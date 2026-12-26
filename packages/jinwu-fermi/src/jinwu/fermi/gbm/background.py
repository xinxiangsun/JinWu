"""GDT polynomial backgrounds, integrated covariance and residual validation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

from .intervals import _validate_intervals

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GBMBackgroundSummary:
    """Selected local polynomial-background fit metadata."""

    polynomial_order: int
    aicc: float
    statistic: float
    dof: int
    fit_ranges_met: tuple[tuple[float, float], ...]
    bin_size_s: float
    n_parameters: int | None = None
    n_observations: int | None = None
    model_selection: str = "aicc"
    residual_validation: Mapping[str, Any] | None = None
    candidate_scores: Mapping[str, float | None] = field(default_factory=dict)
    candidate_standard_errors: Mapping[str, float | None] = field(default_factory=dict)
    qualified_orders: tuple[int, ...] = ()
    # Full-range fitters are an in-process implementation detail used to
    # materialize alternate background spectra for the conservative model
    # set.  They are never serialized into JSON manifests.
    candidate_fitters: Mapping[int, Any] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


def integrate_background_interval(fitter: Any, interval: tuple[float, float]) -> Any:
    """Integrate a fitted GDT background exactly over one source interval.

    ``BackgroundFitter.to_bak`` first evaluates the model on every original
    PHAII bin and can therefore include a whole boundary bin.  Calling
    ``interpolate_bins([start], [stop])`` evaluates the fitted model on the
    requested interval itself and preserves its true exposure before creating
    the OGIP BAK object.  A missing interpolation API is a hard compatibility
    error rather than a silent exposure rescale.
    """
    start, stop = _validate_intervals((interval,))[0]
    interpolate = getattr(fitter, "interpolate_bins", None)
    if not callable(interpolate):
        raise RuntimeError("GDT BackgroundFitter lacks interpolate_bins; exact BAK integration unavailable")
    tstart = np.asarray([start], dtype=float)
    tstop = np.asarray([stop], dtype=float)
    rates = interpolate(tstart, tstop)
    # Build the integrated spectrum from the interpolated *rate* directly.
    # ``BackgroundRates.integrate_time`` uses an edge-snapped time mask and
    # therefore includes whole 4-s bins for a short source interval.  The
    # fitter's ``get_exposure(..., scale=True)`` supplies the dead-time-aware
    # exposure of the requested interval without changing the model rate.
    from gdt.core.background.primitives import BackgroundSpectrum

    rate_values = np.asarray(getattr(rates, "rates", ()), dtype=float)
    uncertainty_values = np.asarray(getattr(rates, "rate_uncertainty", ()), dtype=float)
    if rate_values.ndim == 2:
        bin_exposure = np.asarray(getattr(rates, "exposure", ()), dtype=float)
        if bin_exposure.shape != (rate_values.shape[0],) or np.any(bin_exposure <= 0):
            raise RuntimeError("interpolated background has invalid per-bin exposure")
        total_bin_exposure = float(np.sum(bin_exposure))
        rate_values = np.sum(rate_values * bin_exposure[:, None], axis=0) / total_bin_exposure
        uncertainty_values = np.sqrt(
            np.sum((uncertainty_values * bin_exposure[:, None]) ** 2, axis=0)
        ) / total_bin_exposure
    elif rate_values.ndim == 1:
        rate_values = rate_values.reshape(-1)
        uncertainty_values = uncertainty_values.reshape(-1)
    else:
        raise RuntimeError("interpolated background rates have an invalid shape")
    if rate_values.size == 0 or uncertainty_values.shape != rate_values.shape:
        raise RuntimeError("interpolated background rates have inconsistent shapes")
    data_obj = getattr(fitter, "_data_obj", None)
    exposure_value = None
    get_exposure = getattr(data_obj, "get_exposure", None)
    if callable(get_exposure):
        try:
            exposure_value = float(get_exposure((start, stop), scale=True))
        except TypeError:
            # ``Phaii.get_exposure`` forwards to its underlying
            # ``TimeEnergyBins`` object but does not expose the ``scale``
            # keyword.  Use that lower-level implementation when available;
            # its scaled result is the only one that respects partial edge
            # bins for a short source interval.
            data_bins = getattr(data_obj, "data", None)
            scaled_get_exposure = getattr(data_bins, "get_exposure", None)
            if callable(scaled_get_exposure):
                exposure_value = float(scaled_get_exposure((start, stop), scale=True))
            else:
                exposure_value = float(get_exposure((start, stop)))
    # Lightweight GDT-compatible objects may expose the exact requested
    # exposure on the interpolated result rather than on _data_obj. It
    # is acceptable to use that value; fabricating stop-start would treat
    # dead time and GTI gaps as live time and silently bias the spectrum.
    if exposure_value is None:
        interpolated_exposure = np.asarray(getattr(rates, "exposure", ()), dtype=float)
        if interpolated_exposure.size == 1:
            exposure_value = float(interpolated_exposure.reshape(-1)[0])
    if exposure_value is None or not math.isfinite(exposure_value) or exposure_value <= 0:
        raise RuntimeError(
            "fitted background does not expose the exact source-interval exposure; "
            "refusing to substitute geometric duration"
        )
    emin = np.asarray(getattr(rates, "emin", getattr(rates, "lo_edges", ())), dtype=float)
    emax = np.asarray(getattr(rates, "emax", getattr(rates, "hi_edges", ())), dtype=float)
    if emin.shape != rate_values.shape or emax.shape != rate_values.shape:
        raise RuntimeError("interpolated background energy bounds do not match channels")
    spectrum = BackgroundSpectrum(
        rate_values,
        uncertainty_values,
        emin,
        emax,
        np.full(rate_values.size, exposure_value, dtype=float),
    )
    from gdt.core.pha import Bak
    from gdt.core.data_primitives import Gti

    headers = getattr(data_obj, "headers", None)
    kwargs = {}
    if headers is not None:
        # GDT ``FileHeaders`` intentionally implements ``keys``/``__getitem__``
        # rather than ``Mapping.get``.  Preserve only the SPECTRUM header
        # cards accepted by ``Bak.from_data`` and fall back to PRIMARY for
        # lightweight test doubles.
        spectrum_headers = None
        for key in ("SPECTRUM", "PRIMARY"):
            try:
                spectrum_headers = headers[key]
            except (KeyError, TypeError, AttributeError):
                continue
            if spectrum_headers is not None:
                break
        if spectrum_headers is not None:
            kwargs.update(dict(spectrum_headers))
    return Bak.from_data(spectrum, gti=Gti.from_list([(start, stop)]), **kwargs)


def validate_background_residuals(
    observed_rates: np.ndarray,
    predicted_rates: np.ndarray,
    rate_errors: np.ndarray,
    *,
    times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check mean, trend and nominal Gaussian residual coverage.

    Arrays may be ``(time, channel)`` or one-dimensional.  This is a compact
    diagnostic gate for polynomial-background extrapolation; it does not turn
    a failed check into an extra systematic error.  Callers should mark the
    resulting upper limit ``needs_review`` when ``passed`` is false.
    """
    observed = np.asarray(observed_rates, dtype=float)
    predicted = np.asarray(predicted_rates, dtype=float)
    errors = np.asarray(rate_errors, dtype=float)
    if observed.shape != predicted.shape or observed.shape != errors.shape:
        raise ValueError("observed, predicted and rate_errors must have matching shapes")
    if observed.size == 0 or np.any(~np.isfinite(observed)) or np.any(~np.isfinite(predicted)):
        raise ValueError("background residual arrays must be finite and non-empty")
    if np.any(~np.isfinite(errors)) or np.any(errors <= 0):
        raise ValueError("background rate_errors must be finite and positive")
    standardized = (observed - predicted) / errors
    flat = standardized.reshape(-1)
    mean = float(np.mean(flat))
    std = float(np.std(flat, ddof=1)) if flat.size > 1 else 0.0
    mean_half_width = 1.96 * (std / math.sqrt(flat.size)) if flat.size > 1 else math.inf
    mean_ok = abs(mean) <= mean_half_width
    trend_slope = 0.0
    trend_ok = True
    if times is not None:
        time_values = np.asarray(times, dtype=float)
        if observed.ndim == 1:
            if time_values.shape != observed.shape:
                raise ValueError("times must match the time axis")
            y = flat
            x = time_values
        else:
            if time_values.shape != (observed.shape[0],):
                raise ValueError("times must have one value per time bin")
            x = np.repeat(time_values, observed.shape[1])
            y = flat
        centered = x - np.mean(x)
        denominator = float(np.sum(centered**2))
        if denominator > 0:
            trend_slope = float(np.sum(centered * y) / denominator)
            trend_scale = float(np.std(y, ddof=1) / math.sqrt(max(1, y.size)))
            trend_ok = abs(trend_slope) <= 3.0 * trend_scale / max(float(np.std(x, ddof=1)), 1e-30)
    within_68_count = int(np.sum(np.abs(flat) <= 1.0))
    within_95_count = int(np.sum(np.abs(flat) <= 1.96))
    sample_count = int(flat.size)
    within_68 = within_68_count / sample_count
    within_95 = within_95_count / sample_count
    # Treat the nominal Gaussian coverages as binomial probabilities.  A
    # fixed fraction cut (for example 0.50--0.86) is too permissive for large
    # control samples and too strict for small ones; the exact interval makes
    # the finite-sample uncertainty explicit in the diagnostic payload.
    coverage_68_interval = _binomial_interval(
        within_68_count, sample_count, confidence=0.95
    )
    coverage_95_interval = _binomial_interval(
        within_95_count, sample_count, confidence=0.95
    )
    nominal_68 = float(NormalDist().cdf(1.0) - NormalDist().cdf(-1.0))
    nominal_95 = float(NormalDist().cdf(1.96) - NormalDist().cdf(-1.96))
    coverage_68_ok = coverage_68_interval[0] <= nominal_68 <= coverage_68_interval[1]
    coverage_95_ok = coverage_95_interval[0] <= nominal_95 <= coverage_95_interval[1]
    coverage_ok = bool(coverage_68_ok and coverage_95_ok)
    return {
        "passed": bool(mean_ok and trend_ok and coverage_ok),
        "mean": mean,
        "mean_95_half_width": float(mean_half_width),
        "trend_slope": trend_slope,
        "coverage_68": within_68,
        "coverage_95": within_95,
        "coverage_68_nominal": nominal_68,
        "coverage_95_nominal": nominal_95,
        "coverage_68_interval": list(coverage_68_interval),
        "coverage_95_interval": list(coverage_95_interval),
        "coverage_68_ok": bool(coverage_68_ok),
        "coverage_95_ok": bool(coverage_95_ok),
        "sample_count": sample_count,
    }


def _binomial_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return a finite-sample two-sided binomial interval.

    SciPy is already an optional dependency of the GBM fitting stack, but the
    Wilson calculation keeps diagnostics usable with lightweight GDT test
    doubles when ``scipy.stats`` is unavailable.  This interval is a check on
    predictive coverage only; it is never folded into the source likelihood.
    """
    # 方法：二项比例 p=k/n 的有限样本双侧置信区间：优先 Clopper-Pearson 精确区间
    #       （beta 分位数：下限 beta.ppf(alpha/2, k, n-k+1)，上限
    #       beta.ppf(1-alpha/2, k+1, n-k)），scipy 缺席时回退 Wilson 分数区间
    #       center=(p+z^2/2n)/(1+z^2/n)，half=z*sqrt(p(1-p)/n+z^2/4n^2)/(1+z^2/n)。
    # 参考：Clopper & Pearson, 1934, Biometrika 26, 404 (doi:10.1093/biomet/26.4.404)；
    #       Wilson, 1927, J. Am. Stat. Assoc. 22, 209 (doi:10.1080/01621459.1927.10502953)；
    #       Brown, Cai & DasGupta, 2001, Statist. Sci. 16, 101（两种区间的适用性比较）。
    n = int(trials)
    k = int(successes)
    level = float(confidence)
    if n <= 0 or k < 0 or k > n or not 0.0 < level < 1.0:
        raise ValueError("invalid binomial interval inputs")
    tail = (1.0 - level) / 2.0
    try:
        from scipy.stats import beta

        lower = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
        upper = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
        if math.isfinite(lower) and math.isfinite(upper):
            return max(0.0, lower), min(1.0, upper)
    except Exception:  # pragma: no cover - lightweight installations only
        pass
    z = NormalDist().inv_cdf(1.0 - tail)
    proportion = k / n
    denominator = 1.0 + z * z / n
    center = (proportion + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(
        proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _background_channel_count(phaii: Any, fitter: Any) -> int:
    """Return the number of valid energy channels used by GDT background fits."""
    for owner in (phaii, getattr(phaii, "data", None), getattr(fitter, "_data_obj", None)):
        if owner is None:
            continue
        for name in ("num_chans", "num_channels", "nchan"):
            value = getattr(owner, name, None)
            if value is not None:
                try:
                    integer = int(value)
                except (TypeError, ValueError):
                    continue
                if integer > 0:
                    return integer
        counts = getattr(owner, "counts", None)
        if counts is not None:
            array = np.asarray(counts)
            if array.ndim >= 2 and array.shape[-1] > 0:
                return int(array.shape[-1])
    statistic = np.asarray(getattr(fitter, "statistic", []), dtype=float)
    if statistic.ndim > 0 and statistic.size > 1:
        return int(statistic.size)
    return 1


def _background_holdout_statistics(
    phaii: Any,
    ranges: tuple[tuple[float, float], ...],
    *,
    order: int,
) -> tuple[float, float] | None:
    """Score a polynomial order on contiguous held-out background blocks.

    The score is the Poisson deviance of predicted counts, evaluated on the
    last fifth of each requested background window after fitting the earlier
    four fifths.  It is deliberately a predictive check rather than a second
    likelihood term.  ``None`` means that the GDT object does not expose a
    usable time/count grid, in which case the caller records an AICc fallback.
    """
    # 方法：留出验证（hold-out）：每段本底窗前 80% 拟合 k 阶多项式，后 20% 计算
    #       Poisson 偏差 D = 2*sum[ mu - y + y*ln(y/mu) ]（y=0 时 y*ln(y/mu)=0），
    #       返回均值与标准误；要求训练箱数 >= order+2（k 阶多项式需至少 k+2 个
    #       独立时间箱）。
    # 参考：McCullagh & Nelder, 1989, "Generalized Linear Models" 2nd ed.
    #       (Chapman & Hall) §2.3（Poisson deviance 定义）；
    #       Scargle, Norris, Jackson & Chiang, 2013, ApJ 764, 167 中的期望计数用法可对照。
    from gdt.core.background.binned import Polynomial
    from gdt.core.background.fitter import BackgroundFitter

    data = getattr(phaii, "data", phaii)
    tstart = np.asarray(getattr(data, "tstart", ()), dtype=float)
    tstop = np.asarray(getattr(data, "tstop", ()), dtype=float)
    counts = np.asarray(getattr(data, "counts", ()), dtype=float)
    exposure = np.asarray(getattr(data, "exposure", ()), dtype=float)
    if (
        tstart.ndim != 1
        or tstop.shape != tstart.shape
        or counts.ndim != 2
        or exposure.shape != tstart.shape
        or counts.shape[0] != tstart.size
        or np.any(~np.isfinite(tstart))
        or np.any(~np.isfinite(tstop))
        or np.any(~np.isfinite(counts))
        or np.any(~np.isfinite(exposure))
        or np.any(exposure <= 0)
    ):
        return None
    train_ranges: list[tuple[float, float]] = []
    holdout_ranges: list[tuple[float, float]] = []
    for start, stop in ranges:
        width = float(stop - start)
        if width <= 0:
            continue
        split = float(start + 0.8 * width)
        # A polynomial of order k needs at least k+2 independent time bins;
        # short windows are left to the AICc fallback rather than extrapolated.
        train_mask = (tstart >= start) & (tstop <= split) & (tstop > tstart)
        valid_mask = (tstart >= split) & (tstop <= stop) & (tstop > tstart)
        if int(np.sum(train_mask)) < int(order + 2) or int(np.sum(valid_mask)) < 2:
            continue
        train_ranges.append((float(start), split))
        holdout_ranges.append((split, float(stop)))
    if not train_ranges or not holdout_ranges:
        return None
    try:
        fitter = BackgroundFitter.from_phaii(
            phaii,
            Polynomial,
            time_ranges=train_ranges,
        )
        fitter.fit(order=order)
        deviance_terms: list[float] = []
        for (hold_start, hold_stop) in holdout_ranges:
            mask = (tstart >= hold_start) & (tstop <= hold_stop) & (tstop > tstart)
            if not np.any(mask):
                continue
            predicted_obj = fitter.interpolate_bins(tstart[mask], tstop[mask])
            predicted_rates = np.asarray(predicted_obj.rates, dtype=float)
            if predicted_rates.ndim == 1:
                predicted_rates = predicted_rates.reshape(1, -1)
            observed_counts = counts[mask]
            exposure_values = exposure[mask]
            if predicted_rates.shape != observed_counts.shape:
                return None
            expected_counts = np.maximum(predicted_rates * exposure_values[:, None], 1e-12)
            if np.any(~np.isfinite(expected_counts)) or np.any(expected_counts <= 0):
                return None
            # Poisson deviance remains well-defined at zero observed counts.
            log_term = np.zeros_like(observed_counts, dtype=float)
            positive = observed_counts > 0
            log_term[positive] = observed_counts[positive] * np.log(
                observed_counts[positive] / expected_counts[positive]
            )
            terms = 2.0 * (expected_counts - observed_counts + log_term)
            deviance_terms.extend(float(value) for value in terms.ravel())
        if not deviance_terms:
            return None
        values = np.asarray(deviance_terms, dtype=float)
        if np.any(~np.isfinite(values)):
            return None
        mean = float(np.mean(values))
        standard_error = (
            float(np.std(values, ddof=1) / math.sqrt(values.size))
            if values.size > 1
            else math.inf
        )
        return mean, standard_error
    except Exception as exc:
        logger.debug("background holdout order %d unavailable: %s", order, exc)
        return None


def _select_polynomial_background(phaii: Any, ranges: tuple[tuple[float, float], ...], *, background_bin_s: float) -> tuple[Any, GBMBackgroundSummary]:
    # 方法：对 0/1/2 阶局部多项式背景（GDT Polynomial，逐能道独立拟合）做模型选择：
    #       AICc = statistic + 2k + 2k(k+1)/(n-k-1)，k=(order+1)*n_channels（每能道
    #       一套系数），n=max(k+2, dof+k, N_data)；另有 Poisson deviance hold-out
    #       预测打分（见 _background_holdout_statistics），双门择优。
    # 参考：Akaike, 1974, IEEE Trans. Autom. Control 19, 716 (doi:10.1109/TAC.1974.1100705)；
    #       Sugiura, 1978, Commun. Stat. A7, 13 (doi:10.1080/03610927808827599)（AICc 小样本修正）；
    #       Burnham & Anderson, 2002, "Model Selection and Multimodel Inference" 2nd ed. (Springer)；
    #       多项式背景本身为 GBM 官方 TTE 本底方法（GDT core.background.binned.Polynomial，
    #       与 HEASoft gbacc/gback 多项式本底同族）。
    from gdt.core.background.binned import Polynomial
    from gdt.core.background.fitter import BackgroundFitter

    candidates: list[
        tuple[float, Any, GBMBackgroundSummary, float | None, float | None]
    ] = []
    for order in (0, 1, 2):
        # FIX(C8): protect against singular matrix in polynomial background fitting
        try:
            fitter = BackgroundFitter.from_phaii(phaii, Polynomial, time_ranges=list(ranges))
            fitter.fit(order=order)
        except np.linalg.LinAlgError:
            logger.warning("polynomial order %d fit singular; skipping", order)
            continue
        except Exception as exc:  # noqa: BLE001 - fitting may fail for various numerical reasons
            logger.warning("polynomial order %d fit failed: %s", order, exc)
            continue
        statistic = float(np.nansum(np.asarray(fitter.statistic, dtype=float)))
        dof = int(np.nansum(np.asarray(fitter.dof, dtype=float)))
        # The polynomial is fitted independently for every valid energy
        # channel.  Counting only ``order + 1`` under-penalizes multi-channel
        # models and yields an invalid AICc.  Derive the number of channels
        # from the PHAII data (falling back to the statistic vector for small
        # test doubles) and count one coefficient set per channel.
        n_channels = _background_channel_count(phaii, fitter)
        n_parameters = (order + 1) * n_channels
        data_counts = np.asarray(getattr(getattr(phaii, "data", None), "counts", ()))
        n_data = int(data_counts.size) if data_counts.ndim == 2 else 0
        n_observations = max(n_parameters + 2, dof + n_parameters, n_data)
        correction = 2.0 * n_parameters * (n_parameters + 1) / (n_observations - n_parameters - 1)
        aicc = statistic + 2.0 * n_parameters + correction
        residual_validation = _validate_fitted_background(phaii, fitter, ranges=ranges)
        summary = GBMBackgroundSummary(
            polynomial_order=order,
            aicc=float(aicc),
            statistic=statistic,
            dof=dof,
            fit_ranges_met=ranges,
            bin_size_s=float(background_bin_s),
            n_parameters=int(n_parameters),
            n_observations=int(n_observations),
            model_selection="aicc_fallback",
            residual_validation=residual_validation,
        )
        holdout_statistics = _background_holdout_statistics(
            phaii,
            ranges,
            order=order,
        )
        holdout_score = (
            None if holdout_statistics is None else float(holdout_statistics[0])
        )
        holdout_standard_error = (
            None if holdout_statistics is None else float(holdout_statistics[1])
        )
        candidates.append(
            (aicc, fitter, summary, holdout_score, holdout_standard_error)
        )
    # FIX(C8): if all polynomial orders failed, raise an explicit error
    if not candidates:
        raise RuntimeError("all polynomial background orders failed (singular matrix or fitting error)")
    holdout_scores = {
        str(item[2].polynomial_order): (None if item[3] is None else float(item[3]))
        for item in candidates
    }
    holdout_standard_errors = {
        str(item[2].polynomial_order): (
            None if item[4] is None else float(item[4])
        )
        for item in candidates
    }
    holdout_candidates = [item for item in candidates if item[3] is not None]
    if len(holdout_candidates) >= 2:
        # ``BackgroundFitter.parameters`` is not stable across GDT releases;
        # use the selected tuple's identity instead of relying on it.
        selected_item = min(holdout_candidates, key=lambda item: float(item[3]))
        selected_summary = selected_item[2]
        selected_order = int(selected_summary.polynomial_order)
        best_score = float(selected_item[3])
        best_error = float(selected_item[4]) if selected_item[4] is not None else 0.0
        if not math.isfinite(best_error):
            best_error = 0.0
        qualified_orders = tuple(
            int(item[2].polynomial_order)
            for item in holdout_candidates
            if float(item[3]) <= best_score + best_error
            and isinstance(item[2].residual_validation, Mapping)
            and bool(item[2].residual_validation.get("passed", False))
        )
        # The hold-out fitters were trained on only the first 80% of each
        # control block.  Refit every qualified order on the complete control
        # windows before materialising a source-interval BAK; otherwise an
        # alternate model would be evaluated with a different exposure/model
        # contract from the selected one.
        final_fitters: dict[int, Any] = {}
        for order in qualified_orders:
            try:
                final_fitter = BackgroundFitter.from_phaii(
                    phaii,
                    Polynomial,
                    time_ranges=list(ranges),
                )
                final_fitter.fit(order=int(order))
                final_fitters[int(order)] = final_fitter
            except Exception as exc:
                logger.warning(
                    "qualified background order %d refit failed: %s", order, exc
                )
        if selected_order in final_fitters:
            selected_summary = replace(
                selected_summary,
                model_selection="poisson_deviance_holdout_qualified",
                candidate_scores=holdout_scores,
                candidate_standard_errors=holdout_standard_errors,
                qualified_orders=tuple(sorted(final_fitters)),
                candidate_fitters=final_fitters,
            )
            return final_fitters[selected_order], selected_summary
        logger.warning(
            "selected holdout background order %d could not be refit on all windows",
            selected_order,
        )
    _, fitter, summary, _, _ = min(candidates, key=lambda item: item[0])
    selected_order = int(summary.polynomial_order)
    qualified_orders = (
        (selected_order,)
        if isinstance(summary.residual_validation, Mapping)
        and bool(summary.residual_validation.get("passed", False))
        else ()
    )
    summary = replace(
        summary,
        candidate_scores=holdout_scores,
        candidate_standard_errors=holdout_standard_errors,
        qualified_orders=qualified_orders,
        candidate_fitters={
            int(item[2].polynomial_order): item[1]
            for item in candidates
            if int(item[2].polynomial_order) in qualified_orders
        },
    )
    return fitter, summary


def _validate_fitted_background(
    phaii: Any,
    fitter: Any,
    *,
    ranges: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any] | None:
    """Run residual diagnostics on background windows only.

    ``phaii`` normally spans the source interval as well as both off-source
    windows.  Including the source bins in a background residual check would
    turn a real flare into an apparent background-model failure, so the
    optional ``ranges`` argument explicitly restricts the diagnostic to the
    continuous off-source blocks used by the fitter.
    """
    data = getattr(phaii, "data", phaii)
    tstart = getattr(data, "tstart", None)
    tstop = getattr(data, "tstop", None)
    counts = getattr(data, "counts", None)
    exposure = getattr(data, "exposure", None)
    if any(value is None for value in (tstart, tstop, counts, exposure)):
        return None
    try:
        tstart_array = np.asarray(tstart, dtype=float)
        tstop_array = np.asarray(tstop, dtype=float)
        count_array = np.asarray(counts, dtype=float)
        exposure_array = np.asarray(exposure, dtype=float)
        if count_array.ndim != 2 or exposure_array.shape != (count_array.shape[0],):
            return None
        if np.any(tstop_array <= tstart_array) or np.any(exposure_array <= 0):
            return {"passed": False, "error": "invalid_time_or_exposure_grid"}
        interpolated = fitter.interpolate_bins(tstart_array, tstop_array)
        predicted = np.asarray(interpolated.rates, dtype=float)
        if predicted.shape != count_array.shape:
            return None
        if ranges is not None:
            selected = np.zeros(tstart_array.shape, dtype=bool)
            for start, stop in ranges:
                # Only complete bins inside an off-source block are valid
                # residual controls.  A bin crossing a source/background
                # boundary can contain source photons (or a guard interval)
                # and must not be allowed into the background diagnostic.
                selected |= (tstart_array >= float(start)) & (
                    tstop_array <= float(stop)
                )
            if not np.any(selected):
                return {
                    "passed": False,
                    "error": "no_background_bins_for_residual_validation",
                    "ranges_met": [list(item) for item in ranges],
                }
            tstart_array = tstart_array[selected]
            tstop_array = tstop_array[selected]
            count_array = count_array[selected]
            exposure_array = exposure_array[selected]
            predicted = predicted[selected]
        observed = count_array / exposure_array[:, None]
        errors = np.sqrt(np.maximum(count_array, 1.0)) / exposure_array[:, None]
        times = 0.5 * (tstart_array + tstop_array)
        result = validate_background_residuals(observed, predicted, errors, times=times)
        result["ranges_met"] = (
            None if ranges is None else [list(item) for item in ranges]
        )
        result["background_bin_count"] = int(tstart_array.size)
        return result
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}:{exc}"}


def _ensure_gdt_polynomial_basis() -> None:
    """Stabilize GDT ``Polynomial`` background fits for continuous data.

    GDT evaluates the time basis as raw ``MET**k`` integrals.  For trigger
    data (times referenced to the trigger) that is well conditioned, but the
    continuous daily TTE used here carries absolute MET ~8e8 s, so the order-1
    and order-2 normal matrices reach condition numbers ~1e19/1e28 and
    ``np.linalg.inv`` fails with "Singular matrix".  The patch normalizes the
    basis to ``[-1, 1]`` over the span cached at fit time; every later
    evaluation (model, uncertainty, interpolate/to_bak extrapolation under the
    source window) reuses the same cached span, so the fitted coefficients
    keep exactly their original meaning.
    """
    from gdt.core.background.binned import Polynomial

    if getattr(Polynomial, "_jinwu_normalized_basis", False):
        return

    # FIX(H2): verify GDT Polynomial API compatibility before patching
    import inspect
    for attr in ("_eval_basis", "_eval_model"):
        if not hasattr(Polynomial, attr):
            raise RuntimeError(
                f"GDT Polynomial class missing {attr!r}; jinwu patch incompatible"
            )
    sig = inspect.signature(Polynomial._eval_basis)
    if len(sig.parameters) != 3:
        raise RuntimeError(
            f"GDT Polynomial._eval_basis signature changed: {sig}; jinwu patch may be incompatible"
        )
    logger.info("GDT Polynomial._eval_basis signature: %s", sig)

    def _edges(self, tstart, tstop):
        t0, t1 = self._norm_span
        mid = 0.5 * (t0 + t1)
        half = 0.5 * (t1 - t0)
        s_lo = (np.asarray(tstart, dtype=float) - mid) / half
        s_hi = (np.asarray(tstop, dtype=float) - mid) / half
        ds = s_hi - s_lo
        zerowidth = ds <= 0.0
        ds[zerowidth] = 2e-6 / half
        s_hi[zerowidth] = s_lo[zerowidth] + ds[zerowidth]
        return s_lo, s_hi, ds

    def _eval_basis(self, tstart, tstop):
        if getattr(self, "_norm_span", None) is None:
            # FIX(C6): guard against degenerate time span (t0 == t1) causing NaN propagation
            t0, t1 = float(np.min(tstart)), float(np.max(tstop))
            if t0 >= t1:
                t0, t1 = t0 - 1.0, t1 + 1.0
            object.__setattr__(self, "_norm_span", (t0, t1))
        s_lo, s_hi, ds = _edges(self, tstart, tstop)
        basis_func = np.array(
            [
                (s_hi ** (i + 1.0) - s_lo ** (i + 1.0)) / ((i + 1.0) * ds)
                for i in range(self._order + 1)
            ]
        )
        return np.tile(basis_func[:, :, np.newaxis], self._numchans)

    def _eval_model(self, tstart, tstop):
        s_lo, s_hi, ds = _edges(self, tstart, tstop)
        model = np.zeros((tstart.size, self._numchans))
        for i in range(self._order + 1):
            model += (
                self._coeff[i, :]
                * (
                    (s_hi[:, np.newaxis] ** (i + 1.0) - s_lo[:, np.newaxis] ** (i + 1.0))
                    / ((i + 1.0) * ds[:, np.newaxis])
                )
            ).astype(float)
        if model.ndim == 1:
            model = model.reshape(-1, 1)
        return model

    _eval_basis.__name__ = "_eval_basis"
    _eval_model.__name__ = "_eval_model"
    Polynomial._eval_basis = _eval_basis
    Polynomial._eval_model = _eval_model
    Polynomial._jinwu_normalized_basis = True
