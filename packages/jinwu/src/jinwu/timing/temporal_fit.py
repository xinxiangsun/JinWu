"""Fit temporal models to binned measurements on a common time axis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jinwu.gti import merge_gti


LIGHTCURVE_MODELS = ("powerlaw", "broken_powerlaw", "smoothly_broken_powerlaw")


@dataclass
class BinnedLightcurveFit:
    """Fit diagnostics and the selected bins, with predictions for converged fits."""

    summary: dict
    bins: np.ndarray
    predictions: np.ndarray | None
    evaluate: Callable[[np.ndarray], np.ndarray] | None


def _power_mean(lo, hi, index, reference):
    """Mean of (t / reference)**index over positive-width intervals."""
    exponent = float(np.asarray(index).item()) + 1
    if abs(exponent) < 1e-8:
        return reference * np.log(hi / lo) / (hi - lo)
    fraction = np.ones_like(lo)
    positive = lo > 0
    fraction[positive] = -np.expm1(exponent * np.log(lo[positive] / hi[positive]))
    return reference * np.power(hi / reference, exponent) * fraction / (exponent * (hi - lo))


def _model_fit(model_name, data, intervals, owners, scale):
    from astropy.modeling import Fittable1DModel, Parameter
    from .fit import (
        BrokenPowerLawModel, LightcurveFitter, PowerLawModel, SmoothlyBrokenPowerLawModel,
    )

    start, stop, value, err_lo, err_hi, _ = data.T
    center = (start + stop) / 2
    lo, hi = intervals.T
    duration = hi - lo
    exposure = np.bincount(owners, weights=duration)
    coords = np.arange(len(value), dtype=float)
    fitter = LightcurveFitter((coords, value / scale, (err_lo + err_hi) / (2 * scale)))
    reference = float(np.exp(np.mean(np.log(center))))
    early_floor = -0.95 if np.any(lo == 0) else -8.0
    norm = float(np.clip(np.median(value / scale), 0.05, 5))

    def combine(values, bins):
        return (np.bincount(owners, weights=values * duration) / exposure)[bins.astype(int)]

    if model_name == "powerlaw":
        class Averaged(Fittable1DModel):
            norm = Parameter(default=1.0)
            index = Parameter(default=-0.5)

            @staticmethod
            def evaluate(bins, norm, index):
                return norm * combine(_power_mean(lo, hi, index, reference), bins)

        lower, upper = [0., early_floor], [np.inf, 8.]
        guesses = [[norm, max(early_floor + 0.01, slope)] for slope in (-2., -0.5, 0.5)]
        continuous = lambda time, norm, index: PowerLawModel.evaluate(time, norm, index, reference)
        formula = "norm * (t / reference_s)**index"
    else:
        breaks = np.unique(center)[[1, -2]]
        lower = [0., early_floor, -8., float(breaks[0])]
        upper = [np.inf, 8., 8., float(breaks[1])]
        slopes = ((-0.4, -2.0), (0.5, -0.4), (-0.8, 0.5), (2.0, -2.0))
        guesses = [[norm, early, late, t_break] for (early, late) in slopes
                   for t_break in np.geomspace(*breaks, num=7)[1:-1]]
        if model_name == "broken_powerlaw":
            class Averaged(Fittable1DModel):
                norm = Parameter(default=1.0)
                index1 = Parameter(default=-0.5)
                index2 = Parameter(default=-2.)
                t_break = Parameter(default=100.)

                @staticmethod
                def evaluate(bins, norm, index1, index2, t_break):
                    left, right = lo < t_break, hi > t_break
                    area = np.zeros_like(lo)
                    end = np.minimum(hi[left], t_break)
                    area[left] = _power_mean(lo[left], end, index1, t_break) * (end - lo[left])
                    begin = np.maximum(lo[right], t_break)
                    area[right] += _power_mean(begin, hi[right], index2, t_break) * (hi[right] - begin)
                    return norm * combine(area / duration, bins)

            continuous = BrokenPowerLawModel.evaluate
            formula = "norm * (t / t_break)**index1 before the break and **index2 after it"
        else:
            # A positive smoothness in the existing JinWu model describes a
            # steepening. Fit a positive slope change to keep the indices ordered.
            nodes, weights = np.polynomial.legendre.leggauss(32)
            unit_nodes = (nodes + 1) / 2
            regular = lo > 0
            logs_lo = np.log(lo[regular])
            log_width = np.log(hi[regular]) - logs_lo
            regular_nodes = np.exp(logs_lo[:, None] + log_width[:, None] * unit_nodes)
            regular_weights = log_width[:, None] * regular_nodes / duration[regular, None]

            class Averaged(Fittable1DModel):
                norm = Parameter(default=1.0)
                index1 = Parameter(default=-0.5)
                steepening = Parameter(default=1.5)
                t_break = Parameter(default=100.)

                @staticmethod
                def evaluate(bins, norm, index1, steepening, t_break):
                    power = 1 / (1 + index1) if not np.all(regular) else 1.0
                    values = np.empty_like(lo)
                    values[regular] = (SmoothlyBrokenPowerLawModel.evaluate(
                        regular_nodes, norm, index1, index1 - steepening, t_break, 1.)
                        * regular_weights) @ (weights / 2)
                    # For an interval touching T0, integrate the early power law
                    # analytically via t = hi*u**(1/(1+index1)).
                    ratio = (hi[~regular, None] / t_break) * unit_nodes**power
                    values[~regular] = (norm * power * (hi[~regular] / t_break)**index1
                                        * ((1. / (1. + ratio**steepening)) @ (weights / 2)))
                    return combine(values, bins)

            lower[2], upper[2] = 0., 16.
            guesses = [[a, b, b - c, d] for a, b, c, d in guesses if b > c]
            continuous = lambda time, norm, index1, steepening, t_break: (
                SmoothlyBrokenPowerLawModel.evaluate(time, norm, index1, index1 - steepening, t_break, 1.))
            formula = "norm / ((t / t_break)**(-index1) + (t / t_break)**(-index2)); index2 = index1 - steepening"

    candidates = [
        fitter.fit(Averaged, p0=guess, bounds=(lower, upper), param_names=Averaged.param_names,
                   fitter_method="trf", absolute_sigma=True, maxiter=500, acc=1e-9)
        for guess in guesses
    ]
    converged = [result for result in candidates if result.success]
    if not converged:
        return None, {"optimizer_messages": sorted({r.message for r in candidates})}, None
    best = min(converged, key=lambda result: result.chisq)
    hit = np.isclose(best.params, lower, rtol=1e-5, atol=1e-7)
    hit |= np.isclose(best.params, upper, rtol=1e-5, atol=1e-7)
    covariance = best.covariance
    uncertainty_ok = covariance is not None and np.all(np.isfinite(covariance)) and np.all(best.errors > 0)
    if uncertainty_ok:
        correlation = covariance / np.outer(best.errors, best.errors)
        uncertainty_ok = np.linalg.matrix_rank(correlation, tol=1e-9) == len(best.params)
    transform = np.eye(len(best.params))
    transform[0, 0] = scale
    names = list(best.param_names)
    if model_name == "smoothly_broken_powerlaw":
        transform[2, 1:3] = [1., -1.]
        names[2] = "index2"
    params = dict(zip(names, transform @ best.params, strict=True))
    params = {name: {"value": float(value), "error_1sigma": None} for name, value in params.items()}
    if uncertainty_ok:
        covariance = transform @ covariance @ transform.T
        for parameter, error in zip(params.values(), np.sqrt(np.diag(covariance)), strict=True):
            parameter["error_1sigma"] = float(error)
    if model_name == "powerlaw":
        params["reference_s"] = {"value": reference, "fixed": True}
    elif model_name == "smoothly_broken_powerlaw":
        params["smoothness"] = {"value": 1.0, "fixed": True}
        params["value_at_break"] = {"value": params["norm"]["value"] / 2, "derived": True}
    result = {
        "parameters": params, "covariance_parameter_order": names,
        "covariance": covariance.tolist() if uncertainty_ok else None,
        "bounds": {name: [float(a), float(b) if np.isfinite(b) else None]
                   for name, a, b in zip(best.param_names, lower, upper, strict=True)},
        "boundary_parameters": [name for name, at_bound in zip(best.param_names, hit) if at_bound],
        "chi_square": float(best.chisq), "dof": int(best.dof),
        "reduced_chi_square": float(best.reduced_chisq), "converged_starts": len(converged),
        "attempted_starts": len(candidates), "optimizer_message": best.message, "formula": formula,
    }
    return best.fitted_curve * scale, result, lambda t: continuous(t, *best.params) * scale


def fit_binned_lightcurve(
    bins, *, model, time_min_s=None, time_max_s=None, gtis=None,
    upper_limits=(), invalid_error_profiles=0,
) -> BinnedLightcurveFit:
    """Fit a temporal model averaged over live time in each selected bin.

    Supply one row per bin with start, stop, value, lower error, upper error
    and exposure. Times, exposure, fit-window bounds and GTI pairs are in
    seconds on the same axis. Values and both error magnitudes share the
    caller's observable unit. Signed measurements with valid errors are
    accepted. Only whole bins in the fit window enter the optimization.

    Optional upper limits are (start, stop, limit) triples. They and any
    invalid error profiles excluded upstream count toward the diagnostics.
    The result contains selected bins, fit diagnostics, and, if converged,
    predictions in the supplied unit and a continuous evaluator.
    """
    if model not in LIGHTCURVE_MODELS:
        raise ValueError(f"Expected a model in {LIGHTCURVE_MODELS}")
    for name, value in (("time_min_s", time_min_s), ("time_max_s", time_max_s)):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if time_min_s is not None and time_max_s is not None and time_min_s >= time_max_s:
        raise ValueError("time_min_s must be smaller than time_max_s")
    data = np.asarray(bins, dtype=float)
    if data.shape == (0,):
        data = data.reshape(0, 6)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError("Expected six columns per light-curve bin")
    if gtis is not None:
        gtis = np.asarray(gtis, dtype=float)
        if gtis.shape == (0,):
            gtis = gtis.reshape(0, 2)
        if gtis.ndim != 2 or gtis.shape[1] != 2:
            raise ValueError("Expected start and stop columns for good-time intervals")
        if not np.isfinite(gtis).all() or np.any(gtis[:, 1] <= gtis[:, 0]):
            raise ValueError("Good-time intervals must have finite, increasing bounds")
        if len(gtis):
            gtis = np.column_stack(merge_gti(gtis[:, 0], gtis[:, 1], tol=0.0))
    result = {}
    prediction = evaluate = None
    exclusions = Counter(upper_limits=len(upper_limits), invalid_error_profiles=invalid_error_profiles)
    selected = []
    for i, (start, stop, value, lo, hi, exposure) in enumerate(data):
        if not np.all(np.isfinite([start, stop, exposure])) or stop <= start or exposure <= 0:
            exclusions["invalid_time_or_no_exposure"] += 1
        elif start < -1e-6 or (time_min_s is not None and start < time_min_s - 1e-6) or (
            time_max_s is not None and stop > time_max_s + 1e-6
        ):
            exclusions["outside_fit_window"] += 1
        elif not np.all(np.isfinite([value, lo, hi])) or min(lo, hi) <= 0:
            exclusions["invalid_measurement_or_error"] += 1
        else:
            selected.append(i)
    data = data[selected]
    data[:, 0] = np.maximum(data[:, 0], 0.0)
    data = data[np.argsort(data[:, 0] + data[:, 1], kind="stable")]
    result.update(excluded_bins=dict(exclusions), fitted_bins=len(data))
    n_params = 2 if model == "powerlaw" else 4
    enough_times = len(np.unique((data[:, 0] + data[:, 1]) / 2)) > n_params
    if not enough_times:
        result.update(status="insufficient_data", reason=f"Model requires at least {n_params + 1} distinct usable bin times")
    elif not np.any(data[:, 2] > 0):
        result.update(status="insufficient_data", reason="No positive measurements to constrain a positive model")
    else:
        intervals, owners, approximated = [], [], 0
        for i, (start, stop, _, _, _, exposure) in enumerate(data):
            live = np.array([[start, stop]])
            if gtis is not None:
                live = np.column_stack((np.maximum(gtis[:, 0], start), np.minimum(gtis[:, 1], stop)))
                live = live[live[:, 1] > live[:, 0]]
                if not len(live) or not np.isclose(np.diff(live).sum(), exposure, rtol=1e-6, atol=5e-6):
                    raise ValueError("Binned exposure disagrees with input good-time intervals")
            elif not np.isclose(stop - start, exposure, rtol=1e-6, atol=5e-6):
                approximated += 1
            intervals.extend(live)
            owners.extend([i] * len(live))
        scale = float(np.median(np.maximum(np.abs(data[:, 2]), (data[:, 3] + data[:, 4]) / 2)))
        prediction, fit, evaluate = _model_fit(model, data, np.asarray(intervals),
                                              np.asarray(owners), scale)
        result.update(fit, fitted_window_s=[float(data[:, 0].min()), float(data[:, 1].max())],
                      partial_bins_assuming_uniform_exposure=approximated,
                      prediction_method="Temporal model averaged over live intervals where provided; otherwise over the bin")
        if prediction is None:
            result["status"] = "fit_failed"
        else:
            reasons = []
            if fit["boundary_parameters"]:
                reasons.append("Parameters reached fitted bounds")
            if fit["covariance"] is None:
                reasons.append("Local covariance could not constrain all parameters")
            if approximated:
                reasons.append("Partial-exposure bins lack intra-bin GTIs")
            result.update(status="requires_review" if reasons else "completed", review_reasons=reasons)
    return BinnedLightcurveFit(result, data, prediction, evaluate)


def save_binned_lightcurve_fit(fit, output, *, xlabel, ylabel, limits=(), log_axes=True, figsize=None):
    """Write predictions.csv and fit.png for a converged fit.

    Axis labels are supplied by the caller. Optional limits are rows of
    start and stop seconds and an upper limit in the observable unit.
    Set log_axes=False for a count-rate diagnostic. ``figsize`` overrides
    the standard single-panel canvas in export inches.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from jinwu.plotting.plotstyle import (
        fit_panel_aspect, get_style, place_legend, resolve_layout, save_figure, set_log_axis,
        set_plot_title, style_context,
    )

    if fit.predictions is None or fit.evaluate is None:
        raise ValueError("A converged fit is required to write predictions")
    layout = resolve_layout("single", figsize=figsize)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction = fit.predictions
    start, stop, value, err_lo, err_hi, exposure = fit.bins.T
    center = (start + stop) / 2
    sigma = (err_lo + err_hi) / 2
    table = np.column_stack((start, stop, center, exposure, value, err_lo, err_hi, sigma,
                             prediction, value - prediction, (value - prediction) / sigma))
    np.savetxt(output / "predictions.csv", table, delimiter=",", comments="", fmt="%.12g",
               header="start_s,stop_s,time_s,exposure_s,value,error_minus,error_plus,sigma,model_bin_mean,residual,pull")
    with style_context():
        palette = get_style()["palette"]
        figure = Figure(**layout["figure_kwargs"])
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ax.errorbar(center, value, xerr=(stop - start) / 2, yerr=(err_lo, err_hi), fmt=".",
                    color=palette["data"], alpha=0.75, label="Data")
        ax.scatter(center, prediction, marker="_", color=palette["model"], label="Bin means")
        bounds = np.geomspace(max(center.min() / 4, start.min()), stop.max(), 300)
        ax.plot(bounds, fit.evaluate(bounds), color=palette["model"], label="Temporal model")
        if len(limits):
            left, right, upper = np.asarray(limits, dtype=float).T
            center_limits = (left + right) / 2
            valid = np.isfinite(center_limits) & (center_limits > 0) & np.isfinite(upper) & (upper > 0)
            if np.any(valid):
                ax.errorbar(center_limits[valid], upper[valid], yerr=0.22 * upper[valid],
                            uplims=True, fmt="none", color=palette["muted"], label="Limits (excluded)")
        if log_axes:
            set_log_axis(ax, "x", fit.bins[:, :2], linthresh=float(np.min(stop - start) / 2))
            set_log_axis(ax, "y", value - err_lo, linthresh=float(np.median(sigma)))
        ax.set(xlabel=xlabel, ylabel=ylabel)
        set_plot_title(ax, "Binned light-curve fit")
        place_legend(ax, grow=figsize is None, frameon=False)
        fit_panel_aspect(ax, figsize=figsize)
        save_figure(figure, output / "fit.png", formats="png", **layout["savefig_kwargs"])
