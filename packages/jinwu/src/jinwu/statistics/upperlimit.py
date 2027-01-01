"""Observed count and Gaussian-rate upper limits."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from statistics import NormalDist
from typing import Any, Literal
from astropy import units as u
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.special import gammaincc, gammainccinv


@dataclass(frozen=True, slots=True)
class OneSidedLevel:
    """One-sided Gaussian-equivalent level; posterior bounds have no delta threshold."""

    sigma: float
    confidence: float
    delta_stat: float | None
    label: str

    @classmethod
    def from_sigma(cls, sigma: float) -> "OneSidedLevel":
        value = float(sigma)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("one-sided sigma must be finite and positive")
        confidence = NormalDist().cdf(value)
        return cls(
            sigma=value,
            confidence=float(confidence),
            delta_stat=float(value * value),
            label=f"one-sided {value:g} sigma",
        )

    @classmethod
    def from_confidence(cls, confidence: float) -> "OneSidedLevel":
        value = float(confidence)
        if not math.isfinite(value) or not 0.5 < value < 1.0:
            raise ValueError("one-sided confidence must be between 0.5 and 1")
        sigma = NormalDist().inv_cdf(value)
        level = cls.from_sigma(float(sigma))
        return replace(
            level,
            confidence=value,
            label=f"one-sided {100.0 * value:g}%",
        )


def rapid_xmm_upper_limit(
    counts: int,
    background: float,
    *,
    confidence: float = 0.9,
) -> float:
    """Return a fixed-background Bayesian source-count upper limit.

    Parameters
    ----------
    counts : int
        Total observed aperture counts (source plus background), not net counts.
    background : float
        Fixed expected background counts in the same aperture and time/energy
        window. Its uncertainty is not propagated.
    confidence : float, optional
        Posterior probability below the upper limit, strictly between 0 and 1.

    Returns
    -------
    float
        Non-negative source-count upper limit in the aperture. Divide by the
        exposure in seconds and the encircled energy fraction for a count rate,
        or by the response-folded counts per unit flux for a flux limit. Apply
        the aperture correction only once.

    Notes
    -----
    Uses a uniform prior for non-negative source counts, with likelihood
    ``Poisson(counts | source + background)``. Implements Ruiz et al. (2022),
    MNRAS 511, 4265, equations (7)--(10), using the equivalent upper-gamma
    survival ratio to avoid subtraction from unity:
    https://doi.org/10.1093/mnras/stac272 .
    This is a posterior quantile, not a detection threshold or a calibrated
    frequentist confidence limit.
    """
    n, b, probability = float(counts), float(background), float(confidence)
    if not math.isfinite(n) or n < 0 or not n.is_integer():
        raise ValueError("counts must be a non-negative integer (total aperture counts)")
    if not math.isfinite(b) or b < 0:
        raise ValueError("background must be finite and non-negative")
    if not math.isfinite(probability) or not 0 < probability < 1:
        raise ValueError("confidence must be finite and between 0 and 1")
    log_tail = math.log1p(-probability)
    if n == 0:
        return -log_tail
    tail = (1.0 - probability) * float(gammaincc(n + 1.0, b))
    if tail >= np.finfo(float).tiny:
        upper = float(gammainccinv(n + 1.0, tail)) - b
        if math.isfinite(upper) and upper > 0:
            return upper

    # In a deep background deficit Q(n+1, b) can underflow. For integer n,
    # Q(n+1,x) = exp(-x) x**n/n! * sum_j (n)_j/x**j. Here b > n,
    # so the decreasing recurrence converges without large exponentials.
    if b <= n:
        raise RuntimeError("Could not resolve the fixed-background posterior tail")

    def log_series(x: float) -> float:
        term = total = 1.0
        for index in range(int(n)):
            term *= (n - index) / x
            total += term
            if term <= 1e-15 * total:
                break
        return math.log(total)

    baseline = log_series(b)
    return float(brentq(
        lambda source: -source + n * math.log1p(source / b)
        + log_series(b + source) - baseline - log_tail,
        0.0, -log_tail / (1.0 - n / b),
    ))


@dataclass(frozen=True, slots=True)
class GaussianNetRateObservation:
    """One signed, background-subtracted Gaussian rate measurement.

    ``net_rate`` and ``unit_source_rate`` are :class:`~astropy.units.Quantity`
    vectors in rate units.  The latter is the response-folded rate predicted
    for amplitude one (for example, a power-law normalization of one).  Use
    either ``rate_error`` for independent channels or ``covariance`` for a
    complete channel covariance in squared rate units.  Signed rates are
    intentionally accepted: a downward background fluctuation is data, not a
    zero-flux replacement.
    """

    name: str
    net_rate: u.Quantity
    unit_source_rate: u.Quantity
    rate_error: u.Quantity | None = None
    covariance: u.Quantity | None = None
    exposure: u.Quantity | None = None
    energy_band_keV: tuple[float, float] | None = None
    detector_normalization: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    # ``STAT_ERR`` is the OGIP name used by BAT survey PHA products.  Keep a
    # keyword-compatible alias while retaining ``rate_error`` as the
    # instrument-neutral name used by the core implementation.
    stat_err: u.Quantity | None = None

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("Gaussian net-rate observation name must not be empty")
        if not isinstance(self.net_rate, u.Quantity):
            raise TypeError("net_rate must be an astropy Quantity")
        if not isinstance(self.unit_source_rate, u.Quantity):
            raise TypeError("unit_source_rate must be an astropy Quantity")
        net = np.asarray(self.net_rate.value, dtype=float)
        template = np.asarray(self.unit_source_rate.value, dtype=float)
        if net.ndim != 1 or net.size == 0:
            raise ValueError("net_rate must be a non-empty one-dimensional quantity")
        if template.shape != net.shape:
            raise ValueError("unit_source_rate must have the same shape as net_rate")
        if np.any(~np.isfinite(net)) or np.any(~np.isfinite(template)):
            raise ValueError("net_rate and unit_source_rate must be finite")
        if np.any(template < 0) or not np.any(template > 0):
            raise ValueError("unit_source_rate must be non-negative and non-zero")
        try:
            self.unit_source_rate.to(self.net_rate.unit)
        except Exception as exc:
            raise ValueError("net_rate and unit_source_rate must have compatible units") from exc

        if self.rate_error is not None and self.stat_err is not None:
            raise ValueError("provide rate_error or stat_err, not both")
        if self.rate_error is None and self.stat_err is not None:
            object.__setattr__(self, "rate_error", self.stat_err)
        if self.rate_error is None and self.covariance is None:
            raise ValueError("provide rate_error or covariance for a Gaussian observation")
        if self.rate_error is not None and self.covariance is not None:
            raise ValueError("provide either rate_error or covariance, not both")
        if self.rate_error is not None:
            if not isinstance(self.rate_error, u.Quantity):
                raise TypeError("rate_error must be an astropy Quantity")
            try:
                error = np.asarray(self.rate_error.to(self.net_rate.unit).value, dtype=float)
            except Exception as exc:
                raise ValueError("rate_error must have units compatible with net_rate") from exc
            if error.shape != net.shape or np.any(~np.isfinite(error)) or np.any(error <= 0):
                raise ValueError("rate_error must be finite, positive and match net_rate")
        if self.covariance is not None:
            if not isinstance(self.covariance, u.Quantity):
                raise TypeError("covariance must be an astropy Quantity")
            try:
                covariance = np.asarray(
                    self.covariance.to(self.net_rate.unit**2).value,
                    dtype=float,
                )
            except Exception as exc:
                raise ValueError("covariance must have squared net_rate units") from exc
            if covariance.shape != (net.size, net.size):
                raise ValueError("covariance must be a square matrix matching net_rate")
            if np.any(~np.isfinite(covariance)) or not np.allclose(
                covariance, covariance.T, rtol=1e-10, atol=1e-14
            ):
                raise ValueError("covariance must be finite and symmetric")
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise ValueError("covariance must be positive definite") from exc
        if self.exposure is not None:
            if not isinstance(self.exposure, u.Quantity):
                raise TypeError("exposure must be an astropy Quantity")
            try:
                exposure_s = float(self.exposure.to_value(u.s))
            except Exception as exc:
                raise ValueError("exposure must have time units") from exc
            if not math.isfinite(exposure_s) or exposure_s <= 0:
                raise ValueError("exposure must be finite and positive")
        if self.energy_band_keV is not None:
            emin, emax = (float(value) for value in self.energy_band_keV)
            if not math.isfinite(emin) or not math.isfinite(emax) or not 0 < emin < emax:
                raise ValueError("energy_band_keV must be finite, positive and increasing")
            object.__setattr__(self, "energy_band_keV", (emin, emax))

    @property
    def stat_err_quantity(self) -> u.Quantity | None:
        """Return the OGIP ``STAT_ERR`` alias as a rate quantity."""
        return self.rate_error


@dataclass(frozen=True, slots=True)
class GaussianNetRateProfileResult:
    """Generalized-least-squares profile result for a non-negative amplitude."""

    signed_mle: float
    constrained_mle: float
    upper_bound: float | None
    amplitude_unit: str
    rate_unit: str
    delta_stat: float
    fit_statistic: float
    null_statistic: float
    profile_amplitudes: np.ndarray
    profile_delta_stat: np.ndarray
    boundary: Literal["interior", "lower_bound"]
    converged: bool
    status: Literal["ready", "failed"]
    construction: str = "gaussian_profile"
    calibration_status: str = "conditional_model"
    confidence_level: float = 0.9986501019683699
    confidence_convention: str = "one_sided_gaussian_equivalent"
    # Statistic evaluated at the returned upper crossing.  Keeping this
    # separately from the requested ``delta_stat`` lets instrument adapters
    # verify the numerical root rather than serializing the target level as
    # if it were an independent recheck.
    profile_delta_at_upper: float | None = None
    flux_upper: float | None = None
    flux_unit: str | None = None
    diagnostics: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def signed_mle_quantity(self) -> u.Quantity:
        return self.signed_mle * _amplitude_unit(self.amplitude_unit)

    @property
    def constrained_mle_quantity(self) -> u.Quantity:
        return self.constrained_mle * _amplitude_unit(self.amplitude_unit)

    @property
    def upper_bound_quantity(self) -> u.Quantity | None:
        return None if self.upper_bound is None else self.upper_bound * _amplitude_unit(self.amplitude_unit)

    def to_payload(self) -> dict[str, Any]:
        """Return the stable observed-upper-bound result contract.

        Arrays are converted to ordinary lists so the payload can be written
        directly to JSON.  The ``background`` block deliberately keeps the
        likelihood and covariance provenance separate from the numerical
        profile result.
        """
        return {
            "observed_upper_bound": {
                "value": self.upper_bound,
                "unit": self.amplitude_unit,
                "energy_band": (
                    None
                    if self.provenance.get("energy_band_keV") is None
                    else list(self.provenance["energy_band_keV"])
                ),
                "confidence_level": self.confidence_level,
                "confidence_convention": self.confidence_convention,
                "spectral_model": self.provenance.get("spectral_model"),
                "signed_mle": self.signed_mle,
                "constrained_mle": self.constrained_mle,
                "construction": self.construction,
                "calibration_status": self.calibration_status,
                "profile_status": self.status,
                "delta_stat": self.delta_stat,
                "profile_delta_at_upper": self.profile_delta_at_upper,
                "fit_statistic": self.fit_statistic,
                "null_statistic": self.null_statistic,
                "flux": self.flux_upper,
                "flux_unit": self.flux_unit,
                "diagnostics": list(self.diagnostics),
            },
            "background": {
                "likelihood": self.provenance.get("background_likelihood", "gaussian_net_rate"),
                "provenance": self.provenance,
                "covariance_source": self.provenance.get("covariance_sources"),
                "residual_validation": self.provenance.get("residual_validation"),
            },
            # Keep the primitive payload schema stable even though a generic
            # Gaussian profile does not calibrate a detection threshold by
            # itself.  Instrument adapters fill this object at the pipeline
            # boundary when controls and injection tests are available.
            "detection_sensitivity": None,
            "profile": {
                "amplitudes": self.profile_amplitudes.tolist(),
                "delta_stat": self.profile_delta_stat.tolist(),
            },
        }


def _gaussian_rate_model(items):
    """Signed GLS amplitude, uncertainty and quadratic statistic for fixed templates."""
    bands = {
        tuple(item.energy_band_keV)
        for item in items
        if item.energy_band_keV is not None
    }
    if len(bands) > 1 or (bands and any(item.energy_band_keV is None for item in items)):
        raise ValueError("all Gaussian observations must use the same energy band")
    rate_unit = items[0].net_rate.unit
    rates: list[np.ndarray] = []
    templates: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    covariance_sources: list[str] = []
    for item in items:
        try:
            rate = np.asarray(item.net_rate.to(rate_unit).value, dtype=float)
            template = np.asarray(item.unit_source_rate.to(rate_unit).value, dtype=float)
        except Exception as exc:
            raise ValueError("all observations must use mutually compatible rate units") from exc
        if item.covariance is not None:
            covariance = np.asarray(item.covariance.to(rate_unit**2).value, dtype=float)
            covariance_sources.append("full_covariance")
        else:
            assert item.rate_error is not None
            errors = np.asarray(item.rate_error.to(rate_unit).value, dtype=float)
            covariance = np.diag(errors**2)
            covariance_sources.append("rate_error_diagonal")
        rates.append(rate)
        templates.append(template)
        covariances.append(covariance)

    rate_vector = np.concatenate(rates)
    template_vector = np.concatenate(templates)
    covariance = _block_diag(covariances)
    try:
        chol = cho_factor(covariance, lower=True, check_finite=False)
        solved_template = cho_solve(chol, template_vector, check_finite=False)
        solved_rate = cho_solve(chol, rate_vector, check_finite=False)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise ValueError("Gaussian rate covariance is not positive definite") from exc
    curvature = float(template_vector @ solved_template)
    score = float(template_vector @ solved_rate)
    if not math.isfinite(curvature) or curvature <= 0 or not math.isfinite(score):
        raise ValueError("Gaussian rate profile has non-positive information")
    signed_mle = score / curvature

    def statistic(amplitude: float) -> float:
        residual = rate_vector - float(amplitude) * template_vector
        solved = cho_solve(chol, residual, check_finite=False)
        return float(residual @ solved)

    return signed_mle, 1.0 / math.sqrt(curvature), statistic, rate_unit, covariance_sources


def profile_gaussian_upper_bound(
    observations: GaussianNetRateObservation | Sequence[GaussianNetRateObservation],
    *,
    level: OneSidedLevel | None = None,
    sigma: float = 3.0,
    delta_stat: float | None = None,
    amplitude_unit: str = "model normalization",
    flux_per_amplitude: u.Quantity | float | None = None,
    flux_unit: u.Unit | str | None = None,
    profile_points: int = 240,
) -> GaussianNetRateProfileResult:
    """Profile a signed Gaussian rate measurement with ``A >= 0``.

    For each observation, ``net_rate`` is the measured background-subtracted
    rate and ``unit_source_rate`` is the response-folded rate for unit
    amplitude.  The combined statistic is

    .. math::

       q(A) = (r-A t)^T C^{-1}(r-A t),

    with a diagonal ``C`` from ``rate_error`` or the supplied full covariance.
    The unconstrained GLS estimate is retained even when negative; only the
    physical source amplitude is constrained to be non-negative.  The upper
    crossing is therefore an observed, conditional profile bound.  It does not
    claim empirical coverage unless an instrument calibration adapter supplies
    that calibration separately.
    """
    if isinstance(observations, GaussianNetRateObservation):
        items = [observations]
    else:
        items = list(observations)
    if not items:
        raise ValueError("at least one Gaussian net-rate observation is required")
    if level is not None and delta_stat is not None:
        raise ValueError("provide either level or delta_stat, not both")
    if level is None:
        if delta_stat is None:
            level = OneSidedLevel.from_sigma(sigma)
        else:
            requested_delta = float(delta_stat)
            if not math.isfinite(requested_delta) or requested_delta <= 0:
                raise ValueError("delta_stat must be finite and positive")
            # Keep the serialized confidence metadata consistent with an
            # explicitly supplied profile level rather than retaining the
            # default 3-sigma label.
            level = OneSidedLevel.from_sigma(math.sqrt(requested_delta))
    delta = float(level.delta_stat if delta_stat is None else delta_stat)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta_stat must be finite and positive")
    if int(profile_points) < 2:
        raise ValueError("profile_points must be at least two")

    signed_mle, scale, statistic, rate_unit, covariance_sources = _gaussian_rate_model(items)
    constrained_mle = max(0.0, signed_mle)
    fit_statistic = statistic(constrained_mle)
    null_statistic = max(0.0, statistic(0.0) - fit_statistic)
    target = fit_statistic + delta

    def crossing(amplitude: float) -> float:
        return statistic(amplitude) - target

    upper_bound: float | None = None
    diagnostics: list[str] = []
    bracket = max(constrained_mle + scale, scale, 1e-12)
    for _ in range(100):
        value = crossing(bracket)
        if math.isfinite(value) and value >= 0:
            break
        bracket *= 2.0
    else:
        diagnostics.append("upper_profile_did_not_cross")
    if not diagnostics:
        try:
            upper_bound = float(
                brentq(crossing, constrained_mle, bracket, xtol=1e-12, rtol=1e-11)
            )
        except (ValueError, RuntimeError) as exc:
            diagnostics.append(f"upper_profile_root_failed:{type(exc).__name__}:{exc}")

    if upper_bound is None:
        amplitudes = np.linspace(0.0, bracket, int(profile_points))
        status: Literal["ready", "failed"] = "failed"
        converged = False
    else:
        amplitudes = np.linspace(0.0, max(1.25 * upper_bound, 1e-12), int(profile_points))
        status = "ready"
        converged = True
    profile_delta_at_upper = (
        None
        if upper_bound is None
        else max(0.0, float(statistic(upper_bound) - fit_statistic))
    )
    profile = np.asarray(
        [max(0.0, statistic(value) - fit_statistic) for value in amplitudes],
        dtype=float,
    )

    flux_upper: float | None = None
    resolved_flux_unit: str | None = None
    if flux_per_amplitude is not None and upper_bound is not None:
        if isinstance(flux_per_amplitude, u.Quantity):
            quantity = flux_per_amplitude
            if flux_unit is not None:
                quantity = quantity.to(u.Unit(flux_unit))
            flux_upper = float(upper_bound * quantity.value)
            resolved_flux_unit = str(quantity.unit)
        else:
            if flux_unit is None:
                raise ValueError("flux_unit is required when flux_per_amplitude is a scalar")
            factor = float(flux_per_amplitude)
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError("flux_per_amplitude must be finite and positive")
            flux_upper = float(upper_bound * factor)
            resolved_flux_unit = str(u.Unit(flux_unit))

    provenance = {
        "rate_unit": str(rate_unit),
        "covariance_sources": covariance_sources,
        "observation_names": [item.name for item in items],
        "construction": "gaussian_net_rate_gls_profile",
        "physical_boundary": "amplitude >= 0",
        "energy_band_keV": (
            list(items[0].energy_band_keV)
            if items[0].energy_band_keV is not None
            else None
        ),
        "spectral_model": items[0].provenance.get("spectral_model"),
        "background_likelihood": items[0].provenance.get(
            "background_likelihood", "gaussian_net_rate"
        ),
        "residual_validation": items[0].provenance.get("residual_validation"),
    }
    return GaussianNetRateProfileResult(
        signed_mle=float(signed_mle),
        constrained_mle=float(constrained_mle),
        upper_bound=upper_bound,
        amplitude_unit=str(amplitude_unit),
        rate_unit=str(rate_unit),
        delta_stat=delta,
        fit_statistic=float(fit_statistic),
        null_statistic=float(null_statistic),
        profile_amplitudes=amplitudes,
        profile_delta_stat=profile,
        boundary="lower_bound" if signed_mle <= 0 else "interior",
        converged=converged,
        status=status,
        confidence_level=float(level.confidence),
        confidence_convention="one_sided_gaussian_equivalent",
        profile_delta_at_upper=profile_delta_at_upper,
        flux_upper=flux_upper,
        flux_unit=resolved_flux_unit,
        diagnostics=tuple(diagnostics),
        provenance=provenance,
    )


def _block_diag(blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Build a dense block-diagonal covariance for independent observations."""
    size = sum(int(block.shape[0]) for block in blocks)
    result = np.zeros((size, size), dtype=float)
    offset = 0
    for block in blocks:
        width = int(block.shape[0])
        if block.shape != (width, width):
            raise ValueError("each covariance block must be square")
        result[offset : offset + width, offset : offset + width] = block
        offset += width
    return result


def _amplitude_unit(value: str) -> u.UnitBase:
    """Return a parsable amplitude unit, treating named normalizations as dimensionless."""
    try:
        return u.Unit(value)
    except ValueError:
        return u.dimensionless_unscaled
