"""Instrument-configured, response-aware upper-limit calculations.

The legacy :class:`UpperLimit` class remains available for direct XSPEC chain
and ``Fit.error`` work.  New analyses should use :func:`estimate_upper_limit`,
which separates an observed-data bound from a calibrated
detection sensitivity and obtains its statistical strategy from
``InstrumentConfig.upper_limit``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import re
from statistics import NormalDist
import tempfile
from typing import Any, Literal, Protocol, runtime_checkable

from astropy import units as u
from astropy.io import fits
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaincc, gammainccinv, xlogy

from jinwu.core.config import InstrumentConfig, UpperLimitConfig
from jinwu.core.products import jsonable as _json_safe, sha256_file
from jinwu.core.xspec_session import xspec_session
from jinwu.core.fit import (
    XspecChainResult,
    _require_xspec,
    _xspec_chain_models,
    run_xspec_chain,
)

__all__ = [
    "DEFAULT_CHAIN_LEVELS",
    "DEFAULT_ONE_SIDED_CHAIN_LEVELS",
    "DEFAULT_ERROR_DELTAS",
    "UpperLimit",
    "UpperLimitPoint",
    "UpperLimitResult",
    "OneSidedLevel",
    "CountPredictor",
    "CountTemplateModel",
    "XspecCountPredictor",
    "CallablePhotonModelPredictor",
    "UpperLimitObservation",
    "GaussianNetRateObservation",
    "ObservedUpperBound",
    "GaussianNetRateProfileResult",
    "ProfileAmplitudeResult",
    "DetectionSensitivity",
    "DetectionSensitivityAdapter",
    "EmpiricalCalibrationAdapter",
    "ResponseAwareUpperLimitResult",
    "UpperLimitStrategy",
    "register_upper_limit_strategy",
    "FastNormFit",
    "estimate_upper_limit",
    "rapid_xmm_upper_limit",
    "profile_source_amplitude",
]


DEFAULT_CHAIN_LEVELS = {
    # Historical Jinwu defaults.  These central Gaussian coverages were used
    # directly as posterior quantiles and are retained for numerical backward
    # compatibility only.
    "1sigma": 0.6826894921370859,
    "90%": 0.9,
    "2sigma": 0.9544997361036416,
    "3sigma": 0.9973002039367398,
}

# 方法：chain 后验样本的单侧上限分位（Gaussian-equivalent）：upper = 样本的 Phi(sigma) 分位数；
#       与中心覆盖约定 2*Phi(sigma)-1 区分（legacy DEFAULT_CHAIN_LEVELS 直接把中心覆盖值当分位数，
#       from_chain 已用 warning 显式标记该历史行为）；关键式：P(N <= N_up) = Phi(sigma)
# 参考：Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(55)(62)；
#       XSPEC 12 Manual, "error (and rerror)"（chain 模式按中心百分比排序取值）
DEFAULT_ONE_SIDED_CHAIN_LEVELS = {
    "1sigma": NormalDist().cdf(1.0),
    "90%": 0.9,
    "2sigma": NormalDist().cdf(2.0),
    "3sigma": NormalDist().cdf(3.0),
}

# 方法：XSPEC error 命令的 delta 惯例：置信区间边界为拟合统计量上升 delta 处（单参数 DeltaChi^2）；
#       默认 2.706 = chi^2(df=1) 的 90% 分位数（中心 90% 区间，其上端即 95% 单侧界）；
#       关键式：delta = chi2.ppf(confidence, df=1)，即 1.0/2.706/4.0/9.0 对应 1sigma/90%/2sigma/3sigma
# 参考：XSPEC 12 Manual, "error (and rerror)" 命令（heasarc.gsfc.nasa.gov/xanadu/xspec/manual/node107.html）；
#       Wilks, 1938, Ann. Math. Statist. 9, 60
DEFAULT_ERROR_DELTAS = {
    "1sigma": 1.0,
    # Legacy XSPEC central 90% profile interval.  The new response-aware API
    # uses OneSidedLevel instead and does not reinterpret this historical key.
    "90%": 2.706,
    "2sigma": 4.0,
    "3sigma": 9.0,
}

_CHAIN_INDEX_RE = re.compile(r"__(\d+)$")

_CALIBRATION_STATUSES = frozenset(
    {
        "conditional_model",
        "empirical_fixed_position",
        "empirical_global_search",
        "needs_review",
        "unavailable",
    }
)


# 方法：单侧 profile-likelihood 置信水平的高斯等效换算：振幅约束在物理边界（A >= 0）时，似然比
#       统计量 DeltaC 服从 0.5*delta_0 + 0.5*chi^2_1（Chernoff 混合分布），故置信水平 CL 对应的
#       临界值恰为 z^2，z = Phi^-1(CL)；关键式：confidence = Phi(sigma)，delta_stat = sigma^2
# 参考：Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(53)(60)(61)；
#       Chernoff, 1954, Ann. Math. Statist. 25, 573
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


@runtime_checkable
class CountPredictor(Protocol):
    """Adapter that folds a fixed-shape model to expected detector counts."""

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class CountTemplateModel:
    """A fixed-shape model represented by unit-amplitude expected counts.

    ``predictor`` may call XSPEC with deterministic ``fakeit(applyStats=False)``
    or fold a callable/native photon model through a response.  The likelihood
    engine only consumes the resulting count template and therefore remains
    independent of the response implementation.
    """

    name: str
    predictor: CountPredictor | Callable[..., np.ndarray] | None = None
    amplitude_unit: str = "model normalization"
    flux_per_amplitude: float | None = None
    flux_unit: str = "erg cm^-2 s^-1"
    fluence_per_amplitude: float | None = None
    fluence_unit: str = "erg cm^-2"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        method = getattr(self.predictor, "expected_counts", None)
        if callable(method):
            values = method(observation, interval=interval, energy_band=energy_band)
        elif callable(self.predictor):
            values = self.predictor(
                observation,
                interval=interval,
                energy_band=energy_band,
            )
        else:
            raise TypeError(
                "model predictor must be callable or implement expected_counts when an "
                "observation does not supply unit_source_counts"
            )
        return np.asarray(values, dtype=float)


@dataclass(frozen=True, slots=True)
class XspecCountPredictor:
    """Deterministically fold one fixed XSPEC model through an OGIP response.

    The supplied parameter tuple must contain every XSPEC model parameter in
    flat component order. Its normalization must define one amplitude unit.
    This adapter clears the process-global PyXspec data/model state. JinWu
    serializes access within one process. Use separate worker processes for
    independent sessions.
    """

    model_expression: str
    parameters: tuple[float, ...]
    abundance: str = "wilm"
    cross_section: str = "vern"

    @xspec_session()
    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        del interval
        if observation.response_path is None:
            raise ValueError("XSPEC count prediction requires observation.response_path")
        if observation.exposure_s is None or float(observation.exposure_s) <= 0:
            raise ValueError("XSPEC count prediction requires a positive exposure_s")
        try:
            import xspec  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on HEASoft
            raise RuntimeError("PyXspec is required by XspecCountPredictor") from exc

        response = str(Path(observation.response_path).expanduser())
        arf = "" if observation.arf_path is None else str(Path(observation.arf_path).expanduser())
        xspec.AllData.clear()
        xspec.AllModels.clear()
        xspec.Xset.abund = self.abundance
        xspec.Xset.xsect = self.cross_section
        xspec.Xset.allowPrompting = False
        try:
            model = xspec.Model(self.model_expression)
            parameter_objects = []
            for component_name in model.componentNames:
                component = getattr(model, component_name)
                for parameter_name in component.parameterNames:
                    parameter_objects.append(getattr(component, parameter_name))
            if len(parameter_objects) != len(self.parameters):
                raise ValueError(
                    f"XSPEC model expects {len(parameter_objects)} parameters, "
                    f"got {len(self.parameters)}"
                )
            for parameter, value in zip(parameter_objects, self.parameters, strict=True):
                parameter.values = float(value)

            with tempfile.TemporaryDirectory(prefix="jinwu-upperlimit-") as tempdir:
                output = Path(tempdir) / "expected.pha"
                settings = xspec.FakeitSettings(
                    response=response,
                    arf=arf,
                    exposure=float(observation.exposure_s),
                    fileName=str(output),
                )
                xspec.AllData.fakeit(
                    1,
                    settings,
                    applyStats=False,
                    noWrite=False,
                )
                values, e_min, e_max = _read_fakeit_expected_counts(
                    output,
                    response_path=observation.response_path,
                )
                return _select_template_channels(
                    values,
                    e_min=e_min,
                    e_max=e_max,
                    energy_band=energy_band,
                    observation=observation,
                )
        finally:
            xspec.AllData.clear()
            xspec.AllModels.clear()


# 方法：OGIP 响应折叠：单位振幅光子谱经 ARF(有效面积) x RMF(重分布矩阵) 得到每道期望计数，
#       每 RMF 能量 bin 内做 Gauss-Legendre 数值积分；
#       关键式：C_i = sum_j R_ij * A_eff(E_j) * f_ph(E_j) * dE_j * T_exposure
# 参考：OGIP Calibration Memo CAL/GEN/92-002, George & Arnaud et al., 1992,
#       "The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)"
@dataclass(frozen=True, slots=True)
class CallablePhotonModelPredictor:
    """Fold a callable photon-density model through Jinwu RMF/ARF readers.

    The callable receives an energy array in keV and must return photon density
    in ``photon cm^-2 s^-1 keV^-1`` (plain arrays are interpreted in that
    unit).  Eight-point Gauss-Legendre integration is used inside every RMF
    energy bin.  Set ``matrix_includes_area=True`` for a combined RSP whose
    MATRIX already contains effective area.
    """

    photon_model: Callable[[np.ndarray], Any]
    matrix_includes_area: bool = False
    quadrature_order: int = 8

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        del interval
        if observation.response_path is None:
            raise ValueError("Native response folding requires observation.response_path")
        if observation.exposure_s is None or float(observation.exposure_s) <= 0:
            raise ValueError("Native response folding requires a positive exposure_s")
        if int(self.quadrature_order) < 2:
            raise ValueError("quadrature_order must be at least 2")

        from jinwu.core.io import read_arf, read_rmf

        response = read_rmf(observation.response_path)
        matrix = np.asarray(response.dense_matrix, dtype=float)
        energ_lo = np.asarray(response.energ_lo, dtype=float)
        energ_hi = np.asarray(response.energ_hi, dtype=float)
        if (
            matrix.ndim != 2
            or energ_lo.ndim != 1
            or energ_lo.size == 0
            or energ_hi.shape != energ_lo.shape
            or np.any(~np.isfinite(matrix))
            or np.any(matrix < 0)
            or np.any(~np.isfinite(energ_lo))
            or np.any(~np.isfinite(energ_hi))
            or np.any(energ_hi <= energ_lo)
        ):
            raise ValueError("RMF contains an invalid energy grid or response matrix")
        if matrix.shape[0] != energ_lo.size:
            raise ValueError("RMF energy grid and MATRIX row count do not match")

        if self.matrix_includes_area:
            area_energy = None
            area_values = None
            area_range = None
        else:
            if observation.arf_path is None:
                raise ValueError("RMF folding requires arf_path unless matrix_includes_area=True")
            arf = read_arf(observation.arf_path)
            arf_lo = np.asarray(arf.energ_lo, dtype=float)
            arf_hi = np.asarray(arf.energ_hi, dtype=float)
            area_energy = 0.5 * (arf_lo + arf_hi)
            area_values = np.asarray(arf.specresp, dtype=float)
            if (
                area_energy.ndim != 1
                or area_energy.size == 0
                or area_values.shape != area_energy.shape
                or np.any(~np.isfinite(area_energy))
                or np.any(~np.isfinite(area_values))
                or np.any(area_values < 0)
                or np.any(arf_hi <= arf_lo)
            ):
                raise ValueError("ARF contains an invalid energy grid or effective area")
            area_range = (
                float(np.min(arf_lo)),
                float(np.max(arf_hi)),
            )

        nodes, weights = np.polynomial.legendre.leggauss(int(self.quadrature_order))
        centers = 0.5 * (energ_lo + energ_hi)
        half_widths = 0.5 * (energ_hi - energ_lo)
        energies = centers[:, None] + half_widths[:, None] * nodes[None, :]
        density = _photon_density_values(self.photon_model(energies.reshape(-1))).reshape(
            energies.shape
        )
        if area_energy is None:
            effective_area = 1.0
        else:
            assert area_values is not None
            effective_area = np.interp(
                energies,
                area_energy,
                area_values,
                left=float(area_values[0]),
                right=float(area_values[-1]),
            )
            assert area_range is not None
            effective_area = np.where(
                (energies >= area_range[0]) & (energies <= area_range[1]),
                effective_area,
                0.0,
            )
        incident_counts = (
            half_widths
            * np.sum(weights[None, :] * density * effective_area, axis=1)
            * float(observation.exposure_s)
        )
        channel_counts = incident_counts @ matrix
        e_min = None if response.e_min is None else np.asarray(response.e_min, dtype=float)
        e_max = None if response.e_max is None else np.asarray(response.e_max, dtype=float)
        return _select_template_channels(
            np.asarray(channel_counts, dtype=float),
            e_min=e_min,
            e_max=e_max,
            energy_band=energy_band,
            observation=observation,
        )


@dataclass(frozen=True, slots=True)
class UpperLimitObservation:
    """One detector/module count spectrum and its background measurement."""

    name: str
    source_counts: np.ndarray
    unit_source_counts: np.ndarray | None = None
    background_counts: np.ndarray | None = None
    alpha: float | np.ndarray | None = None
    background_model: np.ndarray | None = None
    background_sigma: np.ndarray | None = None
    background_covariance: np.ndarray | None = None
    exposure_s: float | None = None
    response_path: str | Path | None = None
    arf_path: str | Path | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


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


@dataclass(frozen=True, slots=True)
class ObservedUpperBound:
    """Observed-data bound; ``construction`` identifies its statistical meaning."""

    amplitude_mle: float
    amplitude_upper: float
    amplitude_unit: str
    flux_upper: float | None
    flux_unit: str | None
    fluence_upper: float | None
    fluence_unit: str | None
    level: OneSidedLevel
    fit_statistic: float
    null_statistic: float
    status: str = "ready"
    construction: str = "profile_likelihood"
    calibration_status: str = "conditional_model"
    signed_mle: float | None = None
    constrained_mle: float | None = None
    profile_status: str = "ready"
    confidence_convention: str = "one_sided_gaussian_equivalent"

    def __post_init__(self) -> None:
        if self.calibration_status not in _CALIBRATION_STATUSES:
            raise ValueError(
                f"unknown upper-bound calibration_status: {self.calibration_status!r}"
            )
        if not str(self.profile_status).strip():
            raise ValueError("profile_status must not be empty")


@dataclass(frozen=True, slots=True)
class ProfileAmplitudeResult:
    """Constrained source-amplitude profile fit for detection classification.

    The amplitude is constrained to be non-negative, so ``significance_sigma``
    is a one-sided asymptotic ``sqrt(DeltaStat)`` diagnostic.  It is not an
    ON/OFF Li--Ma significance and callers must retain background/response
    validation before calling a result a detection.
    """

    amplitude_mle: float
    amplitude_unit: str
    null_statistic: float
    fit_statistic: float
    significance_sigma: float
    interval: tuple[float, float]
    energy_band_keV: tuple[float, float]
    instrument: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DetectionSensitivity:
    """Minimum amplitude recovered at the configured detection probability."""

    amplitude: float | None
    amplitude_unit: str
    flux: float | None
    flux_unit: str | None
    fluence: float | None
    fluence_unit: str | None
    threshold: float | None
    false_alarm_confidence: float
    target_power: float
    achieved_power: float | None
    null_trials: int
    signal_trials: int
    status: Literal["ready", "unavailable", "failed"]
    empirical_false_alarm_probability: float | None = None
    reason: str | None = None
    calibration_status: Literal[
        "conditional_model",
        "empirical_fixed_position",
        "empirical_global_search",
        "needs_review",
        "unavailable",
    ] = "conditional_model"
    false_alarm_probability: float | None = None
    search_scope: str = "fixed_position"
    trial_count: int = 0

    def __post_init__(self) -> None:
        if self.calibration_status not in _CALIBRATION_STATUSES:
            raise ValueError(
                f"unknown sensitivity calibration_status: {self.calibration_status!r}"
            )
        if self.false_alarm_probability is not None and not (
            math.isfinite(float(self.false_alarm_probability))
            and 0.0 < float(self.false_alarm_probability) < 1.0
        ):
            raise ValueError("false_alarm_probability must be between 0 and 1")
        if int(self.trial_count) < 0:
            raise ValueError("trial_count must be non-negative")


@runtime_checkable
class DetectionSensitivityAdapter(Protocol):
    """Instrument search-statistic adapter for detection sensitivity.

    Coded-mask instruments should implement their native detector-plane/search
    statistic here rather than substituting the generic count-spectrum
    likelihood ratio.  The observations contain a validated, response-folded
    source template but retain the caller's raw background uncertainty.  The
    adapter must apply ``policy.fractional_background_systematic`` exactly once.
    """

    def estimate_sensitivity(
        self,
        observations: Sequence[UpperLimitObservation],
        *,
        model: CountTemplateModel | str | Any,
        policy: UpperLimitConfig,
        level: OneSidedLevel,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
        seed: int,
    ) -> DetectionSensitivity | tuple[DetectionSensitivity, Mapping[str, np.ndarray]]: ...


@runtime_checkable
class EmpiricalCalibrationAdapter(Protocol):
    """Protocol for instrument-native null and injection calibration.

    Implementations must run the same production detection statistic on null
    control data and on source injections.  The returned mapping is persisted
    as provenance; a caller must set ``calibration_status`` explicitly rather
    than treating a model-only simulation as empirical calibration.
    """

    def calibrate(
        self,
        observations: Sequence[GaussianNetRateObservation],
        *,
        level: OneSidedLevel,
        target_power: float,
        seed: int,
    ) -> Mapping[str, Any]: ...


# 方法：多观测合并的 GLS（广义最小二乘）chi-square 似然 profile（固定形状、非负振幅）：
#       解析 MLE 与上界交叉点均可闭式求解，上界即 statistic(A) 升至 fit_statistic + delta_stat 处；
#       关键式：q(A) = (r - A t)^T C^-1 (r - A t)；A_mle = (t^T C^-1 r)/(t^T C^-1 t)；
#       q(A) - q(A_mle) = (t^T C^-1 t)(A - A_mle)^2；A_up = A_mle + z*sqrt(1/(t^T C^-1 t))，z = Phi^-1(CL)
# 参考：Wilks, 1938, Ann. Math. Statist. 9, 60（DeltaC ~ chi^2_1）；
#       Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(61)
#       （已数值验证：解析根与 scipy brentq 根一致到 1e-14）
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
    constrained_mle = max(0.0, signed_mle)

    def statistic(amplitude: float) -> float:
        residual = rate_vector - float(amplitude) * template_vector
        solved = cho_solve(chol, residual, check_finite=False)
        return float(residual @ solved)

    fit_statistic = statistic(constrained_mle)
    null_statistic = max(0.0, statistic(0.0) - fit_statistic)
    scale = 1.0 / math.sqrt(curvature)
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
    bands = {
        tuple(item.energy_band_keV)
        for item in items
        if item.energy_band_keV is not None
    }
    if len(bands) > 1 or (bands and any(item.energy_band_keV is None for item in items)):
        raise ValueError("all Gaussian observations must use the same energy band")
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


@dataclass(slots=True)
class ResponseAwareUpperLimitResult:
    """Complete response-aware upper-limit result and persisted artifacts."""

    instrument: str
    strategy: str
    interval: tuple[float, float]
    energy_band_keV: tuple[float, float]
    model_name: str
    observed_upper_bound: ObservedUpperBound | None
    detection_sensitivity: DetectionSensitivity | None
    config: dict[str, Any]
    observations: list[dict[str, Any]]
    provenance: dict[str, Any]
    warnings: list[str]
    likelihood_scan: dict[str, np.ndarray]
    sensitivity_diagnostics: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    artifacts: dict[str, str] = field(default_factory=dict)
    status: str = "upper_limits_ready"

    def write(self, output_dir: str | Path, *, plots: bool = True) -> dict[str, str]:
        """Write machine-readable results and compact diagnostic figures."""
        outdir = Path(output_dir).expanduser()
        outdir.mkdir(parents=True, exist_ok=True)

        scan_path = outdir / "likelihood_scan.csv"
        amplitudes = np.asarray(self.likelihood_scan.get("amplitude", []), dtype=float)
        delta_stat = np.asarray(self.likelihood_scan.get("delta_stat", []), dtype=float)
        with scan_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("amplitude", "delta_stat"))
            writer.writerows(zip(amplitudes, delta_stat, strict=True))

        summary_path = outdir / "upper_limit_summary.txt"
        summary_path.write_text(_render_summary(self), encoding="utf-8")

        artifacts = {
            "likelihood_scan_csv": str(scan_path),
            "summary": str(summary_path),
        }
        if self.sensitivity_diagnostics:
            trials_path = outdir / "sensitivity_trials.npz"
            np.savez_compressed(trials_path, **self.sensitivity_diagnostics)
            artifacts["sensitivity_trials"] = str(trials_path)
        if plots:
            try:
                artifacts.update(_write_diagnostic_plots(self, outdir))
            except Exception as exc:  # plotting must not invalidate inference
                self.warnings.append(f"Diagnostic plotting failed: {exc}")
        json_path = outdir / "upper_limit.json"
        artifacts["json"] = str(json_path)
        self.artifacts.update(artifacts)
        json_path.write_text(
            json.dumps(_result_to_json(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return dict(self.artifacts)


@dataclass(frozen=True, slots=True)
class UpperLimitStrategy:
    """Registered statistical behavior for one config strategy key."""

    key: str
    supported_likelihoods: tuple[str, ...]
    supports_sensitivity: bool


_UPPER_LIMIT_STRATEGIES: dict[str, UpperLimitStrategy] = {}


def register_upper_limit_strategy(strategy: UpperLimitStrategy) -> UpperLimitStrategy:
    """Register one strategy without coupling the engine to mission names."""
    if strategy.key in _UPPER_LIMIT_STRATEGIES:
        raise ValueError(f"Upper-limit strategy is already registered: {strategy.key}")
    _UPPER_LIMIT_STRATEGIES[strategy.key] = strategy
    return strategy


for _strategy in (
    UpperLimitStrategy("spatial_onoff", ("poisson_onoff", "known_background"), True),
    UpperLimitStrategy(
        "modeled_count_spectrum",
        (
            "gaussian_model",
            "gaussian_net_rate",
            "poisson_gaussian_profile",
            "known_background",
        ),
        True,
    ),
    UpperLimitStrategy(
        "coded_mask_spectrum",
        (
            "gaussian_model",
            "gaussian_net_rate",
            "poisson_gaussian_profile",
            "known_background",
        ),
        False,
    ),
):
    register_upper_limit_strategy(_strategy)


# ============================================================================
# Poisson TS 归一化快速拟合（移植自 HEASoft burstcube 的 FastNormFit）
# 方法：固定背景的 Poisson 似然比（Cash C-stat 差分）快速拟合；欠涨分支按 Taylor 展开
#       修正原实现的 TS 符号（parabola 极大值处 TS = -dts0^2/(2*ddts0) > 0，原版为负、已验证错误）；
#       Newton 收敛判据收紧为 norm>0 且 |step/norm|<tol（原版 step/norm<tol 会被任何负步长
#       立即误判收敛，已对照 burstcube 原文件核验）；
#       upper_limit 解 TS(N_up) = TS_best - DeltaTS，DeltaTS 取 chi^2(1) 分位数（XSPEC 惯例，90% -> 2.7055）
# 关键式：TS(N) = 2 * sum_i [ d_i * ln((b_i + N e_i)/b_i) - N e_i ]
# 参考：Cash, 1979, ApJ 228, 939 (doi:10.1086/156922)；HEASoft 6.37 burstcube/lib/fast_norm_fit.py；
#       XSPEC 12 Manual "error"（delta=2.706 = chi2.ppf(0.90,1)）；Wilks, 1938, Ann. Math. Statist. 9, 60
# ============================================================================


class FastNormFit:
    """固定背景上的源归一化 Poisson 似然比（TS）快速拟合。

    移植自 HEASoft 6.37 ``burstcube/lib/fast_norm_fit.py``（纯 numpy，无 GDT 依赖），
    相对原版做了两点改进：全面向量化（原版逐道 Python 循环）；欠涨分支的 TS
    按 Taylor 展开取正确符号（原实现符号为负）。

    似然比定义为（对全部道/时间 bin 求和）

    .. math::

        TS(N) = 2 \\sum_i \\left[ d_i \\ln\\frac{b_i + N e_i}{b_i} - N e_i \\right]

    其中 ``d`` 为观测计数，``b`` 为固定的背景预期计数，``e`` 是单位归一化的预期
    超出计数（即总超出计数恰为 ``N``）。数学性质：

    - ``TS(N)`` 具有任意阶解析导数（见 :meth:`dts`），Newton 法从 ``N=0`` 出发保证收敛；
    - 欠涨情形（``dTS(0) < 0``，背景向上涨落）走解析分支，无需迭代；
    - 归一化误差由 ``ΔTS=1`` 抛物线近似给出，仅在渐近（高斯）区有效；
      ``TS`` 与 ``norm`` 本身在 Poisson 区仍然有效。

    假设背景固定不参与浮动（背景估计误差远小于背景自身涨落）。典型用途：
    瞬变源搜索的定量确认、弱源流量与泊松精确区上限（见 :meth:`upper_limit`）。

    参数
    ----
    data : array
        观测计数（逐道或逐时间 bin）。
    bkg : array
        背景预期计数，与 ``data`` 同形，每个元素必须 > 0。
    unit_excess : array
        单位归一化的预期超出计数（如源模型计数模板），与 ``data`` 同形。
    max_iter / conv_frac_tol / zero_ts_tol / allow_negative :
        迭代与数值容差参数，含义同原实现；``allow_negative`` 仅在渐近区有意义。
    """

    def __init__(
        self,
        data: Sequence[float] | np.ndarray,
        bkg: Sequence[float] | np.ndarray,
        unit_excess: Sequence[float] | np.ndarray,
        *,
        max_iter: int = 1000,
        conv_frac_tol: float = 1e-3,
        zero_ts_tol: float = 1e-5,
        allow_negative: bool = False,
    ) -> None:
        self.data = np.asarray(data, dtype=float).ravel()
        self.bkg = np.asarray(bkg, dtype=float).ravel()
        self.unit_excess = np.asarray(unit_excess, dtype=float).ravel()
        if not (self.data.size == self.bkg.size == self.unit_excess.size):
            raise ValueError("data, bkg, unit_excess 必须等长")
        if self.data.size == 0:
            raise ValueError("data 不能为空")
        if np.any(self.bkg <= 0.0):
            raise ValueError("bkg 的每个元素必须 > 0")
        if np.any(self.unit_excess < 0.0):
            raise ValueError("unit_excess 不能为负")
        self.max_iter = int(max_iter)
        self.conv_frac_tol = float(conv_frac_tol)
        self.zero_ts_tol = float(zero_ts_tol)
        self.allow_negative = bool(allow_negative)

    def ts(self, norm: float | np.ndarray) -> float | np.ndarray:
        """计算给定归一化处的似然比 ``TS(N)``（支持标量或数组广播）。

        用 ``log1p(e/b)`` 计算 ``ln((b+e)/b)``，避免弱源时 ``e≪b`` 的舍入损失。
        ``d=0`` 的道由统一公式自然给出 ``-e`` 项（``d·log1p`` 为 0），无需分支。
        """
        norm_arr = np.asarray(norm, dtype=float)
        # e 的形状: norm 各维 + 道维；对道求和得每个 norm 的 TS
        e = norm_arr[..., np.newaxis] * self.unit_excess
        term = self.data * np.log1p(e / self.bkg) - e
        out = 2.0 * term.sum(axis=-1)
        return float(out) if out.ndim == 0 else out

    def dts(self, norm: float | np.ndarray, order: int = 1) -> float | np.ndarray:
        """``TS`` 对归一化的 ``order`` 阶解析导数（任意阶）。

        一阶：``2 [Σ d_i e_i/(b_i+e_i) - Σ e_i]``（``e_i`` 为单位超出）；
        高阶：``2 (-1)^{n-1} (n-1)! Σ d_i (e_i/(b_i+e_i))^n``。
        """
        if order < 1:
            raise ValueError("order 必须 >= 1")
        norm_arr = np.asarray(norm, dtype=float)
        e = norm_arr[..., np.newaxis] * self.unit_excess
        frac = self.unit_excess / (self.bkg + e)
        if order == 1:
            out = 2.0 * ((self.data * frac).sum(axis=-1) - self.unit_excess.sum())
        else:
            out = (
                2.0
                * ((-1.0) ** (order - 1))
                * math.factorial(order - 1)
                * (self.data * frac**order).sum(axis=-1)
            )
        return float(out) if out.ndim == 0 else out

    def solve(self) -> tuple[float, float, float, bool]:
        """求最大 TS、最佳归一化及其误差（``ΔTS=1``）。

        返回 ``(ts, norm, norm_err, failed)``；``failed=False`` 表示结果可信。
        欠涨时：不允许负归一化则解析给出 ``TS=0, norm=0`` 及单侧误差；
        ``allow_negative=True`` 时用 Taylor 展开解析外推（仅渐近区有效）。
        """
        dts0 = float(self.dts(0.0, 1))

        if dts0 < 0.0:
            # 欠涨：背景向上涨落，最优归一化在边界附近，解析处理。
            ddts0 = float(self.dts(0.0, 2))
            if self.allow_negative:
                # TS ≈ dts0*N + ddts0*N^2/2，极值点 N* = -dts0/ddts0
                norm = -dts0 / ddts0
                ts = -0.5 * dts0 * dts0 / ddts0
                norm_err = math.sqrt(-2.0 / ddts0)
            else:
                ts = 0.0
                norm = 0.0
                if ddts0 == 0.0:
                    norm_err = -1.0 / dts0
                else:
                    # 由 DeltaTS=1 的抛物线方程解出单侧 1sigma 误差：欠涨时 TS_best=TS(0)=0
                    # 且 TS(N) 随 N 单调下降，故方程为 TS(N) = TS_best - 1 = -1（非 TS(N)=1；
                    # 同原实现；已数值验证 parabola TS(err) = -1.000000）
                    norm_err = -(math.sqrt(dts0 * dts0 - 2.0 * ddts0) + dts0) / ddts0
            return (ts, norm, norm_err, False)  # 解析结果，永不失败

        # 过涨：Newton 法（从 N=0 出发保证收敛）
        norm = 0.0
        converged = False
        iteration = 0
        while not converged and iteration < self.max_iter:
            step = -float(self.dts(norm, 1)) / float(self.dts(norm, 2))
            norm += step
            if norm > 0.0 and abs(step / norm) < self.conv_frac_tol:
                converged = True
            iteration += 1

        # 补一步 Halley 法，消除 Newton 在有限迭代下的残余偏置（同原实现）
        f = float(self.dts(norm, 1))
        fp = float(self.dts(norm, 2))
        fpp = float(self.dts(norm, 3))
        denom = 2.0 * fp * fp - f * fpp
        if denom != 0.0:
            norm -= 2.0 * f * fp / denom

        ts = float(self.ts(norm))
        norm_err = math.sqrt(-2.0 / float(self.dts(norm, 2)))
        failed = (norm < 0.0) or (iteration >= self.max_iter)
        if ts < -self.zero_ts_tol:
            failed = True  # 解析上 TS>=0，明显为负说明数值异常
        elif ts < 0.0:
            ts = 0.0  # 视为数值噪声
        return (ts, norm, norm_err, failed)

    def upper_limit(self, confidence: float = 0.9) -> tuple[float, float]:
        """泊松精确区的归一化上限：解 ``TS(N_up) = TS_best - ΔTS``。

        ``ΔTS`` 采用 XSPEC 惯例取 ``confidence`` 对应的卡方分位数（双侧中心区间，
        单侧使用时即上限判据），默认 90% → ``ΔTS=2.7055``。求解用 Brent 法，
        从最佳归一化向右单调下降段搜根，不依赖渐近近似，低计数区同样有效。

        返回 ``(norm_upper, delta_ts)``；欠涨（最佳归一化为 0）时从 0 起算。
        """
        from scipy.stats import chi2

        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence 必须在 (0, 1) 内")
        delta_ts = float(chi2.ppf(confidence, df=1))

        _ts_best, norm_best, _err, _failed = self.solve()
        ts_best = float(self.ts(max(norm_best, 0.0)))

        def _f(n: float) -> float:
            # _f 在 lo 处为 +delta_ts > 0，随 N 单调下降，根即上限。
            return float(self.ts(n)) - ts_best + delta_ts

        lo = max(norm_best, 0.0)
        if _f(lo) <= 0.0:
            return (lo, delta_ts)  # 已在阈值之下（理论上 _f(lo)=delta_ts>0，不会进入）
        # 从抛物线近似的 20σ 处起步，倍增直到 _f 变负（即 TS 跌破阈值）
        norm_err = max(float(_err) if math.isfinite(float(_err)) else 0.0, 1e-6)
        hi = lo + max(20.0 * norm_err, 1.0)
        for _ in range(100):
            if _f(hi) < 0.0:
                break
            hi *= 2.0
        else:
            raise RuntimeError("FastNormFit.upper_limit: 未能定位上限搜索区间")
        return (float(brentq(_f, lo, hi, xtol=1e-10)), delta_ts)


@dataclass(frozen=True, slots=True)
class _PreparedObservation:
    name: str
    source_counts: np.ndarray
    unit_source_counts: np.ndarray
    background_counts: np.ndarray | None
    alpha: np.ndarray | None
    background_model: np.ndarray | None
    background_sigma: np.ndarray | None
    background_covariance: np.ndarray | None
    background_cholesky: tuple[np.ndarray, bool] | None
    background_covariance_condition: float | None
    exposure_s: float | None
    response_path: str | None
    arf_path: str | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _ProfileFitState:
    amplitude_mle: float
    maximum_loglike: float
    amplitude_scale: float
    fit_statistic: float
    null_statistic: float


def _canonical_background_likelihood(name: str) -> str:
    """Map public likelihood labels to the internal likelihood engine.

    ``gaussian_net_rate`` is the semantic label used by the BAT survey rate
    product, while ``poisson_gaussian_profile`` describes a source-Poisson,
    Gaussian-background nuisance profile used by GBM/GECAM.  The generic
    count-spectrum engine historically called both paths ``gaussian_model``;
    retaining that internal key keeps older callers and serialized configs
    compatible while preserving the explicit public provenance label.
    """
    aliases = {
        "gaussian_net_rate": "gaussian_model",
        "poisson_gaussian_profile": "gaussian_model",
    }
    return aliases.get(str(name), str(name))


class _ProfileLikelihood:
    def __init__(self, observations: Sequence[_PreparedObservation], likelihood: str):
        self.observations = tuple(observations)
        self.likelihood = _canonical_background_likelihood(likelihood)

    def loglike(self, amplitude: float) -> float:
        amplitude = float(amplitude)
        if not math.isfinite(amplitude) or amplitude < 0:
            return -math.inf
        total = 0.0
        for observation in self.observations:
            signal = amplitude * observation.unit_source_counts
            if self.likelihood == "poisson_onoff":
                total += _onoff_profile_loglike(observation, signal)
            elif self.likelihood == "gaussian_model":
                total += _gaussian_background_profile_loglike(observation, signal)
            elif self.likelihood == "known_background":
                assert observation.background_model is not None
                total += _poisson_loglike(
                    observation.source_counts,
                    signal + observation.background_model,
                )
            else:  # pragma: no cover - config validation protects this
                raise ValueError(f"Unsupported background likelihood: {self.likelihood}")
        return float(total)

    # 方法：Cash C-stat 与似然比检验统计量：fit_statistic = 2*(lnL_saturated - lnL_max)（C-stat 定义），
    #       null_statistic = 2*(lnL_max - lnL(0)) = TS（振幅边界 0 处的似然比；sqrt(TS) 即单侧显著度）；
    #       关键式：C = 2*(lnL_sat - lnL_max)；TS = DeltaC(A=0)
    # 参考：Cash, 1979, ApJ 228, 939 (doi:10.1086/156922)；
    #       Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(55)：Z = sqrt(q0)
    def fit(self) -> _ProfileFitState:
        scale = _amplitude_scale(self.observations, self.likelihood)
        high = max(4.0 * scale, 1e-8)
        result = None
        for _ in range(12):
            candidate = minimize_scalar(
                lambda value: -self.loglike(float(value)),
                bounds=(0.0, high),
                method="bounded",
                options={"xatol": max(1e-12, high * 1e-9)},
            )
            if not candidate.success:
                raise RuntimeError(f"Amplitude optimization failed: {candidate.message}")
            result = candidate
            if candidate.x < 0.95 * high:
                break
            high *= 4.0
        assert result is not None
        amplitude = max(0.0, float(result.x))
        loglike = self.loglike(amplitude)
        if not math.isfinite(loglike):
            raise RuntimeError("Amplitude optimization produced a non-finite likelihood")
        boundary_loglike = self.loglike(0.0)
        if boundary_loglike >= loglike - 1e-10 * max(1.0, abs(loglike)):
            amplitude = 0.0
            loglike = boundary_loglike
        return _ProfileFitState(
            amplitude_mle=amplitude,
            maximum_loglike=loglike,
            amplitude_scale=scale,
            fit_statistic=max(0.0, 2.0 * (self.saturated_loglike() - loglike)),
            null_statistic=max(0.0, 2.0 * (loglike - boundary_loglike)),
        )

    def fit_amplitude(self) -> tuple[float, float]:
        """Compatibility wrapper returning the fitted amplitude and log likelihood."""
        state = self.fit()
        return state.amplitude_mle, state.maximum_loglike

    def delta_stat(self, amplitude: float, fit_state: _ProfileFitState) -> float:
        value = 2.0 * (fit_state.maximum_loglike - self.loglike(amplitude))
        tolerance = 1e-8 * max(1.0, abs(fit_state.maximum_loglike))
        if value < -tolerance:
            raise RuntimeError(
                "Profile likelihood exceeds the stored maximum; amplitude optimization "
                "and likelihood scan are inconsistent"
            )
        return max(0.0, float(value))

    # 方法：profile-likelihood 单侧观测上限：解 DeltaC(A_up) = level.delta_stat（brentq 在单调下降段求根）；
    #       关键式：DeltaC(A_up) = 2*(lnL_max - lnL(A_up)) = z^2，z = Phi^-1(CL_one_sided)；
    #       边界（A >= 0）下 DeltaC ~ 0.5*delta_0 + 0.5*chi^2_1（Chernoff），临界值仍为 z^2
    # 参考：Wilks, 1938, Ann. Math. Statist. 9, 60；Chernoff, 1954, Ann. Math. Statist. 25, 573；
    #       Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(61)
    def upper_bound(
        self,
        level: OneSidedLevel,
        *,
        fit_state: _ProfileFitState | None = None,
    ) -> tuple[float, float, float, float]:
        state = self.fit() if fit_state is None else fit_state

        def crossing(amplitude: float) -> float:
            return self.delta_stat(amplitude, state) - level.delta_stat

        lower = state.amplitude_mle
        upper = max(
            state.amplitude_mle + state.amplitude_scale,
            2.0 * state.amplitude_mle,
            1e-8,
        )
        for _ in range(80):
            value = crossing(upper)
            if math.isfinite(value) and value >= 0:
                break
            upper *= 2.0
        else:
            raise RuntimeError("Could not bracket the profile-likelihood upper bound")

        amplitude_upper = float(brentq(crossing, lower, upper, xtol=1e-12, rtol=1e-10))
        return (
            state.amplitude_mle,
            amplitude_upper,
            state.fit_statistic,
            state.null_statistic,
        )

    def detection_statistic(self) -> float:
        return self.fit().null_statistic

    def saturated_loglike(self) -> float:
        """Return the data-only saturated log likelihood, omitting constants."""
        total = 0.0
        for observation in self.observations:
            total += _poisson_loglike(
                observation.source_counts, observation.source_counts
            )
            if self.likelihood == "poisson_onoff":
                assert observation.background_counts is not None
                total += _poisson_loglike(
                    observation.background_counts, observation.background_counts
                )
        return float(total)


def _prepare_profile_context(
    observations: UpperLimitObservation | Sequence[UpperLimitObservation],
    *,
    model: CountTemplateModel | str | Any,
    instrument_config: InstrumentConfig,
    interval: tuple[float, float],
    energy_band: tuple[float, float] | None,
    label: str,
    disabled_reason: str,
) -> tuple[Any, Any, tuple[float, float], tuple[float, float], list[UpperLimitObservation], list[Any], list[str]]:
    """Validate policy/observations and prepare the shared profile context."""
    policy = instrument_config.upper_limit
    if not policy.enabled or policy.strategy == "unsupported":
        reason = policy.unavailable_reason or disabled_reason
        raise NotImplementedError(f"{instrument_config.name}: {reason}")
    strategy = _UPPER_LIMIT_STRATEGIES.get(policy.strategy)
    if strategy is None:
        raise NotImplementedError(f"No upper-limit engine for strategy {policy.strategy!r}")
    if policy.background_likelihood not in strategy.supported_likelihoods:
        raise ValueError(
            f"Strategy {policy.strategy} does not support "
            f"{policy.background_likelihood}"
        )
    _validate_instrument_policy(instrument_config, policy)

    interval_checked = _validate_interval(interval)
    band_checked = _validate_energy_band(
        instrument_config.energy_range_keV if energy_band is None else energy_band
    )
    raw_observations = (
        [observations]
        if isinstance(observations, UpperLimitObservation)
        else list(observations)
    )
    if not raw_observations:
        raise ValueError(f"At least one {label.lower()} observation is required")
    names = [str(item.name) for item in raw_observations]
    if any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{label} observation names must be non-empty and unique")
    _validate_combination_count(policy, len(raw_observations))

    warnings_list: list[str] = []
    prepared = [
        _prepare_observation(
            observation,
            model=model,
            interval=interval_checked,
            energy_band=band_checked,
            policy=policy,
            warnings_list=warnings_list,
        )
        for observation in raw_observations
    ]
    return policy, strategy, interval_checked, band_checked, raw_observations, prepared, warnings_list


def _rapid_xmm_bound(
    prepared: Sequence[_PreparedObservation],
    raw_observations: Sequence[UpperLimitObservation],
    *,
    level: OneSidedLevel,
    model_info: Mapping[str, Any],
    warnings_list: list[str],
) -> tuple[dict[str, float], _ProfileLikelihood, _ProfileFitState, ObservedUpperBound]:
    """Pool aperture counts and build the fixed-background posterior bound.

    RapidXMM pools aperture counts (Ruiz et al. 2022, eq. 10); it is not the
    product of the channel/module posteriors for a common flux.  Validation,
    pooling, the level rewrite and the result construction stay together so
    the posterior branch has one auditable state.
    """
    if any(np.any(item.source_counts != np.floor(item.source_counts)) for item in prepared):
        raise ValueError("rapid_xmm requires integer total aperture counts, not net rates")
    if any(
        raw.background_sigma is not None or raw.background_covariance is not None
        for raw in raw_observations
    ):
        raise ValueError("rapid_xmm assumes fixed background; background errors are not supported")
    counts = float(sum(np.sum(item.source_counts) for item in prepared))
    background = float(sum(
        np.sum(item.alpha * item.background_counts)
        if item.background_counts is not None
        else np.sum(item.background_model)
        for item in prepared
    ))
    conversion = float(sum(np.sum(item.unit_source_counts) for item in prepared))
    aperture_totals = {
        "counts": counts,
        "background": background,
        "unit_source_counts": conversion,
    }
    aperture = replace(
        prepared[0],
        source_counts=np.asarray([counts]),
        unit_source_counts=np.asarray([conversion]),
        background_model=np.asarray([background]),
        background_counts=None,
        alpha=None,
    )
    likelihood = _ProfileLikelihood([aperture], "known_background")
    fit_state = likelihood.fit()
    warnings_list.append(
        "RapidXMM uses a uniform prior on non-negative source counts and a fixed "
        "background expectation; background uncertainty is not propagated. "
        "Selected channels/modules are pooled into one aperture count measurement."
    )
    amplitude_upper = rapid_xmm_upper_limit(
        counts, background, confidence=level.confidence,
    ) / conversion
    amplitude_mle = fit_state.amplitude_mle
    observed = ObservedUpperBound(
        amplitude_mle=amplitude_mle,
        amplitude_upper=amplitude_upper,
        amplitude_unit=model_info["amplitude_unit"],
        flux_upper=_scaled_value(amplitude_upper, model_info["flux_per_amplitude"]),
        flux_unit=model_info["flux_unit"],
        fluence_upper=_scaled_value(
            amplitude_upper, model_info["fluence_per_amplitude"]
        ),
        fluence_unit=model_info["fluence_unit"],
        level=replace(
            level, delta_stat=None, label=f"posterior {100 * level.confidence:g}%",
        ),
        fit_statistic=fit_state.fit_statistic,
        null_statistic=fit_state.null_statistic,
        construction="rapid_xmm",
        calibration_status="conditional_model",
        signed_mle=amplitude_mle,
        constrained_mle=amplitude_mle,
        profile_status="not_applicable",
        confidence_convention="posterior_quantile",
    )
    return aperture_totals, likelihood, fit_state, observed


def estimate_upper_limit(
    observations: UpperLimitObservation | Sequence[UpperLimitObservation],
    *,
    model: CountTemplateModel | str | Any,
    instrument_config: InstrumentConfig,
    interval: tuple[float, float],
    energy_band: tuple[float, float] | None = None,
    sensitivity_adapter: DetectionSensitivityAdapter | None = None,
    output_dir: str | Path | None = None,
    seed: int = 42,
    plots: bool = True,
) -> ResponseAwareUpperLimitResult:
    """Estimate instrument-configured observed bounds and sensitivities.

    The model shape is fixed.  Each observation must either contain
    ``unit_source_counts`` or the supplied :class:`CountTemplateModel` must
    fold the model through that observation's response.  No ``method``
    argument is accepted: the strategy is selected by
    ``instrument_config.upper_limit``.
    """
    policy, strategy, interval_checked, band_checked, raw_observations, prepared, warnings_list = _prepare_profile_context(
        observations,
        model=model,
        instrument_config=instrument_config,
        interval=interval,
        energy_band=energy_band,
        label="Upper-limit",
        disabled_reason="Upper-limit calculation is disabled.",
    )

    model_info = _model_information(model)
    likelihood = _ProfileLikelihood(prepared, policy.background_likelihood)
    aperture_totals = None
    level = OneSidedLevel.from_sigma(policy.default_sigma)
    configured_false_alarm_probability = (
        1.0 - float(level.confidence)
        if policy.detection_false_alarm_probability is None
        else float(policy.detection_false_alarm_probability)
    )
    if not math.isfinite(configured_false_alarm_probability) or not (
        0.0 < configured_false_alarm_probability < 1.0
    ):
        raise ValueError(
            "detection_false_alarm_probability must be finite and between 0 and 1"
        )
    configured_false_alarm_confidence = 1.0 - configured_false_alarm_probability

    observed = None
    scan: dict[str, np.ndarray] = {
        "amplitude": np.asarray([], dtype=float),
        "delta_stat": np.asarray([], dtype=float),
    }
    if "observed_upper_bound" in policy.result_modes:
        if policy.observed_method == "rapid_xmm":
            aperture_totals, likelihood, fit_state, observed = _rapid_xmm_bound(
                prepared,
                raw_observations,
                level=level,
                model_info=model_info,
                warnings_list=warnings_list,
            )
        else:
            fit_state = likelihood.fit()
            amplitude_mle, amplitude_upper, fit_statistic, null_statistic = (
                likelihood.upper_bound(level, fit_state=fit_state)
            )
            observed = ObservedUpperBound(
                amplitude_mle=amplitude_mle,
                amplitude_upper=amplitude_upper,
                amplitude_unit=model_info["amplitude_unit"],
                flux_upper=_scaled_value(amplitude_upper, model_info["flux_per_amplitude"]),
                flux_unit=model_info["flux_unit"],
                fluence_upper=_scaled_value(
                    amplitude_upper, model_info["fluence_per_amplitude"]
                ),
                fluence_unit=model_info["fluence_unit"],
                level=level,
                fit_statistic=fit_statistic,
                null_statistic=null_statistic,
                construction=policy.observed_method,
                calibration_status="conditional_model",
                signed_mle=amplitude_mle,
                constrained_mle=amplitude_mle,
                profile_status="ready",
                confidence_convention="one_sided_gaussian_equivalent",
            )
        scan_amplitudes = np.linspace(
            0.0, max(1e-12, 1.25 * observed.amplitude_upper), 240,
        )
        scan = {
            "amplitude": scan_amplitudes,
            "delta_stat": np.asarray(
                [likelihood.delta_stat(value, fit_state) for value in scan_amplitudes],
                dtype=float,
            ),
        }

    sensitivity = None
    sensitivity_diagnostics: dict[str, np.ndarray] = {}
    if "detection_sensitivity" in policy.result_modes:
        if sensitivity_adapter is not None:
            adapter_result = sensitivity_adapter.estimate_sensitivity(
                [
                    _adapter_observation(raw, item)
                    for raw, item in zip(raw_observations, prepared, strict=True)
                ],
                model=model,
                policy=policy,
                level=level,
                interval=interval_checked,
                energy_band=band_checked,
                seed=int(seed),
            )
            if isinstance(adapter_result, tuple):
                sensitivity, adapter_diagnostics = adapter_result
                sensitivity_diagnostics = {
                    str(key): np.asarray(value)
                    for key, value in adapter_diagnostics.items()
                }
            else:
                sensitivity = adapter_result
            if not isinstance(sensitivity, DetectionSensitivity):
                raise TypeError(
                    "sensitivity_adapter must return DetectionSensitivity or "
                    "(DetectionSensitivity, diagnostics)"
                )
        elif (
            policy.calibration_mode
            in {"empirical_if_available", "empirical_fixed_position", "empirical_global_search"}
            and sensitivity_adapter is None
        ):
            sensitivity = DetectionSensitivity(
                amplitude=None,
                amplitude_unit=model_info["amplitude_unit"],
                flux=None,
                flux_unit=model_info["flux_unit"],
                fluence=None,
                fluence_unit=model_info["fluence_unit"],
                threshold=None,
                false_alarm_confidence=configured_false_alarm_confidence,
                target_power=policy.detection_power,
                achieved_power=None,
                null_trials=0,
                signal_trials=0,
                status="unavailable",
                empirical_false_alarm_probability=None,
                reason=(
                    "Empirical sensitivity calibration was requested, but no "
                    "instrument-native control/injection adapter was supplied."
                ),
                calibration_status="unavailable",
                false_alarm_probability=configured_false_alarm_probability,
                search_scope=(
                    "global_search"
                    if policy.calibration_mode == "empirical_global_search"
                    else "fixed_position"
                ),
                trial_count=0,
            )
        elif not strategy.supports_sensitivity:
            sensitivity = DetectionSensitivity(
                amplitude=None,
                amplitude_unit=model_info["amplitude_unit"],
                flux=None,
                flux_unit=model_info["flux_unit"],
                fluence=None,
                fluence_unit=model_info["fluence_unit"],
                threshold=None,
                false_alarm_confidence=configured_false_alarm_confidence,
                target_power=policy.detection_power,
                achieved_power=None,
                null_trials=0,
                signal_trials=0,
                status="unavailable",
                empirical_false_alarm_probability=None,
                reason=(
                    "This strategy requires an instrument-specific search-statistic "
                    "adapter; a count-spectrum likelihood ratio is not a valid substitute."
                ),
                calibration_status="unavailable",
                false_alarm_probability=configured_false_alarm_probability,
                search_scope="fixed_position",
                trial_count=0,
            )
        else:
            sensitivity, sensitivity_diagnostics = _estimate_sensitivity(
                prepared,
                likelihood_name=policy.background_likelihood,
                policy=policy,
                level=level,
                model_info=model_info,
                initial_amplitude=(
                    observed.amplitude_upper if observed is not None else None
                ),
                seed=int(seed),
                warnings_list=warnings_list,
            )

    result_status = "upper_limits_ready"
    if sensitivity is not None and sensitivity.status != "ready":
        result_status = "partial"
    background_likelihood = next(
        (
            str(item.metadata["background_likelihood"])
            for item in prepared
            if isinstance(item.metadata, Mapping)
            and item.metadata.get("background_likelihood")
        ),
        policy.background_likelihood,
    )
    if aperture_totals is not None:
        background_likelihood = "known_background"
    result = ResponseAwareUpperLimitResult(
        instrument=instrument_config.name,
        strategy=policy.strategy,
        interval=interval_checked,
        energy_band_keV=band_checked,
        model_name=model_info["name"],
        observed_upper_bound=observed,
        detection_sensitivity=sensitivity,
        config=_json_safe(asdict(policy)),
        observations=[_observation_summary(item) for item in prepared],
        provenance={
            "calculator": "jinwu.core.upperlimit.estimate_upper_limit",
            "random_seed": int(seed),
            "model": _json_safe(model_info["metadata"]),
            "response_folding": policy.response_folding,
            "background_likelihood": background_likelihood,
            "observed_method": policy.observed_method,
            "detection_background_likelihood": policy.background_likelihood,
            "aperture_totals": aperture_totals,
            "source_prior": (
                "uniform_nonnegative_source_counts" if aperture_totals is not None else None
            ),
            "background_provenance": [
                _json_safe(dict(item.metadata)) for item in prepared
            ],
            "covariance_source": [
                "fixed_background"
                if aperture_totals is not None
                else "background_covariance"
                if item.background_covariance is not None
                else "background_sigma"
                if item.background_sigma is not None
                else "poisson_profile"
                for item in prepared
            ],
            "residual_validation": (
                None
                if not any(
                    isinstance(item.metadata, Mapping)
                    and item.metadata.get("residual_validation") is not None
                    for item in prepared
                )
                else [
                    _json_safe(item.metadata.get("residual_validation"))
                    for item in prepared
                ]
            ),
            "combine": policy.combine,
            "numerical_policy": {
                "covariance_condition_warning": 1e8,
                "covariance_condition_reject": 1e12,
                "covariance_solver": "cholesky",
            },
            "adapter_observation_contract": (
                None
                if sensitivity_adapter is None
                else "validated_template_raw_background_v1"
            ),
            "sensitivity_adapter": (
                None
                if sensitivity_adapter is None
                else f"{type(sensitivity_adapter).__module__}.{type(sensitivity_adapter).__qualname__}"
            ),
        },
        warnings=warnings_list,
        likelihood_scan=scan,
        sensitivity_diagnostics=sensitivity_diagnostics,
        status=result_status,
    )
    if output_dir is not None:
        result.write(output_dir, plots=plots)
    return result


def profile_source_amplitude(
    observations: UpperLimitObservation | Sequence[UpperLimitObservation],
    *,
    model: CountTemplateModel | str | Any,
    instrument_config: InstrumentConfig,
    interval: tuple[float, float],
    energy_band: tuple[float, float] | None = None,
) -> ProfileAmplitudeResult:
    """Fit a non-negative response-folded source amplitude.

    This is the detection-side counterpart to :func:`estimate_upper_limit`.
    It deliberately reuses the same instrument policy, response template and
    Gaussian-model background likelihood, so a pipeline cannot accidentally
    classify an event with one statistical contract and limit it with another.
    """
    policy, _strategy, interval_checked, band_checked, _raw_observations, prepared, warnings_list = _prepare_profile_context(
        observations,
        model=model,
        instrument_config=instrument_config,
        interval=interval,
        energy_band=energy_band,
        label="Profile",
        disabled_reason="Profile likelihood is disabled.",
    )
    state = _ProfileLikelihood(prepared, policy.background_likelihood).fit()
    model_info = _model_information(model)
    # 方法：单侧渐近显著度 Z = sqrt(TS)：TS = 2*(lnL_max - lnL(A=0)) 为 A=0 边界处的似然比，
    #       p = 0.5*p(chi^2_1, TS)（半卡方，A>=0 边界），Z = Phi^-1(1 - p) = sqrt(TS)
    # 参考：Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(55)
    return ProfileAmplitudeResult(
        amplitude_mle=state.amplitude_mle,
        amplitude_unit=str(model_info["amplitude_unit"]),
        null_statistic=state.null_statistic,
        fit_statistic=state.fit_statistic,
        significance_sigma=math.sqrt(max(0.0, state.null_statistic)),
        interval=interval_checked,
        energy_band_keV=band_checked,
        instrument=instrument_config.name,
        warnings=tuple(warnings_list),
    )


def _prepare_observation(
    observation: UpperLimitObservation,
    *,
    model: CountTemplateModel | str | Any,
    interval: tuple[float, float],
    energy_band: tuple[float, float],
    policy: UpperLimitConfig,
    warnings_list: list[str],
) -> _PreparedObservation:
    likelihood_name = _canonical_background_likelihood(policy.background_likelihood)
    source = _one_dimensional_array(observation.source_counts, "source_counts", nonnegative=True)
    if observation.unit_source_counts is not None:
        template = _one_dimensional_array(
            observation.unit_source_counts,
            "unit_source_counts",
            nonnegative=True,
        )
    elif isinstance(model, CountTemplateModel):
        template = _one_dimensional_array(
            model.expected_counts(
                observation,
                interval=interval,
                energy_band=energy_band,
            ),
            "model expected counts",
            nonnegative=True,
        )
    else:
        method = getattr(model, "expected_counts", None)
        if not callable(method):
            raise ValueError(
                f"Observation {observation.name!r} has no unit_source_counts and the "
                "model does not implement expected_counts"
            )
        template = _one_dimensional_array(
            method(observation, interval=interval, energy_band=energy_band),
            "model expected counts",
            nonnegative=True,
        )
    if template.shape != source.shape:
        raise ValueError(
            f"Observation {observation.name!r} source/template shape mismatch: "
            f"{source.shape} != {template.shape}"
        )
    if not np.any(template > 0):
        raise ValueError(f"Observation {observation.name!r} has a zero source template")

    background_counts = None
    alpha = None
    background_model = None
    background_sigma = None
    background_covariance = None
    background_cholesky = None
    background_covariance_condition = None

    if likelihood_name == "poisson_onoff":
        if observation.background_counts is None or observation.alpha is None:
            raise ValueError(
                f"Observation {observation.name!r} requires background_counts and alpha"
            )
        background_counts = _one_dimensional_array(
            observation.background_counts,
            "background_counts",
            nonnegative=True,
        )
        if background_counts.shape != source.shape:
            raise ValueError(f"Observation {observation.name!r} ON/OFF shape mismatch")
        alpha = np.broadcast_to(np.asarray(observation.alpha, dtype=float), source.shape).copy()
        if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0):
            raise ValueError(f"Observation {observation.name!r} alpha must be finite and positive")
        if policy.fractional_background_systematic not in (None, 0.0):
            raise NotImplementedError(
                "A fractional ON/OFF background systematic requires an explicit nuisance "
                "model and is not silently approximated."
            )
    else:
        if observation.background_model is None:
            raise ValueError(f"Observation {observation.name!r} requires background_model")
        background_model = _one_dimensional_array(
            observation.background_model,
            "background_model",
            nonnegative=(likelihood_name == "known_background"),
        )
        if background_model.shape != source.shape:
            raise ValueError(f"Observation {observation.name!r} background shape mismatch")

        if likelihood_name == "gaussian_model":
            if observation.background_covariance is not None:
                covariance = np.asarray(observation.background_covariance, dtype=float)
                if covariance.shape != (source.size, source.size):
                    raise ValueError(
                        f"Observation {observation.name!r} covariance shape mismatch"
                    )
                if np.any(~np.isfinite(covariance)) or not np.allclose(
                    covariance, covariance.T, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError("background_covariance must be finite and symmetric")
                if np.any(np.linalg.eigvalsh(covariance) <= 0):
                    raise ValueError("background_covariance must be positive definite")
                background_covariance = covariance.copy()
            elif observation.background_sigma is not None:
                background_sigma = _one_dimensional_array(
                    observation.background_sigma,
                    "background_sigma",
                    positive=True,
                )
                if background_sigma.shape != source.shape:
                    raise ValueError(
                        f"Observation {observation.name!r} background sigma shape mismatch"
                    )
            else:
                raise ValueError(
                    f"Observation {observation.name!r} requires background_sigma or "
                    "background_covariance"
                )

            fractional = policy.fractional_background_systematic
            if fractional not in (None, 0.0):
                extra_variance = (float(fractional) * np.abs(background_model)) ** 2
                if background_covariance is not None:
                    background_covariance = background_covariance + np.diag(extra_variance)
                else:
                    assert background_sigma is not None
                    background_sigma = np.sqrt(background_sigma**2 + extra_variance)
            if background_covariance is not None:
                eigenvalues = np.linalg.eigvalsh(background_covariance)
                if np.any(eigenvalues <= 0):
                    raise ValueError(
                        "background_covariance must remain positive definite after "
                        "applying systematic uncertainty"
                    )
                background_covariance_condition = float(
                    np.max(eigenvalues) / np.min(eigenvalues)
                )
                if background_covariance_condition > 1e12:
                    raise ValueError(
                        f"Observation {observation.name!r} background covariance is "
                        f"numerically singular (condition number "
                        f"{background_covariance_condition:.3e} > 1e12)"
                    )
                if background_covariance_condition > 1e8:
                    warnings_list.append(
                        f"Observation {observation.name!r} background covariance is "
                        f"ill-conditioned (condition number "
                        f"{background_covariance_condition:.3e}); results may be "
                        "numerically sensitive."
                    )
                try:
                    background_cholesky = cho_factor(
                        background_covariance,
                        lower=True,
                        check_finite=False,
                    )
                except np.linalg.LinAlgError as exc:
                    raise ValueError(
                        "background_covariance Cholesky factorization failed"
                    ) from exc

    exposure = None if observation.exposure_s is None else float(observation.exposure_s)
    if exposure is not None and (not math.isfinite(exposure) or exposure <= 0):
        raise ValueError(f"Observation {observation.name!r} exposure_s must be positive")
    return _PreparedObservation(
        name=str(observation.name),
        source_counts=source,
        unit_source_counts=template,
        background_counts=background_counts,
        alpha=alpha,
        background_model=background_model,
        background_sigma=background_sigma,
        background_covariance=background_covariance,
        background_cholesky=background_cholesky,
        background_covariance_condition=background_covariance_condition,
        exposure_s=exposure,
        response_path=_optional_path(observation.response_path),
        arf_path=_optional_path(observation.arf_path),
        metadata=dict(observation.metadata),
    )


# 方法：Poisson 对数似然核（略去仅依赖数据的 ln d! 常数项，即 Cash 约定）；
#       关键式：lnL = sum_i [ d_i*ln(mu_i) - mu_i ]，等价于 C = 2*sum_i [ mu_i - d_i + d_i*ln(d_i/mu_i) ]
# 参考：Cash, 1979, ApJ 228, 939 (doi:10.1086/156922) Eq.(5)；Chandra/Sherpa statistics 文档同式
def _poisson_loglike(counts: np.ndarray, expectation: np.ndarray) -> float:
    if np.any(expectation < 0) or np.any(~np.isfinite(expectation)):
        return -math.inf
    if np.any((expectation == 0) & (counts > 0)):
        return -math.inf
    return float(np.sum(xlogy(counts, expectation) - expectation))


# 方法：ON/OFF 双 Poisson 似然对背景 nuisance 的解析 profile（即 wstat 解析解，取二次方程正根）；
#       关键式：alpha*(1+alpha)*b^2 + [(1+alpha)*s - alpha*(d_on+d_off)]*b - d_off*s = 0
#       的正根 b = [-b_coef + sqrt(b_coef^2 + 4*alpha*(1+alpha)*d_off*s)] / (2*alpha*(1+alpha))
# 参考：XSPEC 12 Manual, 统计附录 wstat（Wachter 解析 profile）；
#       gammapy.stats.get_wstat_mu_bkg 同式（已数值验证：与直接数值极值化一致到 1e-8）
def _onoff_profile_background(
    source_counts: np.ndarray,
    background_counts: np.ndarray,
    alpha: np.ndarray,
    signal: np.ndarray,
) -> np.ndarray:
    coefficient_a = alpha * (1.0 + alpha)
    coefficient_b = (1.0 + alpha) * signal - alpha * (
        source_counts + background_counts
    )
    coefficient_c = -background_counts * signal
    discriminant = np.maximum(0.0, coefficient_b**2 - 4.0 * coefficient_a * coefficient_c)
    return np.maximum(0.0, (-coefficient_b + np.sqrt(discriminant)) / (2.0 * coefficient_a))


def _onoff_profile_loglike(observation: _PreparedObservation, signal: np.ndarray) -> float:
    assert observation.background_counts is not None and observation.alpha is not None
    background = _onoff_profile_background(
        observation.source_counts,
        observation.background_counts,
        observation.alpha,
        signal,
    )
    return _poisson_loglike(
        observation.source_counts, signal + observation.alpha * background
    ) + _poisson_loglike(observation.background_counts, background)


# 方法：Poisson 源 x Gaussian 背景 nuisance 的联合似然解析 profile（对角情形闭式求根、
#       协方差情形数值极小化；背景约束 b >= 0 时截断为 max(T, s)）；
#       关键式：T^2 - (b_meas + s - sigma^2)*T - d*sigma^2 = 0 的正根
#       T = [b_meas + s - sigma^2 + sqrt((sigma^2 - b_meas - s)^2 + 4*d*sigma^2)] / 2（T = s + b 为 ON 期望）
# 参考：Rolke, Lopez & Conrad, 2005, Nucl. Instrum. Meth. A 551, 493 (arXiv:physics/0403059)
#       （Poisson x Gaussian nuisance 的 profile-likelihood 构造，ROOT TRolke 同类实现；
#        已数值验证：闭式解与约束极值化结果一致）
def _gaussian_background_profile_loglike(
    observation: _PreparedObservation,
    signal: np.ndarray,
) -> float:
    assert observation.background_model is not None
    measured = observation.background_model
    if observation.background_covariance is None:
        assert observation.background_sigma is not None
        variance = observation.background_sigma**2
        coefficient = variance - measured - signal
        expected_total = 0.5 * (-coefficient + np.sqrt(coefficient**2 + 4.0 * observation.source_counts * variance))
        background = np.maximum(0.0, expected_total - signal)
        return _poisson_loglike(observation.source_counts, signal + background) - 0.5 * float(
            np.sum(((measured - background) / observation.background_sigma) ** 2)
        )

    cholesky = observation.background_cholesky
    if cholesky is None:  # pragma: no cover - validated during preparation
        raise RuntimeError("Prepared covariance is missing its Cholesky factor")

    def objective(background: np.ndarray) -> float:
        poisson = _poisson_loglike(observation.source_counts, signal + background)
        if not math.isfinite(poisson):
            return math.inf
        difference = measured - background
        solved = cho_solve(cholesky, difference, check_finite=False)
        return -poisson + 0.5 * float(difference @ solved)

    initial = np.maximum(
        measured,
        np.where(observation.source_counts > 0, 1e-6, 0.0),
    )
    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * initial.size,
    )
    if not fitted.success:
        raise RuntimeError(f"Gaussian background profiling failed: {fitted.message}")
    return -float(fitted.fun)


def _amplitude_scale(
    observations: Sequence[_PreparedObservation],
    likelihood_name: str,
) -> float:
    likelihood_name = _canonical_background_likelihood(likelihood_name)
    template_total = sum(float(np.sum(item.unit_source_counts)) for item in observations)
    if template_total <= 0:
        raise ValueError("The combined source count template is zero")
    excess = 0.0
    noise_counts = 0.0
    for observation in observations:
        source_total = float(np.sum(observation.source_counts))
        if likelihood_name == "poisson_onoff":
            assert observation.background_counts is not None and observation.alpha is not None
            estimated_background = float(
                np.sum(observation.alpha * observation.background_counts)
            )
        else:
            assert observation.background_model is not None
            estimated_background = float(np.sum(np.maximum(observation.background_model, 0.0)))
        excess += source_total - estimated_background
        noise_counts += source_total + estimated_background
    estimate = max(0.0, excess) / template_total
    noise_scale = max(1.0, math.sqrt(max(1.0, noise_counts))) / template_total
    return max(estimate, noise_scale, 1e-8)


def _estimate_sensitivity(
    observations: Sequence[_PreparedObservation],
    *,
    likelihood_name: str,
    policy: UpperLimitConfig,
    level: OneSidedLevel,
    model_info: Mapping[str, Any],
    initial_amplitude: float | None,
    seed: int,
    warnings_list: list[str],
) -> tuple[DetectionSensitivity, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    configured_false_alarm_probability = (
        1.0 - float(level.confidence)
        if policy.detection_false_alarm_probability is None
        else float(policy.detection_false_alarm_probability)
    )
    if not math.isfinite(configured_false_alarm_probability) or not (
        0.0 < configured_false_alarm_probability < 1.0
    ):
        raise ValueError(
            "detection_false_alarm_probability must be finite and between 0 and 1"
        )
    configured_false_alarm_confidence = 1.0 - configured_false_alarm_probability
    if policy.calibration == "bootstrap":
        null_statistics = _simulate_detection_statistics(
            observations,
            likelihood_name=likelihood_name,
            amplitude=0.0,
            trials=policy.null_trials,
            rng=rng,
        )
        threshold = _empirical_detection_threshold(
            null_statistics,
            configured_false_alarm_confidence,
        )
        false_alarm_probability = float(np.mean(null_statistics >= threshold))
    else:
        null_statistics = np.asarray([], dtype=float)
        # The observed profile level and the detection false-alarm policy are
        # separate controls.  With no empirical null, use the same Gaussian-
        # equivalent chi-square mapping at the explicitly configured FAP
        # rather than silently reusing the observed-bound sigma.
        # 方法：无经验 null 时的条件模型探测阈值：边界似然比的 Gaussian-equivalent 换算
        #       （与 OneSidedLevel 一致）；关键式：threshold = sigma^2，sigma = Phi^-1(1 - FAP)
        # 参考：Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(61)
        threshold_sigma = NormalDist().inv_cdf(configured_false_alarm_confidence)
        threshold = float(threshold_sigma * threshold_sigma)
        false_alarm_probability = None
        warnings_list.append(
            "Detection sensitivity uses a conditional model calibration; no empirical "
            "fixed-position control sample was supplied."
        )
    tested_amplitudes: list[float] = []
    tested_powers: list[float] = []

    def measure_power(amplitude: float) -> float:
        statistics = _simulate_detection_statistics(
            observations,
            likelihood_name=likelihood_name,
            amplitude=amplitude,
            trials=policy.signal_trials,
            rng=rng,
        )
        power = float(np.mean(statistics >= threshold))
        tested_amplitudes.append(float(amplitude))
        tested_powers.append(power)
        return power

    low = 0.0
    high = max(
        float(initial_amplitude or 0.0),
        _amplitude_scale(observations, likelihood_name),
        1e-8,
    )
    high_power = measure_power(high)
    for _ in range(30):
        if high_power >= policy.detection_power:
            break
        low = high
        high *= 2.0
        high_power = measure_power(high)
    else:
        result = DetectionSensitivity(
            amplitude=None,
            amplitude_unit=model_info["amplitude_unit"],
            flux=None,
            flux_unit=model_info["flux_unit"],
            fluence=None,
            fluence_unit=model_info["fluence_unit"],
            threshold=threshold,
            false_alarm_confidence=configured_false_alarm_confidence,
            target_power=policy.detection_power,
            achieved_power=high_power,
            null_trials=int(null_statistics.size),
            signal_trials=policy.signal_trials,
            status="failed",
            empirical_false_alarm_probability=false_alarm_probability,
            reason="Could not bracket the requested detection power.",
            calibration_status="conditional_model",
            false_alarm_probability=configured_false_alarm_probability,
            search_scope="fixed_position",
            trial_count=int(null_statistics.size + policy.signal_trials),
        )
        return result, {
            "null_statistics": null_statistics,
            "tested_amplitudes": np.asarray(tested_amplitudes),
            "detection_powers": np.asarray(tested_powers),
        }

    for _ in range(18):
        midpoint = 0.5 * (low + high)
        midpoint_power = measure_power(midpoint)
        if midpoint_power >= policy.detection_power:
            high = midpoint
            high_power = midpoint_power
        else:
            low = midpoint

    amplitude = float(high)
    result = DetectionSensitivity(
        amplitude=amplitude,
        amplitude_unit=model_info["amplitude_unit"],
        flux=_scaled_value(amplitude, model_info["flux_per_amplitude"]),
        flux_unit=model_info["flux_unit"],
        fluence=_scaled_value(amplitude, model_info["fluence_per_amplitude"]),
        fluence_unit=model_info["fluence_unit"],
        threshold=threshold,
        false_alarm_confidence=configured_false_alarm_confidence,
        target_power=policy.detection_power,
        achieved_power=high_power,
        null_trials=int(null_statistics.size),
        signal_trials=policy.signal_trials,
        status="ready",
        empirical_false_alarm_probability=false_alarm_probability,
        calibration_status="conditional_model",
        false_alarm_probability=configured_false_alarm_probability,
        search_scope="fixed_position",
        trial_count=int(null_statistics.size + policy.signal_trials),
    )
    diagnostics = {
        "null_statistics": null_statistics,
        "tested_amplitudes": np.asarray(tested_amplitudes, dtype=float),
        "detection_powers": np.asarray(tested_powers, dtype=float),
        "threshold": np.asarray([threshold], dtype=float),
    }
    return result, diagnostics


def _empirical_detection_threshold(statistics: np.ndarray, confidence: float) -> float:
    """Choose a threshold whose empirical ``P(T >= threshold)`` does not exceed alpha."""
    values = np.asarray(statistics, dtype=float)
    if values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Detection-threshold statistics must be finite and non-empty")
    threshold = float(np.quantile(values, confidence, method="higher"))
    allowed = 1.0 - float(confidence)
    if float(np.mean(values >= threshold)) > allowed:
        threshold = float(np.nextafter(threshold, math.inf))
    return threshold


def _simulate_detection_statistics(
    observations: Sequence[_PreparedObservation],
    *,
    likelihood_name: str,
    amplitude: float,
    trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    statistics = np.empty(int(trials), dtype=float)
    for trial in range(int(trials)):
        simulated = [
            _simulate_observation(
                observation,
                likelihood_name=likelihood_name,
                amplitude=amplitude,
                rng=rng,
            )
            for observation in observations
        ]
        statistics[trial] = _ProfileLikelihood(
            simulated, likelihood_name
        ).detection_statistic()
    return statistics


def _simulate_observation(
    observation: _PreparedObservation,
    *,
    likelihood_name: str,
    amplitude: float,
    rng: np.random.Generator,
) -> _PreparedObservation:
    likelihood_name = _canonical_background_likelihood(likelihood_name)
    signal = amplitude * observation.unit_source_counts
    if likelihood_name == "poisson_onoff":
        assert observation.background_counts is not None and observation.alpha is not None
        background_true = _onoff_profile_background(
            observation.source_counts,
            observation.background_counts,
            observation.alpha,
            np.zeros_like(signal),
        )
        simulated_off = rng.poisson(background_true).astype(float)
        simulated_on = rng.poisson(signal + observation.alpha * background_true).astype(float)
        return replace(
            observation,
            source_counts=simulated_on,
            background_counts=simulated_off,
        )

    assert observation.background_model is not None
    background_true = np.maximum(observation.background_model, 0.0)
    simulated_on = rng.poisson(signal + background_true).astype(float)
    if likelihood_name == "known_background":
        return replace(observation, source_counts=simulated_on)
    if observation.background_covariance is not None:
        simulated_background = rng.multivariate_normal(
            background_true, observation.background_covariance
        )
    else:
        assert observation.background_sigma is not None
        simulated_background = rng.normal(background_true, observation.background_sigma)
    return replace(
        observation,
        source_counts=simulated_on,
        background_model=np.asarray(simulated_background, dtype=float),
    )


def _model_information(model: CountTemplateModel | str | Any) -> dict[str, Any]:
    if isinstance(model, CountTemplateModel):
        metadata = dict(model.metadata)
        predictor = model.predictor
        if isinstance(predictor, XspecCountPredictor):
            metadata.setdefault("predictor", "xspec")
            metadata.setdefault("model_expression", predictor.model_expression)
            metadata.setdefault("parameters", list(predictor.parameters))
            metadata.setdefault("abundance", predictor.abundance)
            metadata.setdefault("cross_section", predictor.cross_section)
            metadata.setdefault("fakeit_apply_stats", False)
        elif isinstance(predictor, CallablePhotonModelPredictor):
            callable_name = getattr(predictor.photon_model, "__qualname__", None)
            callable_module = getattr(predictor.photon_model, "__module__", None)
            metadata.setdefault("predictor", "callable_photon_model")
            metadata.setdefault(
                "callable",
                ".".join(part for part in (callable_module, callable_name) if part),
            )
            metadata.setdefault("matrix_includes_area", predictor.matrix_includes_area)
            metadata.setdefault("quadrature_order", predictor.quadrature_order)
        elif predictor is not None:
            metadata.setdefault(
                "predictor",
                f"{type(predictor).__module__}.{type(predictor).__qualname__}",
            )
        return {
            "name": model.name,
            "amplitude_unit": model.amplitude_unit,
            "flux_per_amplitude": _optional_positive(model.flux_per_amplitude),
            "flux_unit": model.flux_unit if model.flux_per_amplitude is not None else None,
            "fluence_per_amplitude": _optional_positive(model.fluence_per_amplitude),
            "fluence_unit": (
                model.fluence_unit if model.fluence_per_amplitude is not None else None
            ),
            "metadata": metadata,
        }
    return {
        "name": str(model),
        "amplitude_unit": "model normalization",
        "flux_per_amplitude": None,
        "flux_unit": None,
        "fluence_per_amplitude": None,
        "fluence_unit": None,
        "metadata": {},
    }


def _observation_summary(observation: _PreparedObservation) -> dict[str, Any]:
    return {
        "name": observation.name,
        "channels": int(observation.source_counts.size),
        "source_counts": float(np.sum(observation.source_counts)),
        "unit_source_counts": float(np.sum(observation.unit_source_counts)),
        "background_counts": (
            None
            if observation.background_counts is None
            else float(np.sum(observation.background_counts))
        ),
        "background_model_counts": (
            None
            if observation.background_model is None
            else float(np.sum(observation.background_model))
        ),
        "background_covariance_condition": observation.background_covariance_condition,
        "alpha_min": None if observation.alpha is None else float(np.min(observation.alpha)),
        "alpha_max": None if observation.alpha is None else float(np.max(observation.alpha)),
        "exposure_s": observation.exposure_s,
        "response": _path_provenance(observation.response_path),
        "arf": _path_provenance(observation.arf_path),
        "metadata": _json_safe(dict(observation.metadata)),
    }


def _adapter_observation(
    raw: UpperLimitObservation,
    prepared: _PreparedObservation,
) -> UpperLimitObservation:
    raw_alpha = None
    if raw.alpha is not None:
        alpha_array = np.asarray(raw.alpha, dtype=float)
        raw_alpha = float(alpha_array) if alpha_array.ndim == 0 else alpha_array.copy()
    metadata = dict(raw.metadata)
    metadata.update(
        {
            "jinwu_adapter_contract": "validated_template_raw_background_v1",
            "fractional_background_systematic_applied": False,
        }
    )
    return UpperLimitObservation(
        name=prepared.name,
        source_counts=prepared.source_counts.copy(),
        unit_source_counts=prepared.unit_source_counts.copy(),
        background_counts=(
            None
            if raw.background_counts is None
            else np.asarray(raw.background_counts, dtype=float).copy()
        ),
        alpha=raw_alpha,
        background_model=(
            None
            if raw.background_model is None
            else np.asarray(raw.background_model, dtype=float).copy()
        ),
        background_sigma=(
            None
            if raw.background_sigma is None
            else np.asarray(raw.background_sigma, dtype=float).copy()
        ),
        background_covariance=(
            None
            if raw.background_covariance is None
            else np.asarray(raw.background_covariance, dtype=float).copy()
        ),
        exposure_s=prepared.exposure_s,
        response_path=prepared.response_path,
        arf_path=prepared.arf_path,
        metadata=metadata,
    )


def _validate_combination_count(policy: UpperLimitConfig, count: int) -> None:
    if policy.combine == "single" and count != 1:
        raise ValueError(f"combine='single' requires exactly one observation, got {count}")
    if policy.combine in {"joint_detectors", "joint_modules"} and count < 1:
        raise ValueError(f"combine={policy.combine!r} requires at least one observation")


def _validate_instrument_policy(
    instrument_config: InstrumentConfig,
    policy: UpperLimitConfig,
) -> None:
    if policy.strategy == "spatial_onoff" and instrument_config.background_type != "spatial":
        raise ValueError("spatial_onoff requires an instrument with spatial background")
    if policy.strategy == "modeled_count_spectrum" and instrument_config.background_type != "temporal":
        raise ValueError(
            "modeled_count_spectrum requires an instrument with temporal background"
        )
    if policy.strategy == "coded_mask_spectrum" and instrument_config.background_type not in {
        "detector_shadow",
        # BAT survey products are already background-subtracted coded-mask
        # rates.  They use the same response-aware coded-mask strategy as the
        # detector-shadow config, but expose their product contract under a
        # distinct background_type so it is not mistaken for an aperture
        # measurement.
        "coded_mask_survey_rate",
    }:
        raise ValueError(
            "coded_mask_spectrum requires a detector-shadow or coded-mask survey-rate instrument"
        )
    # response_folding 与 response_type 的契约（0.2.0 词表规范化后）：
    # - "rsp" 折叠 = 经由"自足"的计数响应（RSP/RSP2/DRM，有效面积已折算）；
    # - "rmf_arf" 折叠 = RMF+ARF 配对（response_type 必须为 "rmf"，此时
    #   InstrumentConfig.__post_init__ 保证 response_requires_arf=True）。
    if policy.response_folding == "rsp" and instrument_config.response_type not in {
        "rsp",
        "rsp2",
        "drm",
    }:
        raise ValueError(
            "rsp upper-limit folding requires InstrumentConfig.response_type "
            "in {'rsp','rsp2','drm'}"
        )
    if policy.response_folding == "rmf_arf" and instrument_config.response_type != "rmf":
        raise ValueError(
            "rmf_arf upper-limit folding requires InstrumentConfig.response_type='rmf' "
            "(an RMF must be paired with an ARF file)"
        )


def _validate_interval(interval: tuple[float, float]) -> tuple[float, float]:
    start, stop = (float(value) for value in interval)
    if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
        raise ValueError("interval must contain finite values with stop > start")
    return start, stop


def _validate_energy_band(band: tuple[float, float]) -> tuple[float, float]:
    emin, emax = (float(value) for value in band)
    if not (math.isfinite(emin) and math.isfinite(emax) and 0 < emin < emax):
        raise ValueError("energy_band must be finite, positive and increasing")
    return emin, emax


def _one_dimensional_array(
    values: Any,
    name: str,
    *,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    return array.copy()


def _read_fakeit_expected_counts(
    path: Path,
    *,
    response_path: str | Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    from jinwu.core.io import read_pha, read_rmf

    pha = read_pha(path)
    values = np.asarray(pha.counts, dtype=float)
    channels = np.asarray(pha.channels, dtype=int)
    if pha.ebounds is not None:
        bound_channels, e_min, e_max = pha.ebounds
    else:
        response = read_rmf(response_path, read_matrix=False)
        if response.channel is None or response.e_min is None or response.e_max is None:
            return values, None, None
        bound_channels = np.asarray(response.channel, dtype=int)
        e_min = np.asarray(response.e_min, dtype=float)
        e_max = np.asarray(response.e_max, dtype=float)

    if (
        np.asarray(e_min).shape != np.asarray(bound_channels).shape
        or np.asarray(e_max).shape != np.asarray(bound_channels).shape
    ):
        raise ValueError("OGIP EBOUNDS channel and energy columns have inconsistent shapes")
    index = {int(channel): idx for idx, channel in enumerate(bound_channels)}
    try:
        selected = np.asarray([index[int(channel)] for channel in channels], dtype=int)
    except KeyError as exc:
        raise ValueError(
            f"XSPEC fakeit PHA channel {int(exc.args[0])} is absent from response EBOUNDS"
        ) from exc
    return values, np.asarray(e_min, dtype=float)[selected], np.asarray(e_max, dtype=float)[selected]


def _select_template_channels(
    values: np.ndarray,
    *,
    e_min: np.ndarray | None,
    e_max: np.ndarray | None,
    energy_band: tuple[float, float],
    observation: UpperLimitObservation,
) -> np.ndarray:
    counts = np.asarray(values, dtype=float)
    explicit_mask = observation.metadata.get("channel_mask")
    if explicit_mask is not None:
        mask = np.asarray(explicit_mask, dtype=bool)
        if mask.shape != counts.shape:
            raise ValueError("observation.metadata['channel_mask'] shape does not match response")
        return counts[mask]
    if e_min is None or e_max is None:
        raise ValueError(
            "Cannot apply energy_band because neither the predicted PHA nor the "
            "response provides EBOUNDS; provide observation.metadata['channel_mask']"
        )
    if e_min.shape != counts.shape or e_max.shape != counts.shape:
        raise ValueError("Response EBOUNDS shape does not match predicted channel counts")
    from jinwu.core.base import EnergyBand
    from jinwu.core.io import channel_mask_from_ebounds

    emin, emax = energy_band
    channels = np.arange(counts.size, dtype=int)
    mask = channel_mask_from_ebounds(
        (channels, e_min, e_max),
        EnergyBand(emin=emin, emin_unit="keV", emax=emax, emax_unit="keV"),
        None,
    )
    return counts[mask]


def _photon_density_values(values: Any) -> np.ndarray:
    if hasattr(values, "unit") and hasattr(values, "to_value"):
        from astropy import units as u

        array = np.asarray(
            values.to_value(u.photon / (u.cm**2 * u.s * u.keV)),
            dtype=float,
        )
    else:
        array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError("Photon model must return finite, non-negative density")
    return array


def _optional_positive(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("model flux/fluence conversion factors must be finite and positive")
    return numeric


def _amplitude_unit(value: str) -> u.UnitBase:
    """Return a parsable amplitude unit, treating named normalizations as dimensionless."""
    try:
        return u.Unit(value)
    except ValueError:
        return u.dimensionless_unscaled


def _scaled_value(amplitude: float, factor: float | None) -> float | None:
    return None if factor is None else float(amplitude * factor)


def _optional_path(value: str | Path | None) -> str | None:
    return None if value is None else str(Path(value).expanduser())


def _path_provenance(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    path = Path(value)
    result: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.is_file():
        result["sha256"] = sha256_file(path)
        result["size"] = path.stat().st_size
    return result


def _result_to_json(result: ResponseAwareUpperLimitResult) -> dict[str, Any]:
    observed_payload = None
    if result.observed_upper_bound is not None:
        observed_payload = asdict(result.observed_upper_bound)
        observed_payload.update(
            {
                "value": result.observed_upper_bound.amplitude_upper,
                "unit": result.observed_upper_bound.amplitude_unit,
                "energy_band": list(result.energy_band_keV),
                "confidence_level": result.observed_upper_bound.level.confidence,
                "spectral_model": result.model_name,
            }
        )
    sensitivity_payload = None
    if result.detection_sensitivity is not None:
        sensitivity_payload = asdict(result.detection_sensitivity)
        sensitivity_payload.update(
            {
                "value": result.detection_sensitivity.amplitude,
                "unit": result.detection_sensitivity.amplitude_unit,
                "energy_band": list(result.energy_band_keV),
            }
        )
    return {
        "instrument": result.instrument,
        "strategy": result.strategy,
        "interval": list(result.interval),
        "energy_band_keV": list(result.energy_band_keV),
        "model_name": result.model_name,
        "observed_upper_bound": _json_safe(observed_payload),
        "detection_sensitivity": _json_safe(sensitivity_payload),
        "background": {
            "likelihood": result.provenance.get("background_likelihood"),
            "provenance": result.provenance.get("background_provenance"),
            "covariance_source": result.provenance.get("covariance_source"),
            "residual_validation": result.provenance.get("residual_validation"),
        },
        "config": result.config,
        "observations": result.observations,
        "provenance": result.provenance,
        "warnings": list(result.warnings),
        "artifacts": dict(result.artifacts),
        "status": result.status,
    }


def _render_summary(result: ResponseAwareUpperLimitResult) -> str:
    lines = [
        f"Instrument: {result.instrument}",
        f"Strategy: {result.strategy}",
        f"Interval: [{result.interval[0]:.9g}, {result.interval[1]:.9g}] s",
        f"Energy band: {result.energy_band_keV[0]:g}-{result.energy_band_keV[1]:g} keV",
        f"Fixed-shape model: {result.model_name}",
    ]
    observed = result.observed_upper_bound
    if observed is not None:
        lines.extend(
            [
                "Observed-data upper bound:",
                f"  construction: {observed.construction}",
                f"  level: {observed.level.label} (p={observed.level.confidence:.9f}, "
                + ("posterior quantile)" if observed.construction == "rapid_xmm"
                   else f"delta_stat={observed.level.delta_stat:g})"),
                f"  amplitude <= {observed.amplitude_upper:.8g} {observed.amplitude_unit}",
            ]
        )
        if observed.flux_upper is not None:
            lines.append(f"  flux <= {observed.flux_upper:.8g} {observed.flux_unit}")
        if observed.fluence_upper is not None:
            lines.append(f"  fluence <= {observed.fluence_upper:.8g} {observed.fluence_unit}")
    sensitivity = result.detection_sensitivity
    if sensitivity is not None:
        lines.append("Detection sensitivity (not an observed-data confidence bound):")
        if sensitivity.status == "ready":
            lines.append(
                f"  amplitude = {sensitivity.amplitude:.8g} {sensitivity.amplitude_unit}; "
                f"power={sensitivity.achieved_power:.4f} at threshold={sensitivity.threshold:.6g}"
            )
            if sensitivity.empirical_false_alarm_probability is not None:
                lines.append(
                    "  empirical false-alarm probability = "
                    f"{sensitivity.empirical_false_alarm_probability:.8g}"
                )
            if sensitivity.flux is not None:
                lines.append(f"  flux = {sensitivity.flux:.8g} {sensitivity.flux_unit}")
        else:
            lines.append(f"  {sensitivity.status}: {sensitivity.reason}")
    if result.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in result.warnings)
    return "\n".join(lines) + "\n"


def _write_diagnostic_plots(
    result: ResponseAwareUpperLimitResult,
    outdir: Path,
) -> dict[str, str]:
    import matplotlib.pyplot as plt

    from .plotstyle import PALETTE, apply_style, save_figure

    apply_style()
    artifacts: dict[str, str] = {}
    amplitudes = np.asarray(result.likelihood_scan.get("amplitude", []), dtype=float)
    delta_stat = np.asarray(result.likelihood_scan.get("delta_stat", []), dtype=float)
    if amplitudes.size:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        ax.plot(amplitudes, delta_stat, color=PALETTE["data"], lw=1.8)
        if result.observed_upper_bound is not None:
            bound = result.observed_upper_bound
            if bound.construction != "rapid_xmm":
                ax.axhline(bound.level.delta_stat, color=PALETTE["reference"], ls="--", label=bound.level.label)
            ax.axvline(bound.amplitude_upper, color=PALETTE["reference"], ls=":",
                       label="Posterior upper quantile" if bound.construction == "rapid_xmm" else None)
        ax.set_xlabel("Model amplitude")
        ax.set_ylabel("Profile delta statistic")
        ax.legend(frameon=False)
        fig.tight_layout()
        for suffix, path in save_figure(fig, outdir / "upper_limit_likelihood", formats=("png", "svg")).items():
            artifacts[f"likelihood_{suffix}"] = str(path)
        plt.close(fig)

    tested = np.asarray(
        result.sensitivity_diagnostics.get("tested_amplitudes", []), dtype=float
    )
    powers = np.asarray(result.sensitivity_diagnostics.get("detection_powers", []), dtype=float)
    if tested.size:
        order = np.argsort(tested)
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        ax.plot(tested[order], powers[order], "o-", color=PALETTE["data"])
        if result.detection_sensitivity is not None:
            ax.axhline(
                result.detection_sensitivity.target_power,
                color=PALETTE["reference"],
                ls="--",
                label="target detection power",
            )
        ax.set_xlabel("Injected model amplitude")
        ax.set_ylabel("Detection probability")
        ax.set_ylim(0.0, 1.02)
        ax.legend(frameon=False)
        fig.tight_layout()
        for suffix, path in save_figure(fig, outdir / "upper_limit_sensitivity", formats=("png", "svg")).items():
            artifacts[f"sensitivity_{suffix}"] = str(path)
        plt.close(fig)
    return artifacts


@dataclass(slots=True)
class UpperLimitPoint:
    """Upper-limit value for one chain confidence or XSPEC delta-stat level."""

    level: str
    upper: float | None
    confidence: float | None
    delta_stat: float | None
    lower: float | None
    linear_upper: float | None
    status: str | None
    confidence_convention: (
        Literal["posterior_quantile", "profile_delta_stat"] | None
    ) = None
    central_coverage: float | None = None
    one_sided_probability: float | None = None


@dataclass(slots=True)
class UpperLimitResult:
    """Upper-limit result for one XSPEC model parameter."""

    method: Literal["chain", "error"]
    parameter: str
    parameter_index: int | None
    unit: str | None
    limits: dict[str, UpperLimitPoint]
    chain_path: str | None
    sample_count: int | None
    sample_min: float | None
    sample_max: float | None
    chain_result: XspecChainResult | None
    warnings: list[str]
    status: str


class UpperLimit:
    """Calculate XSPEC parameter upper limits from chains or ``Fit.error``.

    Chain upper limits are one-sided quantiles of the selected chain column.
    Error upper limits are the high bounds stored in the selected PyXspec
    parameter after ``xspec.Fit.error``.  XSPEC controls the error semantics:
    if chains are loaded in the active session, ``Fit.error`` uses its
    chain-based rule; otherwise it performs the usual error search.
    """

    def __init__(self, parameter: int | str):
        if not isinstance(parameter, (int, str)):
            raise TypeError("parameter must be an XSPEC parameter index or chain column name")
        if isinstance(parameter, int) and parameter < 1:
            raise ValueError("parameter index must be at least 1")
        if isinstance(parameter, str) and not parameter.strip():
            raise ValueError("parameter string must not be empty")

        self.parameter = parameter

    def from_chain(
        self,
        chain_path: str | Path,
        *,
        levels: Mapping[str, float] | None = None,
    ) -> UpperLimitResult:
        """Read an XSPEC chain FITS file and calculate one-sided upper limits."""
        chain_file = Path(chain_path).expanduser()
        using_legacy_defaults = levels is None
        levels = _validated_levels(
            DEFAULT_CHAIN_LEVELS if using_legacy_defaults else levels,
            "chain level",
        )

        with fits.open(chain_file) as hdul:
            try:
                chain_hdu = hdul["CHAIN"]
            except KeyError as exc:
                raise ValueError(f"XSPEC chain file has no CHAIN extension: {chain_file}") from exc

            available_columns = _chain_parameter_columns(chain_hdu.columns.names)
            column_name = self._resolve_chain_column(available_columns)
            samples = np.asarray(chain_hdu.data[column_name], dtype=float)
            unit = _column_unit(chain_hdu, column_name)

        samples = samples[np.isfinite(samples)]
        if samples.size == 0:
            raise ValueError(f"XSPEC chain column has no finite samples: {column_name}")

        parameter_index = _column_parameter_index(column_name)
        limits = {
            str(level): _chain_limit_point(
                str(level),
                confidence,
                samples,
                is_lg10_flux=_is_lg10_flux(column_name),
            )
            for level, confidence in levels.items()
        }
        warnings_list = []
        if using_legacy_defaults:
            warnings_list.append(
                "Legacy UpperLimit.from_chain sigma labels use central Gaussian "
                "coverage values directly as posterior quantiles; for example, "
                "'3sigma' is the 0.997300 quantile, not the one-sided +3 sigma "
                "quantile 0.998650. Pass DEFAULT_ONE_SIDED_CHAIN_LEVELS explicitly "
                "for one-sided Gaussian-equivalent limits."
            )
        return UpperLimitResult(
            method="chain",
            parameter=column_name,
            parameter_index=parameter_index,
            unit=unit,
            limits=limits,
            chain_path=str(chain_file),
            sample_count=int(samples.size),
            sample_min=float(np.min(samples)),
            sample_max=float(np.max(samples)),
            chain_result=None,
            warnings=warnings_list,
            status="upper_limits_ready",
        )

    @xspec_session()
    def run_chain(
        self,
        *,
        chain_path: str | Path,
        levels: Mapping[str, float] | None = None,
        **run_xspec_chain_kwargs,
    ) -> UpperLimitResult:
        """Run the current XSPEC thawed-parameter chain and read its upper limits."""
        chain_result = run_xspec_chain(chain_path=chain_path, **run_xspec_chain_kwargs)
        if chain_result.status != "chain_ready":
            return UpperLimitResult(
                method="chain",
                parameter=str(self.parameter),
                parameter_index=_optional_parameter_index(self.parameter),
                unit=None,
                limits={},
                chain_path=chain_result.chain_path,
                sample_count=None,
                sample_min=None,
                sample_max=None,
                chain_result=chain_result,
                warnings=list(chain_result.warnings),
                status="failed",
            )

        result = self.from_chain(chain_result.chain_path, levels=levels)
        result.chain_result = chain_result
        result.warnings.extend(chain_result.warnings)
        return result

    @xspec_session()
    def error(
        self,
        *,
        deltas: Mapping[str, float] | None = None,
    ) -> UpperLimitResult:
        """Run XSPEC ``Fit.error`` for this parameter and collect high bounds."""
        xspec = _require_xspec()
        parameter_index = self._error_parameter_index()
        parameter = _xspec_parameter(xspec, parameter_index)
        using_legacy_defaults = deltas is None
        deltas = _validated_levels(
            DEFAULT_ERROR_DELTAS if using_legacy_defaults else deltas,
            "delta statistic",
        )

        limits = {}
        warnings_list = []
        if using_legacy_defaults:
            warnings_list.append(
                "Legacy UpperLimit.error label '90%' uses XSPEC delta_stat=2.706 "
                "(central 90% profile interval). Use OneSidedLevel for an explicit "
                "one-sided confidence bound."
            )
        parameter_name = str(getattr(parameter, "name", self.parameter))
        parameter_unit = getattr(parameter, "unit", None) or None
        is_lg10_flux = _is_lg10_flux(parameter_name)

        for level, delta_stat in deltas.items():
            level_name = str(level)
            try:
                xspec.Fit.error(f"{delta_stat} {parameter_index}")
                lower, upper, status = parameter.error
                lower_bound = _float_or_none(lower)
                upper_bound = _float_or_none(upper)
                limits[level_name] = UpperLimitPoint(
                    level=level_name,
                    upper=upper_bound,
                    confidence=None,
                    delta_stat=float(delta_stat),
                    lower=lower_bound,
                    linear_upper=_linear_flux_upper(upper_bound, is_lg10_flux),
                    status=str(status) if status is not None else None,
                    confidence_convention="profile_delta_stat",
                    central_coverage=_profile_central_coverage(delta_stat),
                    one_sided_probability=_profile_one_sided_probability(delta_stat),
                )
            except Exception as exc:
                warnings_list.append(
                    f"XSPEC error failed for parameter {parameter_index} at {level_name}: {exc}"
                )
                limits[level_name] = UpperLimitPoint(
                    level=level_name,
                    upper=None,
                    confidence=None,
                    delta_stat=float(delta_stat),
                    lower=None,
                    linear_upper=None,
                    status=None,
                    confidence_convention="profile_delta_stat",
                    central_coverage=_profile_central_coverage(delta_stat),
                    one_sided_probability=_profile_one_sided_probability(delta_stat),
                )

        failed_levels = sum(point.upper is None for point in limits.values())
        if failed_levels == len(limits):
            status = "failed"
        elif failed_levels:
            status = "partial"
        else:
            status = "upper_limits_ready"

        return UpperLimitResult(
            method="error",
            parameter=parameter_name,
            parameter_index=parameter_index,
            unit=parameter_unit,
            limits=limits,
            chain_path=None,
            sample_count=None,
            sample_min=None,
            sample_max=None,
            chain_result=None,
            warnings=warnings_list,
            status=status,
        )

    def _resolve_chain_column(self, columns: list[str]) -> str:
        if not columns:
            raise ValueError("XSPEC chain has no parameter columns.")

        available = ", ".join(columns)
        parameter = self.parameter
        if isinstance(parameter, int):
            matches = [column for column in columns if _column_parameter_index(column) == parameter]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(f"XSPEC chain parameter index {parameter} is ambiguous: {available}")
            raise ValueError(f"XSPEC chain has no parameter index {parameter}. Available: {available}")

        query = parameter.strip()
        if query in columns:
            return query

        matches = [column for column in columns if _column_stem(column) == query]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"XSPEC chain parameter name {query!r} is ambiguous. Available: {available}")
        raise ValueError(f"XSPEC chain has no parameter {query!r}. Available: {available}")

    def _error_parameter_index(self) -> int:
        parameter_index = _optional_parameter_index(self.parameter)
        if parameter_index is None:
            raise ValueError(
                "XSPEC error upper limits require a parameter index or a string ending in '__<index>'."
            )
        return parameter_index


def _chain_parameter_columns(column_names) -> list[str]:
    return [str(name) for name in column_names if str(name) != "FIT_STATISTIC"]


def _chain_limit_point(
    level: str,
    confidence: float,
    samples: np.ndarray,
    *,
    is_lg10_flux: bool,
) -> UpperLimitPoint:
    upper = float(np.quantile(samples, confidence))
    return UpperLimitPoint(
        level=level,
        upper=upper,
        confidence=confidence,
        delta_stat=None,
        lower=None,
        linear_upper=_linear_flux_upper(upper, is_lg10_flux),
        status=None,
        confidence_convention="posterior_quantile",
        central_coverage=None,
        one_sided_probability=confidence,
    )


# 方法：delta 统计量与覆盖水平的换算（Wilks 定理的单参数情形）：sqrt(delta) 即高斯等效 sigma；
#       中心覆盖 = 2*Phi(sqrt(delta)) - 1，单侧概率 = Phi(sqrt(delta))；数值上
#       chi2.ppf(2*Phi(z)-1, 1) = z^2 与 DEFAULT_ERROR_DELTAS 一致
# 参考：Wilks, 1938, Ann. Math. Statist. 9, 60；XSPEC 12 Manual, "error (and rerror)"
def _profile_central_coverage(delta_stat: float) -> float:
    sigma = math.sqrt(float(delta_stat))
    return float(2.0 * NormalDist().cdf(sigma) - 1.0)


def _profile_one_sided_probability(delta_stat: float) -> float:
    return float(NormalDist().cdf(math.sqrt(float(delta_stat))))


def _column_unit(chain_hdu, column_name: str) -> str | None:
    for column in chain_hdu.columns:
        if column.name == column_name:
            return column.unit or None
    return None


def _column_stem(column_name: str) -> str:
    return _CHAIN_INDEX_RE.sub("", column_name)


def _column_parameter_index(column_name: str) -> int | None:
    match = _CHAIN_INDEX_RE.search(column_name)
    return int(match.group(1)) if match else None


def _optional_parameter_index(parameter: int | str) -> int | None:
    if isinstance(parameter, int):
        return parameter

    stripped = parameter.strip()
    if stripped.isdigit():
        return int(stripped)

    return _column_parameter_index(stripped)


def _validated_levels(levels: Mapping[str, float], name: str) -> dict[str, float]:
    if not levels:
        raise ValueError(f"{name} mapping must not be empty")

    checked = {}
    for level, value in levels.items():
        numeric = float(value)
        if name == "chain level":
            if not 0.0 <= numeric <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1: {level}={value}")
        elif numeric <= 0.0:
            raise ValueError(f"{name} must be greater than 0: {level}={value}")
        checked[str(level)] = numeric
    return checked


def _xspec_parameter(xspec, parameter_index: int):
    models = _xspec_chain_models(xspec)
    if not models:
        raise RuntimeError("UpperLimit.error requires a loaded XSPEC model.")

    try:
        return models[0](parameter_index)
    except Exception as exc:
        raise ValueError(f"XSPEC model has no parameter index {parameter_index}.") from exc


def _is_lg10_flux(name: str) -> bool:
    return _column_stem(name).lower() == "lg10flux"


def _linear_flux_upper(upper: float | None, is_lg10_flux: bool) -> float | None:
    if upper is None or not is_lg10_flux:
        return None
    return float(10.0**upper)


def _float_or_none(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
