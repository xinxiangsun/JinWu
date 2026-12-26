"""Shared science settings and process-wide fit defaults."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import math
from numbers import Integral
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping

from jinwu.integrations.xspec.session import xspec_session
from jinwu.ogip.channels import CHANNEL_RULES, ChannelRule
from jinwu.spectral.parameters import _validate_energy_band

XSPEC_COSMO_PLANCK18 = "67.66 -0.534016305544544 0.6888463055445441"


@dataclass(frozen=True, slots=True)
class EnergyBandConfig:
    """One named analysis band and its event-channel selection."""

    energy_range_keV: tuple[float, float]
    pi_range: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Mission-independent event-product extraction defaults."""

    backend: str = "xselect"
    time_format: str = "scc"
    lightcurve_binsize_s: float = 1.0
    image_binsize: int = 1
    timeout_s: float | None = None
    bands: Mapping[str, EnergyBandConfig] = field(default_factory=dict)
    channel_rule: ChannelRule = "contained"


@dataclass(frozen=True, slots=True)
class RegionConfig:
    """Region generation and review defaults."""

    require_review: bool = True
    source_radius_arcsec: float | None = None
    background_sectors: tuple[tuple[float, float, float, float], ...] = ()
    background_strategy: str = "catalog_or_generated"
    background_orientation: str = "event_roll"
    background_polygon_samples: int = 80


@dataclass(frozen=True, slots=True)
class BackgroundScalingConfig:
    """Exposure-map background-scaling policy."""

    method: str = "exposure_map_ratio"
    mask_mode: str = "exact"
    alpha_rtol: float = 1e-6
    exposure_rtol: float = 1e-6


@dataclass(frozen=True, slots=True)
class DurationConfig:
    """T100/T90/T50 defaults; nmc is full-observation bootstrap diagnostics.

    Principal statistical errors follow Koshut (1996), not bootstrap quantiles.
    """

    p0: float = 0.05
    block_snr_threshold: float = 3.0
    cumulative_mode: str = "adaptive"
    event_binsize_s: float = 1.0
    diagnostic_min_t100_bins: int = 10
    focus_t100: bool = False
    diagnostic_context_fraction: float = 0.25
    nmc: int = 3000
    seed: int = 42


@dataclass(frozen=True, slots=True)
class BayesianBlockSpectrumConfig:
    """Rules for merging Bayesian blocks into fit-worthy spectra."""

    enabled: bool = True
    minimum_net_counts: float = 1.0
    minimum_significance: float = 3.0
    minimum_source_counts: int | None = None
    strict_thresholds: bool = False


@dataclass(frozen=True, slots=True)
class SpectrumConfig:
    """Configure spectral channel selection independently for each instrument.

    With ``group_channel_range="fit"``, select channels from the response
    before grouping. ``contained`` requires both edges inside the band and
    ``overlap`` accepts any positive overlap. A pair fixes inclusive CHANNEL
    numbers. None preserves full-grid grouping followed by the XSPEC cut.
    With a selected range, group_target_bins requests a per-PHA interval
    of usable bins. Set it to None to use the fixed group_min_counts.
    """

    group_min_counts: int = 1
    fit_energy_range_keV: tuple[float, float] | None = None
    group_channel_range: tuple[int, int] | Literal["fit"] | None = None
    channel_rule: ChannelRule = "contained"
    group_target_bins: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.fit_energy_range_keV is not None:
            object.__setattr__(self, "fit_energy_range_keV", _validate_energy_band(self.fit_energy_range_keV))
        minimum = self.group_min_counts
        if isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum < 1:
            raise ValueError("group_min_counts must be a positive integer")
        if self.channel_rule not in CHANNEL_RULES:
            raise ValueError("channel_rule must be 'contained' or 'overlap'")
        target = self.group_target_bins
        if target is not None:
            if (not isinstance(target, (list, tuple)) or len(target) != 2
                    or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in target)
                    or not 1 <= target[0] <= target[1]):
                raise ValueError("group_target_bins must be a positive ordered pair or None")
            object.__setattr__(self, "group_target_bins", tuple(map(int, target)))
        limits = self.group_channel_range
        if limits is None or (isinstance(limits, str) and limits == "fit"):
            return
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in limits)
                or not 0 <= limits[0] <= limits[1]):
            raise ValueError("group_channel_range must be None, 'fit' or two inclusive channel numbers")
        object.__setattr__(self, "group_channel_range", tuple(map(int, limits)))


#: Inference methods selectable via ``FitConfig.method`` / ``fit_spectral``.
_FIT_METHODS: frozenset[str] = frozenset({"mle", "chain", "bxa"})
#: Likelihood engines selectable via ``FitConfig.backend``.  ``xspec`` is the
#: only supported engine today; a native ``jinwu.model`` backend is reserved.
_FIT_BACKENDS: frozenset[str] = frozenset({"xspec"})
#: Model-selection metrics.  ``logz`` is the Bayesian evidence ranking used by
#: the BXA path; ``none`` disables ranking (survey / continuous presets).
_FIT_SELECTION_METRICS: frozenset[str] = frozenset(
    {"aicc", "aic", "bic", "logz", "none"}
)


@dataclass(frozen=True, slots=True)
class FitConfig:
    """Backend-neutral fit defaults used by instrument pipelines.

    ``method`` selects *how* the spectrum is inferred (``mle`` maximum
    likelihood, ``chain`` XSPEC MCMC, ``bxa`` UltraNest nested sampling) and is
    consumed by :func:`jinwu.spectral.fit_spectral` and instrument pipelines.
    ``backend`` is the orthogonal *likelihood engine* identifier (``xspec``;
    a native ``jinwu.model`` engine is reserved for the future).
    """

    enabled: bool = True
    backend: str = "xspec"
    method: Literal["mle", "chain", "bxa"] = "mle"
    model_name: str = "tbabs*powerlaw"
    statistic: str = "cstat"
    abundance: str = "wilm"
    cross_section: str = "vern"
    calculate_errors: bool = True
    error_delta_stat: float = 1.0
    model_class: str = "auto"
    absorption_mode: str = "auto"
    apec_root: str | None = None  # Explicit AtomDB prefix; None retains the XSPEC installation default.
    candidate_keys: tuple[str, ...] | None = None
    selection_metric: str = "aicc"
    comparison_intervals: tuple[str, ...] = ("pipeline", "t100", "t90")
    reference_model: str | None = None

    def __post_init__(self) -> None:
        try:
            value = float(self.error_delta_stat)
        except (TypeError, ValueError) as exc:
            raise ValueError("error_delta_stat must be finite and positive") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("error_delta_stat must be finite and positive")
        object.__setattr__(self, "error_delta_stat", value)
        if self.method not in _FIT_METHODS:
            raise ValueError(
                f"FitConfig.method must be one of {sorted(_FIT_METHODS)}; "
                f"got {self.method!r}"
            )
        if self.backend not in _FIT_BACKENDS:
            raise ValueError(
                f"FitConfig.backend must be one of {sorted(_FIT_BACKENDS)}; "
                f"got {self.backend!r}"
            )
        if self.selection_metric not in _FIT_SELECTION_METRICS:
            raise ValueError(
                f"FitConfig.selection_metric must be one of "
                f"{sorted(_FIT_SELECTION_METRICS)}; got {self.selection_metric!r}"
            )


@dataclass(frozen=True, slots=True)
class BXAConfig:
    """Advanced BXA / UltraNest nested-sampling tuning.

    These are *not* part of the process-wide :class:`FitConfig` singleton so the
    global "basic settings" stay lean; they live on ``InstrumentConfig.bxa`` and
    are threaded into :func:`jinwu.spectral.fit_prepared_bxa`.  Field names
    are contractually identical to that function's keyword arguments.
    """

    n_live_points: int | None = None
    evidence_tolerance: float = 0.5
    speed: str = "safe"
    resume: bool = False
    calculate_flux_chain: bool = True
    # Optional absorbed calcFlux chain. Follow the explicit cflux band when
    # supplied, otherwise retain the standalone BXA default of 2–10 keV.
    flux_erange: str | None = None
    predictive_draws: int = 0
    predictive_seed: int = 0


@dataclass(frozen=True, slots=True)
class PlotConfig:
    """Reusable plotting defaults for pipeline science products."""

    enabled: bool = True
    formats: tuple[str, ...] = ("png", "svg")
    dpi: int = 300
    required: bool = True


@dataclass(frozen=True, slots=True)
class FluxCurveConfig:
    """Time-resolved and fixed-shape quicklook flux-curve policy."""

    enabled: bool = True
    energy_range_keV: tuple[float, float] | None = None
    include_t90_aggregate: bool = True
    build_quicklook: bool = True
    detection_sigma: float = 3.0


@dataclass(frozen=True, slots=True)
class ReportConfig:
    """Human- and machine-readable pipeline reporting defaults."""

    enabled: bool = True
    print_summary: bool = True
    language: str = "zh"


@dataclass(frozen=True, slots=True)
class GalacticAbsorptionConfig:
    """Coordinate-based Galactic column-density lookup policy."""

    service: str = "swift_ukssdc_nhtot"
    equinox: int = 2000
    timeout_s: float = 30.0
    use_cache: bool = True


class _DerivedAliasFloat(float):
    """Mark a computed alias so ``dataclasses.replace`` can recompute it."""


@dataclass(frozen=True, slots=True)
class UpperLimitConfig:
    """Instrument-selected policy for response-aware upper limits.

    The strategy is deliberately part of the instrument configuration rather
    than a free argument to the calculator.  This prevents, for example, a
    coded-mask product from being interpreted as a simple aperture ON/OFF
    measurement. ``observed_method='rapid_xmm'`` selects a fixed-background
    aperture posterior quantile; the default is a profile-likelihood bound.
    """

    strategy: Literal[
        "spatial_onoff",
        "modeled_count_spectrum",
        "coded_mask_spectrum",
        "photometric",
        "unsupported",
    ] = "unsupported"
    background_likelihood: Literal[
        "poisson_onoff",
        "gaussian_model",
        "gaussian_net_rate",
        "poisson_gaussian_profile",
        "known_background",
        "photometric",
    ] = "known_background"
    response_folding: Literal["rmf_arf", "rsp", "count_to_flux"] = "count_to_flux"
    combine: Literal["single", "joint_detectors", "joint_modules"] = "single"
    result_modes: tuple[str, ...] = ()
    default_sigma: float = 3.0
    # Fixed photon index used by conditional upper-limit profiles when an
    # instrument does not fit the spectral shape.  Instrument-specific
    # configuration groups may expose a more descriptive alias, but keeping
    # this value in the shared policy makes the result contract auditable.
    spectral_index: float = 2.0
    detection_power: float = 0.90
    calibration: Literal["bootstrap", "asymptotic", "empirical_if_available"] = "bootstrap"
    null_trials: int = 200_000
    signal_trials: int = 20_000
    fractional_background_systematic: float | None = None
    enabled: bool = False
    unavailable_reason: str | None = "No upper-limit strategy is configured."
    # Explicit science-facing aliases.  ``default_sigma`` and ``calibration``
    # remain for backwards compatibility with existing callers.
    upper_confidence_sigma: float | None = None
    detection_false_alarm_probability: float | None = None
    calibration_mode: Literal[
        "conditional_model", "empirical_if_available", "empirical_fixed_position",
        "empirical_global_search",
    ] = "conditional_model"
    observed_method: Literal["profile_likelihood", "rapid_xmm"] = "profile_likelihood"

    def __post_init__(self) -> None:
        allowed_strategies = {
            "spatial_onoff",
            "modeled_count_spectrum",
            "coded_mask_spectrum",
            "photometric",
            "unsupported",
        }
        if self.strategy not in allowed_strategies:
            raise ValueError(f"Unknown upper-limit strategy: {self.strategy}")
        if self.observed_method not in {"profile_likelihood", "rapid_xmm"}:
            raise ValueError(f"Unknown observed upper-limit method: {self.observed_method}")
        if self.observed_method == "rapid_xmm":
            if self.strategy != "spatial_onoff":
                raise ValueError("rapid_xmm requires spatial aperture Poisson counts")
            if self.fractional_background_systematic not in (None, 0.0):
                raise ValueError("rapid_xmm assumes a fixed background without systematic uncertainty")
        if self.calibration not in {"bootstrap", "asymptotic", "empirical_if_available"}:
            raise ValueError(f"Unknown upper-limit calibration: {self.calibration}")
        if self.calibration_mode not in {
            "conditional_model",
            "empirical_if_available",
            "empirical_fixed_position",
            "empirical_global_search",
        }:
            raise ValueError(f"Unknown upper-limit calibration_mode: {self.calibration_mode}")
        if self.calibration_mode.startswith("empirical_") and self.calibration != "empirical_if_available":
            raise ValueError("empirical calibration_mode requires calibration='empirical_if_available'")
        if self.calibration == "empirical_if_available" and self.calibration_mode == "conditional_model":
            object.__setattr__(self, "calibration_mode", "empirical_if_available")
        allowed_modes = {"observed_upper_bound", "detection_sensitivity"}
        unknown_modes = set(self.result_modes) - allowed_modes
        if unknown_modes:
            raise ValueError(f"Unknown upper-limit result modes: {sorted(unknown_modes)}")
        if len(set(self.result_modes)) != len(self.result_modes):
            raise ValueError("upper-limit result_modes must not contain duplicates")

        sigma = float(self.default_sigma)
        if self.upper_confidence_sigma is not None and not isinstance(self.upper_confidence_sigma, _DerivedAliasFloat):
            sigma_alias = float(self.upper_confidence_sigma)
            if not math.isfinite(sigma_alias) or sigma_alias <= 0:
                raise ValueError("upper_confidence_sigma must be finite and positive")
            if sigma == 3.0:
                sigma = sigma_alias
            elif not math.isclose(sigma, sigma_alias, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    "default_sigma and upper_confidence_sigma disagree; specify one value"
                )
        power = float(self.detection_power)
        spectral_index = float(self.spectral_index)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("upper-limit default_sigma must be finite and positive")
        if not math.isfinite(spectral_index) or spectral_index <= 0:
            raise ValueError("upper-limit spectral_index must be finite and positive")
        if not math.isfinite(power) or not 0.0 < power < 1.0:
            raise ValueError("upper-limit detection_power must be between 0 and 1")
        if int(self.null_trials) <= 0 or int(self.signal_trials) <= 0:
            raise ValueError("upper-limit Monte Carlo trial counts must be positive")
        object.__setattr__(self, "default_sigma", sigma)
        object.__setattr__(self, "spectral_index", spectral_index)
        object.__setattr__(self, "upper_confidence_sigma", _DerivedAliasFloat(sigma))
        object.__setattr__(self, "detection_power", power)
        object.__setattr__(self, "null_trials", int(self.null_trials))
        object.__setattr__(self, "signal_trials", int(self.signal_trials))
        # 1 - Phi(sigma), written without importing scipy in the core
        # configuration layer.
        false_alarm = (
            0.5 * math.erfc(sigma / math.sqrt(2.0))
            if self.detection_false_alarm_probability is None
            or isinstance(self.detection_false_alarm_probability, _DerivedAliasFloat)
            else float(self.detection_false_alarm_probability)
        )
        if not math.isfinite(false_alarm) or not 0.0 < false_alarm < 1.0:
            raise ValueError("detection_false_alarm_probability must be between 0 and 1")
        if self.detection_false_alarm_probability is None or isinstance(
            self.detection_false_alarm_probability, _DerivedAliasFloat
        ):
            object.__setattr__(self, "detection_false_alarm_probability", _DerivedAliasFloat(false_alarm))

        systematic = self.fractional_background_systematic
        if systematic is not None:
            systematic = float(systematic)
            if not math.isfinite(systematic) or systematic < 0:
                raise ValueError(
                    "fractional_background_systematic must be finite and non-negative"
                )
            object.__setattr__(self, "fractional_background_systematic", systematic)

        if self.strategy == "unsupported":
            if self.enabled:
                raise ValueError("unsupported upper-limit strategy cannot be enabled")
            if self.result_modes:
                raise ValueError("unsupported upper-limit strategy cannot define result modes")
            if not self.unavailable_reason:
                raise ValueError("unsupported upper-limit strategy requires unavailable_reason")
            return

        if not self.enabled:
            raise ValueError("a configured upper-limit strategy must be enabled")
        if "observed_upper_bound" not in self.result_modes:
            raise ValueError("enabled upper-limit strategies must provide observed_upper_bound")

        valid_combinations = {
            "spatial_onoff": ({"poisson_onoff", "known_background"}, {"rmf_arf"}, {"single", "joint_modules"}),
            "modeled_count_spectrum": (
                {
                    "gaussian_model",
                    "gaussian_net_rate",
                    "poisson_gaussian_profile",
                    "known_background",
                },
                {"rsp"},
                {"single", "joint_detectors"},
            ),
            "coded_mask_spectrum": (
                {
                    "gaussian_model",
                    "gaussian_net_rate",
                    "poisson_gaussian_profile",
                    "known_background",
                },
                {"rsp"},
                {"single"},
            ),
            "photometric": ({"photometric"}, {"count_to_flux"}, {"single"}),
        }
        likelihoods, responses, combinations = valid_combinations[self.strategy]
        if self.background_likelihood not in likelihoods:
            raise ValueError(
                f"{self.strategy} is incompatible with background likelihood "
                f"{self.background_likelihood}"
            )
        if self.response_folding not in responses:
            raise ValueError(
                f"{self.strategy} is incompatible with response folding {self.response_folding}"
            )
        if self.combine not in combinations:
            raise ValueError(f"{self.strategy} is incompatible with combine={self.combine}")


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Pipeline execution, persistence, and external-tool defaults."""

    workspace: Path | None = None
    resume: bool = True
    overwrite: bool = False
    command_timeout_s: float | None = None


_FIT_SETTINGS: FitConfig = FitConfig()


def get_fit_settings() -> FitConfig:
    """Return the current process-wide fit settings (immutable snapshot)."""
    return _FIT_SETTINGS


@xspec_session()
def set_fit_settings(
    settings: FitConfig | None = None, /, **overrides: Any
) -> FitConfig:
    """Replace or partially update the process-wide fit settings.

    Pass a whole :class:`FitConfig` positionally, or keyword overrides that are
    applied to the current settings via :func:`dataclasses.replace`.  Returns
    the settings in effect after the call.
    """
    global _FIT_SETTINGS
    if "settings" in overrides:
        raise TypeError(
            "set_fit_settings() takes 'settings' as a positional-only "
            "argument. Call set_fit_settings(cfg) to install a whole FitConfig, "
            "or pass field overrides such as set_fit_settings(method='bxa'); "
            "'settings=' is not a valid field override."
        )
    if settings is not None and overrides:
        raise TypeError(
            "set_fit_settings accepts either a FitConfig or keyword overrides, "
            "not both"
        )
    if settings is not None:
        if not isinstance(settings, FitConfig):
            raise TypeError("settings must be a FitConfig instance or None")
        _FIT_SETTINGS = settings
    elif overrides:
        _FIT_SETTINGS = replace(_FIT_SETTINGS, **overrides)
    return _FIT_SETTINGS


def reset_fit_settings() -> None:
    """Restore the process-wide fit settings to the packaged defaults."""
    set_fit_settings(FitConfig())


def set_fit_method(method: Literal["mle", "chain", "bxa"]) -> FitConfig:
    """Convenience switch for the inference method (``mle``/``chain``/``bxa``)."""
    return set_fit_settings(method=method)


def get_fit_method() -> str:
    """Return the inference method currently in effect process-wide."""
    return _FIT_SETTINGS.method


@contextmanager
def fit_settings(**overrides: Any) -> Iterator[FitConfig]:
    """Temporarily override the process-wide fit settings within a ``with`` block.

    The previous settings are restored on exit, even if the block raises.
    Run fits that use the override on the thread that enters the block. Other
    JinWu fits wait until the settings are restored.
    """
    with xspec_session():
        previous = _FIT_SETTINGS
        selected = set_fit_settings(**overrides)
        try:
            yield selected
        finally:
            set_fit_settings(previous)
