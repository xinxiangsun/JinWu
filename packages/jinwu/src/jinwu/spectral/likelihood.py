"""Instrument policy and fixed-shape count likelihoods, independent of limit construction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np

from jinwu.statistics.count_profile import _PreparedObservation, _ProfileLikelihood

from .count_data import _observation_summary, _prepare_counts, _validate_interval
from .count_models import CountTemplateModel, _model_information
from .limit_results import ProfileAmplitudeResult
from .parameters import _validate_energy_band
from .prepared import UpperLimitObservation

if TYPE_CHECKING:
    from jinwu.instruments.config import InstrumentConfig
    from jinwu.settings import UpperLimitConfig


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


@dataclass(frozen=True, slots=True)
class _CountContext:
    policy: UpperLimitConfig
    strategy: UpperLimitStrategy
    interval: tuple[float, float]
    band: tuple[float, float]
    raw: list[UpperLimitObservation]
    prepared: list[_PreparedObservation]
    warnings: list[str]


def _prepare_profile_context(
    observations: UpperLimitObservation | Sequence[UpperLimitObservation],
    *,
    model: CountTemplateModel | str | Any,
    instrument_config: InstrumentConfig,
    interval: tuple[float, float],
    energy_band: tuple[float, float] | None,
    label: str,
    disabled_reason: str,
) -> _CountContext:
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
    return _CountContext(
        policy, strategy, interval_checked, band_checked, raw_observations, prepared, warnings_list,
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
    if observation.unit_source_counts is not None:
        template = observation.unit_source_counts
    else:
        method = getattr(model, "expected_counts", None)
        if not callable(method):
            raise ValueError(
                f"Observation {observation.name!r} has no unit_source_counts and the "
                "model does not implement expected_counts"
            )
        template = method(observation, interval=interval, energy_band=energy_band)
    return _prepare_counts(
        observation, template, likelihood=policy.background_likelihood,
        fractional_systematic=policy.fractional_background_systematic,
        warnings_list=warnings_list,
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
    context = _prepare_profile_context(
        observations,
        model=model,
        instrument_config=instrument_config,
        interval=interval,
        energy_band=energy_band,
        label="Profile",
        disabled_reason="Profile likelihood is disabled.",
    )
    state = _ProfileLikelihood(context.prepared, context.policy.background_likelihood).fit()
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
        interval=context.interval,
        energy_band_keV=context.band,
        instrument=instrument_config.name,
        warnings=tuple(context.warnings),
    )


def source_flux_likelihood(
    observations: UpperLimitObservation | Sequence[UpperLimitObservation],
    flux,
    *,
    model: CountTemplateModel,
    instrument_config: InstrumentConfig,
    interval: tuple[float, float],
    energy_band: tuple[float, float] | None = None,
    background_prior: tuple[float, float] | None = None,
):
    """Evaluate a fixed response template on an energy flux grid starting at zero.

    Uses the same channel selection, exposure and background policy as
    ``profile_source_amplitude``. Plain fluxes are erg cm⁻² s⁻¹. Supply
    ``model.flux_per_amplitude`` in the desired common normalization band.
    For raw ON/OFF counts, ``background_prior=(shape, rate)`` marginalizes
    each OFF background mean under a Gamma prior. Otherwise unknown backgrounds
    are profiled and log likelihoods are relative to saturation. Returns a ``jinwu.statistics.FluxLikelihood``.
    """
    from jinwu.statistics._counts import _as_count_array
    from jinwu.statistics.stacking import FluxLikelihood, _flux, _grid

    info = _model_information(model)
    if info["flux_per_amplitude"] is None:
        raise ValueError("A positive model.flux_per_amplitude is required")
    scale = info["flux_per_amplitude"] * u.Unit(info["flux_unit"])
    amplitude = _grid(_flux(flux) / scale, "flux", zero=True)
    context = _prepare_profile_context(
        observations, model=model, instrument_config=instrument_config, interval=interval,
        energy_band=energy_band, label="Flux", disabled_reason="Flux likelihood is disabled.",
    )
    policy, prepared = context.policy, context.prepared
    for obs in prepared:
        _as_count_array(obs.source_counts, "source_counts")
        if obs.background_counts is not None:
            _as_count_array(obs.background_counts, "background_counts")
    likelihood = _ProfileLikelihood(prepared, policy.background_likelihood)
    if background_prior is not None:
        if likelihood.likelihood != "poisson_onoff":
            raise ValueError("background_prior requires Poisson ON/OFF observations")
        from jinwu.statistics.model_comparison import PreparedOnOffMarginalLikelihood
        shape, rate = background_prior
        components = [
            PreparedOnOffMarginalLikelihood(
                obs.source_counts, obs.background_counts, obs.alpha,
                background_prior_shape=shape, background_prior_rate=rate,
            ) for obs in prepared
        ]
        loglike = [sum(fn(a * obs.unit_source_counts) for fn, obs in zip(components, prepared))
                   for a in amplitude]
    else:
        loglike = [likelihood.relative_loglike(a) for a in amplitude]
    profile = background_prior is None and likelihood.likelihood != "known_background"
    return FluxLikelihood(flux, loglike, profile, {
        "instrument": instrument_config.name, "interval": context.interval,
        "energy_band_keV": context.band,
        "observations": [_observation_summary(obs) for obs in prepared], "model": info,
        "fractional_background_systematic": policy.fractional_background_systematic,
        "loglike_reference": "saturated" if background_prior is None else "normalized_marginal",
        "statistic": likelihood.likelihood, "background_prior": background_prior, "warnings": context.warnings,
    })
