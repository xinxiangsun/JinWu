"""Instrument-configured, response-aware upper-limit calculations.

The legacy :class:`UpperLimit` class remains available for direct XSPEC chain
and ``Fit.error`` work.  New analyses should use :func:`estimate_upper_limit`,
which separates an observed-data bound from a calibrated
detection sensitivity and obtains its statistical strategy from
``InstrumentConfig.upper_limit``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor

from jinwu.instruments.config import InstrumentConfig
from jinwu.settings import UpperLimitConfig
from jinwu.spectral.parameters import _validate_energy_band
from jinwu.utils.provenance import jsonable as _json_safe
from jinwu.statistics.upperlimit import (
    OneSidedLevel, GaussianNetRateObservation, GaussianNetRateProfileResult,
    profile_gaussian_upper_bound as profile_gaussian_upper_bound, rapid_xmm_upper_limit,
)
from jinwu.statistics.count_profile import (
    FastNormFit, _PreparedObservation, _ProfileFitState, _ProfileLikelihood,
    _canonical_background_likelihood,
)

from .chain_limits import (
    DEFAULT_CHAIN_LEVELS, DEFAULT_ERROR_DELTAS, DEFAULT_ONE_SIDED_CHAIN_LEVELS, UpperLimit,
    UpperLimitPoint, UpperLimitResult, _profile_central_coverage as _profile_central_coverage,
    _profile_one_sided_probability as _profile_one_sided_probability,
)
from .count_models import (
    CallablePhotonModelPredictor, CountPredictor, CountTemplateModel, UpperLimitObservation,
    XspecCountPredictor, _model_information,
    _read_fakeit_expected_counts as _read_fakeit_expected_counts,
    _select_template_channels as _select_template_channels,
)
from .limit_results import (
    DetectionSensitivity, ObservedUpperBound, ProfileAmplitudeResult,
    ResponseAwareUpperLimitResult, _observation_summary, _scaled_value,
    _write_diagnostic_plots as _write_diagnostic_plots,
)
from .sensitivity import DetectionSensitivityAdapter, EmpiricalCalibrationAdapter, _estimate_sensitivity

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
            "calculator": "jinwu.spectral.upperlimit.estimate_upper_limit",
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


def _optional_path(value: str | Path | None) -> str | None:
    return None if value is None else str(Path(value).expanduser())
