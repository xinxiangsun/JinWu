"""Instrument-configured, response-aware upper-limit calculations.

The legacy :class:`UpperLimit` class remains available for direct XSPEC chain
and ``Fit.error`` work.  New analyses should use :func:`estimate_upper_limit`,
which separates an observed-data bound from a calibrated
detection sensitivity and obtains its statistical strategy from
``InstrumentConfig.upper_limit``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import math
from pathlib import Path
from typing import Any

import numpy as np

from jinwu.instruments.config import InstrumentConfig
from jinwu.utils.provenance import jsonable as _json_safe
from jinwu.statistics.upperlimit import (
    OneSidedLevel, GaussianNetRateObservation, GaussianNetRateProfileResult,
    profile_gaussian_upper_bound as profile_gaussian_upper_bound, rapid_xmm_upper_limit,
)
from jinwu.statistics.count_profile import (
    FastNormFit, _PreparedObservation, _ProfileFitState, _ProfileLikelihood,
)

from .chain_limits import (
    DEFAULT_CHAIN_LEVELS, DEFAULT_ERROR_DELTAS, DEFAULT_ONE_SIDED_CHAIN_LEVELS, UpperLimit,
    UpperLimitPoint, UpperLimitResult, _profile_central_coverage as _profile_central_coverage,
    _profile_one_sided_probability as _profile_one_sided_probability,
)
from .count_data import _observation_summary
from .likelihood import (
    UpperLimitStrategy, profile_source_amplitude, register_upper_limit_strategy, source_flux_likelihood,
    _prepare_observation as _prepare_observation, _prepare_profile_context,
)
from .count_models import (
    CallablePhotonModelPredictor, CountPredictor, CountTemplateModel, UpperLimitObservation,
    XspecCountPredictor, _model_information,
    _read_fakeit_expected_counts as _read_fakeit_expected_counts,
    _select_template_channels as _select_template_channels,
)
from .limit_results import (
    DetectionSensitivity, ObservedUpperBound, ProfileAmplitudeResult,
    ResponseAwareUpperLimitResult, _scaled_value,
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
    "source_flux_likelihood",
]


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
    context = _prepare_profile_context(
        observations,
        model=model,
        instrument_config=instrument_config,
        interval=interval,
        energy_band=energy_band,
        label="Upper-limit",
        disabled_reason="Upper-limit calculation is disabled.",
    )

    policy, prepared = context.policy, context.prepared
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
                context.raw,
                level=level,
                model_info=model_info,
                warnings_list=context.warnings,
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
            0.0, 1.25 * observed.amplitude_upper, 240,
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
                    for raw, item in zip(context.raw, prepared, strict=True)
                ],
                model=model,
                policy=policy,
                level=level,
                interval=context.interval,
                energy_band=context.band,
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
        elif not context.strategy.supports_sensitivity:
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
                warnings_list=context.warnings,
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
        interval=context.interval,
        energy_band_keV=context.band,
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
                "diagonal_profile": "analytic_nonnegative",
                "correlated_profile": "scaled_lbfgsb_analytic_gradient",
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
        warnings=context.warnings,
        likelihood_scan=scan,
        sensitivity_diagnostics=sensitivity_diagnostics,
        status=result_status,
    )
    if output_dir is not None:
        result.write(output_dir, plots=plots)
    return result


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
