"""Calibrate a count-space detection threshold and estimate injection recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
from statistics import NormalDist
from typing import Any, Protocol, runtime_checkable

import numpy as np

from jinwu.settings import UpperLimitConfig
from jinwu.statistics.upperlimit import OneSidedLevel, GaussianNetRateObservation
from jinwu.statistics.count_profile import (
    _PreparedObservation, _ProfileLikelihood, _amplitude_scale, _canonical_background_likelihood,
    _onoff_profile_background,
)

from .count_models import CountTemplateModel, UpperLimitObservation
from .limit_results import DetectionSensitivity, _scaled_value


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
