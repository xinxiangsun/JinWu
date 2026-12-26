"""GBM count-space profile likelihoods, energy fluxes and detection sensitivity."""

from __future__ import annotations

from dataclasses import replace
import logging
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

from jinwu.instruments.config import GBM, GBMAnalysisConfig
from jinwu.settings import UpperLimitConfig
from jinwu.workflows.pipeline import PipelineStatus, StageResult

from .ogip import read_ogip_products

logger = logging.getLogger(__name__)


KEV_TO_ERG = 1.602176634e-9


# 方法：XSPEC powerlaw（norm=1）在能带 [elo, ehi]（keV）内的能量流：
#       F = KEV_TO_ERG * ∫_elo^ehi E^(1-gamma) dE（keV→erg 精确因子 1 keV =
#       1.602176634e-9 erg，SI 2019 定义值）；gamma=2 时解析积分为 ln(ehi/elo)。
# 参考：XSPEC 12 manual, additive model "powerlaw"（N(E)=K*(E/1keV)^-Gamma，
#       K 单位 ph/cm^2/s/keV）；CODATA 2018 / SI-2019 eV-erg 换算。
def powerlaw_energy_flux_per_norm(gamma: float, elo: float, ehi: float) -> float:
    """Energy flux (erg cm^-2 s^-1) of XSPEC *powerlaw* with norm=1 in a band.

    XSPEC powerlaw photon density is norm * (E/1keV)^-gamma in ph/cm^2/s/keV.
    """
    exponent = 2.0 - float(gamma)
    if abs(exponent) < 1e-9:
        integral = math.log(ehi / elo)
    else:
        integral = (ehi**exponent - elo**exponent) / exponent
    return KEV_TO_ERG * integral


def _fit_for_index(fits_by_group, detector_group: str, gamma: float):
    """Select the same usable fixed-index fit for inference and reporting."""
    return next((item for item in fits_by_group.get(detector_group, ())
                 if item["gamma"] == gamma and _gbm_fit_is_ready(item)), None)


def _fit_gbm_spectra(
    *,
    spectra: Mapping[str, Mapping[str, Any]],
    rsp_paths: Mapping[str, str],
    seg: tuple[float, float],
    windows_per_det: Mapping[str, Mapping[str, Any]],
    fit_dir: Path,
    analysis: GBMAnalysisConfig,
    upper_limit: UpperLimitConfig,
    require_all: bool = False,
) -> StageResult:
    """Validate response-aligned products and profile their NaI/BGO groups."""
    try:
        import xspec

        xspec.Xset.chatter = 0
        xspec.Xset.logChatter = 0
    except Exception as exc:
        return StageResult(
            PipelineStatus.NEEDS_REVIEW,
            message=(
                "xspec_unavailable: PyXspec could not initialize for the "
                f"response-aware profile likelihood ({type(exc).__name__}: {exc})"
            ),
            data={
                "science_result": "not_computed",
                "warnings": (
                    f"xspec_unavailable:{type(exc).__name__}:{exc}",
                ),
            },
        )
    fit_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = {"nai": [], "bgo": []}
    warnings_list: list[str] = []
    detector_inputs: dict[str, Any] = {}
    for det, spec in spectra.items():
        try:
            ogip = read_ogip_products(
                spec["pha"], spec["bak"], rsp_paths[det],
                energy_range_keV=tuple(spec["band_keV"]), channel_rule=spec["channel_rule"],
            )
        except Exception as exc:
            # A corrupt or channel-mismatched detector product must not
            # prevent an independent detector group from being analysed.
            warnings_list.append(
                f"det_{det}:ogip_validation_failed:{type(exc).__name__}:{exc}"
            )
            continue
        if require_all:
            detector_inputs[det] = {
                "source_pha": str(spec["pha"]),
                "background_pha": str(spec["bak"]),
                "response": str(rsp_paths[det]),
                "fit_band_keV": list(spec["band_keV"]), "channel_rule": spec["channel_rule"],
                "response_channel_indices": np.flatnonzero(ogip["channel_mask"]).tolist(),
                "exposure_s": ogip["exposure_s"],
                "background_exposure_s": ogip["background_exposure_s"],
                "background_error_source": ogip["background_error_source"],
                "background_covariance_source": ogip["background_covariance_source"],
            }
        if ogip["sigma_note"].startswith("background_sigma=sqrt"):
            warnings_list.append(f"det_{det}:bak_stat_err_zero")
        groups[spec["kind"]].append(
            {
                "detector": det,
                "kind": spec["kind"],
                "band": tuple(spec["band_keV"]),
                "rsp": Path(rsp_paths[det]),
                "pha": Path(spec["pha"]),
                "bak": Path(spec["bak"]),
                "background_variants": {
                    int(order): Path(path)
                    for order, path in spec.get("background_variants", {}).items()
                },
                "background_order": int(
                    spec.get("background", {}).get("polynomial_order", -1)
                ),
                "background_windows_met": windows_per_det[det]["background_windows_met"],
                "ogip": ogip,
                "background_validation": spec.get("background", {}).get("residual_validation"),
            }
        )
        validation = spec.get("background", {}).get("residual_validation")
        if validation is None:
            # A profile based on a background model without an off-source
            # residual check is conditional only.  Keep the detector in
            # the joint fit for diagnostics, but prevent the report from
            # presenting its result as a validated science measurement.
            warnings_list.append(f"det_{det}:background_residuals_unavailable")
        elif isinstance(validation, Mapping) and not validation.get("passed", False):
            warnings_list.append(f"det_{det}:background_residuals_need_review")
    if require_all and len(detector_inputs) != len(spectra):
        return StageResult(
            PipelineStatus.NEEDS_REVIEW,
            data={"science_result": "not_computed", "warnings": tuple(warnings_list)},
            message="One or more selected GBM spectra failed PHA/BAK/RSP validation.",
        )
    fits_by_group: dict[str, list[dict[str, Any]]] = {"nai": [], "bgo": []}
    systematics: dict[str, float] = {}
    for kind, group in groups.items():
        if not group:
            continue
        band = group[0]["band"]
        # Background covariance is already carried by the Gaussian
        # nuisance in ``read_ogip_products``.  Converting its uncertainty
        # into an additional fractional systematic double-counts the same
        # information.  A non-zero floor remains an explicit opt-in for a
        # separately calibrated analysis, never a 5% default.
        fractional = float(analysis.fractional_systematic_floor or 0.0)
        systematics[kind] = fractional
        if fractional > 0:
            warnings_list.append(
                f"{kind}_explicit_fractional_systematic={fractional:.3f}"
            )
        for gamma in analysis.photon_indices:
            logger.info("GBM fit: %s group gamma=%g", kind, gamma)
            orders = sorted(
                {
                    int(item["background_order"])
                    for item in group
                    if int(item.get("background_order", -1)) >= 0
                }
                | {
                    int(order)
                    for item in group
                    for order in item.get("background_variants", {})
                }
            )
            variants: list[dict[str, Any]] = []
            for order in orders or [-1]:
                variant_group = []
                for item in group:
                    variant = item["background_variants"].get(order)
                    variant_group.append(
                        item
                        if variant is None
                        else {**item, "bak": variant}
                    )
                variant_dir = fit_dir / kind
                if order >= 0:
                    variant_dir = variant_dir / f"background_order{order}"
                try:
                    variant_result = _run_gamma_fit(
                        variant_group,
                        band,
                        gamma,
                        seg,
                        variant_dir,
                        fractional,
                        analysis,
                        background_order=(None if order < 0 else order),
                        upper_limit_policy=upper_limit,
                    )
                except Exception as exc:
                    reason = (
                        f"detector_group_{kind}_gamma_{gamma:g}_fit_failed:"
                        f"{type(exc).__name__}:{exc}"
                    )
                    warnings_list.append(reason)
                    logger.warning("%s", reason)
                    variant_result = _unavailable_gbm_fit(
                        band=band,
                        gamma=gamma,
                        background_order=(None if order < 0 else order),
                        reason=reason,
                        sigma=analysis.significance_threshold_sigma,
                        false_alarm_probability=upper_limit.detection_false_alarm_probability,
                        target_power=upper_limit.detection_power,
                    )
                variants.append(variant_result)
            # Upper limits are the quantity that must remain conservative
            # across acceptable background models.  For a detected fit,
            # retaining the largest bound is still the safe reported
            # profile while the individual variant outputs stay auditable.
            selected = max(
                variants,
                key=lambda item: (
                    -math.inf
                    if item.get("amplitude_upper") is None
                    else float(item["amplitude_upper"])
                ),
            )
            if len(variants) > 1:
                selected = {
                    **selected,
                    "background_model_variants": variants,
                    "conservative_background_model_set": [
                        item.get("background_order") for item in variants
                    ],
                }
            fits_by_group[kind].append(selected)
    primary_nai = _fit_for_index(fits_by_group, "nai", analysis.photon_index_primary)
    primary_bgo = _fit_for_index(fits_by_group, "bgo", analysis.photon_index_primary)
    primary_fit = primary_nai or primary_bgo
    backgrounds = [
        item["background"]
        for group in ("nai", "bgo")
        for item in fits_by_group[group]
        if item.get("background") is not None
    ]
    if primary_fit is None:
        payload = {
            "analysis_status": "needs_review",
            "science_result": "not_computed",
            "fits": fits_by_group,
            "observed_upper_bound": _unavailable_gbm_observed(
                band=tuple(analysis.bat_comparable_band_keV),
                gamma=analysis.photon_index_primary,
                reason=(
                    "No detector group produced a finite validated "
                    "PHA/BAK/RSP profile."
                ),
                sigma=analysis.significance_threshold_sigma,
            ),
            "detection_sensitivity": _unavailable_gbm_sensitivity(
                band=tuple(analysis.bat_comparable_band_keV),
                reason=(
                    "No detector group produced a finite validated "
                    "PHA/BAK/RSP profile."
                ),
                sigma=analysis.significance_threshold_sigma,
                false_alarm_probability=upper_limit.detection_false_alarm_probability,
                target_power=upper_limit.detection_power,
            ),
            "background": backgrounds,
            "fractional_systematics": systematics,
            "warnings": tuple(warnings_list),
        }
        if require_all:
            payload["detectors"] = detector_inputs
        return StageResult(data=payload)
    threshold = analysis.significance_threshold_sigma
    significant = primary_fit["significance_sigma"] >= threshold
    science_result = (
        f"detection_{threshold:g}sigma" if significant else f"upper_limit_{threshold:g}sigma"
    )
    background_review = any(
        str(flag).endswith(
            ("background_residuals_need_review", "background_residuals_unavailable")
        )
        for flag in warnings_list
    )
    fit_review = any(
        not _gbm_fit_is_ready(item)
        for group_items in fits_by_group.values()
        for item in group_items
    )
    payload = {
        "analysis_status": "needs_review" if background_review or fit_review else "ready",
        "science_result": science_result,
        "fits": fits_by_group,
        # Expose the primary pair at the file root while retaining every
        # detector/group/gamma variant under ``fits`` for auditability.
        "observed_upper_bound": primary_fit.get("observed_upper_bound"),
        "detection_sensitivity": primary_fit.get("detection_sensitivity"),
        "background": backgrounds,
        "fractional_systematics": systematics,
        "significance": {
            "nai": primary_nai["significance_sigma"] if primary_nai else None,
            "bgo": primary_bgo["significance_sigma"] if primary_bgo else None,
            "primary": primary_fit["significance_sigma"],
            "threshold_sigma": threshold,
        },
        "warnings": tuple(warnings_list),
    }
    if require_all:
        payload["detectors"] = detector_inputs
    return StageResult(data=payload)

def _unavailable_gbm_observed(
    *,
    band: tuple[float, float],
    gamma: float,
    reason: str,
    sigma: float = 3.0,
) -> dict[str, Any]:
    """Return the stable observed-bound schema for an unavailable GBM fit."""
    sigma_value = float(sigma)
    if not math.isfinite(sigma_value) or sigma_value <= 0:
        raise ValueError("sigma must be finite and positive")
    return {
        "value": None,
        "unit": "xspec_powerlaw_norm_ph_cm2_s_keV_at_1keV",
        "energy_band": list(band),
        "confidence_level": float(NormalDist().cdf(sigma_value)),
        "confidence_convention": "one_sided_gaussian_equivalent",
        "spectral_model": f"powerlaw_gamma{float(gamma):g}",
        "signed_mle": None,
        "constrained_mle": None,
        "construction": "unavailable",
        "calibration_status": "unavailable",
        "profile_status": "unavailable",
        "reason": str(reason),
    }


def _unavailable_gbm_sensitivity(
    *,
    band: tuple[float, float],
    reason: str,
    sigma: float = 3.0,
    target_power: float = 0.90,
    false_alarm_probability: float | None = None,
) -> dict[str, Any]:
    """Return the stable detection-sensitivity schema for an unavailable fit."""
    sigma_value = float(sigma)
    power_value = float(target_power)
    if not math.isfinite(sigma_value) or sigma_value <= 0:
        raise ValueError("sigma must be finite and positive")
    if not math.isfinite(power_value) or not 0 < power_value < 1:
        raise ValueError("target_power must be between 0 and 1")
    alpha = (
        float(1.0 - NormalDist().cdf(sigma_value))
        if false_alarm_probability is None
        else float(false_alarm_probability)
    )
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("false_alarm_probability must be between 0 and 1")
    return {
        "status": "unavailable",
        "calibration_status": "unavailable",
        "value": None,
        "unit": "xspec_powerlaw_norm_ph_cm2_s_keV_at_1keV",
        "energy_band": list(band),
        "false_alarm_probability": alpha,
        "target_power": power_value,
        "achieved_power": None,
        "search_scope": "fixed_position",
        "trial_count": 0,
        "reason": str(reason),
    }


def _gbm_fit_is_ready(value: Mapping[str, Any] | None) -> bool:
    """Return whether one detector/group profile has a finite upper bound."""
    if not isinstance(value, Mapping):
        return False
    if str(value.get("fit_status", "ready")) != "ready":
        return False
    upper = value.get("amplitude_upper")
    try:
        return upper is not None and math.isfinite(float(upper)) and float(upper) > 0.0
    except (TypeError, ValueError):
        return False


def _unavailable_gbm_fit(
    *,
    band: tuple[float, float],
    gamma: float,
    background_order: int | None,
    reason: str,
    sigma: float,
    false_alarm_probability: float | None = None,
    target_power: float = 0.90,
) -> dict[str, Any]:
    """Keep one detector failure auditable without aborting other detectors."""
    return {
        "gamma": float(gamma),
        "band": list(band),
        "background_order": background_order,
        "fit_status": "failed",
        "reason": str(reason),
        "amplitude_mle": None,
        "amplitude_upper": None,
        "significance_sigma": None,
        "null_statistic": None,
        "fit_statistic": None,
        "unit_flux_native": float(powerlaw_energy_flux_per_norm(gamma, *band)),
        "flux_upper_native": None,
        "observed_upper_bound": _unavailable_gbm_observed(
            band=band,
            gamma=gamma,
            reason=reason,
            sigma=sigma,
        ),
        "detection_sensitivity": _unavailable_gbm_sensitivity(
            band=band,
            reason=reason,
            sigma=sigma,
            false_alarm_probability=false_alarm_probability,
            target_power=target_power,
        ),
        "background": {
            "likelihood": "poisson_gaussian_profile",
            "provenance": [],
            "covariance_source": [],
            "residual_validation": [],
        },
        "warnings": [str(reason)],
    }


def _run_gamma_fit(
    group: Sequence[Mapping[str, Any]],
    band: tuple[float, float],
    gamma: float,
    seg: tuple[float, float],
    out_dir: Path,
    fractional_systematic: float,
    analysis: GBMAnalysisConfig,
    *,
    background_order: int | None = None,
    upper_limit_policy: UpperLimitConfig | None = None,
) -> dict[str, Any]:
    """Profile one fixed-shape power law over a joint detector group."""
    from jinwu.spectral.upperlimit import (
        CountTemplateModel,
        UpperLimitObservation,
        XspecCountPredictor,
        estimate_upper_limit,
    )

    unit_flux = powerlaw_energy_flux_per_norm(gamma, *band)
    model = CountTemplateModel(
        name=f"powerlaw_gamma{gamma:g}",
        predictor=XspecCountPredictor(model_expression="powerlaw", parameters=(gamma, 1.0)),
        amplitude_unit="xspec_powerlaw_norm_ph_cm2_s_keV_at_1keV",
        flux_per_amplitude=unit_flux,
    )
    observations = [
        UpperLimitObservation(
            name=item["detector"],
            source_counts=item["ogip"]["counts"],
            background_model=item["ogip"]["background_model"],
            background_sigma=(
                None
                if item["ogip"].get("background_covariance") is not None
                else item["ogip"]["background_sigma"]
            ),
            background_covariance=item["ogip"].get("background_covariance"),
            exposure_s=item["ogip"]["exposure_s"],
            response_path=str(item["rsp"]),
            metadata={
                "channel_mask": item["ogip"]["channel_mask"],
                "background_likelihood": "poisson_gaussian_profile",
                "covariance_source": item["ogip"].get(
                    "background_covariance_source", "BAK.STAT_ERR diagonal"
                ),
                "residual_validation": item.get("background_validation"),
            },
        )
        for item in group
    ]
    kind = group[0]["kind"]
    base_policy = upper_limit_policy or UpperLimitConfig(
        strategy="modeled_count_spectrum",
        background_likelihood="poisson_gaussian_profile",
        response_folding="rsp",
        combine="joint_detectors",
        result_modes=("observed_upper_bound", "detection_sensitivity"),
        default_sigma=analysis.significance_threshold_sigma,
        spectral_index=float(gamma),
        calibration="empirical_if_available",
        calibration_mode="empirical_if_available",
        fractional_background_systematic=None,
        enabled=True,
        unavailable_reason=None,
    )
    # A GBM gamma-grid member changes only the fixed photon index.  Preserve
    # the caller's result-mode, confidence, false-alarm, power and calibration
    # policy so disabling sensitivity or changing the confidence level actually
    # reaches the shared execution engine.  The likelihood/response/combine
    # fields are kept explicit because GBM's source-Poisson plus Gaussian-
    # background contract is not interchangeable with BAT's signed-rate path.
    gbm_policy = replace(
        base_policy,
        strategy="modeled_count_spectrum",
        background_likelihood="poisson_gaussian_profile",
        response_folding="rsp",
        combine="joint_detectors",
        spectral_index=float(gamma),
        enabled=True,
        unavailable_reason=None,
    )
    configured_fractional = float(fractional_systematic)
    if (
        upper_limit_policy is not None
        and base_policy.fractional_background_systematic is not None
    ):
        configured_fractional = float(base_policy.fractional_background_systematic)
    instrument = GBM(
        detector=group[0]["detector"].upper(),
        name=f"GBM_{kind.upper()}_joint",
        energy_range_keV=band,
        upper_limit=replace(
            gbm_policy,
            fractional_background_systematic=configured_fractional,
        ),
    )
    # TODO(M6): add timeout protection for estimate_upper_limit — requires thread-level
    # timeout since PyXspec has no native support; pathological data could cause hang
    result = estimate_upper_limit(
        observations,
        model=model,
        instrument_config=instrument,
        interval=seg,
        energy_band=band,
        output_dir=out_dir / f"gamma_{gamma:g}",
        plots=False,
    )
    bound = result.observed_upper_bound
    # FIX(M2): log warning if numerical noise produces negative TS value
    ts_raw = bound.null_statistic
    if ts_raw < 0:
        logger.warning("negative TS=%.2f, clamping to 0", ts_raw)
    significance = math.sqrt(max(0.0, ts_raw))
    background_provenance = [
        {
            "detector": str(item["detector"]),
            "pha": str(item["pha"]),
            "bak": str(item["bak"]),
            "response": str(item["rsp"]),
            "polynomial_order": background_order,
            "residual_validation": item.get("background_validation"),
        }
        for item in group
    ]
    covariance_sources = [
        str(item["ogip"].get("background_covariance_source", "BAK.STAT_ERR diagonal"))
        for item in group
    ]
    residual_validation = [
        item.get("background_validation")
        for item in group
    ]
    return {
        "gamma": float(gamma),
        "band": list(band),
        "background_order": background_order,
        "amplitude_mle": float(bound.amplitude_mle),
        "amplitude_upper": float(bound.amplitude_upper),
        "significance_sigma": float(significance),
        "null_statistic": float(bound.null_statistic),
        "fit_statistic": float(bound.fit_statistic),
        "unit_flux_native": float(unit_flux),
        "flux_upper_native": float(bound.flux_upper) if bound.flux_upper is not None else None,
        "observed_upper_bound": {
            "value": float(bound.amplitude_upper),
            "unit": bound.amplitude_unit,
            "energy_band": list(band),
            "confidence_level": bound.level.confidence,
            "signed_mle": bound.signed_mle,
            "constrained_mle": bound.constrained_mle,
            "construction": bound.construction,
            "calibration_status": bound.calibration_status,
            "confidence_convention": bound.confidence_convention,
            "profile_status": bound.profile_status,
        },
        "background": {
            "likelihood": "poisson_gaussian_profile",
            "provenance": background_provenance,
            "covariance_source": covariance_sources,
            "residual_validation": residual_validation,
        },
        "detection_sensitivity": (
            None
            if result.detection_sensitivity is None
            else {
                "status": result.detection_sensitivity.status,
                "calibration_status": result.detection_sensitivity.calibration_status,
                "value": result.detection_sensitivity.amplitude,
                "unit": result.detection_sensitivity.amplitude_unit,
                "energy_band": list(band),
                "false_alarm_probability": result.detection_sensitivity.false_alarm_probability,
                "target_power": result.detection_sensitivity.target_power,
                "achieved_power": result.detection_sensitivity.achieved_power,
                "search_scope": result.detection_sensitivity.search_scope,
                "trial_count": result.detection_sensitivity.trial_count,
                "reason": result.detection_sensitivity.reason,
            }
        ),
        "warnings": [str(warning) for warning in result.warnings],
    }
