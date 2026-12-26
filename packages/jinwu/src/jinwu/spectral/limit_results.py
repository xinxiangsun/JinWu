"""Reported bounds, detection sensitivities, diagnostics and serialized spectral-limit products."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from jinwu.reporting.spectral import render_upper_limit
from jinwu.utils.provenance import jsonable as _json_safe, sha256_file
from jinwu.statistics.upperlimit import OneSidedLevel
from jinwu.statistics.count_profile import _PreparedObservation


_CALIBRATION_STATUSES = frozenset(
    {
        "conditional_model",
        "empirical_fixed_position",
        "empirical_global_search",
        "needs_review",
        "unavailable",
    }
)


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
        summary_path.write_text(render_upper_limit(self), encoding="utf-8")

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


def _scaled_value(amplitude: float, factor: float | None) -> float | None:
    return None if factor is None else float(amplitude * factor)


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


def _write_diagnostic_plots(
    result: ResponseAwareUpperLimitResult,
    outdir: Path,
    *,
    figsize=None,
) -> dict[str, str]:
    import matplotlib.pyplot as plt

    from jinwu.plotting.plotstyle import (
        apply_style, fit_panel_aspect, get_style, place_legend, resolve_layout, save_figure, set_plot_title,
    )

    apply_style()
    layout = resolve_layout("single", figsize=figsize)
    palette = get_style()["palette"]
    artifacts: dict[str, str] = {}
    amplitudes = np.asarray(result.likelihood_scan.get("amplitude", []), dtype=float)
    delta_stat = np.asarray(result.likelihood_scan.get("delta_stat", []), dtype=float)
    if amplitudes.size:
        fig, ax = plt.subplots(**layout["figure_kwargs"])
        ax.plot(amplitudes, delta_stat, color=palette["data"])
        if result.observed_upper_bound is not None:
            bound = result.observed_upper_bound
            if bound.construction != "rapid_xmm":
                ax.axhline(bound.level.delta_stat, color=palette["reference"], ls="--", label=bound.level.label)
            ax.axvline(bound.amplitude_upper, color=palette["reference"], ls=":",
                       label="Posterior upper quantile" if bound.construction == "rapid_xmm" else None)
        ax.set_xlabel("Model amplitude")
        ax.set_ylabel("Profile delta statistic")
        set_plot_title(ax, "Upper-limit diagnostic")
        place_legend(ax, grow=figsize is None, frameon=False)
        fit_panel_aspect(ax, figsize=figsize)
        for suffix, path in save_figure(fig, outdir / "upper_limit_likelihood", formats=("png", "svg"),
                                        **layout["savefig_kwargs"]).items():
            artifacts[f"likelihood_{suffix}"] = str(path)
        plt.close(fig)

    tested = np.asarray(
        result.sensitivity_diagnostics.get("tested_amplitudes", []), dtype=float
    )
    powers = np.asarray(result.sensitivity_diagnostics.get("detection_powers", []), dtype=float)
    if tested.size:
        order = np.argsort(tested)
        fig, ax = plt.subplots(**layout["figure_kwargs"])
        ax.plot(tested[order], powers[order], "o-", color=palette["data"])
        if result.detection_sensitivity is not None:
            ax.axhline(
                result.detection_sensitivity.target_power,
                color=palette["reference"],
                ls="--",
                label="Target power",
            )
        ax.set_xlabel("Injected model amplitude")
        ax.set_ylabel("Detection probability")
        ax.set_ylim(0.0, 1.02)
        set_plot_title(ax, "Detection sensitivity")
        place_legend(ax, grow=figsize is None, frameon=False)
        fit_panel_aspect(ax, figsize=figsize)
        for suffix, path in save_figure(fig, outdir / "upper_limit_sensitivity", formats=("png", "svg"),
                                        **layout["savefig_kwargs"]).items():
            artifacts[f"sensitivity_{suffix}"] = str(path)
        plt.close(fig)
    return artifacts
