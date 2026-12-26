"""GBM result tables and review diagnostics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from jinwu.instruments.config import GBMAnalysisConfig
from jinwu.settings import UpperLimitConfig
from jinwu.workflows.pipeline import PipelineStatus, StageResult

from .fitting import (
    _fit_for_index, _unavailable_gbm_observed, _unavailable_gbm_sensitivity,
    powerlaw_energy_flux_per_norm,
)
from .products import GBMPipelineInput, write_product


# FIX(M4): stable CSV column order with fixed fields first
_FIXED_CSV_FIELDS = (
    "target_id", "source_name", "geometry_status", "coverage_fraction",
    "start_utc", "stop_utc", "segment_met", "nai_detectors", "bgo_detectors",
    "model", "gamma_primary", "response_backend", "analysis_status",
    "science_result", "flux_erg_cm2_s", "upper_limit_erg_cm2_s",
    "quality_flags",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(_FIXED_CSV_FIELDS)
    extra = sorted({key for row in rows for key in row} - set(fields))
    fields.extend(extra)
    # Only include fields that actually exist in the data
    fields = [f for f in fields if any(f in row for row in rows)]
    if not fields:
        raise ValueError(f"Refusing to write {path}: no rows, so no header columns can be derived")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    context: Mapping[str, StageResult], *, workspace: Path, inputs: GBMPipelineInput,
    analysis: GBMAnalysisConfig, upper_limit: UpperLimitConfig,
) -> StageResult:
    """Summarize completed fits and preserve all quality and review flags."""
    coverage = context["coverage"].data
    windows = context["windows"].data
    spectra = context.get("spectra")
    response = context.get("response")
    fit = context["fit"]
    fit_data = fit.data if fit.status == PipelineStatus.COMPLETED else {}
    seg = tuple(windows["segment_met"])
    fits_by_group = fit_data.get("fits", {})
    primary_nai = _fit_for_index(fits_by_group, "nai", analysis.photon_index_primary)
    primary_bgo = _fit_for_index(fits_by_group, "bgo", analysis.photon_index_primary)
    primary_fit = primary_nai or primary_bgo
    threshold = analysis.significance_threshold_sigma
    science_result = str(fit_data.get("science_result", "not_computed"))
    # FIX(H9): safe access in case spectra stage returned NEEDS_REVIEW without per_detector
    detectors = spectra.data.get("per_detector", {}) if spectra is not None else {}
    # Cache manifests sort mapping keys. Preserve the selection order in both paths.
    order = context["detectors"].data["all_detectors"]
    row: dict[str, Any] = {
        "target_id": inputs.target_id,
        "source_name": inputs.source_name,
        "geometry_status": coverage["status"],
        "coverage_fraction": coverage["coverage_fraction"],
        "start_utc": inputs.start_utc,
        "stop_utc": inputs.stop_utc,
        "segment_met": json.dumps(list(seg)),
        "nai_detectors": ",".join(det for det in order if det in detectors and detectors[det]["kind"] == "nai"),
        "bgo_detectors": ",".join(det for det in order if det in detectors and detectors[det]["kind"] == "bgo"),
        "model": "powerlaw_fixed_index_profile",
        "gamma_primary": analysis.photon_index_primary,
        "response_backend": response.data.get("response_backend", "") if response is not None else "",
        "analysis_status": (
            "needs_review"
            if str(fit_data.get("analysis_status", "")) == "needs_review"
            else "pgstat_profile_complete"
            if fit.status == PipelineStatus.COMPLETED
            else "not_run"
        ),
        "science_result": science_result,
    }
    if primary_nai is not None:
        row["nai_significance_sigma"] = f"{primary_nai['significance_sigma']:.6e}"
    if primary_bgo is not None:
        row["bgo_significance_sigma"] = f"{primary_bgo['significance_sigma']:.6e}"
    if primary_fit is not None:
        significant = primary_fit["significance_sigma"] >= threshold
        amplitude = primary_fit["amplitude_mle"] if significant else primary_fit["amplitude_upper"]
        comparable = amplitude * powerlaw_energy_flux_per_norm(
            primary_fit["gamma"], *analysis.bat_comparable_band_keV
        )
        if significant:
            row["flux_erg_cm2_s"] = f"{comparable:.6e}"
        else:
            row["upper_limit_erg_cm2_s"] = f"{comparable:.6e}"
        for key, entry, band in (
            ("nai_8_900_erg_cm2_s", primary_nai, analysis.nai_band_keV),
            ("bgo_200_40000_erg_cm2_s", primary_bgo, analysis.bgo_band_keV),
            ("bat_14_195_erg_cm2_s", primary_fit, analysis.bat_comparable_band_keV),
        ):
            if entry is None:
                row[key] = ""
                continue
            group_significant = entry["significance_sigma"] >= threshold
            group_amplitude = entry["amplitude_mle"] if group_significant else entry["amplitude_upper"]
            row[key] = f"{group_amplitude * powerlaw_energy_flux_per_norm(entry['gamma'], *band):.6e}"
        for label, native_band in (("nai", analysis.nai_band_keV), ("bgo", analysis.bgo_band_keV)):
            for gamma in analysis.photon_index_sensitivity:
                if gamma == analysis.photon_index_primary:
                    continue
                match = _fit_for_index(fits_by_group, label, gamma)
                if match is None:
                    continue
                key = f"gamma_{str(gamma).replace('.', 'p')}_{label}_flux_upper_erg_cm2_s"
                row[key] = f"{match['amplitude_upper'] * powerlaw_energy_flux_per_norm(gamma, *native_band):.6e}"
    collected_warnings: list[str] = []
    for result in context.values():
        if isinstance(result.data, dict):
            collected_warnings.extend(str(flag) for flag in result.data.get("warnings", ()))
    row["quality_flags"] = ";".join(sorted(set(collected_warnings))) or "clean"
    report_dir = workspace / "report"
    summary = {
        "target_id": inputs.target_id,
        "source_name": inputs.source_name,
        "ra_deg": inputs.ra_deg,
        "dec_deg": inputs.dec_deg,
        "segment_met": list(seg),
        "coverage": coverage,
        "windows": windows,
        "summary_row": dict(row),
        "fits": fits_by_group,
        "observed_upper_bound": (
            primary_fit.get("observed_upper_bound")
            if primary_fit is not None
            else fit_data.get(
                "observed_upper_bound",
                _unavailable_gbm_observed(
                    band=tuple(analysis.bat_comparable_band_keV),
                    gamma=analysis.photon_index_primary,
                    reason="GBM fit did not produce a primary detector result.",
                    sigma=analysis.significance_threshold_sigma,
                ),
            )
        ),
        "detection_sensitivity": (
            primary_fit.get("detection_sensitivity")
            if primary_fit is not None
            else fit_data.get(
                "detection_sensitivity",
                _unavailable_gbm_sensitivity(
                    band=tuple(analysis.bat_comparable_band_keV),
                    reason="GBM fit did not produce a primary detector result.",
                    sigma=analysis.significance_threshold_sigma,
                    false_alarm_probability=upper_limit.detection_false_alarm_probability,
                    target_power=upper_limit.detection_power,
                ),
            )
        ),
        "background": fit_data.get("background", []),
        "science_result": science_result,
        "analysis_status": row["analysis_status"],
        "warnings": sorted(set(collected_warnings)),
    }
    json_path = write_product(report_dir / "gbm_summary.json", summary)
    csv_path = report_dir / "summary_row.csv"
    _write_csv(csv_path, [dict(row)])
    return StageResult(
        outputs={"report": str(json_path), "report_csv": str(csv_path)},
        data={
            "analysis_status": row["analysis_status"],
            "science_result": science_result,
            "observed_upper_bound": summary["observed_upper_bound"],
            "detection_sensitivity": summary["detection_sensitivity"],
            "background": summary["background"],
            "warnings": tuple(sorted(set(collected_warnings))),
        },
    )
