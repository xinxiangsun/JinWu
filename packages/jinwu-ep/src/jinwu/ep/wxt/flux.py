"""WXT flux curves and common time/flux rows for the EP transient workflow."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Mapping

import numpy as np

from jinwu.instruments.config import InstrumentConfig
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import StageResult
from jinwu.workflows.flux import (
    FluxCurveResult, build_flux_curve, build_quicklook_flux_curve, flux_point_from_fit,
    save_flux_curve,
)
from jinwu.workflows.products import load_net_lightcurve

from .observation import WXTObservationFiles
from .spectra import _pha_values


def band_label(band_keV: tuple[float, float]) -> str:
    """Format the observer-frame integration band for WXT plots."""
    return f"{band_keV[0]:g}-{band_keV[1]:g} keV"


def write_flux_curve(
    context: Mapping[str, StageResult], *, config: InstrumentConfig, target_name: str,
    energy_range: tuple[float, float], output_dir: Path,
) -> StageResult:
    """Build time-resolved and integrated flux points with matching count tests."""
    output_base = output_dir / f"{target_name}_wxt_fluxcurve"
    fits_by_label = context["fit"].data.get("fits", {})
    if not config.flux_curve.enabled or not fits_by_label:
        status = "disabled" if not config.flux_curve.enabled else "fit_unavailable"
        manifest = write_json(output_base.with_suffix(".json"), {"status": status})
        return StageResult(outputs={"manifest": str(manifest)}, data={"status": status})

    threshold = config.flux_curve.detection_sigma
    segments = context["bayesian_block_spectra"].data.get("segments", [])
    duration = context["duration"].data
    native = context["pipeline_spectrum"].data
    t90_counts = context["ogip_finalize"].data.get("count_checks", {})
    curve = build_flux_curve(
        fits_by_label,
        segments,
        duration,
        energy_range_keV=energy_range,
        include_t90_aggregate=config.flux_curve.include_t90_aggregate,
        t90_significance=t90_counts.get("significance"),
        detection_sigma=threshold, significance_method="li_ma",
    )
    if (not curve.science_points and "t90" not in fits_by_label and "pipeline" in fits_by_label
            and native.get("start_met") is not None and native.get("stop_met") is not None):
        point = flux_point_from_fit(
            "pipeline", fits_by_label["pipeline"], native["start_met"], native["stop_met"],
            kind="observation_integrated", energy_range_keV=energy_range,
            significance=native.get("count_checks", {}).get("significance"),
            detection_sigma=threshold, significance_method="li_ma",
        )
        curve = FluxCurveResult((), (point,), status="observation_integrated")
    quicklook = ()
    aggregate = next((point for point in curve.aggregate_points if point.label == "t90"), None)
    if config.flux_curve.build_quicklook and aggregate is not None:
        full_path = context["lightcurves"].data["bands"]["full"]["net_ecsv"]
        net_curve = load_net_lightcurve(full_path)
        quicklook = build_quicklook_flux_curve(
            net_curve, t90_flux=aggregate.flux, t90_start=aggregate.start, t90_stop=aggregate.stop,
            energy_range_keV=energy_range, detection_sigma=threshold,
            model_key=aggregate.model_key, model_expression=aggregate.model_expression,
        )
    count_band = config.extraction.bands["full"].energy_range_keV
    curve = replace(curve, quicklook_points=quicklook, count_band_keV=count_band)
    outputs_saved = save_flux_curve(
        curve,
        output_base,
        formats=config.plotting.formats if config.plotting.enabled else (),
        dpi=config.plotting.dpi,
        single_panel_without_quicklook=True,
        title=f"{target_name} WXT unabsorbed {band_label(energy_range)} flux curve",
    )
    if config.plotting.enabled and config.plotting.required:
        missing_formats = [
            extension for extension in config.plotting.formats
            if f"plot_{extension}" not in outputs_saved
        ]
        if missing_formats:
            raise RuntimeError(f"Required flux-curve plots were not produced: {missing_formats}")
    positive_quicklook = [
        point
        for point in curve.quicklook_points
        if np.isfinite(point.flux) and point.flux > 0.0
    ]
    quicklook_peak = max(positive_quicklook, key=lambda point: point.flux, default=None)
    return StageResult(
        outputs={key: str(path) for key, path in outputs_saved.items()},
        data={
            "status": curve.status,
            "count_band_keV": list(count_band),
            "n_science_points": len(curve.science_points),
            "n_aggregate_points": len(curve.aggregate_points),
            "n_quicklook_points": len(curve.quicklook_points),
            "science_points": [asdict(point) for point in curve.science_points],
            "aggregate_points": [asdict(point) for point in curve.aggregate_points],
            "quicklook_peak_flux": quicklook_peak.flux if quicklook_peak else None,
            "quicklook_peak_time": quicklook_peak.time if quicklook_peak else None,
            "quicklook_peak_significance": (
                quicklook_peak.significance if quicklook_peak else None
            ),
        },
    )


def result_rows(context: Mapping[str, StageResult], files: WXTObservationFiles | None):
    """Return EP flux rows and the underlying spectrum bins, including partial runs."""
    duration = context.get("duration", StageResult()).data
    curve_data = context.get("fluxcurve", StageResult()).data
    flux_points = curve_data.get("science_points") or curve_data.get("aggregate_points") or []
    t0 = (duration or {}).get("t0", {})
    spectrum_bins = [dict(item) for item in context.get("bayesian_block_spectra", StageResult()).data.get("segments", [])]
    for point in flux_points:
        label = point["label"]
        if not label.startswith("bb"):
            product = context.get("pipeline_spectrum" if label == "pipeline" else "ogip_finalize", StageResult())
            prefix = "t100_" if label == "t100" else ""
            if product.outputs.get(f"{prefix}source_pha"):
                spectrum_bins.append({"label": label, "start": point["start"], "stop": point["stop"],
                    "fit_eligible": True, "bin_gate_applied": False, "bin_kind": point.get("kind"),
                    **{key: product.outputs[f"{prefix}{key}"] for key in ("source_pha", "background_pha", "rmf", "arf")}})
    bins_by_label = {item.get("label", f"bb{int(item.get('index', 0)):03d}"): item for item in spectrum_bins}
    for item in spectrum_bins:
        if item.get("source_pha") and item.get("exposure_s") is None:
            item["exposure_s"] = _pha_values(Path(item["source_pha"]))[0]
    fits_by_label = context.get("fit", StageResult()).data.get("fits", {})
    flux_rows = []
    for point in flux_points:
        label = point["label"]
        fit = fits_by_label[label]
        settings = fit.get("xspec_settings") or {}
        flux_rows.append({
            "time_reference": "ep", "t0_utc": t0.get("utc"),
            "t_start": point["start"], "t_stop": point["stop"], "t_center": point["time"],
            "flux": point["flux"], "error_minus": point.get("error_low"), "error_plus": point.get("error_high"),
            "flux_band_keV": [point["energy_min_keV"], point["energy_max_keV"]],
            "flux_frame": "observer", "flux_kind": "unabsorbed", "flux_unit": "erg cm^-2 s^-1",
            "model_key": point.get("model_key"), "status": "spectral_fit",
            "confidence": settings.get("profile_confidence"), "error_kind": settings.get("profile_error_kind"),
            "error_status": (fit.get("flux_unabs") or {}).get("error_status"),
            "shape_status": (fit.get("shape_status") or {}).get("status"),
            "statistics_scope": fit.get("statistics_scope", "single_interval"),
            "cosmic_ray_status": context.get("cosmic_ray_qc", StageResult()).data.get("status", "not_testable"),
            "bin_kind": point.get("kind"), "instrument": "WXT",
            "obsid": files.obsid if files else None, "label": label, "segment": label,
            "detector": files.detector if files else None,
            "is_upper_limit": point["is_upper_limit"], "is_detection": point["is_detection"],
            "significance": point["significance"], "significance_method": point["significance_method"],
            "detection_sigma": point["detection_sigma"], "count_band_keV": curve_data.get("count_band_keV"),
            "exposure_s": bins_by_label.get(label, {}).get("exposure_s"),
        })
    return flux_rows, spectrum_bins
