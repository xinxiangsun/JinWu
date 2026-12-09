"""Normalize adopted EP spectral fits without refitting or converting flux."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from jinwu.time import Time
from .flux_density import one_kev_flux_density

if TYPE_CHECKING:
    from .prepared import TAResult

__all__ = [
    "collect_event_spectral_evolution", "collect_ta_spectral_evolution", "spectral_evolution_row",
]

_ABSORPTION_FIELDS = ("galactic_nh_1e22", "additional_nh_1e22", "total_effective_nh_1e22")


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _estimate(parameter, settings):
    if not parameter:
        return None
    best = _finite(parameter.get("value"))
    upper = _finite(parameter.get("upper_bound"))
    lower = _finite(parameter.get("lower_bound"))
    if best is None and upper is None and lower is None:
        return None
    lo = _finite(parameter.get("error_lo"))
    hi = _finite(parameter.get("error_hi"))
    source_status = parameter.get("error_status")
    error_reasons = parameter.get("error_reasons") or ()
    if upper is not None:
        status, value = "upper_limit", upper
    elif lower is not None:
        status, value = "lower_limit", lower
    elif parameter.get("frozen"):
        status, value = "fixed", best
    elif source_status == "unconstrained" or "new minimum found" in error_reasons:
        status, value = "unconstrained", best
    elif source_status == "boundary":
        status, value = "boundary_limited", best
    elif source_status not in (None, "ok") or lo is None or hi is None or min(lo, hi) < 0:
        status, value = "error_unavailable", best
    else:
        status, value = "measurement", best
    if value is None:
        return None
    errors_valid = status in {"measurement", "boundary_limited"}
    return {
        "value": value,
        "error_minus": lo if errors_valid and lo is not None and lo >= 0 else None,
        "error_plus": hi if errors_valid and hi is not None and hi >= 0 else None,
        "status": status,
        "source_status": source_status,
        "error_reasons": parameter.get("error_reasons"),
        "xspec_error_status": parameter.get("xspec_error_status"),
        "confidence": settings.get("confidence") if status != "fixed" else None,
        "error_kind": settings.get("error_kind") if status != "fixed" else None,
        "upper_limit": upper is not None,
        "lower_limit": lower is not None,
        "best_fit": best,
    }


def spectral_evolution_row(
    interval: Mapping[str, Any],
    *,
    fit: Mapping[str, Any] | None = None,
    group: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Join an observer-frame interval and its adopted XSPEC fit or flux limit.

    Times must already share the desired clock. The interval supplies linear
    energy flux, band and uncertainty. The optional fit supplies model
    parameters in XSPEC units, with errors given as distances from the best
    fit. Pass the matching per_group payload for a joint fit. Absorption
    columns are in units of 10^22 cm^-2. A second absorber is reported at its
    own redshift. A single fitted observer-frame absorber measures the total
    effective column.
    """
    fit = fit or {}
    group = group or {}
    row = {key: interval.get(key) for key in (
        "instrument", "obsid", "detector", "segment", "t_start", "t_stop", "t_center",
        "t_start_ep", "t_stop_ep", "t_center_ep", "time_reference", "time_unit", "t0_utc", "t0_source",
        "exposure_s", "flux_band_keV", "flux_kind", "flux_frame", "flux_unit",
        "model_key", "redshift", "redshift_status", "target_redshift", "extra_nh_interpretation",
        "statistics_scope", "pileup_status", "cosmic_ray_status", "confidence", "construction", "review_status",
    )}
    row.update(time_frame="observer", time_unit=interval.get("time_unit", "s"),
               source_status=interval.get("status"), model=fit.get("model", interval.get("model")),
               model_key=fit.get("model_key") or row["model_key"],
               provenance=dict(provenance or {}))
    shape = fit.get("shape_status") or interval.get("shape_status")
    row["shape_diagnostic"] = shape if isinstance(shape, Mapping) else None
    row["shape_status"] = shape.get("status") if isinstance(shape, Mapping) else shape
    row["model_family"] = fit.get("model_family")
    row["absorption_mode"] = fit.get("absorption_mode")
    row["effective_statistic"] = fit.get("effective_statistic")
    row["statistics"] = fit.get("statistics")
    row["spectral_group_index"] = group.get("group_index", fit.get("group_index"))
    fit_range = group.get("energy_range") or fit.get("energy_range")
    row["fit_band_keV"] = [fit_range["emin"], fit_range["emax"]] if fit_range else None
    row["flux"] = _estimate(
        {"value": None if interval.get("is_upper_limit") else interval.get("flux"),
         "upper_bound": interval.get("flux") if interval.get("is_upper_limit") else None,
         "error_lo": interval.get("error_minus"), "error_hi": interval.get("error_plus"),
         "error_status": interval.get("error_status")},
        {"confidence": interval.get("confidence"), "error_kind": interval.get("error_kind")},
    )
    row.update(gamma=None, **dict.fromkeys(_ABSORPTION_FIELDS))
    if interval.get("is_upper_limit"):
        row["assumed_limit_shape"] = dict(interval.get("shape") or {})
        for key in ("galactic_nh_1e22", "redshift"):
            if interval.get(key) is not None:
                row["assumed_limit_shape"].setdefault(key, interval[key])
        row["fnu_1keV"] = one_kev_flux_density(interval, fit, group, row["flux"],
                                              assumed_shape=row["assumed_limit_shape"])
        return row

    settings = fit.get("xspec_settings") or {}
    errors = {"confidence": settings.get("profile_confidence"), "error_kind": settings.get("profile_error_kind")}
    row["xspec_settings"] = {key: settings[key] for key in ("abundance", "cross_section", "error_delta_stat")
                             if key in settings}
    params = {key.lower(): value for key, value in (group.get("parameters") or fit.get("parameters") or {}).items()}
    root = {key.lower(): value for key, value in (fit.get("parameters") or {}).items()}
    expression = str(row["model"] or "").lower().replace(" ", "")
    if row["model_family"] == "powerlaw" or (
        row["model_family"] is None and expression.rsplit("*", 1)[-1] == "powerlaw" and "+" not in expression
    ):
        row["gamma"] = _estimate(params.get("powerlaw.phoindex"), errors)
    if "tbabs.nh" in params:
        absorber = params["tbabs.nh"]
        if absorber.get("link"):
            absorber = root.get("tbabs.nh")
        if absorber and absorber.get("frozen"):
            row["galactic_nh_1e22"] = _estimate(absorber, errors)
        elif "ztbabs.nh" not in params:
            row["total_effective_nh_1e22"] = _estimate(absorber, errors)
    if "ztbabs.nh" in params:
        absorber = params["ztbabs.nh"]
        if absorber.get("link"):
            absorber = root.get("ztbabs.nh")
        row["additional_nh_1e22"] = _estimate(absorber, errors)
        redshift = params.get("ztbabs.redshift", {}).get("value")
        if redshift is None:
            redshift = row["redshift"]
        row["additional_nh_redshift"] = _finite(redshift)
    if row["total_effective_nh_1e22"] is not None:
        row["total_effective_nh_redshift"] = 0.0
    row["fnu_1keV"] = one_kev_flux_density(interval, fit, group, row["flux"], gamma=row["gamma"])
    return row


def _interval_key(row):
    return row["obsid"], row.get("detector"), row["segment"]


def _wxt_bin_label(item):
    return item["label"] if item.get("label") else f"bb{int(item['index']):03d}"


def _wxt_group_order(children):
    """Recover the exact order used to prepare spectra in TAPipeline."""
    order = []
    for child in children:
        if child.files is None:
            continue
        eligible = {_wxt_bin_label(item) for item in child.spectrum_bins
                    if item.get("fit_eligible", True) and item.get("source_pha")}
        order.extend(_interval_key(row) for row in child.flux_rows
                     if row["obsid"] == child.files.obsid and row.get("detector") == child.files.detector
                     and row["segment"] in eligible)
    return order


def _adopted_fit(comparison):
    return comparison.get("candidates", {}).get(comparison.get("adopted_key"))


def _mark_shared_absorption(rows):
    by_fit = {}
    for row in rows:
        if row.get("shared_absorption_id"):
            by_fit.setdefault(row["shared_absorption_id"], []).append(row)
    for linked in by_fit.values():
        if len(linked) < 2:
            linked[0].pop("shared_absorption_id")
            continue
        start, stop = min(row["t_start"] for row in linked), max(row["t_stop"] for row in linked)
        support = [{"obsid": row["obsid"], "detector": row["detector"], "segment": row["segment"],
                    "t_start": row["t_start"], "t_stop": row["t_stop"]} for row in linked]
        for key in _ABSORPTION_FIELDS:
            estimate = next((row[key] for row in linked if row[key] is not None), None)
            if estimate is None:
                continue
            linked[0][key] = dict(estimate, shared=True, t_start=start, t_stop=stop, t_center=(start + stop) / 2,
                                  support=support)
            for row in linked[1:]:
                row[key] = None


def collect_ta_spectral_evolution(result: TAResult) -> list[dict[str, Any]]:
    """Read exactly the fits used for the TA common-clock flux rows.

    Joint WXT bounds come from the common TA clock. Shared absorption is
    emitted once per fit, with its contributing intervals. Linkage and
    interval quality are independent: a shared estimate keeps its original
    profile error state, including unavailable errors and hard bounds.
    FXT non-detections
    retain conditional flux limits and no fitted spectrum. Missing fit
    products leave an explicit provenance diagnostic on the flux row.
    """
    wxt = {_interval_key(row): child for child in result.wxt_results for row in child.flux_rows}
    fxt = {(epoch["obsid"], epoch["segment"]): epoch
           for epoch in result.fxt_result.epoch_results} if result.fxt_result else {}
    reports, rows = {}, []
    shared_order = {}
    if any(row["status"] == "joint_WXT_spectral_fit" for row in result.flux_rows):
        shared_order = {key: index for index, key in enumerate(_wxt_group_order(result.wxt_results), start=1)}

    for interval in result.flux_rows:
        fit = group = None
        shared_id = None
        provenance = {}
        if interval["instrument"] == "WXT":
            key, segment = _interval_key(interval), interval["segment"]
            joint = interval["status"] == "joint_WXT_spectral_fit"
            child = wxt.get(key)
            report = (Path(interval["comparison_report"]) if joint else
                      Path(getattr(child, "fit_summary", None) or child.workspace / "fit" / "fit_summary.json")
                      if child is not None else None)
            payload = {}
            if report is not None:
                provenance["report"] = str(report)
                if report not in reports:
                    try:
                        reports[report] = json.loads(report.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        reports[report] = {"read_error": str(exc)}
                payload = reports[report]
                if "read_error" in payload:
                    provenance["fit_error"] = payload["read_error"]
            if joint:
                provenance["selection_reason"] = payload.get("adopted_reason")
                fit = _adopted_fit(payload)
                if fit:
                    index = shared_order.get(key)
                    group = next((item for item in fit.get("per_group") or ()
                                  if item["spectrum_indices"] == [index]), None)
                    if group is None:
                        provenance["fit_error"] = "No matching group in adopted WXT fit"
                        fit = None
                    elif fit.get("shared_absorption_only"):
                        shared_id = str(report)
            else:
                fit = payload.get("fits", {}).get(segment)
                if fit:
                    joint_label = fit.get("joint_fit")
                    comparison = payload.get("model_comparisons", {}).get(joint_label or segment, {})
                    provenance["comparison_report"] = comparison.get("comparison_json")
                    provenance["selection_reason"] = comparison.get("adopted_reason")
                    if joint_label:
                        group = next((item for item in fit.get("per_group") or ()
                                      if item["group_index"] == fit.get("group_index")), None)
                        if group is None:
                            provenance["fit_error"] = "No matching group in adopted WXT fit"
                            fit = None
                        elif fit.get("shared_absorption_only"):
                            fit = _adopted_fit(comparison) or payload.get("fits", {}).get(joint_label)
                            shared_id = str(report) + "#" + joint_label
                    else:
                        fit = _adopted_fit(comparison) or fit
            if child is not None:
                source = next((item for item in child.spectrum_bins if _wxt_bin_label(item) == segment), None)
                if source:
                    provenance["spectra"] = [{key: source.get(key) for key in
                                               ("source_pha", "background_pha", "arf", "rmf")}]
        elif interval["instrument"] == "FXT":
            epoch = fxt.get((interval["obsid"], interval["segment"]), {})
            comparison = epoch.get("comparison", {})
            provenance.update(report=comparison.get("comparison_json"),
                              selection_reason=comparison.get("adopted_reason"),
                              spectra=epoch.get("input_products"), upper_limit_products=epoch.get("upper_limit"))
            fit = _adopted_fit(comparison)
        if fit is not None and fit.get("model_key") != interval["model_key"]:
            provenance["fit_error"] = "Adopted fit model differs from the normalized flux row"
            fit = group = shared_id = None
        if fit is None and not interval.get("is_upper_limit"):
            provenance.setdefault("fit_error", "Adopted spectrum unavailable")
        row = spectral_evolution_row(interval, fit=fit, group=group, provenance=provenance)
        if shared_id and fit is not None:
            row["shared_absorption_id"] = shared_id
        rows.append(row)

    rows.sort(key=lambda row: (row["t_center"], row["instrument"], row["obsid"]))
    _mark_shared_absorption(rows)
    return rows


def collect_event_spectral_evolution(
    event_report: Mapping[str, Any] | str | Path, *, t0_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Collect adopted per-segment spectroscopy from an event_result.json report.

    Fluxes keep their original unabsorbed observer-frame band. Use the supplied
    UTC clock, recorded trigger, or earliest requested interval. Intervals
    where extraction or fitting failed retain fit-state provenance and missing
    estimates.
    """
    from jinwu.time import Time

    report_path = None
    if isinstance(event_report, (str, Path)):
        report_path = Path(event_report)
        event_report = json.loads(report_path.read_text(encoding="utf-8"))
    segments = event_report.get("segments") or {}
    if not segments:
        return []
    t0_source = "user"
    if t0_utc is None:
        t0_utc = event_report.get("trigger_time_utc")
        t0_source = "event_trigger" if t0_utc else "earliest_interval_start"
    if t0_utc is None:
        fallback = Time(min(item["interval_met_s"][0] for item in segments.values()), format="ep").utc
        fallback.precision = 9
        t0_utc = fallback.isot
    anchor = float(Time(t0_utc, scale="utc").ep)
    instrument = event_report["instrument"]
    detector = event_report.get("detector") or (instrument if instrument in {"FXTA", "FXTB"} else None)
    redshift = event_report.get("redshift")
    result = []
    for segment, item in segments.items():
        start, stop = item["interval_met_s"]
        center = (start + stop) / 2
        comparison = item.get("model_comparison") or {}
        fit = _adopted_fit(comparison) or {}
        flux = fit.get("flux_unabs") or {}
        settings = fit.get("xspec_settings") or {}
        review = item.get("adopted_fit_review") or {}
        stellar = fit.get("model_family") in {"apec", "double_apec"}
        spectra = {key: item.get(key) for key in ("source_pha", "background_pha", "fit_source_pha")}
        if event_report.get("paths"):
            spectra.update({key: event_report["paths"].get(key) for key in ("arf", "rmf")})
        interval = {
            "instrument": "FXT" if instrument in {"FXTA", "FXTB"} else instrument,
            "obsid": event_report.get("obsid"), "detector": detector, "segment": segment,
            "t_start": start - anchor, "t_stop": stop - anchor, "t_center": center - anchor,
            "t_start_ep": start, "t_stop_ep": stop, "t_center_ep": center, "t0_utc": t0_utc,
            "t0_source": t0_source, "time_reference": "seconds_since_t0", "exposure_s": item.get("exposure_s"),
            "flux": flux.get("erg_cm2_s"), "error_minus": flux.get("error_lo"), "error_plus": flux.get("error_hi"),
            "error_status": flux.get("error_status"), "flux_band_keV": flux.get("energy_range_keV"),
            "flux_kind": "unabsorbed", "flux_frame": "observer", "flux_unit": "erg cm^-2 s^-1",
            "confidence": settings.get("profile_confidence"), "error_kind": settings.get("profile_error_kind"),
            "model_key": comparison.get("adopted_key"), "status": item.get("fit_status"),
            "review_status": review.get("status"), "statistics_scope": "single_interval",
            "redshift": 0.0 if stellar or redshift is None else redshift, "target_redshift": redshift,
            "redshift_status": ("fixed_stellar_zero" if stellar else
                                "provided" if redshift is not None else "unknown_fixed_zero"),
        }
        row = spectral_evolution_row(
            interval, fit=fit,
            provenance={"report": str(report_path) if report_path else None,
                        "comparison_report": comparison.get("comparison_json"), "spectra": [spectra],
                        "fit_error": item.get("fit_error"), "selection_reason": comparison.get("adopted_reason")},
        )
        if row["additional_nh_1e22"] is not None:
            row["extra_nh_interpretation"] = ("local_stellar_absorption" if stellar else
                                              "at_provided_redshift" if redshift is not None else
                                              "observer_frame_effective")
        result.append(row)
    return sorted(result, key=lambda row: row["t_center"])


def _larry_evolution(report, anchor):
    from .prepared import combine_ta_flux_rows

    summary = json.loads(report.read_text())
    anchor = anchor or summary["t0_utc"]
    lightcurve = report.with_name("flux_curve.csv")
    t100 = summary["t100"]
    base = {
        "instrument": "WXT", "obsid": t100["obsid"], "t0_utc": summary["t0_utc"],
        "time_reference": "seconds_since_t0", "flux_band_keV": summary["observer_band_keV"],
        "flux_frame": "observer", "flux_kind": "unabsorbed",
        "flux_unit": "erg cm^-2 s^-1", "model_key": t100["reference_model"],
        "status": "conditional_on_T100_spectrum", "is_upper_limit": False,
    }
    flux_rows = []
    with lightcurve.open(newline="") as stream:
        for index, fields in enumerate(csv.DictReader(stream)):
            start, stop = float(fields["start_s"]), float(fields["stop_s"])
            value = float(fields["unabsorbed_flux_erg_cm2_s"])
            error = float(fields["approx_counting_error_erg_cm2_s"])
            exposure = float(fields["exposure_s"])
            # Keep the original signed quantities in the Larry table; only
            # positive measurements enter the common log-scale flux panel.
            if not math.isfinite(value) or value <= 0 or exposure <= 0:
                continue
            flux_rows.append(dict(
                base, segment=f"larry-{index:03d}", t_start=start, t_stop=stop,
                t_center=(start + stop) / 2, flux=value, exposure_s=exposure,
                error_minus=error if math.isfinite(error) else None,
                error_plus=error if math.isfinite(error) else None,
                error_kind="approximate_counting_error_with_shared_calibration",
            ))
    rows = []
    for row in combine_ta_flux_rows(flux_rows, trigger_time_utc=anchor):
        item = spectral_evolution_row(row, provenance={
            "lightcurve": str(lightcurve), "calibration": str(report),
        })
        item["flux"]["status"] = "conditional_flux"
        rows.append(item)
    compare_path = report.parent / t100["model_comparison_json"]
    fit = json.loads(compare_path.read_text())["candidates"][t100["reference_model"]]
    anchor_time = Time(anchor, scale="utc")
    start = float((Time(summary["t0_utc"], scale="utc") - anchor_time).to_value("s"))
    stop = float((Time(summary["t100_utc"], scale="utc") - anchor_time).to_value("s"))
    support = dict(base, segment="T100", status="T100_calibration_support",
                   t0_utc=anchor, t_start=start, t_stop=stop, t_center=(start + stop) / 2,
                   statistics_scope="T100", target_redshift=summary.get("absorber_redshift"))
    fitted_flux = fit.get("flux_unabs") or {}
    calibrator = spectral_evolution_row(dict(support, flux=fitted_flux.get("erg_cm2_s")), fit=fit,
                                       provenance={"report": str(compare_path)})
    conversion = calibrator["fnu_1keV"]
    if conversion.get("fnu_uJy") is not None:
        factor = conversion["fnu_uJy"] / fitted_flux["erg_cm2_s"]
        for row in rows:
            flux = row["flux"]
            row["fnu_1keV"] = {
                **conversion, "fnu_uJy": flux["value"] * factor,
                "method": "fixed T100 spectral shape; " + conversion["method"],
                "uncertainty_method": "approximate counting bounds conditional on the shared T100 calibration",
                "fnu_error_minus_uJy": None if flux["error_minus"] is None else flux["error_minus"] * factor,
                "fnu_error_plus_uJy": None if flux["error_plus"] is None else flux["error_plus"] * factor,
            }
    # The T100 row describes the calibration of other light-curve points.
    # It must not appear as a second, overlapping flux measurement.
    calibrator["flux"] = None
    rows.append(calibrator)
    return rows


def _flux_inputs(rows):
    inputs = []
    for row in rows:
        flux = row.get("flux")
        if not flux or flux["status"] == "conditional_flux":
            continue
        inputs.append({
            **row, "flux": flux["value"], "is_upper_limit": flux["upper_limit"],
            "error_minus": flux["error_minus"], "error_plus": flux["error_plus"],
            "error_status": flux["source_status"], "confidence": flux["confidence"],
        })
    return inputs


def check_independent_flux_intervals(path):
    rows = json.loads(path.read_text())
    latest = {}
    for row in sorted(rows, key=lambda row: row["t_start"]):
        key = row["instrument"], row["obsid"]
        if row["t_start"] < latest.get(key, -math.inf) - 1e-6:
            raise ValueError(f"Overlapping flux intervals for {key}; choose disjoint segments for joint fitting")
        latest[key] = row["t_stop"]


def save_transient_evolution(output, target, ta_result, larry_report, event_report):
    from jinwu.plotting.transient import plot_transient_evolution
    from jinwu.utils.provenance import write_json

    directory = output / "evolution"
    rows = collect_ta_spectral_evolution(ta_result) if ta_result else []
    anchor = target.get("trigger_time_utc") or (rows[0]["t0_utc"] if rows else None)
    events = []
    if event_report:
        events = collect_event_spectral_evolution(event_report, t0_utc=anchor)
        if anchor is None and events:
            anchor = events[0]["t0_utc"]
        rows.extend(events)
    if larry_report:
        anchor = anchor or json.loads(Path(larry_report).read_text())["t0_utc"]
        rows.extend(_larry_evolution(larry_report, anchor))
    rows.sort(key=lambda row: (row["t_start"], row["instrument"], row["segment"]))
    result = {"table": str(write_json(directory / "spectral_evolution.json", rows)),
              "t0_utc": anchor, "rows": len(rows)}
    if rows:
        result["plot"] = str(plot_transient_evolution(rows, directory / "spectral_evolution.png",
                                                      title=target["name"]))
        fitted = _flux_inputs(rows)
        if fitted:
            result["fit_flux_rows"] = str(write_json(directory / "fit_flux_rows.json", fitted))
        if event_flux := _flux_inputs(events):
            result["event_flux_rows"] = str(write_json(directory / "event_flux_rows.json", event_flux))
    return result
