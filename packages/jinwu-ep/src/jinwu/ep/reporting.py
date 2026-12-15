"""Collect EP products for the file-independent jinwu.reporting renderers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from jinwu.reporting import (
    render_observation_summary,
    render_ta_report,
    render_wechat_fit_messages,
)
from jinwu.reporting.ep import _wxt_spectrum
from jinwu.reporting.xspec import _fit_point
from jinwu.time import Time

__all__ = ["load_ta_report", "render_observation_summary", "render_ta_report", "render_wechat_fit_messages"]


def _fit_fields(fit):
    """Keep only fields needed to change text format or flux convention offline."""
    fit = _fit_point(fit)
    return {
        key: fit[key]
        for key in (
            "bxa",
            "model_key",
            "model_family",
            "model",
            "absorption_mode",
            "parameters",
            "flux_unabs",
            "flux_abs",
            "xspec_settings",
            "shape_status",
            "fit_convergence_warnings",
            "cflux_extrapolated_spectra",
            "effective_statistic_verified",
            "warnings",
        )
        if key in fit
    }


def _adopted(comparison):
    key = comparison.get("adopted_key")
    fit = (comparison.get("candidates") or {}).get(key)
    return _fit_fields(fit) if fit else None


def _field(obj, name):
    """Access either a live TA dataclass or its JSON representation without copying the fit tree."""
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _prepared_briefing(result, inputs, base=Path(".")):
    spectra = []
    children = _field(result, "wxt_results") or ()
    trigger = _field(inputs, "trigger_time_utc")
    for child in children:
        path = _field(child, "fit_summary")
        payload = json.loads((base / path).read_text(encoding="utf-8")) if path else {}
        row = _wxt_spectrum(
            dict(
                payload,
                duration=_field(child, "duration"),
                status=_field(child, "status"),
                obsid=_field(_field(child, "files"), "obsid"),
            )
        )
        if row.get("fit"):
            row["fit"] = _fit_fields(row["fit"])
        spectra.append(row)
    fxt = _field(result, "fxt_result")
    epochs = {(e["obsid"], e["segment"]): e for e in _field(fxt, "epoch_results") or ()}
    intervals = _field(result, "flux_rows") or ()
    for interval in intervals:
        if interval["instrument"] != "FXT":
            continue
        epoch = epochs.get((interval["obsid"], interval["segment"]), {})
        row = {
            key: interval.get(key)
            for key in (
                "instrument",
                "obsid",
                "segment",
                "t_start",
                "t_stop",
                "t0_utc",
                "is_upper_limit",
                "shape",
                "flux",
                "flux_band_keV",
                "flux_kind",
                "confidence",
                "construction",
            )
        }
        row["since_trigger"] = bool(trigger)
        if not row["is_upper_limit"]:
            row["fit"] = _adopted(epoch.get("comparison") or {})
        spectra.append(row)
    return {
        "name": _field(inputs, "target_id"),
        "trigger_time_utc": trigger,
        "redshift": _field(inputs, "redshift"),
        "spectra": spectra,
        "pileup_pending": any(row.get("pileup_status") == "deferred" for row in intervals),
        "cosmic_ray_pending": any(
            (_field(child, "cosmic_ray_qc") or {}).get("requires_review") for child in children
        ),
    }


def _source_briefing(report, data, larry_report, events):
    spectra = [dict(row) for row in data.get("spectra", ())]
    trigger = report["target"].get("trigger_time_utc")
    for row in spectra:
        # An inferred WXT T0 may have been used as the FXT display clock.
        row["since_trigger"] = bool(trigger)
    if larry_report:
        path = Path(larry_report)
        products = json.loads(path.read_text(encoding="utf-8"))
        t100 = products["t100"]
        if t100.get("model_comparison_json"):
            comparison = json.loads((path.parent / t100["model_comparison_json"]).read_text(encoding="utf-8"))
            fit = _adopted(comparison)
        else:
            fit = _fit_fields(json.loads((path.parent / t100["fit_json"]).read_text(encoding="utf-8")))
        start = Time(products["t0_utc"], scale="utc")
        end = Time(products["t100_utc"], scale="utc")
        spectra.append(
            {
                "instrument": "WXT",
                "obsid": t100["obsid"],
                "segment": "T100",
                "start_utc": start.utc.isot,
                "duration_s": float((end - start).to_value("s")),
                "fit": fit,
                "reference_model": t100.get("reference_model"),
            }
        )
    if events:
        zero = events.get("trigger_met_s")
        for key, segment in sorted(events["segments"].items(), key=lambda pair: pair[1]["interval_met_s"][0]):
            row = {
                "instrument": "WXT",
                "obsid": events.get("obsid"),
                "segment": key,
                "status": segment["fit_status"],
                "fit": _adopted(segment.get("model_comparison") or {}),
            }
            if zero is not None:
                start, stop = segment["interval_met_s"]
                row.update(
                    t_start=start - zero,
                    t_stop=stop - zero,
                    t0_utc=events.get("trigger_time_utc"),
                    since_trigger=bool(trigger),
                )
            if key.lower() in {"t100", "t90"}:
                row["segment"] = key.upper()
                if key.lower() == "t100":
                    start, stop = segment["interval_met_s"]
                    row.update(start_utc=Time(start, format="ep").utc.isot, duration_s=stop - start)
            spectra.append(row)
    return dict(data, trigger_time_utc=trigger, spectra=spectra)


def _save_briefing(report, output, optical, active_counterpart):
    """Refresh the current revision, including optical-only updates, without modifying its parent."""
    report["briefing"] = dict(
        report.get("briefing") or {},
        optical=[item.to_record() for item in optical],
        active_counterpart=active_counterpart,
    )
    report["summary_zh"] = render_ta_report(report)
    path = Path(output) / "summary_zh.txt"
    path.write_text(report["summary_zh"] + "\n", encoding="utf-8")
    report["products"] = dict(report.get("products") or {}, summary_zh=str(path))


def load_ta_report(path: str | Path) -> dict:
    """Read an observation_result.json or ta_result.json for render_ta_report.

    Current files already contain a briefing. For trusted older reports, read
    their referenced local fit products and any original optical measurements
    from flux_density.ecsv. Missing referenced files raise FileNotFoundError.
    No report is overwritten, no fit or network service is started.
    """
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    if "result" in report and "input" in report:
        result = report["result"]
        if "briefing" not in result:
            result["briefing"] = _prepared_briefing(result, report["input"], base)
    elif "target" in report and "products" in report:
        result = report
        if "briefing" not in result:
            products = report["products"]
            data = {}
            if products.get("ta"):
                prepared = json.loads((base / products["ta"]).read_text(encoding="utf-8"))
                data = prepared["result"].get("briefing") or _prepared_briefing(
                    prepared["result"],
                    prepared["input"],
                    (base / products["ta"]).parent,
                )
            larry = base / products["wxt"] if products.get("wxt") else None
            events = (
                json.loads((base / products["wxt_events"]).read_text(encoding="utf-8"))
                if products.get("wxt_events")
                else None
            )
            data = _source_briefing(report, data, larry, events)
            if table := (report.get("flux_density") or {}).get("table"):
                from astropy.table import Table

                rows = Table.read(base / table)
                data["active_counterpart"] = rows.meta.get("active_counterpart_id")
                data["optical"] = [
                    item["measurement"]
                    for value in rows["provenance"]
                    if (item := json.loads(value)).get("measurement")
                ]
            result["briefing"] = data
    else:
        raise ValueError("Expected a TA observation_result.json or ta_result.json")
    result["summary_zh"] = render_ta_report(result)
    return report
