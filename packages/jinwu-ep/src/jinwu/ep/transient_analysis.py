"""Source-level prototype using the WXT and FXT observation pipelines."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

from jinwu.core.products import write_json
from jinwu.core.time import Time

from .observation import _lightcurve_options, _path, _run_observation

__all__ = ["analyze_transient"]


def analyze_transient(
    config: Mapping[str, Any] | str | Path,
    *,
    output: str | Path | None = None,
    resume: bool = False,
    submit_missing: bool = False,
    wait: bool = True,
    ssh_password: bool = False,
) -> dict[str, Any]:
    """Run the EP source workflow from a Python mapping or a TOML file.

    Supply `target` (name, ICRS coordinates, optional UTC T0 and redshift),
    `observation` (WXT and/or FXT IDs plus archives or eptools jobs), and
    optional `fit` and `lightcurve` policies. `transient.fxt` can select
    validated region-event re-extraction. `wxt_events` accepts a prepared
    source/background event pair with explicit intervals.

    Mappings resolve paths from the current directory. TOML paths are
    relative to the configuration file. The result includes a common-clock
    evolution table and a PNG in addition to instrument products.
    """
    if isinstance(config, Mapping):
        base = Path.cwd()
        config = dict(config)
    else:
        path = Path(config).expanduser().resolve()
        base = path.parent
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    target = dict(config["target"])
    if output is None:
        if "output" not in target:
            raise ValueError("Provide output or target.output")
        output = _path(target["output"], base)
    else:
        output = Path(output).expanduser().resolve()
    config["observation"] = dict(config.get("observation", {}))
    transient = dict(config.get("transient", {}))
    if transient.keys() - {"fxt", "joint_flux_fit"}:
        raise ValueError("transient accepts only fxt and joint_flux_fit")
    fxt = transient.get("fxt", {})
    allowed_fxt = {"segment_seconds", "segment_window_s", "response_compatible",
                   "intervals", "pileup_reviewed", "nondetection_obsids",
                   "event_files", "source_regions", "background_regions"}
    if fxt.keys() - allowed_fxt:
        raise ValueError("transient.fxt sets timing, regions, and response review; use observation for selection")
    if config.get("wxt_events") and (config.get("wxt") or config["observation"].get("wxt_obsids")):
        raise ValueError("Select WXT region events or observation discovery for this analysis")
    config["transient"] = transient
    curve = _lightcurve_options(config)
    if transient.get("joint_flux_fit") and curve.get("observable") != "flux":
        raise ValueError("transient.joint_flux_fit requires a flux lightcurve model")
    return _run_observation(
        config, target, base, output, curve, submit_missing=submit_missing,
        wait=wait, ssh_password=ssh_password, resume=resume,
    )


def _larry_evolution(report, anchor):
    from .evolution import spectral_evolution_row
    from .ta import combine_ta_flux_rows

    summary = json.loads(report.read_text())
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
    rows.append(spectral_evolution_row(support, fit=fit, provenance={"report": str(compare_path)}))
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


def _check_independent_flux_intervals(path):
    rows = json.loads(path.read_text())
    latest = {}
    for row in sorted(rows, key=lambda row: row["t_start"]):
        key = row["instrument"], row["obsid"]
        if row["t_start"] < latest.get(key, -math.inf) - 1e-6:
            raise ValueError(f"Overlapping flux intervals for {key}; choose disjoint segments for joint fitting")
        latest[key] = row["t_stop"]


def _save_transient_evolution(output, target, ta_result, larry_report, event_report):
    from jinwu.core.transient import plot_transient_evolution
    from .evolution import collect_event_spectral_evolution, collect_ta_spectral_evolution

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
