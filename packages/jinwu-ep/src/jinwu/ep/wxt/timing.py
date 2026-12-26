"""WXT duration measurements and mission-clock cross-checks."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta

from jinwu.instruments.config import InstrumentConfig
from jinwu.time import mission_time_format, time_from_mission_seconds
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import StageResult

from .observation import WXTPointingInput

logger = logging.getLogger(__name__)


def _event_mjdref(path: Path) -> tuple[float, str] | None:
    with fits.open(path, memmap=False) as hdul:
        headers = [hdu.header for hdu in hdul]
        for header in headers:
            if "MJDREF" in header:
                mjdref = float(header["MJDREF"])
                return mjdref, str(header.get("TIMESYS", "TT")).lower()
            if "MJDREFI" in header or "MJDREFF" in header:
                mjdref = float(header.get("MJDREFI", 0.0)) + float(header.get("MJDREFF", 0.0))
                return mjdref, str(header.get("TIMESYS", "TT")).lower()
    return None


def _pipeline_t0(
    event: Path,
    trigger_time_utc: str | None,
    t100_start: float,
    mission: str | None,
) -> dict[str, Any]:
    """Return the single T0 definition used by duration outputs and plots."""
    if trigger_time_utc is not None:
        reference = _event_mjdref(event)
        trigger = Time(trigger_time_utc, scale="utc")
        mission_time = None
        if reference is not None:
            mjdref, scale = reference
            mission_time = float((trigger - Time(mjdref, format="mjd", scale=scale)).to_value("s"))
        return {
            "source": "external_trigger",
            "mission_time_s": mission_time,
            "utc": trigger.utc.isot,
        }
    anchor = time_from_mission_seconds(mission, t100_start)
    return {
        "source": "t100_start",
        "mission_time_s": float(t100_start),
        "utc": anchor.utc.isot if anchor is not None else None,
    }


def _time_reference_provenance(
    event: Path, anchor: Time | None, mission_time_s: float | None
) -> dict[str, Any]:
    """Record, but do not replace, the FITS clock consistency check."""
    reference = _event_mjdref(event)
    if reference is None:
        return {"available": False, "matches_mission_clock": None}
    mjdref, scale = reference
    result: dict[str, Any] = {
        "available": True,
        "mjdref": mjdref,
        "timesys": scale.upper(),
    }
    if anchor is None or mission_time_s is None or not np.isfinite(mission_time_s):
        result["matches_mission_clock"] = None
        return result
    from_fits = Time(mjdref, format="mjd", scale=scale) + TimeDelta(
        float(mission_time_s), format="sec"
    )
    delta_s = float((anchor - from_fits).to_value("sec"))
    result.update(
        {
            "utc_from_fits": from_fits.utc.isot,
            "mission_clock_delta_s": delta_s,
            "matches_mission_clock": abs(delta_s) <= 1e-3,
        }
    )
    return result


def measure_duration(
    context: Mapping[str, StageResult], *, config: InstrumentConfig,
    inputs: WXTPointingInput, workspace: Path,
) -> StageResult:
    """Estimate Txx from the final event pair and record the mission clock and diagnostics."""
    from jinwu.timing.timescale import txx

    source = Path(context["final_events"].outputs["source_event"])
    background = Path(context["final_events"].outputs["background_event"])
    alpha = float(context["exposure_arm_qc"].data["alpha"])
    cfg = config.duration
    duration = txx(
        source,
        background=background,
        alpha=alpha,
        p0=cfg.p0,
        block_snr_threshold=cfg.block_snr_threshold,
        cumulative_mode=cfg.cumulative_mode,
        evt_binsize=cfg.event_binsize_s,
        nmc=cfg.nmc,
        seed=cfg.seed,
    )
    start = float(duration.get("t90_tstart", math.nan))
    stop = float(duration.get("t90_tstop", math.nan))
    if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
        raise RuntimeError("Txx did not produce a finite positive T90 interval")
    duration.setdefault("negative_net_policy", "signed")
    duration["evt_binsize"] = cfg.event_binsize_s
    duration["diagnostic_min_t100_bins"] = cfg.diagnostic_min_t100_bins
    duration["focus_t100"] = cfg.focus_t100
    duration["diagnostic_context_fraction"] = cfg.diagnostic_context_fraction
    duration["t0"] = _pipeline_t0(
        source,
        inputs.trigger_time_utc,
        float(duration["t100_tstart"]),
        config.mission,
    )
    time_anchor = None
    time_warning = None
    if inputs.trigger_time_utc is not None:
        time_anchor = Time(inputs.trigger_time_utc, scale="utc")
    else:
        time_anchor = time_from_mission_seconds(
            config.mission, duration["t0"]["mission_time_s"]
        )
        if time_anchor is None:
            time_warning = (
                f"No registered MET-to-UTC conversion for mission "
                f"{config.mission!r}; duration plots use relative seconds."
            )
    duration["time_axis"] = {
        "anchor_source": duration["t0"]["source"],
        "mission": config.mission,
        "time_format": mission_time_format(config.mission),
        "utc": duration["t0"]["utc"],
        "relative_seconds_only": time_anchor is None,
        "warning": time_warning,
        "fits_time_reference": _time_reference_provenance(
            source, time_anchor, duration["t0"]["mission_time_s"]
        ),
    }
    path = write_json(workspace / "duration" / "duration.json", duration)
    outputs = {"duration": str(path)}
    if config.plotting.enabled:
        from jinwu.plotting.plot import plot_event_txx

        plot_base = workspace / "duration" / f"{inputs.target_name}_wxt_txx"
        t0_seconds = duration["t0"].get("mission_time_s")
        plot_timezero = time_anchor if time_anchor is not None else t0_seconds
        for extension in config.plotting.formats:
            plot_path = plot_base.with_suffix(f".{extension}")
            figure, _ = plot_event_txx(
                source,
                duration,
                background=background,
                alpha=alpha,
                srcname=inputs.target_name,
                title=f"{inputs.target_name} WXT duration",
                out=plot_path,
                timezero=plot_timezero,
                min_t100_bins=cfg.diagnostic_min_t100_bins,
                focus_t100=cfg.focus_t100,
                t100_context_fraction=cfg.diagnostic_context_fraction,
            )
            try:
                import matplotlib.pyplot as plt

                plt.close(figure)
            except Exception as exc:
                logger.debug("Failed to close duration plot figure: %s", exc)
            outputs[f"plot_{extension}"] = str(plot_path)
        if config.plotting.required:
            missing = [value for key, value in outputs.items() if key.startswith("plot_") and not Path(value).is_file()]
            if missing:
                raise RuntimeError(f"Required duration plots were not produced: {missing}")
    return StageResult(outputs=outputs, data=json.loads(path.read_text()))
