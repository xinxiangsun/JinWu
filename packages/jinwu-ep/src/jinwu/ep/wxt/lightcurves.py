"""Render WXT net light curves and record their time axes."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from astropy.time import Time

from jinwu.instruments.config import InstrumentConfig
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import StageResult
from jinwu.workflows.products import load_net_lightcurve, plot_net_lightcurve

logger = logging.getLogger(__name__)


def write_lightcurves(
    context: Mapping[str, StageResult], *, config: InstrumentConfig, target_name: str, workspace: Path,
) -> StageResult:
    """Render net WXT light curves on the recorded T0 time axis."""
    alpha = float(context["exposure_arm_qc"].data["alpha"])
    duration = context["duration"].data
    t0 = duration.get("t0") or {}
    t0_met = t0.get("mission_time_s")
    try:
        timezero = float(t0_met)
    except (TypeError, ValueError):
        timezero = math.nan
    if not np.isfinite(timezero):
        raise RuntimeError("Duration stage did not provide a finite T0 mission time for light curves")
    time_axis = dict(duration.get("time_axis") or {})
    time_anchor = None
    utc = t0.get("utc")
    if utc is not None:
        try:
            time_anchor = Time(str(utc), scale="utc")
        except Exception as exc:
            logger.debug("Duration UTC anchor could not be reconstructed: %s", exc)
            time_axis["relative_seconds_only"] = True
            time_axis["warning"] = (
                "Duration UTC anchor could not be reconstructed; "
                "light curves use relative T0 seconds without a UTC label."
            )
    outputs: dict[str, str] = {}
    bands_data: dict[str, Any] = {}
    raw = context["standard_products"].outputs
    for band_name, band in config.extraction.bands.items():
        base = Path(raw[f"{band_name}_net_ecsv"])
        plots = ()
        if config.plotting.enabled:
            plots = plot_net_lightcurve(
                load_net_lightcurve(base), base.with_name(base.stem + "_plot"),
                title=f"{target_name} WXT {band_name} count light curve",
                timezero=timezero,
                timezero_obj=time_anchor,
                formats=config.plotting.formats,
                dpi=config.plotting.dpi,
            )
            if config.plotting.required and len(plots) != len(config.plotting.formats):
                raise RuntimeError(f"Required {band_name} light-curve plots were not produced")
        outputs.update({key: value for key, value in raw.items() if key.startswith(f"{band_name}_")})
        outputs.update({f"{band_name}_plot_{path.suffix.lstrip('.')}": str(path) for path in plots})
        bands_data[band_name] = {
            "energy_range_keV": list(band.energy_range_keV),
            "pi_range": list(context["final_events"].data["pi_ranges"][band_name]),
            "alpha": alpha,
            "net_ecsv": str(base),
            "time_axis": {
                **time_axis,
                "t0_met": timezero,
                "t0_utc": utc,
                "anchor_source": t0.get("source"),
            },
        }
    manifest = write_json(workspace / "lightcurves" / "lightcurves.json", bands_data)
    outputs["manifest"] = str(manifest)
    return StageResult(outputs=outputs, data={"bands": bands_data})
