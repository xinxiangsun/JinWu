"""Compatibility entry point for the GBM geometry stage of a GW report."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import astropy.units as u

from .models import CoverageResult, SkyMap, scalar_time


def gbm_coverage_for_skymap(
    skymap: SkyMap,
    target_time: Any,
    cache: str | Path,
    *,
    mode: Literal["auto", "observed", "predicted", "none"] = "auto",
    download: bool = True,
    max_nai_angle: float = 60.0,
    max_bgo_angle: float = 90.0,
    order_start: int = 10,
    order_max: int = 13,
    tolerance: float = 1e-3,
    max_interpolation_gap: u.Quantity = 5 * u.s,
    selection=None,
    allow_proxy_dns: bool = False,
) -> CoverageResult:
    """Delegate to the Fermi plugin, keeping missing geometry explicitly unknown."""
    if mode == "none":
        return CoverageResult(
            "GBM", "unknown", None, target_time=scalar_time(target_time), reasons=("disabled",)
        )
    try:
        from jinwu.fermi.gbm.coverage import gbm_coverage_for_skymap as coverage
    except ImportError as exc:
        return CoverageResult(
            "GBM",
            "unknown",
            None,
            target_time=scalar_time(target_time),
            reasons=(f"dependency_missing:{exc}",),
        )
    return coverage(
        skymap,
        target_time,
        cache,
        mode=mode,
        download=download,
        max_nai_angle=max_nai_angle,
        max_bgo_angle=max_bgo_angle,
        order_start=order_start,
        order_max=order_max,
        tolerance=tolerance,
        max_interpolation_gap=max_interpolation_gap,
        selection=selection,
        allow_proxy_dns=allow_proxy_dns,
    )
