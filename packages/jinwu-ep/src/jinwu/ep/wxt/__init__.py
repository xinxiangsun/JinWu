"""Einstein Probe WXT geometry and normal-pointing analysis pipeline."""

from .lags import wxt_spectral_lags
from .archive import WXTAuxiliary, WXTDataUnavailable, fetch_wxt_auxiliary
from .fov import WXTDetector, WXTField, WXTGeometry, plot_wxt_fields, wxt_teldefs
from .plan import fetch_wxt_plan, read_wxt_plan
from .pipeline import (
    BackgroundScalingResult,
    ExposureMeasure,
    TimeResolvedSegment,
    WXTObservationFiles,
    WXTPointingInput,
    WXTPointingPipeline,
    WXTPointingResult,
)

__all__ = [
    "wxt_spectral_lags",
    "WXTAuxiliary", "WXTDataUnavailable", "fetch_wxt_auxiliary",
    "fetch_wxt_plan", "read_wxt_plan",
    "WXTGeometry", "WXTDetector", "WXTField", "wxt_teldefs", "plot_wxt_fields",
    "BackgroundScalingResult",
    "ExposureMeasure",
    "TimeResolvedSegment",
    "WXTObservationFiles",
    "WXTPointingInput",
    "WXTPointingPipeline",
    "WXTPointingResult",
]
