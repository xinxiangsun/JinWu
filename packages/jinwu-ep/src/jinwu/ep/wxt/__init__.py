"""Einstein Probe WXT normal-pointing analysis pipeline."""

from .lags import wxt_spectral_lags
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
    "BackgroundScalingResult",
    "ExposureMeasure",
    "TimeResolvedSegment",
    "WXTObservationFiles",
    "WXTPointingInput",
    "WXTPointingPipeline",
    "WXTPointingResult",
]
