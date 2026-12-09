"""Compatibility exports for the former EP transient-analysis module."""

from .epta.pipeline import (
    TA_FLUX_BAND_KEV as TA_FLUX_BAND_KEV,
    TAInput as TAInput,
    TAPipeline as TAPipeline,
    TAResult as TAResult,
    TApipeline as TApipeline,
    WXTEventInput as WXTEventInput,
    combine_ta_flux_rows as combine_ta_flux_rows,
    save_ta_flux_curve as save_ta_flux_curve,
)
