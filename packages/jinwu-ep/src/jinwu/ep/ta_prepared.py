"""Compatibility exports for the former prepared TA module."""

from .epta.prepared import (
    PreparedTA as PreparedTA,
    TA_FLUX_BAND_KEV as TA_FLUX_BAND_KEV,
    TAInput as TAInput,
    TAResult as TAResult,
    combine_ta_flux_rows as combine_ta_flux_rows,
    save_ta_flux_curve as save_ta_flux_curve,
)
