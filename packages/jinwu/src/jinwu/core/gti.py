"""Compatibility imports for :mod:`jinwu.gti` and :mod:`jinwu.ogip.operations`."""

from jinwu.gti import (
    _HAVE_NUMBA,
    _exposure_per_bins_core,
    adjust_gti_to_frame,
    exposure_per_bins,
    intervals_from_mask,
    merge_gti,
    njit,
    union_gti,
)
from jinwu.ogip.operations import estimate_exposure_from_eventdata
