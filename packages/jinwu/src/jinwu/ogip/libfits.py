"""Compatibility imports for the former OGIP I/O layout."""

from jinwu.io.events import (
    _decode_evt as _decode_evt,
)
from jinwu.io.fits import (
    OgipKind as OgipKind,
    _build_meta as _build_meta,
    _collect_headers_dump as _collect_headers_dump,
    _column_keyword as _column_keyword,
    _column_unit_scale as _column_unit_scale,
    _combine_mjdref as _combine_mjdref,
    _first_non_empty as _first_non_empty,
    _guess_ogip_kind as _guess_ogip_kind,
    _matrix_area_scale as _matrix_area_scale,
    _mission_timezero_object as _mission_timezero_object,
    _reject_existing_file as _reject_existing_file,
    _response_matrices as _response_matrices,
)
from jinwu.io.lightcurve import (
    _decode_lc as _decode_lc,
    _extract_gti as _extract_gti,
    _load_regions as _load_regions,
)
from jinwu.io.spectrum import (
    _normalize_grouping_to_flags as _normalize_grouping_to_flags,
    _write_pha as _write_pha,
    _write_pha_fits as _write_pha_fits,
)
