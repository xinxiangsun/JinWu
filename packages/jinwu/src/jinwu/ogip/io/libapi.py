"""Compatibility imports for the former OGIP I/O layout."""

from jinwu.io.api import (
    LightcurveReader as LightcurveReader,
    OgipData as OgipData,
    OgipEventReader as OgipEventReader,
    OgipLightcurveReader as OgipLightcurveReader,
    OgipPhaReader as OgipPhaReader,
    OgipWritableData as OgipWritableData,
    read_evt as read_evt,
    read_lc as read_lc,
    read_pha as read_pha,
    readfits as readfits,
    writefits as writefits,
)
from jinwu.io.events import (
    EventWriter as EventWriter,
    read_event as read_event,
    write_evt as write_evt,
)
from jinwu.io.fits import (
    OgipKind as OgipKind,
    _OgipReader as _OgipReader,
    _OgipWriter as _OgipWriter,
    _Product as _Product,
    _build_meta as _build_meta,
    _collect_headers_dump as _collect_headers_dump,
    _column_keyword as _column_keyword,
    _column_unit_scale as _column_unit_scale,
    _combine_mjdref as _combine_mjdref,
    _guess_ogip_kind as _guess_ogip_kind,
    _matrix_area_scale as _matrix_area_scale,
    _opt_int as _opt_int,
    _reject_existing_file as _reject_existing_file,
    _response_matrices as _response_matrices,
    guess_ogip_kind as guess_ogip_kind,
)
from jinwu.io.lightcurve import (
    LightcurveWriter as LightcurveWriter,
    read_curve as read_curve,
    write_lc as write_lc,
)
from jinwu.io.product import (
    write_image as write_image,
)
from jinwu.io.response import (
    ArfReader as ArfReader,
    ArfWriter as ArfWriter,
    OgipArfReader as OgipArfReader,
    OgipRmfReader as OgipRmfReader,
    RmfReader as RmfReader,
    RmfWriter as RmfWriter,
    RspReader as RspReader,
    _Response as _Response,
    _copy_rsp_header as _copy_rsp_header,
    _read_response_matrix as _read_response_matrix,
    _read_single_response as _read_single_response,
    _rsp_matrix_hdu as _rsp_matrix_hdu,
    _write_rsp_fits as _write_rsp_fits,
    band_from_arf_bins as band_from_arf_bins,
    read_arf as read_arf,
    read_rmf as read_rmf,
    read_rsp as read_rsp,
    read_rsp2 as read_rsp2,
    write_arf as write_arf,
    write_rmf as write_rmf,
    write_rsp as write_rsp,
    write_rsp2 as write_rsp2,
)
from jinwu.io.spectrum import (
    PhaWriter as PhaWriter,
    _write_pha_fits as _write_pha_fits,
    channel_mask_from_ebounds as channel_mask_from_ebounds,
    read_spectrum as read_spectrum,
    write_pha as write_pha,
)

from jinwu.ogip.base import ChannelBand as ChannelBand, EnergyBand as EnergyBand
from jinwu.ogip.events import EventData as EventData
from jinwu.ogip.lightcurve import LightcurveData as LightcurveData
from jinwu.ogip.response import ArfData as ArfData, RmfData as RmfData, RspData as RspData, Rsp2Data as Rsp2Data
from jinwu.ogip.spectrum import PhaData as PhaData
from jinwu.ogip.validation import OgipFitsBase as OgipFitsBase, ValidationReport as ValidationReport
