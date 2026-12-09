"""Compatibility imports for the former OGIP I/O layout."""

from jinwu.io.events import (
    EventWriter as EventWriter,
    write_evt as write_evt,
)
from jinwu.io.fits import (
    _OgipWriter as _OgipWriter,
    _copy_header as _copy_header,
    _restore_column_metadata as _restore_column_metadata,
    _write_series as _write_series,
)
from jinwu.io.lightcurve import (
    LightcurveWriter as LightcurveWriter,
    _lightcurve_bins as _lightcurve_bins,
    write_lc as write_lc,
)
from jinwu.io.product import (
    write_image as write_image,
)
from jinwu.io.spectrum import (
    PhaWriter as PhaWriter,
    write_pha as write_pha,
)
