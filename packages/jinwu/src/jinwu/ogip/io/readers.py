"""Compatibility imports for the former OGIP I/O layout."""

from jinwu.io.events import (
    _Event as _Event,
    read_event as read_event,
)
from jinwu.io.fits import (
    _opt_int as _opt_int,
)
from jinwu.io.lightcurve import (
    _Curve as _Curve,
    read_curve as read_curve,
    read_extracted_curve as read_extracted_curve,
)
from jinwu.io.spectrum import (
    _Pha as _Pha,
    read_spectrum as read_spectrum,
)
