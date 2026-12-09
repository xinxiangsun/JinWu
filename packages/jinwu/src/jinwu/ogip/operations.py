"""Compatibility imports for event selection and spectrum slicing."""

from jinwu.io.events import _read_column_from_evt as _read_column_from_evt

from .selection import (
    _masked_event_columns as _masked_event_columns,
    _masked_raw_event_columns as _masked_raw_event_columns,
    _new_event_like as _new_event_like,
    estimate_exposure_from_eventdata as estimate_exposure_from_eventdata,
    slice_events as slice_events,
)
from .spectrum import slice_pha as slice_pha

__all__ = ["estimate_exposure_from_eventdata", "slice_events", "slice_pha"]
