"""Public Python selections and HEASoft XSELECT entry points."""

from __future__ import annotations

from pathlib import Path

from .libxselect import (
    XSelectExecutionError as XSelectExecutionError,
    XSelectOutputPaths as XSelectOutputPaths,
    XSelectProductKind as XSelectProductKind,
    XSelectRole as XSelectRole,
    XSelectRunResult as XSelectRunResult,
    build_effective_ds9_region as build_effective_ds9_region,
    build_xselect_output_paths as build_xselect_output_paths,
    extract_products_with_xselect as extract_products_with_xselect,
    extract_spectrum_with_xselect as extract_spectrum_with_xselect,
)
from jinwu.ogip.events import (
    EventData as EventData,
    XSelectSession as XSelectSession,
    write_curve as write_curve,
    write_image as write_image,
    select_events as select_events,
    filter_time as filter_time,
    filter_energy as filter_energy,
    merge_gti as merge_gti,
    trim_events_to_gti as trim_events_to_gti,
    clear_region as clear_region,
    clear_time as clear_time,
    clear_energy as clear_energy,
    clear_all as clear_all,
    filter_region as filter_region,
    extract_spectrum as extract_spectrum,
    extract_lightcurve as extract_lightcurve,
    extract_curve as extract_curve,
    extract_image as extract_image,
    accumulate_spectrum_from_events as accumulate_spectrum_from_events,
)
from jinwu.io import read_evt as read_evt
from jinwu.io.events import _read_column_from_evt as _read_column_from_evt
from jinwu.ogip.lightcurve import LightcurveData as LightcurveData
from jinwu.ogip.selection import (
    _masked_event_columns as _masked_event_columns,
    _new_event_like as _new_event_like,
    estimate_exposure_from_eventdata as estimate_exposure_from_eventdata,
)
from jinwu.ogip.spectrum import PhaData
from jinwu.ftools import region as regionmod
from jinwu.ftools import xselect_mdb

__all__ = [
    'XSelectExecutionError',
    'XSelectOutputPaths',
    'XSelectProductKind',
    'XSelectRole',
    'XSelectRunResult',
    'build_xselect_output_paths',
    'build_effective_ds9_region',
    'extract_products_with_xselect',
    'extract_spectrum_with_xselect',
    'select_events',
    'accumulate_spectrum_from_events',
    'write_pha',
    'XSelectSession',
]


def write_pha(pha: PhaData, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """写出 PHA，统一委托到 core.io.PhaWriter。"""
    from jinwu.io import write_pha as _io_write_pha

    return _io_write_pha(pha, outpath, overwrite=overwrite)
