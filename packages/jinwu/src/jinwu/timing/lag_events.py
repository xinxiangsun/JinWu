"""Common OGIP event and channel checks for instrument lag measurements."""

import numpy as np
from astropy import units as u
from jinwu.ogip.channels import channel_mask_for_band
from jinwu.ogip.rebin import _event_gti

from .lags import _bands_keV, _time_grid


def event_windows(time_edges):
    """Return uniform, half-open source bins in seconds relative to T0."""
    edges, _ = _time_grid(time_edges)
    return np.column_stack([edges[:-1], edges[1:]])


def resolve_bands(ebounds, bands):
    """Resolve disjoint energy bands into inclusive channel ranges and actual keV edges."""
    selected = []
    actual = []
    for limits in _bands_keV(bands):
        use = channel_mask_for_band(ebounds, limits, rule="contained")
        rows = ebounds.data[use]
        selected.append((int(rows["CHANNEL"][0]), int(rows["CHANNEL"][-1])))
        actual.append((float(rows["E_MIN"][0]), float(rows["E_MAX"][-1])))
    return np.asarray(selected), u.Quantity(actual, u.keV)


def count_windows(events, field, channels, windows_s, t0_met_s):
    """Count native channels in half-open time windows wholly inside one GTI each.

    Use the event and GTI offsets recorded by read_evt. The window endpoints
    are seconds relative to T0, never relative to the first detected photon.
    """
    if str(events.header.get("TIMEUNIT", "")).lower() != "s":
        raise ValueError("Expected event times in seconds")
    if not np.isfinite([t0_met_s, events.timezero]).all():
        raise ValueError("Expected finite trigger and event time origins")
    start, stop = _event_gti(events, events.timezero)
    absolute = np.asarray(windows_s, dtype=float) + t0_met_s
    if (absolute.ndim != 2 or not len(absolute) or absolute.shape[1] != 2
            or not np.isfinite(absolute).all() or np.any(absolute[:, 0] >= absolute[:, 1])):
        raise ValueError("The time grid is unresolved at the precision of the event clock")
    index = np.searchsorted(start, absolute[:, 0], side="right") - 1
    if np.any(index < 0) or np.any(absolute[:, 1] > stop[index]):
        raise ValueError("A requested time window has incomplete GTI coverage, choose a continuous interval")
    if field not in events.raw_columns:
        raise ValueError(f"Missing event channel column {field}")
    time = events.absolute_time
    native = events.raw_columns[field]
    if (not np.isfinite(time).all() or np.any(np.diff(time) < 0)
            or native.shape != time.shape or native.dtype.kind not in "iu"):
        raise ValueError("Expected sorted, finite event times and integer channels")
    lo, hi = np.searchsorted(time, [absolute[:, 0].min(), absolute[:, 1].max()])
    time, native = time[lo:hi], native[lo:hi]
    counts = []
    for first, last in channels:
        selected = time[(native >= first) & (native <= last)]
        counts.append(np.diff(np.searchsorted(selected, absolute), axis=1)[:, 0])
    return np.asarray(counts)
