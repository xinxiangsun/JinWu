"""Fermi MET and GTI checks for GBM source, background and response products."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from astropy.io import fits
import numpy as np

from jinwu.time import Time

from ..detectors import _normalise_detector
from . import ogip, response_selection
from .intervals import _intersect_intervals, _interval_duration, _merge_intervals, _validate_intervals

TimeIntervals = tuple[tuple[float, float], ...]

# Absolute Fermi MET for science data is large, whereas the burst-relative
# convention uses compact offsets from the explicit TRIGTIME.
_ABSOLUTE_MET_MIN = 1e6
_CLOCK_TOLERANCE_S = 1e-6


def _check_clock(header: fits.Header) -> None:
    """Check FITS clock metadata while allowing its omission in exported PHA."""
    unit = str(header.get("TIMEUNIT", "")).strip().lower()
    scale = str(header.get("TIMESYS", "")).strip().upper()
    if unit not in {"", "s", "sec", "second", "seconds"} or scale not in {"", "TT"}:
        raise ValueError("GBM spectrum/response times must use the Fermi MET clock in seconds")
    if float(header.get("TIMEZERO", 0)) != 0:
        raise ValueError("GBM spectrum/response has an unsupported nonzero TIMEZERO")
    if "MJDREF" in header or "MJDREFI" in header or "MJDREFF" in header:
        ref = float(header["MJDREF"]) if "MJDREF" in header else (
            float(header.get("MJDREFI", 0)) + float(header.get("MJDREFF", 0))
        )
        if not math.isclose(ref, Time(0.0, format="fermi").tt.mjd, abs_tol=1e-10, rel_tol=0):
            raise ValueError("GBM spectrum/response MJDREF disagrees with the Fermi MET epoch")


def _met_intervals(header: fits.Header, intervals: Sequence[tuple[float, float]]) -> TimeIntervals:
    """Normalize an absolute or explicitly trigger-relative Fermi time axis."""
    pairs = _validate_intervals(intervals)
    if pairs and all(start >= _ABSOLUTE_MET_MIN for start, _ in pairs):
        return tuple(pairs)
    trigger = float(header.get("TRIGTIME", 0))
    if not math.isfinite(trigger) or trigger < _ABSOLUTE_MET_MIN or any(
        abs(start) >= _ABSOLUTE_MET_MIN or abs(stop) >= _ABSOLUTE_MET_MIN for start, stop in pairs
    ):
        raise ValueError("Cannot establish absolute Fermi MET for the spectrum/response")
    return tuple((start + trigger, stop + trigger) for start, stop in pairs)


def _bounds(header: fits.Header) -> TimeIntervals:
    start, stop = header.get("TSTART"), header.get("TSTOP")
    if start is None or stop is None or str(start).strip() == "" or str(stop).strip() == "":
        return ()
    return _met_intervals(header, ((float(start), float(stop)),))


def _fits_identity(header: fits.Header, detector: str) -> None:
    """Validate any FITS identities against the selected GBM bundle."""
    telescope = str(header.get("TELESCOP", "")).strip().upper()
    instrument = str(header.get("INSTRUME", "")).strip().upper()
    declared = str(header.get("DETNAM", "")).strip()
    if telescope not in {"", "FERMI", "GLAST"} or instrument not in {"", "GBM"}:
        raise ValueError("FITS telescope/instrument does not identify Fermi/GBM")
    if declared and _normalise_detector(declared)[0] != detector:
        raise ValueError(f"FITS detector {declared!r} does not match {detector}")


def _spectrum_intervals(path: Path, detector: str, *, background: bool) -> tuple[TimeIntervals, str]:
    with fits.open(path, memmap=False) as hdus:
        required = {"CHANNEL", "COUNTS"} | ({"STAT_ERR"} if background else set())
        table = ogip._find_ogip_table(
            hdus, required_columns=required, preferred_names=("SPECTRUM", "PHA", "BACKGROUND", "BAK"),
        )
        header = hdus[0].header.copy()
        _check_clock(header)
        _check_clock(table.header)
        header.update(table.header)
        _fits_identity(header, detector)
        counts = np.asarray(table.data["COUNTS"], dtype=float)
        kind = str(header.get("HDUCLAS4", "")).replace(":", "").upper()
        if kind == "TYPEII" or counts.ndim != 1 or not counts.size:
            raise ValueError("Prepared spectra require a single nonempty Type-I count spectrum")
        for key in ("BACKSCAL", "AREASCAL"):
            scale = np.asarray(table.data[key] if key in table.columns.names else header.get(key, 1))
            if not np.all(scale == 1):
                raise ValueError(f"GBM integrated count spectra require unity {key}")
        poisson = header.get("POISSERR")
        if background:
            if poisson is True:
                raise ValueError("GBM profile fitting requires Gaussian background STAT_ERR")
        elif poisson is False or (poisson is None and "STAT_ERR" in table.columns.names):
            raise ValueError("GBM profile fitting requires Poisson source COUNTS")
        if not background and np.any(counts != np.rint(counts)):
            raise ValueError("GBM source COUNTS must be integer-valued")
        if "GTI" in hdus:
            gti = hdus["GTI"]
            if len(gti.data) == 0:
                raise ValueError("Spectrum GTI is empty")
            _check_clock(gti.header)
            header.update(gti.header)
            for column in ("START", "STOP"):
                unit = gti.columns[column].unit
                if unit and str(unit).strip().lower() not in {"s", "sec", "second", "seconds"}:
                    raise ValueError("GBM spectrum GTI columns must be in seconds")
            return _met_intervals(header, list(zip(gti.data["START"], gti.data["STOP"]))), "gti"
        bounds = _bounds(header)
        return bounds, "fits_bounds" if bounds else "unavailable"


def _uncovered_s(intervals: TimeIntervals, coverage: TimeIntervals) -> float:
    overlaps = _intersect_intervals(intervals, coverage)
    return _interval_duration(intervals) - _interval_duration(overlaps)


def _response_windows(path: Path, detector: str) -> tuple[TimeIntervals, int, bool]:
    with fits.open(path, memmap=False) as hdus:
        matrices = response_selection._gbm_response_matrices(hdus)
        if not matrices:
            raise ValueError("Response has no matrix")
        primary = hdus[0].header.copy()
        _check_clock(primary)
        _fits_identity(primary, detector)
        matrix_headers = []
        for matrix in matrices:
            _check_clock(matrix.header)
            _fits_identity(matrix.header, detector)
            header = primary.copy()
            # A missing per-matrix time must be diagnosed for RSP2; the
            # primary bounds describe the envelope, not each matrix window.
            header.pop("TSTART", None)
            header.pop("TSTOP", None)
            header.update(matrix.header)
            matrix_headers.append(header)
        if "EBOUNDS" in hdus:
            _fits_identity(hdus["EBOUNDS"].header, detector)
        timed = len(matrices) > 1 or path.name.lower().endswith((".rsp2", ".rsp2.gz"))
        if timed:
            windows = [_bounds(header) for header in matrix_headers]
            if not all(windows):
                raise ValueError("Response matrix is missing its time window")
            return tuple(_merge_intervals([window[0] for window in windows])), len(matrices), True
        # By convention the primary time bounds on a single response
        # describe its validity. For a collapsed GBM response the last
        # constituent DRM header can retain its old shorter time window.
        return _bounds(primary) or _bounds(matrix_headers[0]), 1, False


def require_response_coverage(source: TimeIntervals, bounds: TimeIntervals) -> None:
    """Require the union of DRM windows to cover the source GTIs in absolute Fermi MET (s)."""
    if not bounds:
        raise ValueError("Response has no verified applicability time bounds")
    gap = _uncovered_s(source, bounds)
    if gap > _CLOCK_TOLERANCE_S:
        raise ValueError(f"Response does not cover the full source GTI ({gap:.6g} s uncovered)")
