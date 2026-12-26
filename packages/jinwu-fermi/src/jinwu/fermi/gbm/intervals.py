"""Fermi MET intervals, TTE good-time coverage and background windows."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import numpy as np


def _validate_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    checked = []
    for start, stop in intervals:
        left = float(start)
        right = float(stop)
        if not math.isfinite(left) or not math.isfinite(right) or not left < right:
            raise ValueError("all GTI intervals must be finite increasing pairs")
        checked.append((left, right))
    return _merge_intervals(checked)


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    merged: list[list[float]] = []
    for start, stop in sorted(intervals):
        if not merged or start > merged[-1][1] + 1e-9:
            merged.append([start, stop])
        else:
            merged[-1][1] = max(merged[-1][1], stop)
    return [(float(start), float(stop)) for start, stop in merged]


def _intersect_intervals(left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for left_start, left_stop in left:
        for right_start, right_stop in right:
            start = max(left_start, right_start)
            stop = min(left_stop, right_stop)
            if start < stop:
                result.append((start, stop))
    return _merge_intervals(result)


def _interval_duration(intervals: Sequence[tuple[float, float]]) -> float:
    return float(sum(stop - start for start, stop in intervals))


def tte_coverage(paths: Sequence[str | Path]) -> tuple[float, float]:
    """Union time coverage of several GBM TTE files in Fermi MET."""
    from gdt.missions.fermi.gbm.tte import GbmTte

    lo, hi = math.inf, -math.inf
    for path in paths:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tte = GbmTte.open(str(path))
        lo = min(lo, float(tte.time_range[0]))
        hi = max(hi, float(tte.time_range[1]))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        raise ValueError(f"invalid TTE coverage from {paths}")
    return lo, hi


def gti_intervals_for_paths(
    paths: Sequence[str | Path],
    interval: tuple[float, float],
    *, merge_compatible: bool = False,
) -> tuple[tuple[float, float], ...]:
    """Return merged TTE GTI overlap intervals in absolute Fermi MET.

    The response and spectrum stages must use the exposure that was actually
    available in the requested source interval.  This helper reads the GTI
    extensions from each TTE file, intersects them with ``interval`` and
    merges touching intervals.  It never turns a wall-clock interval into a
    scaled exposure estimate.

    ``merge_compatible=True`` additionally applies the existing continuous
    pipeline's GDT merge policy: later files contribute only after the last
    event already retained. This prevents accepting GTI coverage whose photons
    would be discarded by that merge; the default remains the raw GTI union.
    """
    start, stop = _validate_intervals((interval,))[0]
    from gdt.missions.fermi.gbm.tte import GbmTte

    records = []
    selected = []
    for path in paths:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tte = GbmTte.open(str(path))
        gti = getattr(tte, "gti", None)
        if gti is None or not hasattr(gti, "as_list"):
            raise ValueError(f"TTE {path} has no readable GTI")
        # GDT subtracts TRIGTIME for triggered TTE; this API returns absolute MET.
        offset = float(getattr(tte, "trigtime", None) or 0.0)
        overlaps = []
        for left, right in _validate_intervals(gti.as_list()):
            left, right = left + offset, right + offset
            overlap_left = max(start, float(left))
            overlap_right = min(stop, float(right))
            if overlap_right > overlap_left:
                overlaps.append((overlap_left, overlap_right))
        if merge_compatible:
            if tte.time_range is None:
                raise ValueError(f"Cannot validate GDT event merging for empty TTE {path}")
            records.append((float(tte.time_range[0]) + offset, float(tte.time_range[1]) + offset, overlaps))
        else:
            selected.extend(overlaps)
    if merge_compatible:
        selected = []
        cutoff = -math.inf
        for index in np.argsort([record[0] for record in records]):
            _, last_event, overlaps = records[index]
            selected.extend((max(left, cutoff), right) for left, right in overlaps if right > max(left, cutoff))
            cutoff = max(cutoff, last_event)
    return tuple(_merge_intervals(selected))


def _tte_gti_coverage(
    paths: Sequence[str | Path], intervals: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """Describe TTE coverage and gaps in required absolute-MET seconds.

    Source and background windows are checked separately from unused gaps.
    Merge overlapping files before checking, with an absolute 2-microsecond
    boundary tolerance matching TTE timestamp precision, independent of MET.
    """
    required = _validate_intervals(intervals)
    if not required:
        raise ValueError("at least one required TTE interval is needed")
    available = gti_intervals_for_paths(paths, (required[0][0], required[-1][1]), merge_compatible=True)
    covered = _intersect_intervals(required, available)
    missing = []
    for start, stop in required:
        cursor = start
        for left, right in covered:
            if right <= cursor or left >= stop:
                continue
            if left - cursor > 2e-6:
                missing.append((cursor, left))
            cursor = max(cursor, right)
        if stop - cursor > 2e-6:
            missing.append((cursor, stop))
    return {
        "required_intervals_met": required,
        "covered_intervals_met": covered,
        "missing_intervals_met": missing,
    }


def _coverage_blockers(
    *,
    has_tte: bool,
    has_cspec: bool,
    coverage: Mapping[str, Any],
) -> list[str]:
    """Return the reasons a detector's downloaded coverage is unusable."""
    blockers: list[str] = []
    if not has_tte:
        blockers.append("tte_missing")
    if not has_cspec:
        blockers.append("cspec_missing")
    if coverage.get("error"):
        blockers.append("coverage_error")
    if coverage.get("background_window_error"):
        blockers.append("background_window_error")
    if coverage.get("missing_intervals_met"):
        blockers.append("missing_intervals_met")
    return blockers


def background_windows(
    seg: tuple[float, float],
    coverage: tuple[float, float],
    *,
    guard_s: float,
    context_min_s: float,
    context_max_s: float,
) -> tuple[list[tuple[float, float]], list[str]]:
    """Background windows flanking the source segment, adjacent to the event.

    Windows are anchored at the source side with the far side truncated to
    ``context_max_s``; anything shorter than ``context_min_s`` is flagged but
    still used down to a quarter of ``context_min_s``.
    """
    flags: list[str] = []
    windows: list[tuple[float, float]] = []
    sides = (
        ("pre", coverage[0], seg[0] - guard_s),
        ("post", seg[1] + guard_s, coverage[1]),
    )
    for name, start, stop in sides:
        length = stop - start
        if length <= 0:
            continue
        used = min(context_max_s, length)
        if used < context_min_s:
            flags.append(f"short_background_{name}:{used:.0f}s<{context_min_s:.0f}s")
        # FIX(M15): document the 1/4 minimum background fraction threshold
        # Polynomial background fitting requires at least ~75s (order=0) of data;
        # context_min_s/4 is the empirical lower bound below which results are unreliable.
        _MIN_BACKGROUND_FRACTION = 0.25
        if used >= context_min_s * _MIN_BACKGROUND_FRACTION:
            # Anchor the window at the source side; the far side is truncated.
            if name == "pre":
                windows.append((stop - used, stop))
            else:
                windows.append((start, start + used))
    if not windows:
        flags.append("no_usable_background_window")
    return windows, flags
