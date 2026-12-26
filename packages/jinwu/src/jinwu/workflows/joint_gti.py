"""Joint spectral coverage on a common clock, without changing input spectra."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from jinwu.gti import intersect_gti, merge_gti
from jinwu.io.gti import MissingGTI, read_gti_with_header
from jinwu.time import Time


def common_gti_coverage(
    products: Mapping[str, Path], *, reference_utc: str,
    windows_s: Mapping[str, tuple[float, float]] | None = None,
    time_formats: Mapping[str, str] | None = None, tolerance_s: float = 1e-7,
) -> dict:
    """Measure overlap in seconds from reference_utc for products of one epoch.

    Supply keyed PHA or GTI paths. Optional extraction windows, also in
    relative seconds, must contain each product's GTIs. time_formats gives
    verified mission clocks for products lacking MJDREF. Missing GTIs
    leave the intersection unknown. Disjoint, empty or inconsistent GTIs
    raise ValueError. No dead-time scaling or arrival-time correction is
    applied. Existing spectra are never trimmed to fabricate simultaneity.
    """
    if len(products) < 2 or not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("Expected multiple products and finite nonnegative GTI tolerance")
    reference = Time(reference_utc, scale="utc")
    series, members, warnings = [], {}, []
    positions = set()
    for key, path in products.items():
        try:
            pairs, header = read_gti_with_header(path, time_format=(time_formats or {}).get(key))
        except MissingGTI:
            members[key] = {"status": "missing", "path": str(path), "coverage": None}
            warnings.append(f"{key}: no GTI table")
            continue
        if not pairs:
            raise ValueError(f"{key}: empty GTI")
        position = str(header.get("TREFPOS") or header.get("TIMEREF", "")).strip().upper()
        position = {"TOPOCENTER": "LOCAL", "SATELLITE": "LOCAL", "SOLARSYSTEM": "BARYCENTER",
                    "GEOCENTRIC": "GEOCENTER"}.get(position, position)
        if position:
            positions.add(position)
        else:
            warnings.append(f"{key}: unspecified time reference position")
        if str(header.get("CLOCKAPP", "")).upper() in ("F", "FALSE", "0"):
            warnings.append(f"{key}: CLOCKAPP is false, verify the mission clock convention")
        start, stop = (np.array([(time - reference).sec for time in times]) for times in zip(*pairs))
        start, stop = merge_gti(start, stop, tol=0)
        if windows_s is not None:
            lo, hi = windows_s[key]
            if (not np.isfinite([lo, hi]).all() or lo >= hi or start[0] < lo - tolerance_s
                    or stop[-1] > hi + tolerance_s):
                raise ValueError(f"{key}: GTI extends outside the declared extraction interval")
        series.append((start, stop))
        duration = float((stop - start).sum())
        members[key] = {
            "status": "available", "path": str(path), "timeref": position or None,
            "timesys": header.get("TIMESYS"), "gti_s": duration, "coverage": None,
            "intervals_s": np.column_stack([start, stop]).tolist(),
            "gap_s": max(0., float(stop[-1] - start[0] - duration)),
        }
    if len(positions) > 1:
        raise ValueError(f"Inconsistent GTI reference positions {sorted(positions)}")
    windows = intersect_gti(series) if series else []
    if series and not windows:
        raise ValueError("Spectra have no common good time, re-extract spectra or use separate epochs")
    complete = len(series) == len(products)
    common = float(sum(b - a for a, b in windows)) if complete else None
    if complete:
        for record in members.values():
            record["coverage"] = min(1.0, common / record["gti_s"])
    return {
        "status": "measured" if complete else "unverified", "reference_utc": reference_utc,
        "common_gti_s": common, "intervals_s": windows if complete else None,
        "members": members, "warnings": warnings,
    }
