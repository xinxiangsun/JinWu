"""Geometry, exposure and counts of OGIP lightcurve bins."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .data import LightcurveData


def _infer_bin_geometry(lc: 'LightcurveData') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve (bin_lo, bin_hi, bin_width) with variable-bin support."""
    t = np.asarray(lc.time, dtype=float)
    if t.size == 0:
        return np.asarray([], float), np.asarray([], float), np.asarray([], float)

    if getattr(lc, 'bin_lo', None) is not None and getattr(lc, 'bin_hi', None) is not None:
        lo = np.asarray(lc.bin_lo, dtype=float)
        hi = np.asarray(lc.bin_hi, dtype=float)
        if lo.shape == hi.shape == t.shape:
            return lo, hi, hi - lo

    if getattr(lc, 'bin_width', None) is not None:
        bw = np.asarray(lc.bin_width, dtype=float)
        if bw.shape == t.shape:
            return t - 0.5 * bw, t + 0.5 * bw, bw

    dt_raw = getattr(lc, 'dt', None)
    if dt_raw is not None:
        dt_arr = np.asarray(dt_raw, dtype=float)
        if dt_arr.ndim == 0:
            dt_val = float(dt_arr)
            if np.isfinite(dt_val) and dt_val > 0:
                bw = np.full_like(t, dt_val, dtype=float)
                return t - 0.5 * bw, t + 0.5 * bw, bw
        elif dt_arr.shape == t.shape:
            bw = dt_arr
            return t - 0.5 * bw, t + 0.5 * bw, bw

    est = float(np.median(np.diff(t))) if t.size >= 2 else 1.0
    bw = np.full_like(t, est, dtype=float)
    return t - 0.5 * bw, t + 0.5 * bw, bw


def _effective_exposure_from_lc(lc: 'LightcurveData', width: np.ndarray) -> np.ndarray:
    expo = getattr(lc, 'bin_exposure', None)
    if expo is None:
        return width
    expo_arr = np.asarray(expo, dtype=float)
    if expo_arr.size == 0 or expo_arr.shape != width.shape:
        return width
    return np.where(np.isfinite(expo_arr) & (expo_arr > 0), expo_arr, width)


def _lc_to_counts(
    lc: 'LightcurveData',
    *,
    exposure_policy: Literal["effective", "raw"] = "effective",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return time, bin edges, counts, errors and exposure.

    ``effective`` falls back to bin width for missing/nonpositive bin exposure;
    ``raw`` preserves bin_exposure -> dt -> 1.0 exactly.
    """
    if lc.value is None:
        raise ValueError("LightcurveData.value is None")
    t = np.asarray(lc.time, dtype=float)
    vals = np.asarray(lc.value, dtype=float)
    errs = np.asarray(lc.error, dtype=float) if lc.error is not None else None
    left, right, width = _infer_bin_geometry(lc)
    if exposure_policy == "raw":
        exposure = lc.bin_exposure if lc.bin_exposure is not None else (lc.dt if lc.dt is not None else 1.0)
        eff_width = np.asarray(exposure, dtype=float)
    else:
        eff_width = _effective_exposure_from_lc(lc, width)
    if lc.is_rate:
        counts = vals * eff_width
        errors = errs * eff_width if errs is not None else None
    else:
        counts = vals.copy()
        errors = errs.copy() if errs is not None else None
    if errors is None:
        errors = np.sqrt(np.maximum(counts, 0.0))
    return t, left, right, counts, errors, np.asarray(eff_width, dtype=float)
