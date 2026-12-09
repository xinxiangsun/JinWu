"""Shared time-bin geometry, exposure and overlap calculations."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .base import LightcurveDataBase

def _infer_bin_geometry(lc: LightcurveDataBase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _effective_exposure_from_lc(lc: LightcurveDataBase, width: np.ndarray) -> np.ndarray:
    expo = getattr(lc, 'bin_exposure', None)
    if expo is None:
        return width
    expo_arr = np.asarray(expo, dtype=float)
    if expo_arr.size == 0 or expo_arr.shape != width.shape:
        return width
    return np.where(np.isfinite(expo_arr) & (expo_arr > 0), expo_arr, width)


def _lc_to_counts(
    lc: LightcurveDataBase,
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


def _positive_scalar_or_none(v: object) -> Optional[float]:
    """Return the finite positive median of a scalar or array."""
    if v is None:
        return None
    try:
        arr = np.asarray(v, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    val = float(np.nanmedian(arr))
    if (not np.isfinite(val)) or val <= 0.0:
        return None
    return val


def _project_by_overlap(
    src_left: np.ndarray,
    src_right: np.ndarray,
    src_values: np.ndarray,
    tgt_left: np.ndarray,
    tgt_right: np.ndarray,
    *,
    power: float = 1.0,
) -> np.ndarray:
    """Project integrated values onto target bins by positive overlap.

    Use power=1 for counts or exposure and power=2 for independent source-bin
    variances. A NaN only affects targets with positive overlap with that bin.
    The zero returned for no overlap represents no contribution.
    """
    out = np.zeros(tgt_left.shape[0], dtype=float)
    for i in range(tgt_left.shape[0]):
        a = float(tgt_left[i])
        b = float(tgt_right[i])
        overlap = np.minimum(src_right, b) - np.maximum(src_left, a)
        mask = overlap > 0.0
        if not np.any(mask):
            continue
        width = src_right[mask] - src_left[mask]
        out[i] = float(np.sum(src_values[mask] * ((overlap[mask] / width) ** power)))
    return out


def _require_finite_projection(values: np.ndarray, quantity: str) -> None:
    """Flag the first affected target bin when finite input is required."""
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        raise ValueError(f"Nonfinite projected {quantity} in target bin {invalid[0]} (zero-based)")


def _resolve_alpha_for_src_bkg(
    alpha: Optional[float],
    lc_src: LightcurveDataBase,
    lc_bkg: LightcurveDataBase,
    *,
    context: str,
    dataset_area_ratio: Optional[float] = None,
) -> float:
    """解析 src/bkg 的 alpha。优先显式参数，其次数据元信息，最后报错。"""
    if alpha is not None:
        alpha_val = _positive_scalar_or_none(alpha)
        if alpha_val is None:
            raise ValueError(f"{context}: alpha 必须为正且有限，当前={alpha}")
        return alpha_val

    area_ratio = _positive_scalar_or_none(dataset_area_ratio)
    if area_ratio is not None:
        return area_ratio

    ratio_attr = _positive_scalar_or_none(getattr(lc_src, 'ratio', None))
    if ratio_attr is not None:
        return ratio_attr

    bs_src = _positive_scalar_or_none(getattr(lc_src, 'backscal', None))
    bs_bkg = _positive_scalar_or_none(getattr(lc_bkg, 'backscal', None))
    if bs_src is None:
        bs_src = _positive_scalar_or_none(
            getattr(lc_src, 'get_keyword_ci', lambda *_args, **_kwargs: None)(
                'BACKSCAL', None
            )
        )
    if bs_bkg is None:
        bs_bkg = _positive_scalar_or_none(
            getattr(lc_bkg, 'get_keyword_ci', lambda *_args, **_kwargs: None)(
                'BACKSCAL', None
            )
        )
    if bs_src is not None and bs_bkg is not None and bs_bkg > 0.0:
        return float(bs_src / bs_bkg)

    a_src = _positive_scalar_or_none(getattr(getattr(lc_src, 'region', None), 'area', None))
    a_bkg = _positive_scalar_or_none(getattr(getattr(lc_bkg, 'region', None), 'area', None))
    if a_src is not None and a_bkg is not None and a_bkg > 0.0:
        return float(a_src / a_bkg)

    raise ValueError(
        f"{context}: 无法从数据元信息推断 alpha。"
        "请显式传入 alpha，或提供 ratio/backscal/region.area。"
    )
