"""Signed cumulative counts, percentile crossings and Koshut uncertainties."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _txx54_asymm_err_from_samples(samples: np.ndarray, nominal: float) -> tuple[float, float]:
    vals = np.asarray(samples, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 10 or (not np.isfinite(nominal)):
        return np.nan, np.nan
    q16, q84 = np.percentile(vals, [16.0, 84.0])
    # Signed offsets preserve intervals that do not contain the nominal value.
    err_m = float(nominal - q16)
    err_p = float(q84 - nominal)
    return err_m, err_p


def _txx54_robust_sigma(samples: np.ndarray) -> float:
    vals = np.asarray(samples, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return np.nan
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = 1.4826 * mad
    if np.isfinite(sig) and sig > 0.0:
        return float(sig)
    std = float(np.std(vals, ddof=1))
    if np.isfinite(std) and std >= 0.0:
        return std
    return np.nan


def _duration_plateau(curve_time: np.ndarray, cumulative: np.ndarray,
                      interval: tuple[float, float]) -> tuple[float, float, int]:
    """Mean and sample *scatter variance* of cumulative samples, not mean error."""
    a, b = interval
    use = (curve_time >= a) & (curve_time <= b)
    vals = cumulative[use]
    if vals.size < 2:
        return np.nan, np.nan, int(vals.size)
    return float(np.mean(vals)), float(np.var(vals, ddof=1)), int(vals.size)


def _duration_koshut(curve_time: np.ndarray, cumulative: np.ndarray,
                     on: np.ndarray, off: np.ndarray, alpha: float,
                     levels: tuple[float, float], variances: tuple[float, float],
                     fractions: np.ndarray, nominal: np.ndarray,
                     signal_range: Optional[tuple[float, float]] = None) -> dict:
    """Koshut (1996) error prescription adapted to ON/OFF and a fixed window.

    Time inputs/outputs are seconds, levels/counts are counts. The extension
    to measured OFF data uses N_on + alpha**2 N_off in Eq. 9. The paper assumes
    a known background model. Linear interpolation and the battblocks midpoint
    convention replace BATSE's bin-edge rounding. Delta-t is the FULL width
    between S_f +/- sigma, not half that width. Uncrossed thresholds stay NaN.
    With signal_range, levels are the cumulative values at its boundaries,
    and Eq. 9 count variance is limited to that same window. Plateau scatter
    remains an error-model assumption; this is not the paper's plateau-mean
    definition of the nominal fluence. Sigma crossings use all observed data.
    """
    lz, lt = levels
    vz, vt = variances
    nodes = np.ones(curve_time.size, dtype=bool)
    bins = np.ones(on.size, dtype=bool)
    if signal_range is not None:
        a, z = signal_range
        nodes = (curve_time >= a) & (curve_time <= z)
        bins = (curve_time[1:] > a) & (curve_time[:-1] < z)
    above = np.flatnonzero(nodes & (cumulative > lz))
    tau0 = float(curve_time[above[0]]) if above.size else np.nan
    sigma = np.full(fractions.size, np.nan)
    crossings = np.full((fractions.size, 2), np.nan)
    widths = np.full(fractions.size, np.nan)
    count_variances = np.full(fractions.size, np.nan)
    status = []
    for i, (q, tau) in enumerate(zip(fractions, nominal)):
        if not np.all(np.isfinite([lz, lt, vz, vt, tau0, tau])):
            status.append('missing_plateau_or_nominal_crossing')
            continue
        # Eq. 9 sums discrete observed-bin variances, including the crossing
        # bins. Do not fractionally scale Poisson variances as counts**2.
        use = bins & (curve_time[1:] >= tau0) & (curve_time[:-1] <= tau)
        count_var = float(np.sum((on + alpha**2 * off)[use]))
        count_variances[i] = count_var
        sigma[i] = np.sqrt(count_var + (1-q)**2 * vz + q**2 * vt)
        target = (1-q)*lz + q*lt
        for j, level in enumerate((target-sigma[i], target+sigma[i])):
            try:
                crossings[i, j] = _crossing_midpoint(curve_time, cumulative, level)
            except ValueError:
                pass
        if np.all(np.isfinite(crossings[i])) and crossings[i, 1] >= crossings[i, 0]:
            widths[i] = crossings[i, 1] - crossings[i, 0]
            status.append('ok')
        else:
            status.append('uncrossed_or_reversed_sigma_threshold')
    return dict(fractions=fractions, sigma_counts=sigma, crossing_times=crossings,
                crossing_full_width=widths, status=status, tau0=tau0,
                count_variances=count_variances, fluence_levels=levels,
                threshold_counts=(1-fractions)*lz+fractions*lt,
                signal_range=signal_range,
                crossing_search_range=np.asarray([curve_time[0], curve_time[-1]]))


def _signed_cumulative_curve(
    left: np.ndarray,
    right: np.ndarray,
    counts: np.ndarray,
    bkg_counts: np.ndarray,
    signal_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build the piecewise-linear signed net-count cumulative curve.

    Only the positive overlap of each bin with ``signal_range`` contributes.
    A bin cut by either boundary contributes in proportion to its overlap,
    equivalent to a uniform rate within that bin.  Gaps are represented by
    horizontal segments rather than silently accumulating unavailable time.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    counts = np.asarray(counts, dtype=float)
    bkg_counts = np.asarray(bkg_counts, dtype=float)
    if not (left.shape == right.shape == counts.shape == bkg_counts.shape):
        raise ValueError("left/right/counts/bkg_counts 必须同形")
    if np.any(~np.isfinite(left)) or np.any(~np.isfinite(right)):
        raise ValueError("分箱边界必须有限")
    if np.any(right <= left) or np.any(np.diff(left) < 0.0):
        raise ValueError("分箱必须按时间排序且具有正宽度")

    s0, s1 = sorted(float(x) for x in signal_range)
    if not (np.isfinite(s0) and np.isfinite(s1) and s1 > s0):
        raise ValueError("signal_range 必须是有限的正宽区间")

    overlap_left = np.maximum(left, s0)
    overlap_right = np.minimum(right, s1)
    use = overlap_right > overlap_left
    if not np.any(use):
        raise ValueError("signal_range 与光变分箱没有正重叠")

    curve_time = [s0]
    cumulative = [0.0]
    current_time = s0
    current_counts = 0.0
    net = counts - bkg_counts
    for i in np.flatnonzero(use):
        a = float(overlap_left[i])
        b = float(overlap_right[i])
        if a > current_time:
            curve_time.append(a)
            cumulative.append(current_counts)
        width = float(right[i] - left[i])
        current_counts += float(net[i]) * (b - a) / width
        curve_time.append(b)
        cumulative.append(current_counts)
        current_time = b

    if current_time < s1:
        curve_time.append(s1)
        cumulative.append(current_counts)
    return np.asarray(curve_time, dtype=float), np.asarray(cumulative, dtype=float)


# 方法：同一阈值多次穿越时，取最早与最晚交点的中点作为分位时刻（稳健化处理，同
#       Swift/BAT battblocks 的 T(X%) 时刻约定）。
# 参考：HEASoft/HEADAS battblocks 文档, https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/battblocks.html
def _crossing_midpoint(
    curve_time: np.ndarray,
    cumulative: np.ndarray,
    target: float,
) -> float:
    """Return the midpoint of the earliest and latest target crossings."""
    scale = max(1.0, float(np.max(np.abs(cumulative))), abs(float(target)))
    atol = 32.0 * np.finfo(float).eps * scale
    crossings: list[float] = []
    for t0, t1, c0, c1 in zip(
        curve_time[:-1], curve_time[1:], cumulative[:-1], cumulative[1:]
    ):
        d0 = float(c0 - target)
        d1 = float(c1 - target)
        if abs(d0) <= atol and abs(d1) <= atol:
            crossings.extend((float(t0), float(t1)))
            continue
        if d0 * d1 > 0.0 or abs(float(c1 - c0)) <= atol:
            continue
        frac = float((target - c0) / (c1 - c0))
        if -atol <= frac <= 1.0 + atol:
            crossings.append(float(t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0)))
    if not crossings:
        raise ValueError(f"有符号累计曲线未穿越目标计数 {target:g}")
    return 0.5 * (min(crossings) + max(crossings))


# 方法：双侧净计数分位区间：累计净计数曲线达到 (1-q)/2 与 1-(1-q)/2 倍总量的交点即为
#       Txx 的起止时刻（负净计数箱保持有符号贡献；区间按时间有序返回）。
# 参考：Koshut, Paciesas, Kouveliotou, et al. 1996, ApJ 463, 570 (doi:10.1086/177272)；
#       q=0.9 即标准 T90 定义 t(95%)-t(5%)：Kouveliotou et al. 1993, ApJ 413, L101
#       (doi:10.1086/186969)；battblocks (HEASoft) 交点约定。
def _quantile_interval(
    left: np.ndarray,
    right: np.ndarray,
    counts: np.ndarray,
    bkg_counts: np.ndarray,
    signal_range: tuple[float, float],
    quantile: float,
) -> tuple[float, float]:
    """Return a symmetric signed-net-count quantile interval.

    Negative background-subtracted bins remain negative.  If a threshold is
    crossed more than once, the reported crossing is the midpoint between the
    earliest and latest solutions, matching the ``battblocks`` convention.
    """
    q = float(quantile)
    if not 0.0 < q < 1.0:
        raise ValueError("quantile 必须在 (0, 1) 内")
    curve_time, cumulative = _signed_cumulative_curve(
        left, right, counts, bkg_counts, signal_range
    )
    total = float(cumulative[-1])
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("signal_range 内有符号净计数总量必须为正")
    half = 0.5 * (1.0 - q)
    t1 = _crossing_midpoint(curve_time, cumulative, half * total)
    t2 = _crossing_midpoint(curve_time, cumulative, (1.0 - half) * total)
    if t2 < t1:
        raise ValueError("有符号累计分位交点反序")
    return (t1, t2)
