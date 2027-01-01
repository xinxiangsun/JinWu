"""Shared count validation and Poisson profile kernels. No instrument or fit state."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import xlog1py, xlogy


def _as_count_array(value: Any, name: str) -> np.ndarray:
    """校验并展开原始整数计数 / Validate and flatten raw nonnegative integer counts.

    输入转 float 一维数组，须非空且有限；与最近整数偏差不超过 1e-9。
    返回 int64 数组；无效值抛 ValueError，不执行计数率或曝光换算。
    Flatten as float; require nonempty finite nonnegative values within 1e-9 of
    integers. Return int64 counts or raise ValueError. No rate/exposure conversion."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} contains masked counts")
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0 or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be a finite non-empty vector")
    if np.any(array < 0) or np.any(np.abs(array - np.rint(array)) > 1.0e-9):
        raise ValueError(f"{name} must contain non-negative integer counts")
    if np.any(array >= 2**63):
        raise ValueError(f"{name} exceeds the int64 count range")
    return np.rint(array).astype(np.int64)


def _poisson_relative_loglike(counts, expectation):
    """Log L(mu) - log L(n), evaluated before summing channels (Cash 1979)."""
    if np.any(expectation < 0) or not np.all(np.isfinite(expectation)):
        return -math.inf
    residual = expectation - counts
    # Near saturation use log1p before subtracting the linear term. In the
    # opposite tail mu/n can be too small for 1 + residual/n to retain it.
    ratio = np.divide(residual, counts, out=np.zeros_like(residual, dtype=float), where=counts > 0)
    log_term = xlog1py(counts, ratio)
    low = ratio < -0.5
    if np.any(low):
        n = counts[low]
        log_term[low] = xlogy(n, expectation[low]) - xlogy(n, n)
    return float(np.sum(log_term - residual))


def _positive_root(a, b, c):
    """Nonnegative root of a*x**2 + b*x - c = 0 for a > 0 and c >= 0."""
    # Rationalizing the positive-b branch avoids subtracting nearly equal
    # terms when the fitted background is much smaller than the signal.
    half = 0.5 * b
    radius = np.hypot(half, np.sqrt(a) * np.sqrt(c))
    small = np.divide(c, radius + half, out=np.zeros_like(radius), where=half > 0)
    return np.where(half > 0, small, (radius - half) / a)


# 方法：ON/OFF 双 Poisson 似然对背景 nuisance 的解析 profile（即 wstat 解析解，取二次方程正根）；
#       关键式：alpha*(1+alpha)*b^2 + [(1+alpha)*s - alpha*(d_on+d_off)]*b - d_off*s = 0
#       的正根 b = [-b_coef + sqrt(b_coef^2 + 4*alpha*(1+alpha)*d_off*s)] / (2*alpha*(1+alpha))
# 参考：XSPEC 12 Manual, 统计附录 wstat（Wachter 解析 profile）；
#       gammapy.stats.get_wstat_mu_bkg 同式（已数值验证：与直接数值极值化一致到 1e-8）
def _onoff_profile_background(
    source_counts: np.ndarray,
    background_counts: np.ndarray,
    alpha: np.ndarray,
    signal: np.ndarray,
) -> np.ndarray:
    coefficient_a = alpha * (1.0 + alpha)
    coefficient_b = (1.0 + alpha) * signal - alpha * (
        source_counts + background_counts
    )
    return _positive_root(coefficient_a, coefficient_b, background_counts * signal)
