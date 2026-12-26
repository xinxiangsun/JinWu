"""Minimum-count grouping on contiguous good detector channels."""

from __future__ import annotations

from numbers import Integral

import numpy as np


# 方法：min-counts 分组——从左到右贪心累计，组内和一旦 >= min_counts 立即封组；
#       末尾累计不足 min_counts 的"尾组"通道各自单列一组（GROUPING=1）并标
#       QUALITY=2（坏数据），而不是并成一个正常组（HEASoft grouping::loadMin：
#       `for i in istart..Last: m_groupingFlag[i]=1; m_qualityFlag[i]=2`）。
# 参考：HEASoft 6.37 heacore/heasp/grouping.cxx grouping::loadMin；
#       heasptools/ftgrouppha/ftgrouppha.cxx（getMinCountsGrouping 调用路径）；
#       heacore/heasp/pha.cxx pha::setGrouping（坏通道强制自成组、质量取最坏）。
def _load_min_groups(counts: np.ndarray, min_counts: float) -> tuple[list[list[int]], int]:
    """Return greedy loadMin groups and the start of the incomplete tail."""
    counts = np.asarray(counts, dtype=float)
    groups: list[list[int]] = []
    current: list[int] = []
    accumulated = 0.0
    for index, value in enumerate(counts):
        current.append(index)
        accumulated += float(value)
        if accumulated >= float(min_counts):
            groups.append(current)
            current = []
            accumulated = 0.0
    tail_start = int(counts.size) - len(current) if current else int(counts.size)
    groups.extend([index] for index in current)
    return groups, tail_start


def minimum_for_target_bins(runs: list[np.ndarray], target: tuple[int, int]) -> tuple[int, int]:
    """Choose a source-region count threshold and predict the resulting bin count.

    Each array is a separate, nonempty good-channel run after energy and
    quality selection. Attach incomplete tails to the last completed bin
    within their own run. An isolated short run stays one bin. Search for
    the integer minimum giving the closest count to the target midpoint.
    """
    if not runs or any(run.ndim != 1 or not len(run) or np.any(~np.isfinite(run))
                       or np.any(run < 0) or np.any(run != np.floor(run)) for run in runs):
        raise ValueError("Adaptive grouping requires nonnegative integer source COUNTS")
    if (not isinstance(target, (list, tuple)) or len(target) != 2
            or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in target)
            or not 1 <= target[0] <= target[1]):
        raise ValueError("Expected positive ordered target bin limits")

    def count(minimum):
        total = 0
        for run in runs:
            groups, tail = _load_min_groups(run, minimum)
            total += max(1, len(groups) - (len(run) - tail))
        return total

    midpoint = sum(target) / 2
    best = (1, count(1))
    if best[1] <= midpoint:
        return best
    # Greedy minimum-count grouping is monotone for nonnegative counts.
    left, right = 2, int(max(run.sum() for run in runs))
    while left <= right:
        trial = (left + right) // 2
        n = count(trial)
        if (abs(n - midpoint), trial) < (abs(best[1] - midpoint), best[0]):
            best = trial, n
        if n > midpoint:
            left = trial + 1
        else:
            right = trial - 1
    return best
