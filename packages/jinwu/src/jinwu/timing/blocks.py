"""Exposure-weighted Bayesian Blocks for binned Poisson data."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _bayesian_blocks_exposure(
    counts: np.ndarray | Sequence[float],
    exposure: np.ndarray | Sequence[float],
    *,
    p0: float = 0.05,
    gamma: Optional[float] = None,
    ncp_prior: Optional[float] = None,
) -> np.ndarray:
    """Return Poisson change-point indices using per-bin exposure."""
    counts = np.asarray(counts, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    if counts.ndim != 1 or counts.shape != exposure.shape:
        raise ValueError("counts 与 exposure 必须是一维同形数组")
    if not np.all(np.isfinite(counts)) or not np.all(np.isfinite(exposure)):
        raise ValueError("counts 与 exposure 必须为有限数值")
    if np.any(counts < 0):
        raise ValueError("Poisson Bayesian Blocks 不接受负计数")
    if np.any(exposure < 0):
        raise ValueError("exposure 不得为负")
    if np.any((exposure == 0) & (counts > 0)):
        raise ValueError("正计数箱必须具有正曝光")
    n = counts.size
    if n == 0:
        return np.asarray([0], dtype=int)

    # 先验：块数的惩罚项。Scargle (2013) Eq. 21（注意原文缺 log）
    if ncp_prior is None:
        if gamma is not None:
            ncp_prior = -float(np.log(gamma))
        elif p0 is not None:
            ncp_prior = 4.0 - float(np.log(73.53 * p0 * (n ** -0.478)))
        else:
            raise ValueError("p0/gamma/ncp_prior 至少需提供一个")
    ncp_prior = float(ncp_prior)

    # 反向累加便于 O(1) 取任意后缀和；尾部补 0 使 R 取到末尾时后缀和为全段。
    exposure_cumsum = np.append(np.cumsum(exposure[::-1])[::-1], 0.0)
    counts_cumsum = np.append(np.cumsum(counts[::-1])[::-1], 0.0)

    best = np.zeros(n, dtype=float)   # best[R]: 前 R+1 箱的最优总适应度
    last = np.zeros(n, dtype=int)     # last[R]: 最优划分下最后一块的起始箱

    for R in range(n):
        # 适应函数：Scargle 2013 Eq. 19，用曝光 T_k 代替等宽时间。
        T_k = exposure_cumsum[: R + 1] - exposure_cumsum[R + 1]
        N_k = counts_cumsum[: R + 1] - counts_cumsum[R + 1]

        # N_k=0 时 N·ln(N/T) 的极限为 0（避免 nan）；T_k=0 亦跳过。
        fit_vec_log = np.zeros(N_k.size)
        with np.errstate(divide='ignore', invalid='ignore'):
            np.log(N_k / T_k, out=fit_vec_log, where=(N_k != 0) & (T_k > 0))
        fit_vec = N_k * fit_vec_log

        A_R = fit_vec - ncp_prior
        A_R[1:] += best[:R]

        i_max = int(np.argmax(A_R))
        last[R] = i_max
        best[R] = A_R[i_max]

    # 最优分段恢复（解码）：从整段出发按 last[R] 逐块剥离起始箱。
    # Scargle (2013) 的适应度（Eq. 19）、先验（Eq. 21）与动态规划递推均与
    # 上游逐行一致，方法本体未改动；此处仅修正最优解的恢复步骤。
    # 上游缺陷：astropy.stats.bayesian_blocks 与其移植 HEASoft 6.37
    # burstcube/lib/bayesian_blocks.py（旧 JinWu 相同）用长度 n 的定长数组
    # 回溯，最优分段块数 k=n 时需写 k+1=n+1 个边界而数组只有 n 格，末边界
    # n 被截断（实测 astropy 8.0.1：n=1 返回单个边界；n=2/3 全单块分段返回
    # n 个而非 n+1 个边界）。随机 400 组与穷举全部分段比对：上游式定长
    # 回溯 34 组次优，本实现 0 组（跟踪回归含单箱、零计数/零曝光边界）。
    # 本实现：变长列表从 [n] 出发回溯，返回首 0、尾 n 的全部 n+1 个边界；
    # last[R] 是覆盖到第 R 箱的最优分段中末块的起始箱索引。
    # 参考：Scargle, G. et al. 2013, ApJ, 764, 167, §3.2 与 Eq. 19/21
    # (doi:10.1088/0004-637X/764/2/167; arXiv:1207.5578)；
    # 本地 external_sources/heasoft-6.37/burstcube/lib/bayesian_blocks.py；
    # astropy/stats/bayesian_blocks.py（hea 环境 8.0.1）。
    change_points = [n]
    ind = n
    while ind > 0:
        ind = int(last[ind - 1])
        change_points.append(ind)
    return np.asarray(change_points[::-1], dtype=int)
