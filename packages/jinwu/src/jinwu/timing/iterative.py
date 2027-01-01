"""Iterative polynomial background and exposure-aware Bayesian blocks for durations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path as _Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence
import warnings

import numpy as np

from jinwu.ogip.base import LightcurveDataBase, EventDataBase

from .duration_inputs import (
    _duration_fixed_edges, _duration_time_reference, _require_matching_duration_clock,
    _resolve_duration_event,
)
from .duration_quantiles import _quantile_interval


@dataclass
class IterativeBBResult:
    """迭代背景自洽贝叶斯块分析的完整产物。

    属性
    ----
    bb_index : 变点箱索引（块 ``i`` 覆盖原始箱 ``bb_index[i]:bb_index[i+1]``）
    block_left/right/rates : 贝叶斯块的时间边界与块率
    bkg_counts : 每原始箱的背景模型计数
    signal_range : 候选活动区间 ``(tstart, tstop)``（prominence 定界）
    peak : 信号区间内的峰时刻
    n_iterations / converged : 迭代收敛信息
    bkg_times : 最终用于拟合背景的时间区间
    segmentation_exposure / signal_range_status : 分块曝光选择和峰是否被夹定。
    """

    bb_index: np.ndarray
    block_left: np.ndarray
    block_right: np.ndarray
    block_rates: np.ndarray
    bkg_counts: np.ndarray
    signal_range: tuple[float, float]
    peak: float
    n_iterations: int
    converged: bool
    bkg_times: list[tuple[float, float]] = field(default_factory=list)
    segmentation_exposure: str = "background_counts"
    signal_range_status: str = "not_identified"


def _polynomial_rate(times, counts, exposure, order):
    """Exposure-weighted background rate on preselected live bins."""
    rate = counts / exposure
    weights = np.sqrt(np.maximum(exposure, 1e-12))
    return np.polynomial.polynomial.polyfit(times, rate, order, w=weights)


def _fit_poly_background_counts(
    times: np.ndarray,
    counts: np.ndarray,
    exposure: np.ndarray,
    intervals: Sequence[tuple[float, float]],
    order: int,
) -> np.ndarray:
    """在背景区间上按曝光加权拟合多项式背景率，外推到全部箱并换算为计数。

    权重取 ``sqrt(exposure)``：计数率的 Poisson 方差近似 ``rate/exposure``，
    加权最小二乘下等价于 ``w ∝ sqrt(exposure)``。区间内样本不足时自动降阶。
    """
    mask = np.zeros(times.size, dtype=bool)
    for a, b in intervals:
        mask |= (times >= a) & (times <= b)
    mask &= exposure > 0
    order = int(max(0, min(order, max(mask.sum() - 1, 0))))
    if mask.sum() == 0:
        # 无背景区间：退化为全段常数背景
        total = float(counts.sum())
        expo_tot = float(exposure.sum())
        rate0 = total / expo_tot if expo_tot > 0 else 0.0
        return np.full(times.size, rate0) * exposure
    coef = _polynomial_rate(times[mask], counts[mask], exposure[mask], order)
    bkg_rate = np.polynomial.polynomial.polyval(times, coef)
    return np.maximum(bkg_rate, 0.0) * exposure


# 方法：迭代背景自洽贝叶斯块：每轮在信号排除区做曝光加权多项式背景拟合 → 以
#       "曝光:=背景计数"的 Giacomo 技巧运行贝叶斯块（把含背景的 Poisson 过程化为
#       近似齐次 Poisson，等效率恒定）→ 块率峰的 prominence 定信号区，向外排除
#       buffer_blocks 个边缘块宽（不超过到光变端距离之半）作背景区 → 收敛判据为
#       背景区间重复（含 2-3 周期近似振荡的循环检测）。
# 参考：移植自 HEASoft 6.37 BurstCube GDT burstcube/lib/bayesian_lc.py
#       （BayesianBlocksLightcurve.compute_bayesian_blocks；本仓库
#       external_sources/heasoft-6.37/ 同路径可查）；Giacomo 技巧见 threeML
#       utils/bayesian_blocks.py (G. Vianello)，github.com/threeML/threeML
#       e31db70 .../threeML/utils/bayesian_blocks.py#L171；贝叶斯块本身见
#       Scargle, Norris, Jackson & Chiang 2013, ApJ 764, 167 (arXiv:1207.5578)。
def iterative_bayesian_blocks(
    left: np.ndarray,
    right: np.ndarray,
    counts: np.ndarray,
    *,
    exposure: Optional[np.ndarray] = None,
    bkg_counts_fixed: Optional[np.ndarray] = None,
    p0: float = 0.05,
    poly: int = 2,
    buffer_blocks: int = 5,
    max_iter: int = 100,
    signal_range: Optional[tuple[float, float]] = None,
) -> IterativeBBResult:
    """迭代背景自洽的贝叶斯块分析（核心算法，对应原 ``compute_bayesian_blocks``）。

    参数
    ----
    left / right / counts : 原始箱边界与计数。
    exposure : 逐箱有效曝光；默认取箱宽。
    bkg_counts_fixed : 若提供（如已有背景模型×alpha），背景不再拟合，
        仅迭代信号区间；否则在信号排除区间上拟合 ``poly`` 阶多项式背景。
    p0 / poly / buffer_blocks / max_iter : 同原实现语义。
    signal_range : 可选的信号区间初值。

    Notes
    -----
    When a positive-count bin has zero expected background, the background-time
    transformation is undefined. Segment with actual live exposure instead,
    retaining the supplied background for signed subtraction. The result marks
    this fallback; it does not regularize zero background or measure a signal
    significance. Positive-background inputs retain the original algorithm.

    Returns
    -------
    IterativeBBResult
        迭代分块、背景模型与信号区间的诊断结果。
    """
    from scipy.signal import argrelmax, peak_prominences

    from .blocks import _bayesian_blocks_exposure

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n == 0:
        raise ValueError("输入光变为空")
    times = 0.5 * (left + right)
    expo = np.asarray(exposure, dtype=float) if exposure is not None else (right - left)
    if (counts.ndim != 1 or not (left.shape == right.shape == expo.shape == counts.shape)
            or not np.all(np.isfinite([left, right, counts, expo]))
            or np.any(right <= left) or np.any(counts < 0) or np.any(expo < 0)
            or np.any((expo == 0) & (counts > 0))):
        raise ValueError("Finite aligned bins, nonnegative counts and valid live exposure are required")
    t_lo, t_hi = float(left[0]), float(right[-1])

    # 初始背景区间：全域，或由信号初值切成左右两段
    if signal_range is None:
        bkg_times = [(t_lo, t_hi)]
    else:
        s0, s1 = sorted(float(x) for x in signal_range)
        bkg_times = [(t_lo, s0), (s1, t_hi)]

    previous_bkg_times: list[list[tuple[float, float]]] = []
    converged = False
    iteration = 0
    bb_index = np.asarray([0, n], dtype=int)
    bkg_counts = np.zeros(n)
    block_left = np.asarray([t_lo])
    block_right = np.asarray([t_hi])
    block_rates = np.asarray([float(counts.sum()) / max(float(expo.sum()), 1e-12)])
    signal_tstart, signal_tstop = t_lo, t_hi
    segmentation_exposure = "background_counts"
    signal_range_status = "not_identified"

    for iteration in range(int(max_iter)):
        # ---- 1. 背景模型 ----
        if bkg_counts_fixed is not None:
            bkg_counts = np.asarray(bkg_counts_fixed, dtype=float)
        else:
            # 背景阶数随迭代逐步放开（前几轮只拟常数/线性，避免过拟合信号翼）
            bkg_counts = _fit_poly_background_counts(
                times, counts, expo, bkg_times, order=min(int(poly), iteration)
            )

        # ---- 2. 贝叶斯块（Giacomo 技巧：曝光 := 背景计数）----
        if (bkg_counts.shape != counts.shape or not np.all(np.isfinite(bkg_counts))
                or np.any(bkg_counts < 0)):
            raise ValueError("Background counts must be finite, nonnegative and match the source bins")
        bb_exposure = bkg_counts
        if np.any((bkg_counts == 0) & (counts > 0)):
            if segmentation_exposure == "background_counts":
                warnings.warn("Zero-background bins with source counts: using live-exposure segmentation; "
                              "background subtraction is unchanged", RuntimeWarning, stacklevel=2)
            segmentation_exposure = "live_exposure_zero_background"
            bb_exposure = expo
        bb_index = _bayesian_blocks_exposure(counts, bb_exposure, p0=p0)
        block_left = left[bb_index[:-1]]
        block_right = right[bb_index[1:] - 1]
        block_expo = np.asarray(
            [float(expo[bb_index[i]:bb_index[i + 1]].sum()) for i in range(bb_index.size - 1)]
        )
        block_counts = np.asarray(
            [float(counts[bb_index[i]:bb_index[i + 1]].sum()) for i in range(bb_index.size - 1)]
        )
        with np.errstate(divide='ignore', invalid='ignore'):
            block_rates = np.where(block_expo > 0, block_counts / block_expo, 0.0)

        # ---- 3. 峰与 prominence 定信号边界 ----
        peaks = argrelmax(block_rates)[0]
        if peaks.size == 0:
            # No internal prominence peak brackets the signal. Keep the
            # numerical diagnostic, without claiming a measured burst window.
            signal_range_status = "peak_not_bracketed"
            break
        prominence, left_base, right_base = peak_prominences(block_rates, peaks)
        leftmost_base = int(np.min(left_base))
        rightmost_base = int(np.max(right_base))

        new_start_signal = int(bb_index[leftmost_base + 1])
        new_stop_signal = int(bb_index[rightmost_base])
        signal_tstart = float(left[new_start_signal])
        signal_tstop = float(right[new_stop_signal - 1])
        signal_range_status = "prominence_bracketed"

        # 缓冲区：向外再排除若干"边缘块宽度"，避免信号翼污染背景拟合；
        # 且不外推超过到光变两端距离的一半（同原实现）。
        # 注意：缓冲区 **仅用于背景排除**，不并入 signal_range；
        # Txx 分位计算基于 prominence 区间（与原实现 signal_range 口径一致）。
        block_widths = block_right - block_left
        left_buffer = min(
            float(buffer_blocks) * float(block_widths[left_base[0] + 1]),
            (signal_tstart - t_lo) / 2.0,
        )
        right_buffer = min(
            float(buffer_blocks) * float(block_widths[right_base[-1] - 1]),
            (t_hi - signal_tstop) / 2.0,
        )
        cand = np.digitize(
            [signal_tstart - left_buffer, signal_tstop + right_buffer], left
        ) - 1
        new_start, new_stop = int(cand[0]), int(cand[1])

        # ---- 4. 更新背景区间 ----
        bkgex_tstart = max(float(left[new_start]), float(left[bb_index[1]]))
        bkgex_tstop = min(float(right[new_stop - 1]), float(right[bb_index[-2] - 1]))
        new_bkg_times = [(t_lo, bkgex_tstart), (bkgex_tstop, t_hi)]

        # ---- 5. 收敛/循环检测 ----
        # 收敛时相邻两轮背景区间相同；但有时会出现 2-3 周期的近似振荡，
        # 若当前区间在历史中出现过（且已迭代至少 2 轮）即判定收敛（同原实现）。
        if new_bkg_times in previous_bkg_times and iteration >= 2:
            bkg_times = new_bkg_times
            converged = True
            break
        # 完全不变的相邻两轮也视为收敛
        if bkg_times == new_bkg_times:
            bkg_times = new_bkg_times
            converged = True
            break
        previous_bkg_times.append(bkg_times)
        bkg_times = new_bkg_times
        if bkg_counts_fixed is not None:
            # 背景固定时，一轮即自洽（信号区间不再反馈背景）
            converged = True
            break
    else:
        warnings.warn(
            f"iterative_bayesian_blocks: 达到最大迭代次数 {max_iter} 仍未收敛",
            RuntimeWarning,
            stacklevel=2,
        )

    # 峰时刻：信号区间内的最大计数率箱中心
    i0 = int(np.clip(np.digitize(signal_tstart, left) - 1, 0, n - 1))
    i1 = int(np.clip(np.digitize(signal_tstop, left), 1, n))
    seg_rates = counts[i0:i1] / np.maximum(expo[i0:i1], 1e-12)
    peak = float(times[i0 + int(np.argmax(seg_rates))]) if seg_rates.size else t_lo

    return IterativeBBResult(
        bb_index=bb_index,
        block_left=block_left,
        block_right=block_right,
        block_rates=block_rates,
        bkg_counts=bkg_counts,
        signal_range=(signal_tstart, signal_tstop),
        peak=peak,
        n_iterations=iteration + 1,
        converged=converged,
        bkg_times=bkg_times,
        segmentation_exposure=segmentation_exposure,
        signal_range_status=signal_range_status,
    )


def txx_iterbkg(
    lc_src: EventDataBase | LightcurveDataBase | str | _Path,
    background: EventDataBase | LightcurveDataBase | str | _Path | None = None,
    *,
    alpha: Optional[float] = None,
    percent: float | Sequence[float] = (0.5, 0.9),
    p0: float = 0.05,
    poly: int = 2,
    buffer_blocks: int = 5,
    max_iter: int = 100,
    evt_binsize: float = 1.0,
    nsamples: int = 0,
    containment: float | Sequence[float] = 0.68,
    seed: Optional[int] = None,
    event_path: str | _Path | None = None,
    background_event_path: str | _Path | None = None,
    lightcurve_dir: str | _Path | None = None,
) -> dict:
    """迭代背景自洽贝叶斯块法计算 T100/T90/T50（burstcube 方法，分箱光变输入）。

    与 ``jinwu.timing.timescale.txx``（事件级、A&A 5.4 方法）互为独立方法学：

    - 本方法先在分箱光变上迭代拟合背景、做曝光加权贝叶斯块与显著性定界，
      再用背景扣除累积计数插值出各分位时长；
    - ``nsamples > 0`` 时，用 Poisson 重采样把 **整条流水线** 重跑得到
      时长统计误差（含块选择效应），并叠加时间分箱系统误差。
    - 通过 ``jinwu.ogip.data.timescale.compute(method='iterbkg')`` 使用，可与默认方法对比。

    参数
    ----
    lc_src : LightcurveData | EventData | str | Path
        源 EVT、已选事件对象或有可重放 EVT 的光变。使用 ``evt_binsize`` 重新计数。
    background : 同上，可选。按与源相同的绝对网格重新计数，保持各自 GTI，
        按 ``alpha`` 和有效曝光缩放为固定背景模式。
    event_path, background_event_path : 对应所选事件的 EVT 路径，可选。
    lightcurve_dir : 显式保留重新提取的源、背景光变的目录，可选。
    alpha : 源/背景缩放因子；未提供时尝试从元信息推断（同 ``bin_bblocks``）。
    percent : 分位（如 0.9 → T90）。
    nsamples : 重采样次数（0=不计算统计误差）。
    containment : 误差区间置信度。
    seed : 重采样随机种子。

    返回
    ----
    dict：键与 ``txx`` 兼容（``method/percent/txx/t50/t90/t100`` 及 ``*_err*``、
    ``*_tstart/_tstop`` 族），另含 ``peak``、``n_iterations``、``converged``、
    ``bb_edges_time``、``background_rate``、``background_model_counts``；
    以及 ``alpha``（源/背景缩放因子，无法推断或无背景时为 ``None``）和
    ``time_reference``（``"absolute"`` 表示各 ``*_tstart/_tstop`` 与
    ``peak`` 为绝对 MET——输入 timezero 非零；``"relative"`` 表示相对秒）。
    ``status='needs_review'`` / ``duration_scope='diagnostic_only'`` 表示峰未被
    两侧夹定或迭代未收敛；此时数值仅作条件诊断，不是可信的完整暴发时长。
    """
    from jinwu.ogip.bins import _resolve_alpha_for_src_bkg
    from jinwu.io.lightcurve import write_lc
    from jinwu.io.lightcurve import _decode_lc
    from jinwu.ogip.rebin import event_lightcurve_on_grid

    src = _resolve_duration_event(lc_src, event_path=event_path, role='lc_src')
    if background is None and background_event_path is not None:
        background = background_event_path
    bkg = None if background is None else _resolve_duration_event(
        background, event_path=background_event_path, role='background',
    )
    src_clock = _duration_time_reference(src, arg_name='lc_src')
    if bkg is not None:
        _require_matching_duration_clock(src_clock, _duration_time_reference(bkg, arg_name='background'))

    # Build the common grid in the source clock to avoid loss of precision in MET.
    zero = float(src.timezero or 0.0)
    if src.gti_start is not None and src.gti_stop is not None and len(src.gti_start):
        start, stop = float(np.min(src.gti_start)), float(np.max(src.gti_stop))
    else:
        raise ValueError('lc_src: event GTI is required to extract a duration light curve')
    edges = _duration_fixed_edges(start, stop, float(evt_binsize))

    def materialize(evt: EventDataBase, directory: _Path, role: str) -> LightcurveDataBase:
        template = LightcurveDataBase(
            path=evt.path, header=evt.header, meta=evt.meta, headers_dump=evt.headers_dump,
            timezero=zero, timezero_obj=src.timezero_obj, dt=float(evt_binsize),
        )
        curve = event_lightcurve_on_grid(evt, edges[:-1], edges[1:], template=template)
        prefix = _Path(evt.path).stem if evt.path is not None else "events"
        output = directory / f"{prefix}_txx_{role}_lc_{float(evt_binsize):g}s.lc"
        write_lc(curve, output)
        loaded = LightcurveDataBase(path=output, **_decode_lc(output))
        offset = float(loaded.timezero) - zero
        atol = max(1e-9, 2 * abs(np.spacing(float(loaded.timezero))))
        if not (
            np.allclose(np.asarray(loaded.bin_lo) + offset, edges[:-1], rtol=0, atol=atol)
            and np.allclose(np.asarray(loaded.bin_hi) + offset, edges[1:], rtol=0, atol=atol)
        ):
            raise ValueError(f"Duration light-curve grid did not survive FITS round-trip: {output}")
        return loaded

    if lightcurve_dir is None:
        with TemporaryDirectory(prefix='jinwu_txx_') as tmp:
            lc_obj = materialize(src, _Path(tmp), 'src')
            bkg_obj = None if bkg is None else materialize(bkg, _Path(tmp), 'bkg')
    else:
        directory = _Path(lightcurve_dir)
        directory.mkdir(parents=True, exist_ok=True)
        lc_obj = materialize(src, directory, 'src')
        bkg_obj = None if bkg is None else materialize(bkg, directory, 'bkg')

    warnings.warn(
        f"时标光变已从 EVT 在共同网格上按事件时间戳重新计数（请求箱宽 {evt_binsize:g} s）；"
        "建议保留同筛选条件的源和背景 EVT。 "
        f"Duration light curves were rebinned directly from EVT timestamps on a shared grid "
        f"(requested width {evt_binsize:g} s); keep source and background EVT with matching selections.",
        RuntimeWarning, stacklevel=2,
    )
    # Use the exact shared boundaries; the FITS reader restores the physical
    # grid via TIMEZERO and TIMEPIXR, independently for each product.
    left, right = edges[:-1] + zero, edges[1:] + zero
    counts = np.asarray(lc_obj.counts, dtype=float)
    expo = np.asarray(lc_obj.bin_exposure, dtype=float)
    alpha_val = None
    bkg_counts_fixed = None
    if bkg_obj is not None:
        alpha_val = _resolve_alpha_for_src_bkg(alpha, lc_obj, bkg_obj, context="txx_iterbkg")
        b_counts = np.asarray(bkg_obj.counts, dtype=float)
        b_expo = np.asarray(bkg_obj.bin_exposure, dtype=float)
        uncovered = np.flatnonzero((expo > 0.0) & (b_expo <= 0.0))
        if uncovered.size:
            raise ValueError(f"Background has no exposure in source target bin {uncovered[0]} (zero-based)")
        ratio = np.divide(expo, b_expo, out=np.zeros_like(expo), where=b_expo > 0.0)
        bkg_counts_fixed = float(alpha_val) * b_counts * ratio

    # ---- 用户分位 → 内部统一补 0.5/0.9（与 txx 口径一致）----
    if np.ndim(percent) == 0:
        user_percent = np.asarray([float(percent)])
    else:
        user_percent = np.asarray(list(percent), dtype=float)
    if np.any((user_percent <= 0.0) | (user_percent >= 1.0)):
        raise ValueError("percent 必须在 (0, 1) 内")
    core_percent = np.unique(np.concatenate([user_percent, [0.5, 0.9]]))

    def _run(src_counts: np.ndarray) -> IterativeBBResult:
        return iterative_bayesian_blocks(
            left, right, src_counts,
            exposure=expo,
            bkg_counts_fixed=bkg_counts_fixed,
            p0=p0, poly=poly, buffer_blocks=buffer_blocks, max_iter=max_iter,
        )

    result = _run(counts)

    # ---- 名义时长：T100=prominence 信号区间，分位区间由累积净计数插值 ----
    t100_start, t100_stop = result.signal_range
    intervals = {float(q): _quantile_interval(left, right, counts, result.bkg_counts, result.signal_range, float(q))
                 for q in core_percent}
    intervals[1.0] = (t100_start, t100_stop)  # 对应原实现 signal_range(1)

    def _vectors(quants: np.ndarray):
        dur = np.array([intervals[float(q)][1] - intervals[float(q)][0] for q in quants])
        t1 = np.array([intervals[float(q)][0] for q in quants])
        t2 = np.array([intervals[float(q)][1] for q in quants])
        return dur, t1, t2

    dur_nom, t1_nom, t2_nom = _vectors(core_percent)

    # ---- 分箱系统误差（名义口径：区间首尾箱半宽和）----
    def _sys_row(q: float) -> np.ndarray:
        t1q, t2q = intervals[float(q)]
        i0 = int(np.clip(np.digitize(t1q, left) - 1, 0, left.size - 1))
        i1 = int(np.clip(np.digitize(t2q, left), 0, left.size - 1))
        half_bins = 0.5 * (right[i0] - left[i0]) + 0.5 * (right[i1] - left[i1])
        return np.array([half_bins, half_bins])

    dur_err_sys_all = np.array([_sys_row(float(q)) for q in core_percent])

    # ---- 统计误差：整条流水线在 Poisson 重采样上重跑（捕获选择效应）----
    err_shape = (core_percent.size, 2)
    dur_err_stat_all = np.full(err_shape, np.nan)
    t1_err_stat_all = np.full(err_shape, np.nan)
    t2_err_stat_all = np.full(err_shape, np.nan)
    if nsamples and int(nsamples) > 0:
        # 均值模型：背景模型 + 信号区间内的块率模型（原实现 duration_error 的做法）
        mean_counts = result.bkg_counts.copy()
        block_edges_all = np.concatenate((result.block_left, [float(result.block_right[-1])]))
        idx_in = np.clip(np.digitize(0.5 * (left + right), block_edges_all) - 1, 0, result.block_rates.size - 1)
        block_model = result.block_rates[idx_in] * expo
        in_sig = (left >= t100_start) & (right <= t100_stop)
        mean_counts[in_sig] = block_model[in_sig]
        mean_counts = np.maximum(mean_counts, 0.0)

        rng = np.random.default_rng(None if seed is None else int(seed))
        containment_arr = np.atleast_1d(np.asarray(containment, dtype=float))
        samples = {k: np.empty((int(nsamples), core_percent.size)) for k in ("dur", "t1", "t2")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 重采样内的未收敛告警不逐条上报
            for s in range(int(nsamples)):
                fluct = rng.poisson(mean_counts).astype(float)
                r_s = _run(fluct)
                for i_q, q in enumerate(core_percent):
                    seg = _quantile_interval(left, right, fluct, r_s.bkg_counts, r_s.signal_range, float(q))
                    samples["dur"][s, i_q] = seg[1] - seg[0]
                    samples["t1"][s, i_q] = seg[0]
                    samples["t2"][s, i_q] = seg[1]

        # 误差 = 分位边界 - 中位数（原实现口径），取第一个置信度的半宽为 ± 误差。
        q_lo = float((1.0 - containment_arr[0]) / 2.0)
        q_hi = float(1.0 - (1.0 - containment_arr[0]) / 2.0)
        for i_q in range(core_percent.size):
            for key, out in (("dur", dur_err_stat_all), ("t1", t1_err_stat_all), ("t2", t2_err_stat_all)):
                med = float(np.quantile(samples[key][:, i_q], 0.5))
                lo = float(np.quantile(samples[key][:, i_q], q_lo)) - med
                hi = float(np.quantile(samples[key][:, i_q], q_hi)) - med
                out[i_q] = (lo, hi)

    # 总误差：统计与分箱系统误差正交相加（无统计误差时仅系统项）
    def _tot(stat_row: np.ndarray, sys_row: np.ndarray) -> np.ndarray:
        if np.all(np.isfinite(stat_row)):
            return np.sqrt(stat_row ** 2 + sys_row ** 2)
        return sys_row

    dur_err_tot_all = np.array([
        _tot(dur_err_stat_all[i], dur_err_sys_all[i]) for i in range(core_percent.size)
    ])

    def _pick(arr: np.ndarray) -> np.ndarray:
        idx = [int(np.where(np.isclose(core_percent, p))[0][0]) for p in user_percent]
        return arr[idx]

    def _scalar(q: float) -> int:
        return int(np.where(np.isclose(core_percent, q))[0][0])

    i50, i90 = _scalar(0.5), _scalar(0.9)
    nan_pair = np.array([np.nan, np.nan])
    nan_mat = np.full((user_percent.size, 2), np.nan)

    def _row(arr: np.ndarray, i: int) -> np.ndarray:
        return arr[i] if np.all(np.isfinite(arr[i])) else nan_pair

    seg_width = np.maximum(right - left, 1e-12)
    time_reference = (
        "absolute"
        if zero != 0.0
        else "relative"
    )
    return {
        "method": "iterbkg_bblocks_burstcube",
        "status": "completed" if result.converged else "needs_review",
        "duration_scope": "selected_signal_window" if result.converged else "diagnostic_only",
        "signal_range_status": result.signal_range_status,
        "alpha": (float(alpha_val) if alpha_val is not None else None),
        "time_reference": time_reference,
        "percent": user_percent,
        "txx": _pick(dur_nom),
        "txx_err": _pick(dur_err_tot_all),
        "txx_err_stat": _pick(dur_err_stat_all) if nsamples else nan_mat,
        "txx_err_sys": _pick(dur_err_sys_all),
        "txx1": _pick(t1_nom),
        "txx2": _pick(t2_nom),
        "txx1_err_stat": _pick(t1_err_stat_all) if nsamples else nan_mat,
        "txx2_err_stat": _pick(t2_err_stat_all) if nsamples else nan_mat,
        "t50": float(dur_nom[i50]),
        "t50_err": _row(dur_err_tot_all, i50),
        "t50_err_stat": _row(dur_err_stat_all, i50) if nsamples else nan_pair,
        "t50_err_sys": _row(dur_err_sys_all, i50),
        "t50_tstart": float(t1_nom[i50]),
        "t50_tstop": float(t2_nom[i50]),
        "t90": float(dur_nom[i90]),
        "t90_err": _row(dur_err_tot_all, i90),
        "t90_err_stat": _row(dur_err_stat_all, i90) if nsamples else nan_pair,
        "t90_err_sys": _row(dur_err_sys_all, i90),
        "t90_tstart": float(t1_nom[i90]),
        "t90_tstop": float(t2_nom[i90]),
        "t100": float(t100_stop - t100_start),
        "t100_err": nan_pair,
        "t100_tstart": float(t100_start),
        "t100_tstop": float(t100_stop),
        "burst_tstart": float(t100_start),
        "burst_tstop": float(t100_stop),
        "peak": float(result.peak),
        "n_iterations": int(result.n_iterations),
        "converged": bool(result.converged),
        "segmentation_exposure": result.segmentation_exposure,
        "bb_edges_time": np.concatenate((result.block_left, [float(result.block_right[-1])])),
        "background_rate": result.bkg_counts / seg_width,
        "background_model_counts": result.bkg_counts,
    }
