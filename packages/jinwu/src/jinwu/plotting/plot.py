# -*- coding: utf-8 -*-
"""
jinwu.plotting.plot

只负责绘图（plot-only）。本模块提供对 OGIP 数据的基础可视化：
- PHA 能谱图（EP/WXT、Swift/BAT 等）
- 光变曲线（支持单能段与多能段）

与 jinwu.ogip.data / jinwu.io 的数据类和读取器配合使用：
- 接受 PhaData / LightcurveData 直接绘图；
- 也可传入路径，内部自动读取并路由；
- 一切筛选/切片/重采样逻辑请放在其他模块完成后再调用这里的绘图。

"""

from __future__ import annotations
from PIL import Image
from typing import Optional, Union, List, Tuple, Any, Sequence, Literal
from math import ceil
from pathlib import Path
from shutil import copyfile
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory, gettempdir
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from astropy.io import fits
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from jinwu.integrations.xspec.session import xspec_session
from jinwu.io import readfits
from jinwu.plotting.libogip import (
    _render_event_txx, _render_lightcurve, _render_spectrum, _require_event,
)
from jinwu.plotting.plotstyle import (
    _overlay_style, apply_style, fit_panel_aspect, format_math_label, get_style, place_legend,
    resolve_layout, save_figure, set_plot_title,
)

PathLike = Union[str, Path]

__all__ = [
    "plot_spectrum",
    "plot_lightcurve",
    "plot_event_txx",
    "plotfit",
]


# ----------------------------
# 内部小工具
# ----------------------------

def _safe_filename_token(value: Any) -> str:
    """Return a portable filename component without changing display labels."""
    from jinwu.utils.provenance import safe_filename_token

    return safe_filename_token(value)


def _place_lightcurve_fit_labels(
    ax1, result, t_plot, y_plot, yerr_plot, t_arr, *,
    show_norm_in_labels=False, label_num_candidates=80,
    label_padding_px=3, label_min_gap_px=2, label_fontsize=None,
) -> None:
    """Place slope and break labels on an already plotted lightcurve fit.

    Called by ``LightcurveFitter.plot_fit`` after its positive-data mask and
    logarithmic axes are established. Times keep the caller's time units;
    rates or fluxes keep the plotted data units. Searches and padding use
    display pixels, candidate count controls the vertical search, and font size
    is in points. ``ax1`` receives artists in place; the return value is None.
    ``result`` supplies model parameters and errors; the three plotted arrays
    describe data obstacles, with ``t_arr`` providing the original time span
    fallback. Parameter formatting, obstacles and collision search form
    one plotting responsibility, independent of fitting and residual plots.
    The existing horizontal anchors and candidate scoring are preserved.
    """
    fig = ax1.figure
    fig.canvas.draw()  # Render once before measuring axes and data obstacles.
    # 构建障碍物（数据点与误差棒的显示空间包围盒）
    def _build_obstacles(ax, xs, ys, yerrs, pad_px: int):
        obstacles = []
        if len(xs) == 0:
            return obstacles
        # 以像素度量，给每个点一个固定的水平半宽
        half_w = max(pad_px, 4)
        for i in range(len(xs)):
            x = xs[i]
            y = ys[i]
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            # 误差棒竖向范围
            if yerrs is None:
                y_low, y_high = y, y
            else:
                err_i = yerrs[i]
                if np.ndim(err_i) == 0:
                    y_low, y_high = y - err_i, y + err_i
                else:
                    # 允许 [lo, hi] 非对称
                    if len(err_i) == 2:
                        y_low, y_high = y - err_i[0], y + err_i[1]
                    else:
                        y_low, y_high = y, y
            # 转到显示坐标
            p_low = ax.transData.transform((x, max(y_low, np.finfo(float).tiny)))
            p_mid = ax.transData.transform((x, max(y, np.finfo(float).tiny)))
            p_high = ax.transData.transform((x, max(y_high, np.finfo(float).tiny)))
            # 垂直包络
            y0 = min(p_low[1], p_high[1])
            y1 = max(p_low[1], p_high[1])
            # 水平给定固定半宽
            x0 = p_mid[0] - half_w
            x1 = p_mid[0] + half_w
            # padding
            x0 -= pad_px
            x1 += pad_px
            y0 -= pad_px
            y1 += pad_px
            obstacles.append((x0, y0, x1, y1))
        return obstacles

    def _overlap(a, b):
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    def _area(a):
        return max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])

    def _intersect(a, b):
        x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
        x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
        if x1 <= x0 or y1 <= y0:
            return (0,0,0,0)
        return (x0, y0, x1, y1)

    def _text_bbox(ax, s: str, xdata: float, ydata: float):
        # 获取在数据坐标 (xdata,ydata) 放置文本 s 的显示坐标包围盒
        txt = ax.text(xdata, ydata, s, fontsize=label_fontsize, transform=ax.transData)
        try:
            fig.canvas.draw()
            bb = txt.get_window_extent()
            bbox = (bb.x0, bb.y0, bb.x1, bb.y1)
        finally:
            txt.remove()
        # 加 padding
        return (bbox[0]-label_padding_px, bbox[1]-label_padding_px,
                bbox[2]+label_padding_px, bbox[3]+label_padding_px)

    def _score(bbox, obstacles, occupied, axes_win):
        # 评分：优先无重叠；其次窗口溢出像素最小；再按重叠面积最小
        # 统计与障碍/已占用重叠
        overlap_cnt = 0
        overlap_area = 0.0
        for ob in obstacles:
            if _overlap(bbox, ob):
                overlap_cnt += 1
                overlap_area += _area(_intersect(bbox, ob))
        for oc in occupied:
            if _overlap(bbox, oc):
                overlap_cnt += 1
                overlap_area += _area(_intersect(bbox, oc))
        # 轴窗口外溢像素
        overflow = 0.0
        if bbox[0] < axes_win.x0:
            overflow += (axes_win.x0 - bbox[0])
        if bbox[2] > axes_win.x1:
            overflow += (bbox[2] - axes_win.x1)
        if bbox[1] < axes_win.y0:
            overflow += (axes_win.y0 - bbox[1])
        if bbox[3] > axes_win.y1:
            overflow += (bbox[3] - axes_win.y1)
        # 返回元组用于排序
        return (overlap_cnt, overflow, overlap_area)

    def _find_best_y(ax, s: str, x_fixed: float, y_candidates: np.ndarray, obstacles, occupied, axes_win):
        best = None
        for y in y_candidates:
            bbox = _text_bbox(ax, s, x_fixed, y)
            # 与已占用最小间隔要求
            gap_ok = True
            for oc in occupied:
                # 扩张对比框实现最小间隙
                exp = (oc[0]-label_min_gap_px, oc[1]-label_min_gap_px, oc[2]+label_min_gap_px, oc[3]+label_min_gap_px)
                if _overlap(bbox, exp):
                    gap_ok = False
                    break
            if not gap_ok:
                continue
            score = _score(bbox, obstacles, occupied, axes_win)
            if (best is None) or (score < best[0]):
                best = (score, y, bbox)
        return best[1:] if best is not None else (None, None)

    # 仅使用正值数据构建障碍
    obstacles = _build_obstacles(ax1, t_plot, y_plot, yerr_plot, label_padding_px)
    occupied_bboxes = []

    # 当前轴窗口（显示坐标）
    axes_win = ax1.get_window_extent()

    # y 候选（对数均匀）
    y_min, y_max = ax1.get_ylim()
    y_min = max(y_min, np.finfo(float).tiny)
    if y_max <= y_min:
        y_max = y_min * 10.0
    y_candidates = np.logspace(np.log10(y_min*1.02), np.log10(y_max/1.02), max(5, label_num_candidates))

    # 构造标签文本（仅 α 与 t_break，norm 可选）
    vals = np.asarray(result.params)
    names = list(result.param_names)
    if result.errors_lower is not None and result.errors_upper is not None:
        lo = np.asarray(result.errors_lower)
        up = np.asarray(result.errors_upper)
    elif result.errors is not None:
        lo = up = np.asarray(result.errors)
    else:
        lo = np.array([None]*len(vals), dtype=object)
        up = np.array([None]*len(vals), dtype=object)

    def _find_param(name):
        if name in names:
            i = names.index(name)
            return vals[i], (lo[i] if i < lo.size else None), (up[i] if i < up.size else None)
        return None

    # 构造模型特异的段与折断
    tmin_seg = np.min(t_plot) if t_plot.size>0 else np.min(t_arr[t_arr>0])
    tmax_seg = np.max(t_plot) if t_plot.size>0 else np.max(t_arr)
    tmin_seg = max(tmin_seg, np.finfo(float).tiny)

    def _geom_mean(a, b):
        a = max(a, np.finfo(float).tiny)
        b = max(b, np.finfo(float).tiny)
        return 10**((np.log10(a)+np.log10(b))/2.0)

    model_name = result.model_name
    # labels_to_place: list of tuples (text, x_fixed)
    labels_to_place = []

    # 内部 mathtext 格式化（不含外层 $...$，用单反斜杠）
    def _fmt(name_math_inner: str, val: float, lo: float | None, up: float | None) -> str:
        return format_math_label(name_math_inner, val, lo, up)

    def _alpha_label(idx_name, subscript: str | None = None):
        # 构造 mathtext：单反斜杠在最终字符串中
        mname = "\\alpha" if not subscript else f"\\alpha_{{{subscript}}}"
        p = _find_param(idx_name)
        if p is None:
            return None
        v, lo_i, up_i = p
        return _fmt(mname, v, lo_i, up_i)

    def _tbreak_label(n: int | None = None):
        if n is None:
            key = 't_break'
            sub = '\\mathrm{break}'
        else:
            key = f't_break{n}'
            sub = f'\\mathrm{{break}}{n}'
        p = _find_param(key)
        if p is None:
            return None
        v, lo_i, up_i = p
        return _fmt(f't_{{{sub}}}', v, lo_i, up_i)

    # Powerlaw: 仅一个斜率 α
    if model_name == 'powerlaw':
        s = _alpha_label('index')
        if s is not None:
            x_fixed = _geom_mean(tmin_seg, tmax_seg)
            labels_to_place.append((s, x_fixed))

    # Broken powerlaw: 两段 α1, α2 + t_break
    if model_name in ('broken_powerlaw', 'smoothly_broken_powerlaw'):
        tb = _find_param('t_break')
        if tb is not None:
            tb_val = tb[0]
            # α1
            s1 = _alpha_label('index1', '1')
            if s1 is not None and np.isfinite(tb_val) and tb_val>tmin_seg:
                labels_to_place.append((s1, _geom_mean(tmin_seg, tb_val)))
            # α2
            s2 = _alpha_label('index2', '2')
            if s2 is not None and np.isfinite(tb_val) and tb_val<tmax_seg:
                labels_to_place.append((s2, _geom_mean(tb_val, tmax_seg)))
            # t_break 标签（x 固定为 tb）
            s_tb = _tbreak_label()
            if s_tb is not None and np.isfinite(tb_val):
                labels_to_place.append((s_tb, max(tb_val, np.finfo(float).tiny)))

    # Double broken powerlaw 及其平滑版: 三段 α1,α2,α3 + t_break1, t_break2
    if model_name in ('double_broken_powerlaw', 'smoothly_double_broken_powerlaw'):
        tb1 = _find_param('t_break1')
        tb2 = _find_param('t_break2')
        tb1_val = tb1[0] if tb1 is not None else None
        tb2_val = tb2[0] if tb2 is not None else None
        # α1
        s1 = _alpha_label('index1', '1')
        if s1 is not None and tb1_val is not None and np.isfinite(tb1_val) and tb1_val>tmin_seg:
            labels_to_place.append((s1, _geom_mean(tmin_seg, tb1_val)))
        # α2
        s2 = _alpha_label('index2', '2')
        if s2 is not None and (tb1_val is not None) and (tb2_val is not None) \
            and np.isfinite(tb1_val) and np.isfinite(tb2_val) and (tb2_val>tb1_val):
            labels_to_place.append((s2, _geom_mean(tb1_val, tb2_val)))
        # α3
        s3 = _alpha_label('index3', '3')
        if s3 is not None and tb2_val is not None and np.isfinite(tb2_val) and (tmax_seg>tb2_val):
            labels_to_place.append((s3, _geom_mean(tb2_val, tmax_seg)))
        # t_break1, t_break2 标签
        s_tb1 = _tbreak_label(1)
        if s_tb1 is not None and tb1_val is not None and np.isfinite(tb1_val):
            labels_to_place.append((s_tb1, max(tb1_val, np.finfo(float).tiny)))
        s_tb2 = _tbreak_label(2)
        if s_tb2 is not None and tb2_val is not None and np.isfinite(tb2_val):
            labels_to_place.append((s_tb2, max(tb2_val, np.finfo(float).tiny)))

    if show_norm_in_labels and model_name in (
        'powerlaw', 'broken_powerlaw', 'smoothly_broken_powerlaw',
        'double_broken_powerlaw', 'smoothly_double_broken_powerlaw',
    ):
        p = _find_param('norm')
        if p is not None:
            s = _fmt(r'\mathrm{norm}', p[0], p[1], p[2])
            labels_to_place.append((s, _geom_mean(tmin_seg, tmax_seg)))

    # 分离 α 标签和 t_break 标签进行不同处理
    alpha_labels = []
    tbreak_labels = []
    other_labels = []
    for s, x_fixed in labels_to_place:
        if '\\alpha' in s:
            alpha_labels.append((s, x_fixed))
        elif 'break' in s:
            tbreak_labels.append((s, x_fixed))
        else:
            other_labels.append((s, x_fixed))

    # 处理 norm 等其他标签（保持原逻辑）
    for s, x_fixed in other_labels:
        y_best, bbox_best = _find_best_y(ax1, s, x_fixed, y_candidates, obstacles, occupied_bboxes, axes_win)
        if y_best is None:
            y_best = y_candidates[len(y_candidates)//2]
            bbox_best = _text_bbox(ax1, s, x_fixed, y_best)
        txt = ax1.text(
            x_fixed, y_best, s,
            transform=ax1.transData,
            fontsize=label_fontsize,
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=mpl.rcParams['axes.facecolor'], alpha=0.75),
            clip_on=True,
        )
        occupied_bboxes.append(bbox_best)

    # 处理 t_break 标签：绘制竖直虚线，标签固定在下方 1/5 纵轴高度
    y_min_log, y_max_log = ax1.get_ylim()
    y_span_log = np.log10(y_max_log) - np.log10(y_min_log)
    y_tbreak_offset = 0.2  # 从底部 20% (1/5) 位置
    y_tbreak = 10**(np.log10(y_min_log) + y_tbreak_offset * y_span_log)

    for s, x_fixed in tbreak_labels:
        # 绘制竖直虚线
        ax1.axvline(x_fixed, color=get_style()['palette']['reference'], linestyle='--', alpha=0.6)
        # 标签放在固定 y 位置
        bbox_best = _text_bbox(ax1, s, x_fixed, y_tbreak)
        txt = ax1.text(
            x_fixed, y_tbreak, s,
            transform=ax1.transData,
            fontsize=label_fontsize,
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=mpl.rcParams['axes.facecolor'], alpha=0.75),
            clip_on=True,
        )
        occupied_bboxes.append(bbox_best)

    # 处理 α 标签：放在拟合线附近，距离在 1/8~1/4 纵轴高度之间
    # 对每个 α 标签，在拟合线上下 1/8~1/4 纵轴范围内搜索
    offset_min = 0.125  # 1/8
    offset_max = 0.25   # 1/4

    for s, x_fixed in alpha_labels:
        # 计算拟合线在 x_fixed 处的 y 值（使用 result.evaluate）
        fit_y = None
        if result.model is not None:
            try:
                fit_y_raw = result.evaluate(x_fixed)
                # 确保返回标量
                fit_y = float(np.asarray(fit_y_raw).item()) if np.asarray(fit_y_raw).size == 1 else None
            except Exception:
                # A custom model can evaluate the plotted array but reject a
                # singleton input; labels then use the existing global search.
                pass

        if fit_y is None or not np.isfinite(fit_y) or fit_y <= 0:
            # 回退：使用全局 y 候选
            y_best, bbox_best = _find_best_y(ax1, s, x_fixed, y_candidates, obstacles, occupied_bboxes, axes_win)
            if y_best is None:
                y_best = y_candidates[len(y_candidates)//2]
                bbox_best = _text_bbox(ax1, s, x_fixed, y_best)
        else:
            # 在拟合线附近搜索：对数空间偏移 ±(1/8~1/4)纵轴高度
            fit_y_log = np.log10(fit_y)
            # 生成候选 y：拟合线上下各 offset_min~offset_max 范围
            offset_range = np.linspace(-offset_max, -offset_min, label_num_candidates//4).tolist() + \
                           np.linspace(offset_min, offset_max, label_num_candidates//4).tolist()
            alpha_y_candidates = [10**(fit_y_log + off * y_span_log) for off in offset_range]
            # 确保在轴范围内
            alpha_y_candidates = [y for y in alpha_y_candidates if y_min_log <= y <= y_max_log]
            if not alpha_y_candidates:
                alpha_y_candidates = [fit_y]

            y_best, bbox_best = _find_best_y(ax1, s, x_fixed, np.array(alpha_y_candidates),
                                             obstacles, occupied_bboxes, axes_win)
            if y_best is None:
                # 回退：直接放在拟合线位置
                y_best = fit_y
                bbox_best = _text_bbox(ax1, s, x_fixed, y_best)

        txt = ax1.text(
            x_fixed, y_best, s,
            transform=ax1.transData,
            fontsize=label_fontsize,
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=mpl.rcParams['axes.facecolor'], alpha=0.75),
            clip_on=True,
        )
        occupied_bboxes.append(bbox_best)


# ----------------------------
# OGIP 绘图入口
# ----------------------------

def _load_plot_file(
    src: Any, kind: Literal["pha", "lc", "evt"], *, path_label: str = "路径",
) -> Any:
    """Resolve a path input, keeping loaded objects and HDULists as given."""
    if not isinstance(src, (str, Path)) or getattr(src, "kind", None) == kind:
        return src
    apply_style()
    obj = readfits(src, kind=kind)
    if getattr(obj, "kind", None) != kind:
        raise ValueError(f"提供的{path_label}看起来不是 {kind.upper()}：{src}")
    return obj


def plot_spectrum(
    src: Union[Any, PathLike, fits.HDUList],
    *,
    ax: Optional[Axes] = None,
    ykind: str = "rate",  # "rate" 或 "counts"
    show_errorbar: bool = True,
    color: Optional[str] = None,
    label: Optional[str] = None,
    title: Optional[str] = None,
    grid: bool = True,
    out: Optional[PathLike] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Axes:
    """绘制 OGIP PHA 能谱。

    参数
    - src: 可为 PhaData 或 PHA 文件路径（或已打开的 HDUList）。
    - ykind: "rate" 时优先 COUNTS/EXPOSURE，"counts" 时直接 COUNTS。
    - grid: 是否显示网格线；默认跟随统一样式（rcParams），False 显式关闭。
    - out: 若提供路径，则保存图片（不做任何非绘图处理）。
    - figsize: 新建图的画布宽高（英寸）。传入 ax 时沿用其画布。
    """
    return _render_spectrum(
        _load_plot_file(src, "pha"), ax=ax, ykind=ykind,
        show_errorbar=show_errorbar, color=color, label=label, title=title, grid=grid, out=out,
        figsize=figsize,
    )


# ----------------------------
# 光变曲线绘图
# ----------------------------

def plot_lightcurve(
    src: Union[Any, PathLike, fits.HDUList],
    *,
    ax: Optional[Axes] = None,
    srcname: Optional[str] = None,
    T0: Optional[float] = None,
    ykind: Literal['auto', 'rate', 'counts', 'flux'] = 'auto',  # auto: 根据 is_rate 自动选择；flux 需要外部提供 flux_array 或从 spectrum 反演
    multiband: Union[bool, str] = "auto",  # auto: 若 value 为 (N,M) 则分面
    color: Optional[str] = None,
    label: Optional[str] = None,
    title: Optional[str] = None,
    grid: bool = True,
    out: Optional[PathLike] = None,
    flux_array: Optional[np.ndarray] = None,
    fmt: Optional[str] = None,
    show_bin_width: bool = False,
    stairs: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
    **artist_kwargs: Any,
) -> Union[Axes, List[Axes]]:
    """绘制光变曲线（单能段或多能段）。

    参数
    - src: 可为 LightcurveData 或 LC 文件路径（或 HDUList）。
    - srcname: 源名称（源昵称），若提供则在标题/标签中显示
    - T0: 保留兼容；不修改时间数组或时间标签。
    - ykind: "rate" 或 "counts" 或 "flux"；auto 时根据 is_rate 自动选择
    - multiband: True/"auto" 时若 value 为 (N,M) 则按行分面绘制
    - color: 线条颜色
    - label: 数据标签
    - title: 图表标题（若为 None 则自动生成）
    - grid: 是否显示网格线；默认跟随统一样式（rcParams），False 显式关闭
    - out: 若提供路径，则保存图片
    - flux_array: 若 ykind='flux' 需要手动提供 flux 数组；自动反演为未来实现
    - fmt: Matplotlib format for points or lines. Additional artist keywords
      are passed to Matplotlib.
    - show_bin_width: draw horizontal error bars using the data object's
      explicit bin bounds, or its bin widths in seconds if bounds are absent.
    - stairs: draw the bin values on their recorded intervals, leaving gaps
      between disjoint bins. Requires bin geometry in the lightcurve object.
    - HDUList 转换 counts/rate 需要 TIMEDEL（秒），有 FRACEXP 时乘有效曝光比例。
      缺少曝光时明确报错；LightcurveData 保留原生单位回退行为。

    说明
    - 对于从 join() 得到的多条 LC，横轴使用 "Time since <TIMEZERO_0>" 格式
    - 自动标注仪器名称（从 TELESCOP 字段）
    - 若多条 LC 有不同的 timezero，会在图上标注
    """
    return _render_lightcurve(
        _load_plot_file(src, "lc"), ax=ax, srcname=srcname, T0=T0, ykind=ykind,
        multiband=multiband, color=color, label=label, title=title, grid=grid,
        out=out, flux_array=flux_array, fmt=fmt, show_bin_width=show_bin_width,
        stairs=stairs, figsize=figsize, **artist_kwargs,
    )


def plot_event_txx(
    src: Union[Any, PathLike],
    txx_result: dict,
    *,
    background: Optional[Union[Any, PathLike]] = None,
    alpha: Optional[float] = None,
    srcname: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    out: Optional[PathLike] = None,
    timezero: Optional[Any] = None,
    min_t100_bins: int | None = None,
    focus_t100: bool = False,
    t100_context_fraction: float = 0.25,
    forpaper: bool = False,
    for_paper: Optional[bool] = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """可视化事件 Txx 结果：Source/Background + Bayesian Blocks 风格图。

    参数
    - src: EventData 或事件文件路径。
    - txx_result: `ops.txx` 返回字典。
    - background: 背景 EventData 或路径；若提供则优先使用真实背景事件绘图。
    - alpha: 背景缩放系数；若缺省，将尝试从结果或数据自动估计。
    - srcname: 图中显示的源名称（缺省时自动从元信息推断）。
    - timezero: 时间零点。支持数值秒（与事件时间同标尺）或 astropy.time.Time。
    - out: 若提供路径则保存图片。
    - min_t100_bins: T100 内诊断光变的最少 bin 数。给定时会减小分箱以满足该要求。
    - focus_t100: 是否将图的横轴聚焦到 T100 及两侧少量上下文。默认显示
      全部分析时段。
    - t100_context_fraction: T100 两侧显示的上下文比例。
    - forpaper: 使用双面板论文版式。移除原始 counts 面板，保留净计数率和
      Bayesian-block 面板，字号与图例跟随当前样式。默认 ``False``
      保持三面板诊断图和既有返回顺序 ``(counts_axis, rate_axis)``；论文
      版返回 ``(rate_axis, block_axis)``。
    - for_paper: ``forpaper`` 的兼容别名；两者指定为冲突值时抛出错误。
    """

    apply_style()
    if for_paper is not None:
        if forpaper and bool(for_paper) is not bool(forpaper):
            raise ValueError("forpaper and for_paper specify conflicting plot modes")
        forpaper = bool(for_paper)

    evt = _require_event(_load_plot_file(src, "evt"))
    bkg_evt = None
    if background is not None:
        bkg_evt = _require_event(
            _load_plot_file(background, "evt", path_label=" background "), background=True,
        )
    return _render_event_txx(
        evt, txx_result, bkg_evt=bkg_evt, alpha=alpha, srcname=srcname, title=title,
        figsize=figsize, out=out, timezero=timezero, min_t100_bins=min_t100_bins,
        focus_t100=focus_t100, t100_context_fraction=t100_context_fraction, forpaper=forpaper,
    )


def _safe_xspec_plot_command(plot, *panels: str) -> None:
    try:
        plot(*panels)
    except Exception:
        if "eeufspec" not in panels:
            raise
        plot(*("eeuf" if panel == "eeufspec" else panel for panel in panels))


def _xspec_plot_groups(xspec_module) -> int:
    try:
        return max(1, int(xspec_module.AllData.nSpectra))
    except Exception:
        return 1


def _xspec_plot_arrays(xspec_module, command: str, *, model: bool) -> list[dict[str, np.ndarray]]:
    _safe_xspec_plot_command(xspec_module.Plot, command)
    arrays = []
    for group in range(1, _xspec_plot_groups(xspec_module) + 1):
        item = {
            "x": np.asarray(xspec_module.Plot.x(group), dtype=float),
            "y": np.asarray(xspec_module.Plot.y(group), dtype=float),
            "xerr": np.asarray(xspec_module.Plot.xErr(group), dtype=float),
            "yerr": np.asarray(xspec_module.Plot.yErr(group), dtype=float),
        }
        if model:
            try:
                item["model"] = np.asarray(xspec_module.Plot.model(group), dtype=float)
            except Exception:
                item["model"] = np.asarray([], dtype=float)
        arrays.append(item)
    return arrays


def _same_length_mask(*arrays: np.ndarray) -> np.ndarray:
    if not arrays:
        return np.asarray([], dtype=bool)
    size = min(array.size for array in arrays)
    if size == 0:
        return np.asarray([], dtype=bool)
    return np.ones(size, dtype=bool)


def _finite_xy_mask(item: dict[str, np.ndarray], *, include_model: bool = False, positive_y: bool = False) -> tuple[np.ndarray, int]:
    """Return a finite, positive-x plot mask for one XSPEC plot item."""
    model = item.get("model", np.asarray([], dtype=float)) if include_model else None
    arrays = [item["x"], item["y"], item["xerr"], item["yerr"]]
    if model is not None:
        arrays.append(model)
    mask = _same_length_mask(*arrays)
    size = mask.size
    if size == 0:
        return mask, size
    mask &= (
        np.isfinite(item["x"][:size])
        & np.isfinite(item["y"][:size])
        & np.isfinite(item["xerr"][:size])
        & np.isfinite(item["yerr"][:size])
        & (item["x"][:size] > 0)
    )
    if model is not None:
        mask &= np.isfinite(model[:size])
        if positive_y:
            mask &= (item["y"][:size] > 0) & (model[:size] > 0)
    return mask, size


def _draw_plot_errorbar(ax, item: dict[str, np.ndarray], mask: np.ndarray, *,
                       color: str, label: str | None, marker: str = "o", plot_kwargs=None):
    """Draw one XSPEC series, preserving explicit artist options over defaults."""
    options = dict(plot_kwargs or {})
    fmt = options.pop("fmt", None)
    if fmt is None:
        options.setdefault("color", color)
        options.setdefault("marker", marker)
        options.setdefault("linestyle", "none")
    size = mask.size
    return ax.errorbar(
        item["x"][:size][mask],
        item["y"][:size][mask],
        xerr=item["xerr"][:size][mask],
        yerr=item["yerr"][:size][mask],
        fmt=fmt if fmt is not None else "",
        label=label,
        **options,
    )


#: plottype 支持的面板令牌 -> (XSPEC/绘图命令, Y 轴标签, 是否含模型曲线)
_PLOT_PANELS: dict[str, tuple[str, str, bool]] = {
    "ldata": ("ldata", r"$|\mathrm{data}|$ [ct s$^{-1}$ keV$^{-1}$]", True),
    "eeufspec": ("eeufspec", r"$E^2 N(E)$ [keV cm$^{-2}$ s$^{-1}$]", True),
    "eeuf": ("eeuf", r"$E^2 N(E)$ [keV cm$^{-2}$ s$^{-1}$]", True),
    "delchi": ("delchi", r"(data$-$model)/error", False),
    "ratio": ("ratio", r"data/model", False),
}


def _parse_plot_panels(plottype: str) -> list[str]:
    """把 ``"ldata_eeufspec_delchi"`` 这类 plottype 解析成面板令牌列表。"""
    tokens = [token for token in re.split(r"[+_ \-]+", plottype.lower()) if token]
    panels = [token for token in tokens if token in _PLOT_PANELS]
    return panels or ["ldata", "eeufspec", "delchi"]


def _save_native_xspec_plot(plot, panels: list[str], commands: tuple[str, ...], output: Path, dpi: int) -> None:
    """Close the PGPLOT file device before publishing PS or rasterizing it."""
    format_name = output.suffix[1:].lower()
    if format_name != "ps" and dpi <= 0:
        raise ValueError("XSPEC raster output requires a positive dpi")

    device = plot.device
    device_type = device.lower().rsplit("/", 1)[-1]
    display_devices = {
        "", "none", "null", "xw", "xs", "xwindow", "xserve", "xt", "xterm", "tk",
        "xd", "xdisp", "tek4010", "gf", "retro", "tk4100", "vt125",
    }
    if device_type not in display_devices:
        # Reopening a file device through Plot.device can truncate its existing output.
        raise RuntimeError("Close the active XSPEC plot device with Plot.device = '/null' before exporting")

    # PyXspec splits the file device string on whitespace, even for quoted paths.
    temp_root = gettempdir()
    if any(character.isspace() for character in temp_root):
        temp_root = "/tmp"
    with TemporaryDirectory(prefix="jinwu-xspec-", dir=temp_root) as temporary:
        ps_file = Path(temporary) / "plot.ps"
        axis, x_log, y_log = plot.xAxis, plot.xLog, plot.yLog
        previous_commands = plot.commands
        try:
            plot.device = f"{ps_file}/cps"
            plot.xAxis = "keV"
            plot.xLog = True
            plot.yLog = True
            if commands:
                plot.commands = commands
            _safe_xspec_plot_command(plot, *panels)
        finally:
            # The numeric BoundingBox and EOF are emitted only when PGPLOT closes /cps.
            plot.device = "/null"
            plot.xAxis, plot.xLog, plot.yLog = axis, x_log, y_log
            if commands:
                plot.commands = previous_commands
            if device != "/null":
                plot.device = device or "none"

        if not ps_file.is_file():
            raise RuntimeError("XSPEC 未生成 PostScript 文件")

        with TemporaryDirectory(prefix=".jinwu-plot-", dir=output.parent) as staging:
            staged = Path(staging) / output.name
            if format_name == "ps":
                copyfile(ps_file, staged)
            else:
                try:
                    with Image.open(ps_file) as image:
                        # EPS dimensions are in points. Render at or above the target dpi.
                        size = tuple(max(1, round(points * dpi / 72)) for points in image.size)
                        image.load(scale=ceil(dpi / 72))
                        raster = image.convert("RGB")
                    if raster.size != size:
                        raster = raster.resize(size, Image.LANCZOS)
                    # /cps rotates the drawing on the PS page. Use an upright raster.
                    raster = raster.transpose(Image.ROTATE_270)
                    if format_name in ("jpg", "jpeg"):
                        raster.save(staged, "JPEG", quality=95, dpi=(dpi, dpi))
                    else:
                        raster.save(staged, format_name.upper(), dpi=(dpi, dpi))
                except (OSError, ValueError, KeyError, CalledProcessError) as exc:
                    raise RuntimeError(f"XSPEC绘图转换失败: {exc}") from exc
            staged.replace(output)


@xspec_session()
def plotfit(
    srcname: str,
    instname: str,
    group_min: int,
    modelname: str,
    redshift: float = 0.0,
    plottype: str = "ldata_eeufspec_delchi",
    outputdir: Optional[Path | str] = None,
    backend: str = "matplotlib",
    output_format: str = "png",
    dpi: int = 300,
    density: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    *,
    spectrum_labels: Sequence[str] | None = None,
    statistic_label: str | None = None,
    **kwargs
) -> Tuple[Optional[Path], Optional[Figure]]:
    """
    XSPEC 光谱拟合结果绘图
    Matplotlib 面板共享对数能量横轴。计数谱和展开谱采用对数纵轴，残差和比值采用线性纵轴。

    参数:
        srcname: 源名称
        instname: 仪器名称
        group_min: 分组最小计数
        modelname: 模型名称
        redshift: 红移（默认0.0）
        plottype: 面板组合，``_``/``+`` 分隔的令牌：
            ldata / eeufspec(或 eeuf) / delchi / ratio。
            默认 ``ldata_eeufspec_delchi`` 三面板。
        outputdir: 输出目录（默认当前目录）
        backend: 绘图后端，'matplotlib'或'xspec'。使用 'xspec' 导出前需关闭已打开的文件设备。
        output_format: 输出格式，'png'、'jpg'等。xspec 后端直接导出 'ps'，
            转换位图需安装 Ghostscript。
        dpi: 输出分辨率（默认300）
        density: dpi 的旧别名，仅为兼容保留；与 dpi 同给时以 dpi 为准。
        figsize: 新图尺寸；缺省采用 paper_style 画布，否则按面板数自动计算。
        spectrum_labels: Matplotlib 逐谱短标签，顺序与 XSPEC 谱编号一致。
            多谱未指定时用 Spectrum 1、Spectrum 2 等编号。
        statistic_label: Matplotlib 标题采用的统计量标签。
        **kwargs: 其他绘图参数（title/xlabel/ylabel/label）

    返回:
        (输出文件路径, matplotlib Figure对象；xspec 后端时 fig 为 None)

    示例:
        >>> path, fig = plotfit(
        ...     srcname="WXT_test",
        ...     instname="WXT",
        ...     group_min=1,
        ...     modelname="tbabs*ztbabs*cflux*powerlaw",
        ...     redshift=5.47,
        ...     outputdir="output"
        ... )
    """
    import xspec

    apply_style()
    if density is not None and dpi == 300:
        dpi = int(density)

    if outputdir is None:
        outputdir = Path.cwd()
    else:
        outputdir = Path(outputdir)

    outputdir.mkdir(parents=True, exist_ok=True)

    panels = _parse_plot_panels(plottype)
    plot_tag = "_".join(panels)
    redshiftstr = "True" if redshift and redshift != 0 else "False"
    filename_stem = (
        f"{_safe_filename_token(srcname)}_{_safe_filename_token(instname)}_"
        f"{plot_tag}_{_safe_filename_token(modelname)}_"
        f"redshift{redshiftstr}_groupmin{group_min}"
    )
    if backend == "xspec":
        commands = []
        if kwargs.get("title"):
            commands.append(f'title "{kwargs["title"]}"')
        if kwargs.get("xlabel"):
            commands.append(f'xlabel "{kwargs["xlabel"]}"')
        if kwargs.get("ylabel"):
            commands.append(f'ylabel "{kwargs["ylabel"]}"')
        if kwargs.get("label"):
            commands.append(kwargs["label"])

        output_file = (outputdir / f"{filename_stem}.ps").with_suffix(f".{output_format}")
        _save_native_xspec_plot(
            xspec.Plot, [_PLOT_PANELS[token][0] for token in panels], tuple(commands), output_file, dpi,
        )
        return output_file, None

    if spectrum_labels is not None:
        if len(spectrum_labels) != _xspec_plot_groups(xspec):
            raise ValueError("spectrum_labels must contain one label per XSPEC spectrum")
        xspec.Plot.setGroup(None)
    from matplotlib.cbook import normalize_kwargs
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    palette = get_style()["palette"]
    grouped = spectrum_labels is not None or _xspec_plot_groups(xspec) > 1
    if grouped and spectrum_labels is None:
        spectrum_labels = [f"Spectrum {i + 1}" for i in range(_xspec_plot_groups(xspec))]
    visual_keys = {"color", "c", "fmt", "marker", "linestyle", "ls", "linewidth", "lw",
                   "markersize", "ms", "markeredgewidth", "mew", "capsize", "capthick",
                   "elinewidth", "ecolor", "alpha"}
    artist_options = normalize_kwargs({key: value for key, value in kwargs.items()
                                       if key in visual_keys}, Line2D)

    n_panels = len(panels)
    height_ratios = {1: (3,), 2: (3, 2), 3: (3, 3, 2)}
    ratios = height_ratios.get(n_panels, tuple([3] * (n_panels - 1) + [2]))
    layout = resolve_layout("single" if n_panels == 1 else "spectrum", nrows=n_panels, figsize=figsize,
                            height_ratios=ratios, fallback=(11, 2.9 * n_panels + 0.9))
    fig = plt.figure(**layout["figure_kwargs"])
    if n_panels > 1:
        engine = fig.get_layout_engine()
        # Keep the physical padding at the canvas edges, with none between shared axes.
        outer_pad = min(engine.get()["h_pad"] / fig.get_figheight(), 0.25)
        engine.set(h_pad=0, hspace=0, rect=(0, outer_pad, 1, 1 - 2 * outer_pad))
    grid = fig.add_gridspec(n_panels, 1, **layout["gridspec_kw"])
    axes = []
    for index in range(n_panels):
        share_with = axes[0] if axes else None
        axes.append(fig.add_subplot(grid[index], sharex=share_with))
    axes[0].set_xscale("log")

    xspec.Plot.device = "/null"
    xspec.Plot.xAxis = "keV"
    xspec.Plot.xLog = True
    xspec.Plot.yLog = True
    panel_data = {
        token: _xspec_plot_arrays(xspec, _PLOT_PANELS[token][0], model=_PLOT_PANELS[token][2])
        for token in panels
    }

    def plot_data_model(ax, items: list[dict[str, np.ndarray]], *, positive_y: bool, with_legend: bool) -> None:
        for i, item in enumerate(items):
            x_vals = item["x"]
            model_y = item.get("model", np.asarray([], dtype=float))
            mask, _ = _finite_xy_mask(item, include_model=True, positive_y=positive_y)
            style = _overlay_style(i)
            data_artist = None
            if np.any(mask):
                data_artist = _draw_plot_errorbar(
                    ax,
                    item,
                    mask,
                    plot_kwargs=artist_options,
                    color=style["color"] if grouped else palette["data"],
                    marker=style["marker"],
                    label=(spectrum_labels[i] if spectrum_labels is not None else "Data") if with_legend else None,
                )
            # Nonpositive net measurements cannot appear on a log axis. Their
            # bins still carry a prediction from the forward-folded model.
            size = min(x_vals.size, model_y.size)
            model_x, model_y = x_vals[:size], model_y[:size]
            model_mask = np.isfinite(model_x) & (model_x > 0) & np.isfinite(model_y)
            if positive_y:
                model_mask &= model_y > 0
            if not np.any(model_mask):
                continue
            model_options = {key: value for key, value in artist_options.items()
                             if key in {"color", "linestyle", "linewidth", "alpha"}}
            model_options.setdefault("linestyle", style["linestyle"])
            model_color = style["color"] if grouped else palette["model"]
            if artist_options.get("fmt") is not None and data_artist is not None and data_artist.lines[0] is not None:
                model_color = data_artist.lines[0].get_color()
            model_options.setdefault("color", model_color)
            ax.plot(
                model_x[model_mask],
                model_y[model_mask],
                label="Model" if with_legend and spectrum_labels is None else None,
                **model_options,
            )

    def plot_residual(ax, items: list[dict[str, np.ndarray]], *, with_legend: bool) -> None:
        for i, item in enumerate(items):
            mask, size = _finite_xy_mask(item)
            if size == 0 or not np.any(mask):
                continue
            style = _overlay_style(i)
            _draw_plot_errorbar(
                ax,
                item,
                mask,
                plot_kwargs=artist_options,
                color=style["color"] if grouped else palette["residual"],
                marker=style["marker"],
                label=spectrum_labels[i] if spectrum_labels is not None and with_legend else None,
            )

    title = kwargs.get("title")
    if title is None:
        narrow = fig.get_figwidth() * 72 / mpl.rcParams["font.size"] < 35
        model_separator = ":\n" if narrow else ": "
        statistic_separator = "\n" if narrow else "   "
        title = f"{srcname} {instname}{model_separator}{modelname}"
        if redshift:
            title += f" (z={redshift})"
        try:
            fit_statistic_label = statistic_label or xspec.Fit.statMethod
            if statistic_label is None and fit_statistic_label.lower() == "cstat":
                backgrounds = []
                for spectrum_index in range(1, xspec.AllData.nSpectra + 1):
                    try:
                        backgrounds.append(bool(xspec.AllData(spectrum_index).background.isPoisson))
                    except Exception:
                        backgrounds.append(False)
                if any(backgrounds):
                    fit_statistic_label = "W-stat" if all(backgrounds) else "C/W-stat"
            title += f"{statistic_separator}{fit_statistic_label}={xspec.Fit.statistic:.2f}/{xspec.Fit.dof:g}"
        except Exception:
            title += f"{statistic_separator}group min {group_min}"

    for index, (token, ax) in enumerate(zip(panels, axes)):
        _, ylab, has_model = _PLOT_PANELS[token]
        positive_y = token not in ("delchi", "ratio")
        if has_model:
            ax.set_yscale("log")
            plot_data_model(ax, panel_data[token], positive_y=positive_y, with_legend=(index == 0))
            # Dense minor labels can touch on short, stacked spectra. Keep
            # minor ticks, and label 1, 2, 5 when decades alone are too sparse.
            low, high = ax.get_ylim()
            span = high / low
            ax.yaxis.set_minor_formatter(NullFormatter())
            if span < 100:
                locator = (MaxNLocator(nbins=4) if span < 5 else
                           LogLocator(subs=(1, 2, 5), numticks=9))
                ax.yaxis.set_major_locator(locator)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            if n_panels > 1:
                # Center the whole exponent box to keep shared spines together.
                for text in ax.get_yticklabels():
                    text.set_verticalalignment("center")
        else:
            plot_residual(ax, panel_data[token], with_legend=(index == 0))
        if index == 0:
            set_plot_title(ax, title)
        if token == "delchi":
            ax.axhline(0, color=palette["reference"], linestyle="--")
            ax.axhspan(-3, 3, facecolor=palette["band"], edgecolor=palette["reference"],
                       alpha=0.12, linewidth=mpl.rcParams["patch.linewidth"])
            ax.set_ylim(-5.5, 5.5)
            if n_panels > 1:
                # Leave the shared spine clear even with presentation-size ticks.
                ax.set_yticks([-4, 0, 4])
                ylab = r"$(D-M)/\sigma$"
        if index < n_panels - 1:
            ax.tick_params(axis="x", which="both", labelbottom=False)
        else:
            ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(ylab.replace(" [", "\n[") if n_panels > 1 else ylab)
        if has_model and not positive_y:  # ratio 面板
            ax.axhline(1, color=palette["reference"], linestyle="--")

    # Short energy spans need plain labels with enough room on a single column.
    emin, emax = axes[-1].get_xlim()
    if emax / emin < 16:
        energy_axis = axes[-1].xaxis
        energy_axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        energy_axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        energy_axis.set_minor_formatter(NullFormatter())

    # 图例只放首个面板。
    place_legend(axes[0], grow=figsize is None, loc="upper right", frameon=True, framealpha=0.3,
                 handlelength=1.2, handletextpad=0.4)
    fit_panel_aspect(axes[0], figsize=figsize)

    output_file = None
    if output_format:
        outputs = save_figure(fig, outputdir / filename_stem, formats=(output_format,), dpi=dpi,
                              **layout["savefig_kwargs"])
        output_file = outputs.get(output_format.lower())
    return output_file, fig
