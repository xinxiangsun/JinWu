# -*- coding: utf-8 -*-
"""
jinwu.plotting.plot

只负责绘图（plot-only）。本模块提供对 OGIP 数据的基础可视化：
- PHA 能谱图（EP/WXT、Swift/BAT 等）
- 光变曲线（支持单能段与多能段）

与 jinwu.ogip.data / jinwu.ogip.io 的数据类和读取器配合使用：
- 接受 PhaData / LightcurveData 直接绘图；
- 也可传入路径，内部自动读取并路由；
- 一切筛选/切片/重采样逻辑请放在其他模块完成后再调用这里的绘图。

"""

from __future__ import annotations
from PIL import Image
from typing import Optional, Union, List, Tuple, Any, Sequence, cast, Literal
from math import ceil
from pathlib import Path
from shutil import copyfile
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory, gettempdir
import re
import warnings

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
try:
        from jinwu.time import Time as AstroTime, TimeDelta as AstroTimeDelta
except Exception:  # pragma: no cover
        from astropy.time import Time as AstroTime, TimeDelta as AstroTimeDelta
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from jinwu.plotting.plotstyle import (
    PALETTE, SERIES_COLORS, apply_style, format_log_axis, format_math_label, paper_figsize, save_figure,
)
from jinwu.integrations.xspec.session import xspec_session

"""在运行期尝试导入实际数据类；若失败，则使用哑类以便 isinstance 不抛错。"""
try:  # runtime import; avoids typing.Any isinstance crash
    from jinwu.ogip.data import PhaData, LightcurveData  # type: ignore
except Exception:  # pragma: no cover
    class _Dummy:  # minimal placeholder
        pass
    PhaData = _Dummy  # type: ignore
    LightcurveData = _Dummy  # type: ignore

try:
    from jinwu.ogip.io import readfits  # type: ignore
except Exception:  # 允许在未安装上游模块时静态检查通过
    def readfits(path: Union[str, Path], kind: Optional[str] = None) -> Any:  # type: ignore
        return path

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

def _ensure_axes(ax: Optional[Axes], figsize=None) -> Axes:
    if ax is not None:
        return ax
    if figsize is None:
        figsize = (7.5, 4.5)
    fig, ax = plt.subplots(figsize=paper_figsize(figsize))
    return ax


def _safe_filename_token(value: Any) -> str:
    """Return a portable filename component without changing display labels."""
    from jinwu.utils.provenance import safe_filename_token

    return safe_filename_token(value)


def _dedup_legend(ax: Axes, **kwargs) -> None:
    """绘制去重后的图例（跳过 ``_nolegend_`` 与重复标签）。"""
    handles, labels = ax.get_legend_handles_labels()
    seen: set[str] = set()
    h_show: list = []
    l_show: list[str] = []
    for handle, label in zip(handles, labels):
        if label == "_nolegend_" or label in seen:
            continue
        seen.add(label)
        h_show.append(handle)
        l_show.append(label)
    if h_show:
        ax.legend(h_show, l_show, **kwargs)


def _place_lightcurve_fit_labels(
    ax1, result, t_plot, y_plot, yerr_plot, t_arr, *,
    show_norm_in_labels=False, label_num_candidates=80,
    label_padding_px=3, label_min_gap_px=2, label_fontsize=10,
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
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75),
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
        ax1.axvline(x_fixed, color='gray', linestyle='--', linewidth=1.5, alpha=0.6)
        # 标签放在固定 y 位置
        bbox_best = _text_bbox(ax1, s, x_fixed, y_tbreak)
        txt = ax1.text(
            x_fixed, y_tbreak, s,
            transform=ax1.transData,
            fontsize=label_fontsize,
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75),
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
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75),
            clip_on=True,
        )
        occupied_bboxes.append(bbox_best)


# ----------------------------
# PHA 能谱绘图
# ----------------------------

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
) -> Axes:
    """绘制 OGIP PHA 能谱。

    参数
    - src: 可为 PhaData 或 PHA 文件路径（或已打开的 HDUList）。
    - ykind: "rate" 时优先 COUNTS/EXPOSURE，"counts" 时直接 COUNTS。
    - grid: 是否显示网格线；默认跟随统一样式（rcParams），False 显式关闭。
    - out: 若提供路径，则保存图片（不做任何非绘图处理）。
    """
    apply_style()
    color = color or PALETTE["data"]
    # 将输入统一为 PhaData
    pha: Optional[Any] = None
    hdul: Optional[fits.HDUList] = None
    # (no file closing logic needed here; we only accept already opened dataclasses or HDUList/path)

    # Duck typing：优先按 kind == 'pha'
    if (hasattr(src, 'kind') and getattr(src, 'kind') == 'pha'):
        pha = src  # type: ignore[assignment]
    elif isinstance(src, (str, Path)):
        # 借助 file 模块读取
        obj = readfits(src, kind="pha")  # type: ignore[arg-type]
        if hasattr(obj, "kind") and getattr(obj, "kind") == "pha":
            pha = obj  # type: ignore[assignment]
        else:
            raise ValueError(f"提供的路径看起来不是 PHA：{src}")
    elif isinstance(src, fits.HDUList):
        hdul = src
    else:
        raise TypeError("plot_spectrum 需要 PhaData、路径或 HDUList 作为输入")

    ax = _ensure_axes(ax)

    # 情况 A：我们已有 PhaData
    if pha is not None:
        hdr = pha.header if hasattr(pha, "header") else {}
        # X 轴：优先能量（来自 ebounds），否则 channel
        if getattr(pha, "ebounds", None) is not None:
            ch, e_lo, e_hi = pha.ebounds  # type: ignore[misc]
            x = 0.5 * (np.asarray(e_lo, float) + np.asarray(e_hi, float))
            xerr = 0.5 * (np.asarray(e_hi, float) - np.asarray(e_lo, float))
            xlabel = "Energy (keV)"
        else:
            x = np.asarray(pha.channels, float)
            xerr = None
            xlabel = "Channel"

        # Y 轴：rate 或 counts
        if ykind == "rate":
            exp = getattr(pha, "exposure", None)
            if exp and float(exp) > 0:
                y = np.asarray(pha.counts, float) / float(exp)
                ylab = "Rate (counts s$^{-1}$)"
                yerr = (
                    np.asarray(pha.stat_err, float) / float(exp)
                    if pha.stat_err is not None
                    else None
                )
            else:
                y = np.asarray(pha.counts, float)
                ylab = "Counts (no EXPOSURE)"
                yerr = np.asarray(pha.stat_err, float) if pha.stat_err is not None else None
        else:
            y = np.asarray(pha.counts, float)
            ylab = "Counts"
            yerr = np.asarray(pha.stat_err, float) if pha.stat_err is not None else None

        if show_errorbar and yerr is not None:
            ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", ms=3.5, lw=1, color=color, label=label)
        else:
            if xerr is not None:
                ax.errorbar(x, y, xerr=xerr, fmt="o", ms=3.5, lw=1, color=color, label=label)
            else:
                ax.plot(x, y, "o-", ms=3.5, lw=1, color=color, label=label)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        if title is None:
            base = Path(getattr(pha, "path", "")).name
            exp = getattr(pha, "exposure", None)
            if exp:
                title = f"{base}  EXP={float(exp):.1f}s"
            else:
                title = base or "PHA"
        ax.set_title(title)
        if label:
            ax.legend()

    # 情况 B：直接从 HDUList 绘图（极少用，仅兜底）
    else:
        assert hdul is not None
        # 找到 SPECTRUM 表
        spec = None
        for h in hdul[1:]:
            if isinstance(h, fits.BinTableHDU) and h.name.upper() in ("SPECTRUM", "PHA"):
                spec = h
                break
        if spec is None:
            for h in hdul[1:]:
                if isinstance(h, fits.BinTableHDU):
                    spec = h
                    break
        if spec is None:
            raise ValueError("未在 HDUList 中找到 SPECTRUM 表用于 PHA 绘图")
        d = spec.data
        cols = list(getattr(spec.columns, "names", []) or [])
        # X 轴：尝试 EBOUNDS
        try:
            eb_hdu = hdul["EBOUNDS"]
            eb = getattr(eb_hdu, "data", None)
            if eb is None:
                raise KeyError("EBOUNDS has no data")
            e_lo = np.asarray(eb["E_MIN"], float)
            e_hi = np.asarray(eb["E_MAX"], float)
            x = 0.5 * (e_lo + e_hi)
            xerr = 0.5 * (e_hi - e_lo)
            xlabel = "Energy (keV)"
        except Exception:
            if "CHANNEL" in cols:
                x = np.asarray(d["CHANNEL"], float)
            else:
                x = np.arange(len(d), dtype=float)
            xerr = None
            xlabel = "Channel"

        # Y 轴
        if "RATE" in cols and ykind == "rate":
            y = np.asarray(d["RATE"], float)
            yerr = np.asarray(d["ERROR"], float) if "ERROR" in cols else None
            ylab = "Rate (counts s$^{-1}$)"
        else:
            y = np.asarray(d["COUNTS"], float) if "COUNTS" in cols else np.asarray(d["RATE"], float)
            # 注意：FITS_rec 没有 .get 方法，必须先检查列名再取列。
            yerr = np.asarray(d["STAT_ERR"], float) if "STAT_ERR" in cols else None
            ylab = "Counts"

        if show_errorbar and yerr is not None:
            ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", ms=3.5, lw=1, color=color, label=label)
        else:
            if xerr is not None:
                ax.errorbar(x, y, xerr=xerr, fmt="o", ms=3.5, lw=1, color=color, label=label)
            else:
                ax.plot(x, y, "o-", ms=3.5, lw=1, color=color, label=label)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        if title is None:
            title = Path(str(hdul.filename())).name if hasattr(hdul, "filename") else "PHA"
        ax.set_title(title)
        if label:
            ax.legend()

    if not grid:
        ax.grid(False)
    if out is not None:
        fig = cast(Figure, ax.get_figure() if hasattr(ax, "get_figure") else plt.gcf())
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,))
    return ax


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
    fmt: str = "-",
    show_bin_width: bool = False,
    stairs: bool = False,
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
    apply_style()
    color = color or PALETTE["data"]
    lc: Optional[Any] = None
    hdul: Optional[fits.HDUList] = None

    if (hasattr(src, 'kind') and getattr(src, 'kind') == 'lc'):
        lc = src  # type: ignore[assignment]
    elif isinstance(src, (str, Path)):
        obj = readfits(src, kind="lc")  # type: ignore[arg-type]
        if hasattr(obj, "kind") and getattr(obj, "kind") == "lc":
            lc = obj  # type: ignore[assignment]
        else:
            raise ValueError(f"提供的路径看起来不是 LC：{src}")
    elif isinstance(src, fits.HDUList):
        hdul = src
    else:
        raise TypeError("plot_lightcurve 需要 LightcurveData、路径或 HDUList 作为输入")

    def _draw(
        ax_: Axes,
        t: np.ndarray,
        y: np.ndarray,
        yerr: Optional[np.ndarray],
        lab: Optional[str],
        timezero: Optional[float],
        ylab: str,
        timezero_obj: Optional[Any] = None,
        instrume: Optional[str] = None,
        binsize: Optional[float] = None,
        lc_kind: Optional[str] = None,
        bin_edges: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """绘制光变曲线数据点和误差棒

        参数
        - t: 时间数组（相对于 timezero 的秒数）
        - y: 计数或速率数组
        - yerr: 误差数组（可选）
        - lab: 数据标签
        - timezero: TIMEZERO 值（第一个点的绝对时间）
        - ylab: Y 轴标签
        - timezero_obj: Time 对象（用于显示 UTC 时间）
        - instrume: 仪器/望远镜名称（用于标注）
        - binsize: bin 宽度（秒），若提供则在标签中标注
        - lc_kind: 光变曲线类型（'src'/'bkg'/'net'），用于标注
        """
        kwargs = dict(artist_kwargs)
        if not {"lw", "linewidth"} & kwargs.keys():
            kwargs["lw"] = 1.0
        if stairs and bin_edges is not None:
            lo, hi = bin_edges
            for indices in np.split(np.arange(t.size), np.flatnonzero(lo[1:] != hi[:-1]) + 1):
                if indices.size:
                    ax_.stairs(y[indices], np.r_[lo[indices], hi[indices[-1]]],
                               baseline=None, color=color, label=lab, **kwargs)
                    lab = None
        else:
            xerr = None
            if show_bin_width and bin_edges is not None:
                lo, hi = bin_edges
                xerr = (t - lo, hi - t)
            if yerr is not None or xerr is not None:
                ax_.errorbar(t, y, yerr=yerr, xerr=xerr, fmt=fmt, color=color, label=lab, **kwargs)
            else:
                ax_.plot(t, y, fmt, color=color, label=lab, **kwargs)

        # 构造 X 轴标签：包含 TIMEZERO 对应的 UTC 信息
        xlabel_parts = ["Time since"]
        if timezero_obj is not None:
            try:
                # 获取 UTC 时间字符串（优先使用 astropy Time 的 timezero_obj.utc.isot）
                utc_str = None
                if hasattr(timezero_obj, 'utc') and hasattr(getattr(timezero_obj, 'utc'), 'isot'):
                    utc_str = timezero_obj.utc.isot
                elif hasattr(timezero_obj, 'isot'):
                    utc_str = timezero_obj.isot
                else:
                    utc_str = str(timezero_obj)
                xlabel_parts.append(f"{utc_str} (UTC) (s)")
            except Exception:
                if timezero is not None:
                    xlabel_parts.append(f"{timezero:.3f} (s)")
                else:
                    xlabel_parts.append("start (s)")
        else:
            if timezero is not None:
                xlabel_parts.append(f"{timezero:.3f} (s)")
            else:
                xlabel_parts.append("start (s)")

        # 如果有仪器名称 / bin 宽度 / 数据类型，在 X 轴标签末尾补充
        extra_parts = []
        if instrume is not None:
            extra_parts.append(str(instrume))
        if binsize is not None:
            try:
                extra_parts.append(f"Δt={float(binsize):.3f} s")
            except Exception:
                pass
        if lc_kind is not None:
            extra_parts.append(lc_kind)

        xlabel = " ".join(xlabel_parts)
        if extra_parts:
            xlabel += "  [" + " | ".join(extra_parts) + "]"

        ax_.set_xlabel(xlabel)
        ax_.set_ylabel(ylab)

    # 入口只提取数组与元信息；单位选择和绘图共用下方逻辑。
    if lc is not None:
        # 时间轴（必须存在）
        time = np.asarray(lc.time, float)

        # 主数据列：优先 value，缺失时回退到 counts/rate
        val_raw = getattr(lc, "value", None)
        if val_raw is None:
            if getattr(lc, "counts", None) is not None:
                val_raw = lc.counts
            elif getattr(lc, "rate", None) is not None:
                val_raw = lc.rate
        if val_raw is None:
            raise ValueError("LightcurveData 缺少 value/counts/rate，无法绘图")
        val_arr = np.asarray(val_raw, float)

        # 误差列：优先 error，缺失时回退到 counts_err/rate_err
        err_raw = getattr(lc, "error", None)
        if err_raw is None:
            if getattr(lc, "counts_err", None) is not None:
                err_raw = lc.counts_err
            elif getattr(lc, "rate_err", None) is not None:
                err_raw = lc.rate_err
        err = None if err_raw is None else np.asarray(err_raw, float)

        # 提取仪器/望远镜名称和 timezero_obj
        instrume = None
        # 优先使用 meta.instrume；否则退回 TELESCOP
        if getattr(lc, 'meta', None) is not None and getattr(lc.meta, 'instrume', None) is not None:  # type: ignore[union-attr]
            instrume = str(lc.meta.instrume)  # type: ignore[union-attr]
        elif hasattr(lc, 'telescop') and lc.telescop is not None:
            instrume = str(lc.telescop)

        # UTC labels are optional; synthetic and mission-agnostic products may
        # only have a numeric timezero.
        timezero_obj_lc = getattr(lc, 'timezero_obj', None)

        # 推断 bin 宽度（秒）
        binsize_val: Optional[float] = None
        try:
            if getattr(lc, 'dt', None) is not None:
                dt = lc.dt  # type: ignore[assignment]
                if isinstance(dt, (int, float)):
                    binsize_val = float(dt)
                else:
                    arr_dt = np.asarray(dt, float)
                    if arr_dt.size:
                        binsize_val = float(np.median(arr_dt))
            elif getattr(lc, 'bin_hi', None) is not None and getattr(lc, 'bin_lo', None) is not None:
                arr_hi = np.asarray(lc.bin_hi, float)
                arr_lo = np.asarray(lc.bin_lo, float)
                if arr_hi.size and arr_lo.size and arr_hi.size == arr_lo.size:
                    binsize_val = float(np.median(arr_hi - arr_lo))
        except Exception:
            binsize_val = None

        # 推断 LC 类型：src / bkg / net
        lc_kind: Optional[str] = None
        hdr = getattr(lc, 'header', None)
        if isinstance(hdr, dict):
            for key in ('HDUCLAS2', 'LCTYPE', 'DATATYPE'):
                hdr_val = hdr.get(key)
                if isinstance(hdr_val, str):
                    v_up = hdr_val.strip().upper()
                    if v_up in ('SRC', 'SOURCE'):
                        lc_kind = 'src'
                    elif v_up in ('BKG', 'BKGD', 'BACK', 'BACKGROUND'):
                        lc_kind = 'bkg'
                    elif v_up in ('NET', 'NETLC'):
                        lc_kind = 'net'
                    if lc_kind is not None:
                        break

        # 若用户未提供 legend label，则用 lc_kind 作为默认标签
        label_eff = label
        if label_eff is None and lc_kind is not None:
            label_eff = lc_kind

        is_rate = lc.is_rate
        width = None
        for attr in ('bin_exposure', 'bin_width', 'dt'):
            width = getattr(lc, attr, None)
            if width is not None:
                if attr == 'dt':
                    dt_arr = np.asarray(width, float)
                    if dt_arr.ndim == 0 and (not np.isfinite(dt_arr) or dt_arr <= 0):
                        width = None
                break
        # 使用原始 TIME，不再减去 TRIGTIME/T0；仅在标签中标注 TIMEZERO
        t = time
        tz = None
        # 优先从 lc.timezero 字段
        if hasattr(lc, 'timezero') and lc.timezero is not None:
            try:
                tz = float(lc.timezero)
            except (ValueError, TypeError):
                tz = None
        # 其次 meta.timezero
        if tz is None and hasattr(lc, 'meta') and getattr(lc.meta, 'timezero', None) is not None:
            try:
                tz = float(lc.meta.timezero)  # type: ignore[arg-type]
            except Exception:
                tz = None
        # 再次 header.TIMEZERO
        if tz is None and hasattr(lc, 'header'):
            hv = lc.header.get('TIMEZERO')
            try:
                tz = float(hv) if hv is not None else None
            except Exception:
                tz = None

        # 检查 timezero 是否成功获取；合成数据可能没有 TIMEZERO，此时
        # 退化为 0 并在横轴标注 "start (s)"，而不是直接报错。
        if tz is None:
            warnings.warn(
                "LightcurveData 缺少 timezero 字段；横轴按相对时间（起点为 0）绘制。",
                UserWarning,
            )
            tz = 0.0

    else:
        assert hdul is not None
        rate_hdu = next((h for h in hdul[1:] if isinstance(h, fits.BinTableHDU)
                         and h.name.upper() in ("RATE", "LIGHTCURVE", "LC")), None)
        if rate_hdu is None:
            rate_hdu = next((h for h in hdul[1:] if isinstance(h, fits.BinTableHDU)), None)
        if rate_hdu is None:
            raise ValueError("未在 HDUList 中找到 RATE/LC 表")
        d = rate_hdu.data
        cols = rate_hdu.columns.names
        t = np.asarray(d["TIME"], float)  # 保留 HDUList 原始 TIME，不改时间基准。
        hv = hdul[0].header.get('TIMEZERO')
        try:
            tz = float(hv) if hv is not None else None
        except (TypeError, ValueError):
            tz = None
        # TOT_RATE 是全能段汇总列，优先于可能为二维的 RATE。
        value_col = next((name for name in ("TOT_RATE", "RATE", "COUNTS") if name in cols), None)
        if value_col is None:
            raise ValueError("LC 表缺少 TOT_RATE/RATE/COUNTS，无法绘图")
        val_arr = np.asarray(d[value_col], float)
        error_col = "TOT_ERROR" if value_col == "TOT_RATE" else "ERROR"
        err = np.asarray(d[error_col], float) if error_col in cols else None
        is_rate = value_col != "COUNTS"
        width = None
        if "TIMEDEL" in cols:
            width = np.asarray(d["TIMEDEL"], float)
        else:
            width = rate_hdu.header.get("TIMEDEL", hdul[0].header.get("TIMEDEL"))
        if width is not None and "FRACEXP" in cols:
            fracexp = np.asarray(d["FRACEXP"], float)
            # 与现有 LC reader 相同：非有限值取 1，比例限制为 [0, 1]。
            fracexp = np.clip(np.where(np.isfinite(fracexp), fracexp, 1.0), 0.0, 1.0)
            width = np.asarray(width, float) * fracexp
        instrume = binsize_val = lc_kind = timezero_obj_lc = None
        label_eff = label

    bin_edges = None
    if show_bin_width or stairs:
        if lc is not None:
            lo, hi = getattr(lc, "bin_lo", None), getattr(lc, "bin_hi", None)
            bin_width = getattr(lc, "bin_width", None)
            if lo is not None and hi is not None:
                bin_edges = (np.asarray(lo, float), np.asarray(hi, float))
            elif bin_width is not None:
                bin_edges = (t - np.asarray(bin_width, float) / 2, t + np.asarray(bin_width, float) / 2)
        if bin_edges is None:
            raise ValueError("Lightcurve bin widths or explicit edges are required for this display")

    # 对象与原始 HDU 使用同一套单位选择和误差传播。
    eff_kind = ('rate' if is_rate else 'counts') if ykind == 'auto' else ykind
    if eff_kind == 'flux' and flux_array is None:
        warnings.warn("ykind='flux' 但未提供 flux_array；自动反演为未来实现，降级到 rate", UserWarning)
        eff_kind = 'rate'
    y, yerr = val_arr, err
    if eff_kind == 'flux':
        y, yerr = np.asarray(flux_array, float), None
        if y.shape != val_arr.shape:
            raise ValueError("flux_array 形状必须与光变数据一致")
    elif (eff_kind == 'rate') != bool(is_rate):
        if width is not None:
            width = np.asarray(width, float)
            if width.ndim == 0:
                width = np.full(val_arr.shape[0], float(width))
            elif width.shape[0] != val_arr.shape[0]:
                width = None
        if width is None:
            if hdul is not None:
                raise ValueError("HDUList 转换 counts/rate 需要每 bin 曝光 TIMEDEL")
            eff_kind = 'rate' if is_rate else 'counts'
        else:
            width = np.where(width > 0.0, width, np.nan)
            if val_arr.ndim == 2 and width.ndim == 1:
                width = width[:, None]
            if eff_kind == 'rate':
                y = val_arr / width
                yerr = err / width if err is not None else None
            else:
                y = val_arr * width
                yerr = err * width if err is not None else None
    ylab = {
        "rate": "Rate (counts s$^{-1}$)",
        "counts": "Counts",
        "flux": "Flux (erg cm$^{-2}$ s$^{-1}$)",
    }[eff_kind]

    # 同一条绘图路径处理单能段/多能段，保留两种输入各自的标题/图例惯例。
    split_bands = (val_arr.ndim == 2 and val_arr.shape[1] > 1
                   and (multiband is True or multiband == "auto"))
    if split_bands:
        nb = val_arr.shape[1]
        figsize = paper_figsize((8.0, 1.9 * nb))
        fig, axes = plt.subplots(nb, 1, sharex=True, figsize=figsize, constrained_layout=True)
        axes_to_return: Union[List[Axes], Axes] = list(axes)
    else:
        axes_to_return = _ensure_axes(ax)
    axes_list = axes_to_return if isinstance(axes_to_return, list) else [axes_to_return]
    for i, axis in enumerate(axes_list):
        yi = y[:, i] if split_bands else y.reshape(-1)
        if split_bands:
            yerri = yerr[:, i] if yerr is not None and yerr.ndim == 2 and yerr.shape[1] == nb else None
        else:
            yerri = yerr.reshape(-1) if yerr is not None else None
        _draw(axis, t, yi, yerri, (label_eff or f"Band {i+1}") if split_bands else label_eff,
              tz, ylab, timezero_obj=timezero_obj_lc, instrume=instrume,
              binsize=binsize_val, lc_kind=lc_kind, bin_edges=bin_edges)
        if lc is not None:
            if split_bands:
                axis.legend(loc="upper right", fontsize=9)
            elif label_eff:
                axis.legend(loc="best")
    if title is None:
        if lc is not None:
            base = Path(getattr(lc, "path", "")).name
            if srcname and base:
                title = f"{srcname} Lightcurve" if split_bands else f"{srcname} ({base})"
            else:
                title = srcname or base or "Lightcurve"
        else:
            title = Path(str(hdul.filename())).name or "Lightcurve"
    axes_list[0].set_title(title)
    if not grid:
        for axis in axes_list:
            axis.grid(False)
    if out is not None:
        fig = cast(Figure, axes_list[0].get_figure())
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,))
    return axes_to_return


def plot_event_txx(
    src: Union[Any, PathLike],
    txx_result: dict,
    *,
    background: Optional[Union[Any, PathLike]] = None,
    alpha: Optional[float] = None,
    srcname: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.5, 8.2),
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
      Bayesian-block 面板，并放大标题、坐标轴和图例字体。默认 ``False``
      保持三面板诊断图和既有返回顺序 ``(counts_axis, rate_axis)``；论文
      版返回 ``(rate_axis, block_axis)``。
    - for_paper: ``forpaper`` 的兼容别名；两者指定为冲突值时抛出错误。
    """

    apply_style()
    if for_paper is not None:
        if forpaper and bool(for_paper) is not bool(forpaper):
            raise ValueError("forpaper and for_paper specify conflicting plot modes")
        forpaper = bool(for_paper)

    evt: Optional[Any] = None
    if hasattr(src, "kind") and getattr(src, "kind") == "evt":
        evt = src
    elif isinstance(src, (str, Path)):
        obj = readfits(src, kind="evt")  # type: ignore[arg-type]
        if hasattr(obj, "kind") and getattr(obj, "kind") == "evt":
            evt = obj
        else:
            raise ValueError(f"提供的路径看起来不是 EVT：{src}")
    else:
        raise TypeError("plot_event_txx 需要 EventData 或事件文件路径作为输入")

    bkg_evt: Optional[Any] = None
    if background is not None:
        if hasattr(background, "kind") and getattr(background, "kind") == "evt":
            bkg_evt = background
        elif isinstance(background, (str, Path)):
            bkg_obj = readfits(background, kind="evt")  # type: ignore[arg-type]
            if hasattr(bkg_obj, "kind") and getattr(bkg_obj, "kind") == "evt":
                bkg_evt = bkg_obj
            else:
                raise ValueError(f"提供的 background 看起来不是 EVT：{background}")
        else:
            raise TypeError("background 需要 EventData 或事件文件路径")

    bb_edges = np.asarray(txx_result.get("bb_edges_time", np.asarray([], dtype=float)), dtype=float).reshape(-1)
    if bb_edges.size < 2:
        raise ValueError("txx_result 缺少有效 bb_edges_time，无法绘图")

    def _safe_float_any(val: Any, default: float = np.nan) -> float:
        try:
            return float(val)
        except Exception:
            return float(default)

    def _event_timezero() -> float:
        tz_evt = _safe_float_any(getattr(evt, "timezero", np.nan), np.nan)
        if np.isfinite(tz_evt):
            return tz_evt
        meta = getattr(evt, "meta", None)
        if meta is not None:
            tz_evt = _safe_float_any(getattr(meta, "timezero", np.nan), np.nan)
            if np.isfinite(tz_evt):
                return tz_evt
        hdr = getattr(evt, "header", None)
        if isinstance(hdr, dict):
            tz_evt = _safe_float_any(hdr.get("TIMEZERO", np.nan), np.nan)
            if np.isfinite(tz_evt):
                return tz_evt
        return np.nan

    evt_tz = _event_timezero()
    evt_tz_obj = getattr(evt, "timezero_obj", None)

    def _resolve_plot_timezero(value: Any) -> tuple[float, Optional[Any]]:
        # 默认采用事件 timezero，使横轴与 time_rel 一致。
        if value is None:
            if np.isfinite(evt_tz):
                return float(evt_tz), evt_tz_obj
            return 0.0, None

        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value), None

        if AstroTime is not None and isinstance(value, AstroTime):
            if value.isscalar:
                t0_obj = value
            else:
                if len(value) == 0:
                    raise ValueError("timezero 为 Time 数组时不能为空")
                t0_obj = value[0]
            if (not np.isfinite(evt_tz)) or (evt_tz_obj is None):
                raise ValueError("传入 astropy.time.Time 作为 timezero 时，事件对象需包含 timezero 与 timezero_obj")
            dt_sec = float((t0_obj - evt_tz_obj).to_value("sec"))
            return float(evt_tz + dt_sec), t0_obj

        if AstroTimeDelta is not None and isinstance(value, AstroTimeDelta):
            if not np.isfinite(evt_tz):
                raise ValueError("传入 astropy.time.TimeDelta 作为 timezero 时，事件对象需包含可用 timezero")
            dt_sec = _safe_float_any(value.to_value("sec"), np.nan)
            if not np.isfinite(dt_sec):
                raise ValueError("无法将 astropy.time.TimeDelta 转换为秒")
            return float(evt_tz + dt_sec), evt_tz_obj

        try:
            return float(value), None
        except Exception:
            pass

        if (evt_tz_obj is not None) and np.isfinite(evt_tz):
            try:
                dt_obj = value - evt_tz_obj
                if hasattr(dt_obj, "to_value"):
                    dt_sec = _safe_float_any(dt_obj.to_value("sec"), np.nan)
                    if np.isfinite(dt_sec):
                        return float(evt_tz + dt_sec), value
                if hasattr(dt_obj, "sec"):
                    dt_sec = _safe_float_any(dt_obj.sec, np.nan)
                    if np.isfinite(dt_sec):
                        return float(evt_tz + dt_sec), value
            except Exception:
                pass

        raise TypeError("timezero 仅支持数值秒、astropy.time.Time 或可转换为秒偏移的 Time-like 对象")

    tz_plot_abs, tz_plot_obj = _resolve_plot_timezero(timezero)

    def _axis_label_from_timezero(tz_abs: float, tz_obj: Optional[Any]) -> str:
        if tz_obj is not None:
            try:
                utc_str = None
                if hasattr(tz_obj, "utc") and hasattr(getattr(tz_obj, "utc"), "isot"):
                    utc_str = tz_obj.utc.isot
                elif hasattr(tz_obj, "isot"):
                    utc_str = tz_obj.isot
                else:
                    utc_str = str(tz_obj)
                return f"Time since {utc_str} (UTC) (s)"
            except Exception:
                pass
        if np.isfinite(tz_abs):
            return f"Time - {tz_abs:.3f} (s)"
        return "Time (s)"

    x_label = _axis_label_from_timezero(tz_plot_abs, tz_plot_obj)

    def _to_plot_x(arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=float) - float(tz_plot_abs)

    def _choose_event_time_axis(evt_obj: Any, edges_abs: np.ndarray) -> np.ndarray:
        cands: list[np.ndarray] = []

        t_raw = np.asarray(getattr(evt_obj, "time", np.asarray([], dtype=float)), dtype=float).reshape(-1)
        if t_raw.size > 0:
            t_raw = t_raw[np.isfinite(t_raw)]
            if t_raw.size > 0:
                cands.append(t_raw)

        t_rel = np.asarray(getattr(evt_obj, "time_rel", np.asarray([], dtype=float)), dtype=float).reshape(-1)
        tz_val = getattr(evt_obj, "timezero", None)
        try:
            tz = float(tz_val) if tz_val is not None else np.nan
        except Exception:
            tz = np.nan
        if t_rel.size > 0 and np.isfinite(tz):
            t_rel = t_rel[np.isfinite(t_rel)]
            if t_rel.size > 0:
                cands.append(t_rel + tz)

        abs_attr = getattr(evt_obj, "absolute_time", None)
        if abs_attr is not None:
            try:
                t_abs = np.asarray(abs_attr, dtype=float).reshape(-1)
                t_abs = t_abs[np.isfinite(t_abs)]
                if t_abs.size > 0:
                    cands.append(t_abs)
            except Exception:
                pass

        if not cands:
            return np.asarray([], dtype=float)

        lo = float(edges_abs[0])
        hi = float(edges_abs[-1])
        best = cands[0]
        best_in = int(np.sum((best >= lo) & (best <= hi)))
        for c in cands[1:]:
            n_in = int(np.sum((c >= lo) & (c <= hi)))
            if n_in > best_in:
                best = c
                best_in = n_in
        return best

    evt_time = _choose_event_time_axis(evt, bb_edges)
    if evt_time.size == 0:
        raise ValueError("事件数据 time 为空，无法绘制 Txx 结果")

    def _fit_len(arr_in: Any, n: int, fill: float = 0.0) -> np.ndarray:
        arr = np.asarray(arr_in, dtype=float).reshape(-1)
        if arr.size == n:
            return arr
        if arr.size > n:
            return arr[:n]
        out_arr = np.full(n, fill, dtype=float)
        if arr.size > 0:
            out_arr[:arr.size] = arr
        return out_arr

    # 贝叶斯分块计数与模型背景计数（用于分块标注/SNR 与背景率估计）。
    src_hist_bb, _ = np.histogram(evt_time, bins=bb_edges)
    n_bb = max(bb_edges.size - 1, 0)
    bkg_model_bb = _fit_len(txx_result.get("bb_block_bkg_model_counts", np.zeros(n_bb)), n_bb, fill=0.0)
    bb_width = np.maximum(np.diff(bb_edges), 1e-12)
    bb_center = 0.5 * (bb_edges[:-1] + bb_edges[1:])
    bb_bkg_rate = bkg_model_bb / bb_width

    def _estimate_bkg_counts_from_bb(edges_target: np.ndarray) -> np.ndarray:
        out = np.zeros(max(edges_target.size - 1, 0), dtype=float)
        if out.size == 0:
            return out
        l_bb = bb_edges[:-1]
        r_bb = bb_edges[1:]
        for i_bin, (a, b) in enumerate(zip(edges_target[:-1], edges_target[1:])):
            overlap = np.minimum(float(b), r_bb) - np.maximum(float(a), l_bb)
            overlap = np.maximum(overlap, 0.0)
            out[i_bin] = float(np.sum(overlap * bb_bkg_rate))
        return out

    def _infer_lc_binsize() -> float:
        v = txx_result.get("evt_binsize", np.nan)
        try:
            bs = float(v)
            if np.isfinite(bs) and bs > 0.0:
                return bs
        except Exception:
            pass

        e_cum = np.asarray(txx_result.get("cumulative_edges_time", np.asarray([], dtype=float)), dtype=float).reshape(-1)
        if e_cum.size >= 3:
            d = np.diff(e_cum)
            d = d[np.isfinite(d) & (d > 0.0)]
            if d.size > 0:
                med = float(np.median(d))
                if med > 0.0:
                    rel = float(np.std(d) / max(med, 1e-12))
                    if rel < 0.05:
                        return med
        return np.nan

    def _safe_float(key: str, default: float = np.nan) -> float:
        val = txx_result.get(key, default)
        try:
            return float(val)
        except Exception:
            return float(default)

    t100_start = _safe_float("t100_tstart", bb_edges[0])
    t100_stop = _safe_float("t100_tstop", bb_edges[-1])
    t100_duration = t100_stop - t100_start

    # A compact T100 window avoids visually collapsing the burst inside a
    # long observation while retaining enough pre/post-burst context.
    display_start = float(bb_edges[0])
    display_stop = float(bb_edges[-1])
    if (
        focus_t100
        and np.isfinite(t100_duration)
        and t100_duration > 0.0
        and np.isfinite(t100_context_fraction)
        and t100_context_fraction >= 0.0
    ):
        margin = t100_duration * float(t100_context_fraction)
        duration_start = _safe_float("t90_tstart", t100_start)
        duration_stop = _safe_float("t90_tstop", t100_stop)
        if not np.isfinite(duration_start):
            duration_start = t100_start
        if not np.isfinite(duration_stop):
            duration_stop = t100_stop
        display_start = max(display_start, min(t100_start,duration_start) - margin)
        display_stop = min(display_stop, max(t100_stop,duration_stop) + margin)
        if display_stop <= display_start:
            display_start = float(bb_edges[0])
            display_stop = float(bb_edges[-1])

    # 原始光变：优先使用固定 binsize，并保证 T100 至少有指定数量的点。
    bs_lc = _infer_lc_binsize()
    if (
        min_t100_bins is not None
        and min_t100_bins > 0
        and np.isfinite(t100_duration)
        and t100_duration > 0.0
    ):
        required_binsize = t100_duration / float(min_t100_bins)
        bs_lc = required_binsize if not (np.isfinite(bs_lc) and bs_lc > 0.0) else min(bs_lc, required_binsize)
    if np.isfinite(bs_lc) and bs_lc > 0.0:
        lc_edges = np.arange(display_start, display_stop + bs_lc, bs_lc, dtype=float)
        if lc_edges.size < 2:
            lc_edges = np.asarray([display_start, display_stop], dtype=float)
        elif lc_edges[-1] < display_stop:
            lc_edges = np.append(lc_edges, display_stop)
        elif lc_edges[-1] > display_stop:
            lc_edges[-1] = display_stop
    else:
        interior = bb_edges[(bb_edges > display_start) & (bb_edges < display_stop)]
        lc_edges = np.concatenate(([display_start], interior, [display_stop]))

    src_hist_lc, _ = np.histogram(evt_time, bins=lc_edges)
    n_lc = max(lc_edges.size - 1, 0)

    bkg_model_lc_raw = np.asarray(txx_result.get("background_model_counts", np.asarray([], dtype=float)), dtype=float).reshape(-1)
    if bkg_model_lc_raw.size == n_lc:
        bkg_model_lc = bkg_model_lc_raw
    else:
        bkg_model_lc = _estimate_bkg_counts_from_bb(lc_edges)

    bkg_hist_lc_raw = np.zeros(n_lc, dtype=float)
    has_real_bkg = False
    if bkg_evt is not None:
        bkg_evt_time = _choose_event_time_axis(bkg_evt, bb_edges)
        if bkg_evt_time.size > 0:
            bkg_hist_lc_raw, _ = np.histogram(bkg_evt_time, bins=lc_edges)
            has_real_bkg = True

    alpha_eff = _safe_float_any(alpha, np.nan)
    if (not np.isfinite(alpha_eff)) or (alpha_eff < 0.0):
        alpha_eff = _safe_float_any(txx_result.get("alpha", np.nan), np.nan)
    if (not np.isfinite(alpha_eff)) or (alpha_eff < 0.0):
        sum_bkg_raw = float(np.sum(np.maximum(bkg_hist_lc_raw, 0.0))) if has_real_bkg else 0.0
        sum_bkg_model = float(np.sum(np.maximum(bkg_model_lc, 0.0)))
        if sum_bkg_raw > 0.0 and sum_bkg_model > 0.0:
            alpha_eff = sum_bkg_model / sum_bkg_raw

    if has_real_bkg:
        if np.isfinite(alpha_eff) and alpha_eff >= 0.0:
            bkg_counts_lc = bkg_hist_lc_raw.astype(float) * float(alpha_eff)
            bkg_err_counts_lc = np.sqrt(np.maximum(bkg_hist_lc_raw.astype(float), 0.0)) * float(alpha_eff)
            bkg_var_for_net = (float(alpha_eff) ** 2) * np.maximum(bkg_hist_lc_raw.astype(float), 0.0)
            bkg_label_top = f"Scaled background (α={alpha_eff:.4f})"
        else:
            bkg_counts_lc = bkg_hist_lc_raw.astype(float)
            bkg_err_counts_lc = np.sqrt(np.maximum(bkg_hist_lc_raw.astype(float), 0.0))
            bkg_var_for_net = np.maximum(bkg_hist_lc_raw.astype(float), 0.0)
            bkg_label_top = "Background (unscaled)"
    else:
        bkg_counts_lc = bkg_model_lc.astype(float)
        bkg_err_counts_lc = np.sqrt(np.maximum(bkg_model_lc.astype(float), 0.0))
        bkg_var_for_net = np.maximum(bkg_model_lc.astype(float), 0.0)
        bkg_label_top = "Scaled background (model)"

    lc_width = np.maximum(np.diff(lc_edges), 1e-12)
    lc_center = 0.5 * (lc_edges[:-1] + lc_edges[1:])

    src_err_counts_lc = np.sqrt(np.maximum(src_hist_lc.astype(float), 0.0))

    src_rate_lc = src_hist_lc.astype(float) / lc_width
    src_err_rate_lc = src_err_counts_lc / lc_width
    net_rate_lc = (src_hist_lc.astype(float) - bkg_counts_lc) / lc_width
    net_err_rate_lc = np.sqrt(np.maximum(src_hist_lc.astype(float), 0.0) + bkg_var_for_net) / lc_width

    t90_start = _safe_float("t90_tstart")
    t90_stop = _safe_float("t90_tstop")
    t90_val = _safe_float("t90")

    t90_err_raw = np.asarray(txx_result.get("t90_err", np.asarray([], dtype=float)), dtype=float).reshape(-1)
    if t90_err_raw.size >= 2 and np.all(np.isfinite(t90_err_raw[:2])):
        t90_err_lo = float(abs(t90_err_raw[0]))
        t90_err_hi = float(abs(t90_err_raw[1]))
    elif t90_err_raw.size == 1 and np.isfinite(t90_err_raw[0]):
        t90_err_lo = float(abs(t90_err_raw[0]))
        t90_err_hi = float(abs(t90_err_raw[0]))
    else:
        t90_err_lo = np.nan
        t90_err_hi = np.nan

    if np.isfinite(t90_val):
        if np.isfinite(t90_err_lo) and np.isfinite(t90_err_hi):
            t90_text = f"{t90_val:.1f} (-{t90_err_lo:.1f}/+{t90_err_hi:.1f}) s"
        else:
            t90_text = f"{t90_val:.1f} s"
    else:
        t90_text = "N/A"

    snr_arr = _fit_len(txx_result.get("bb_block_snr", np.zeros(n_bb)), n_bb, fill=np.nan)
    snr_thr = _safe_float("bb_snr_threshold")

    if srcname is None:
        srcname = None
        meta = getattr(evt, "meta", None)
        if meta is not None and getattr(meta, "object", None):
            srcname = str(meta.object)
        if srcname is None:
            hdr = getattr(evt, "header", None)
            if isinstance(hdr, dict):
                obj_name = hdr.get("OBJECT")
                if obj_name:
                    srcname = str(obj_name)
        if srcname is None:
            evt_path = getattr(evt, "path", "")
            srcname = Path(str(evt_path)).stem if str(evt_path) else "Unknown source"

    x_bb_edges = _to_plot_x(bb_edges)
    x_lc_edges = _to_plot_x(lc_edges)
    x_lc_center = _to_plot_x(lc_center)
    x_t100_start = _safe_float_any(t100_start - tz_plot_abs)
    x_t100_stop = _safe_float_any(t100_stop - tz_plot_abs)
    x_t90_start = _safe_float_any(t90_start - tz_plot_abs)
    x_t90_stop = _safe_float_any(t90_stop - tz_plot_abs)

    if forpaper:
        # Keep the default physical plotting range and products unchanged; this
        # is only a publication-oriented layout of the same diagnostic data.
        plot_figsize = (11.0, 7.0) if figsize == (10.5, 8.2) else figsize
        fig, (ax_mid, ax_blocks) = plt.subplots(
            2,
            1,
            figsize=plot_figsize,
            sharex=True,
            constrained_layout=True,
            gridspec_kw={"height_ratios": [3.0, 0.9]},
        )
        ax_top: Optional[Axes] = None
        title_fontsize = 24
        label_fontsize = 24
        tick_fontsize = 18
        rate_legend_fontsize = 18
        block_legend_fontsize = 21
        block_text_fontsize = 18
    else:
        fig, (ax_top, ax_mid, ax_blocks) = plt.subplots(
            3,
            1,
            figsize=figsize,
            sharex=True,
            constrained_layout=True,
            gridspec_kw={"height_ratios": [2.25, 2.1, 0.72]},
        )
        title_fontsize = None
        label_fontsize = None
        tick_fontsize = None
        rate_legend_fontsize = 9
        block_legend_fontsize = 8
        block_text_fontsize = 7

    err_src_color = PALETTE["data"]
    err_bkg_color = PALETTE["background"]
    err_net_color = PALETTE["model"]

    # 上面板：原始 Source vs Background（柱状 + 误差）。论文版式有意移除。
    if ax_top is not None:
        ax_top.bar(x_lc_center, src_hist_lc.astype(float), width=lc_width * 0.82, alpha=0.72, label="Source counts (real events)", color=PALETTE["data"])
        ax_top.bar(x_lc_center, bkg_counts_lc, width=lc_width * 0.82, alpha=0.50, label=bkg_label_top, color=PALETTE["background"])
        ax_top.errorbar(
            x_lc_center,
            src_hist_lc.astype(float),
            yerr=src_err_counts_lc,
            fmt="none",
            ecolor=err_src_color,
            elinewidth=1.0,
            capsize=1.5,
            alpha=0.75,
        )
        ax_top.errorbar(
            x_lc_center,
            bkg_counts_lc,
            yerr=bkg_err_counts_lc,
            fmt="none",
            ecolor=err_bkg_color,
            elinewidth=1.0,
            capsize=1.5,
            alpha=0.72,
        )
        ax_top.set_ylabel("Counts")
        if title is not None:
            top_title = str(title)
        else:
            top_title = f"{srcname} Duration Diagnostic" if srcname is not None else "Duration Diagnostic"
        ax_top.set_title(top_title)
        ax_top.legend(loc="upper right")

        if np.isfinite(bs_lc) and bs_lc > 0.0:
            binsize_text = f"Bin size: {bs_lc:.3f} s"
        else:
            binsize_text = "Bin size: adaptive"

        info_lines = [
            f"Source: {srcname}",
            f"Burst window: [{x_t100_start:.3f}, {x_t100_stop:.3f}] s",
            binsize_text,
        ]
        if np.isfinite(t90_val):
            info_lines.append(f"T90: {t90_text}")
        ax_top.text(
            0.01,
            0.98,
            "\n".join(info_lines),
            transform=ax_top.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9),
        )

    # 中间面板：原始 step 光变 + 误差 + 分块/SNR + T0/T100/T90
    if src_rate_lc.size > 0:
        rate_linewidth = 1.6 if forpaper else 1.1
        ax_mid.step(x_lc_edges[:-1], src_rate_lc, where="post", color=PALETTE["data"], linewidth=rate_linewidth, label="Source rate")
        ax_mid.hlines(src_rate_lc[-1], x_lc_edges[-2], x_lc_edges[-1], colors=PALETTE["data"], linewidth=rate_linewidth)
        ax_mid.fill_between(x_lc_edges[:-1], 0.0, src_rate_lc, step="post", alpha=0.28, color=PALETTE["data"])
    ax_mid.errorbar(
        x_lc_center,
        src_rate_lc,
        yerr=src_err_rate_lc,
        fmt="none",
        ecolor=err_src_color,
        elinewidth=1.2 if forpaper else 0.95,
        capsize=2.5 if forpaper else 1.5,
        alpha=0.76,
    )
    ax_mid.errorbar(
        x_lc_center,
        net_rate_lc,
        yerr=net_err_rate_lc,
        fmt="none",
        ecolor=err_net_color,
        elinewidth=1.2 if forpaper else 0.95,
        capsize=2.5 if forpaper else 1.5,
        alpha=0.74,
    )

    for e in x_bb_edges:
        ax_mid.axvline(float(e), color=PALETTE["net"], linestyle="-", linewidth=1.0, alpha=0.45, label="_nolegend_")

    sig_mask = np.isfinite(snr_arr) & np.isfinite(snr_thr) & (snr_arr > snr_thr)
    for i in range(n_bb):
        if sig_mask[i]:
            ax_mid.axvspan(float(x_bb_edges[i]), float(x_bb_edges[i + 1]), alpha=0.25, color=PALETTE["band"], label="_nolegend_")

    window_label = "T100"
    if np.isfinite(x_t100_start):
        t100_start_label = f"{window_label} start" if forpaper else f"{window_label} start: {x_t100_start:.1f}s"
        ax_mid.axvline(x_t100_start, color=PALETTE["secondary"], linestyle="--", linewidth=2.0, label=t100_start_label)
    if np.isfinite(x_t100_stop):
        t100_stop_label = f"{window_label} end" if forpaper else f"{window_label} end: {x_t100_stop:.1f}s"
        ax_mid.axvline(x_t100_stop, color=PALETTE["secondary"], linestyle="--", linewidth=2.0, label=t100_stop_label)
    if np.isfinite(x_t90_start) and np.isfinite(x_t90_stop) and (x_t90_stop > x_t90_start):
        if forpaper:
            lab_t90 = "T90 interval"
        elif np.isfinite(t90_val):
            lab_t90 = f"T90 interval: {t90_text}"
        else:
            lab_t90 = "T90 interval"
        ax_mid.axvspan(x_t90_start, x_t90_stop, alpha=0.20, color=PALETTE["band"], label=lab_t90)

    title_bottom = "" if forpaper else "Light Curve with Bayesian Blocks and Duration"
    ax_mid.set_ylabel("Rate (counts/s)", fontsize=label_fontsize)
    if title_bottom:
        ax_mid.set_title(title_bottom, fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax_mid.tick_params(axis="both", labelsize=tick_fontsize)

    _dedup_legend(
        ax_mid,
        loc="upper right",
        fontsize=rate_legend_fontsize,
        framealpha=0.55 if forpaper else None,
    )

    # 下面板：贝叶斯分块区间色带（独立子图）
    sig_label_added = False
    other_label_added = False
    x_span = max(float(x_bb_edges[-1] - x_bb_edges[0]), 1e-9)
    for i in range(n_bb):
        is_sig = bool(sig_mask[i]) if i < sig_mask.size else False
        if is_sig:
            block_color = PALETTE["block_sig"]
            label = f"Significant blocks (Li-Ma > {snr_thr:.1f}σ)" if (np.isfinite(snr_thr) and not sig_label_added) else "_nolegend_"
            sig_label_added = sig_label_added or np.isfinite(snr_thr)
            edge_col = PALETTE["block_sig_edge"]
            hatch_pat = "///"
        else:
            block_color = PALETTE["block_alt_a"] if (i % 2 == 0) else PALETTE["block_alt_b"]
            label = "Non-significant Bayesian blocks" if not other_label_added else "_nolegend_"
            other_label_added = True
            edge_col = PALETTE["block_alt_edge"]
            hatch_pat = None
        ax_blocks.axvspan(
            float(x_bb_edges[i]),
            float(x_bb_edges[i + 1]),
            ymin=0.08,
            ymax=0.92,
            facecolor=block_color,
            alpha=0.94,
            edgecolor=edge_col,
            linewidth=1.2,
            hatch=hatch_pat,
            label=label,
        )

        x_left = float(x_bb_edges[i])
        x_right = float(x_bb_edges[i + 1])
        x_mid = 0.5 * (x_left + x_right)
        block_w = max(x_right - x_left, 0.0)
        snr_txt = f"{snr_arr[i]:.1f}σ" if (i < snr_arr.size and np.isfinite(snr_arr[i])) else "--"
        txt = f"B{i+1}\n{snr_txt}"
        rotate_txt = 90 if (block_w < 0.06 * x_span) else 0
        ax_blocks.text(
            x_mid,
            0.5,
            txt,
            ha="center",
            va="center",
            fontsize=block_text_fontsize,
            color=(PALETTE["block_sig_text"] if is_sig else PALETTE["block_alt_text"]),
            rotation=rotate_txt,
            alpha=0.95,
            fontweight=("bold" if is_sig else "normal"),
            clip_on=True,
            zorder=5,
        )

    for e in x_bb_edges:
        ax_blocks.axvline(float(e), color=PALETTE["block_edge"], linewidth=1.0, alpha=0.68, label="_nolegend_")

    if np.isfinite(x_t100_start):
        ax_blocks.axvline(x_t100_start, color=PALETTE["secondary"], linestyle="--", linewidth=1.6, alpha=0.9, label="_nolegend_")
    if np.isfinite(x_t100_stop):
        ax_blocks.axvline(x_t100_stop, color=PALETTE["secondary"], linestyle="--", linewidth=1.6, alpha=0.9, label="_nolegend_")
    if np.isfinite(x_t90_start) and np.isfinite(x_t90_stop) and (x_t90_stop > x_t90_start):
        ax_blocks.axvspan(x_t90_start, x_t90_stop, ymin=0.0, ymax=1.0, color=PALETTE["band"], alpha=0.16, label="_nolegend_")

    ax_blocks.set_ylim(0.0, 1.0)
    ax_blocks.set_yticks([])
    # ax_blocks.set_ylabel("Bayesian Blocks", fontsize=label_fontsize)
    if not forpaper:
        ax_blocks.set_title("Bayesian Block Significance (Li-Ma)", fontsize=title_fontsize)
    ax_blocks.set_xlabel(x_label, fontsize=label_fontsize)
    if tick_fontsize is not None:
        ax_blocks.tick_params(axis="x", labelsize=tick_fontsize)

    if not forpaper:
        _dedup_legend(ax_blocks, loc="upper right", fontsize=block_legend_fontsize)

    if focus_t100 and x_lc_edges.size >= 2:
        x_lo = float(x_lc_edges[0])
        x_hi = float(x_lc_edges[-1])
        ax_mid.set_xlim(x_lo, x_hi)
        ax_blocks.set_xlim(x_lo, x_hi)

    if out is not None:
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,))

    if ax_top is None:
        return fig, (ax_mid, ax_blocks)
    return fig, (ax_top, ax_mid)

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


def _draw_plot_errorbar(ax, item: dict[str, np.ndarray], mask: np.ndarray, *, color: str, label: str | None) -> None:
    """Draw one XSPEC data point series with the shared error-bar style."""
    size = mask.size
    ax.errorbar(
        item["x"][:size][mask],
        item["y"][:size][mask],
        xerr=item["xerr"][:size][mask],
        yerr=item["yerr"][:size][mask],
        fmt="o",
        markersize=3.5,
        capsize=2,
        elinewidth=0.9,
        color=color,
        label=label,
    )


#: plottype 支持的面板令牌 -> (XSPEC/绘图命令, Y 轴标签, 是否含模型曲线)
_PLOT_PANELS: dict[str, tuple[str, str, bool]] = {
    "ldata": ("ldata", r"|data| [ct s$^{-1}$ keV$^{-1}$]", True),
    "eeufspec": ("eeufspec", r"E$^2$N(E) [keV cm$^{-2}$ s$^{-1}$]", True),
    "eeuf": ("eeuf", r"E$^2$N(E) [keV cm$^{-2}$ s$^{-1}$]", True),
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
        spectrum_labels: Matplotlib 图例的逐谱标签，顺序与 XSPEC 谱编号一致。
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
    colors = [
        SERIES_COLORS[i % len(SERIES_COLORS)] for i in range(len(spectrum_labels))
    ] if spectrum_labels is not None else None

    n_panels = len(panels)
    height_ratios = {1: (3,), 2: (3, 2), 3: (3, 3, 2)}
    ratios = height_ratios.get(n_panels, tuple([3] * (n_panels - 1) + [2]))
    if figsize is None:
        figsize = paper_figsize((11, 2.9 * n_panels + 0.9))
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(n_panels, 1, height_ratios=ratios, hspace=0.1)
    axes = []
    for index in range(n_panels):
        share_with = axes[0] if axes else None
        axes.append(fig.add_subplot(grid[index], sharex=share_with))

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
            mask, size = _finite_xy_mask(item, include_model=True, positive_y=positive_y)
            if size == 0 or not np.any(mask):
                continue
            _draw_plot_errorbar(
                ax,
                item,
                mask,
                color=colors[i] if colors is not None else PALETTE["data"],
                label=(spectrum_labels[i] if spectrum_labels is not None else "Data") if with_legend else None,
            )
            ax.plot(
                x_vals[:size][mask],
                model_y[:size][mask],
                linewidth=1.8,
                color=colors[i] if colors is not None else PALETTE["model"],
                label="Model" if with_legend and spectrum_labels is None else None,
            )

    def plot_residual(ax, items: list[dict[str, np.ndarray]], *, with_legend: bool) -> None:
        for i, item in enumerate(items):
            mask, size = _finite_xy_mask(item)
            if size == 0 or not np.any(mask):
                continue
            _draw_plot_errorbar(
                ax,
                item,
                mask,
                color=colors[i] if colors is not None else PALETTE["residual"],
                label=spectrum_labels[i] if spectrum_labels is not None and with_legend else None,
            )

    title = kwargs.get("title")
    if title is None:
        title = f"{srcname} {instname}: {modelname}"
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
            title += f"   {fit_statistic_label}={xspec.Fit.statistic:.2f}/{xspec.Fit.dof:g}"
        except Exception:
            title += f"   group min {group_min}"

    for index, (token, ax) in enumerate(zip(panels, axes)):
        _, ylab, has_model = _PLOT_PANELS[token]
        positive_y = token not in ("delchi", "ratio")
        if has_model:
            plot_data_model(ax, panel_data[token], positive_y=positive_y, with_legend=(index == 0))
        else:
            plot_residual(ax, panel_data[token], with_legend=(index == 0))
        if index == 0:
            ax.set_title(title)
        if token == "delchi":
            ax.axhline(0, color=PALETTE["reference"], linestyle="--", linewidth=1.2)
            ax.axhspan(-3, 3, color="0.5", alpha=0.12, linewidth=0)
            ax.set_ylim(-5.5, 5.5)
        if index < n_panels - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(ylab)
        format_log_axis(ax, axis="x")
        if has_model and not positive_y:  # ratio 面板
            ax.axhline(1, color=PALETTE["reference"], linestyle="--", linewidth=1.2)

    # 图例只放首个面板。
    _dedup_legend(axes[0], loc="best")

    output_file = None
    if output_format:
        outputs = save_figure(fig, outputdir / filename_stem, formats=(output_format,), dpi=dpi)
        output_file = outputs.get(output_format.lower())
    return output_file, fig
