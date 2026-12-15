"""OGIP rendering from datasets already loaded by the caller."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple, Union, cast
import warnings

from astropy.io import fits
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from jinwu.plotting.plotstyle import (
    _share_ylabel, apply_style, fit_panel_aspect, get_style, place_legend, resolve_layout, save_figure,
    series_style, set_plot_title,
)
from jinwu.time import Time as AstroTime, TimeDelta as AstroTimeDelta

PathLike = Union[str, Path]


def _ensure_axes(ax: Optional[Axes], figsize=None) -> Axes:
    if ax is not None:
        return ax
    layout = resolve_layout(figsize=figsize, fallback=(7.5, 4.5))
    fig, ax = plt.subplots(**layout["figure_kwargs"])
    return ax


def _render_spectrum(
    src: Any,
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
    """Render a PHA object or an already open HDUList."""
    apply_style()
    color = color if color is not None else get_style()["palette"]["data"]
    # 将输入统一为 PhaData
    pha: Optional[Any] = None
    hdul: Optional[fits.HDUList] = None
    # The caller owns any open HDUList.

    # Duck typing：优先按 kind == 'pha'
    if (hasattr(src, 'kind') and getattr(src, 'kind') == 'pha'):
        pha = src  # type: ignore[assignment]
    elif isinstance(src, fits.HDUList):
        hdul = src
    else:
        raise TypeError("plot_spectrum 需要 PhaData、路径或 HDUList 作为输入")

    standalone = ax is None
    ax = _ensure_axes(ax, figsize=figsize)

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
            ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", color=color, label=label)
        else:
            if xerr is not None:
                ax.errorbar(x, y, xerr=xerr, fmt="o", color=color, label=label)
            else:
                ax.plot(x, y, "o-", color=color, label=label)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        if title is None:
            base = Path(getattr(pha, "path", "")).name
            exp = getattr(pha, "exposure", None)
            if exp:
                title = f"{base}  EXP={float(exp):.1f}s"
            else:
                title = base or "PHA"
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
            ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", color=color, label=label)
        else:
            if xerr is not None:
                ax.errorbar(x, y, xerr=xerr, fmt="o", color=color, label=label)
            else:
                ax.plot(x, y, "o-", color=color, label=label)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        if title is None:
            title = Path(str(hdul.filename())).name if hasattr(hdul, "filename") else "PHA"

    set_plot_title(ax, title)
    if label:
        if standalone:
            place_legend(ax, grow=figsize is None)
        else:
            ax.legend()
    if not grid:
        ax.grid(False)
    if standalone:
        fit_panel_aspect(ax, figsize=figsize)
    if out is not None:
        fig = cast(Figure, ax.get_figure() if hasattr(ax, "get_figure") else plt.gcf())
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,))
    return ax


def _render_lightcurve(
    src: Any,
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
    """Render a light curve object or an already open HDUList."""
    apply_style()
    from matplotlib.cbook import normalize_kwargs
    from matplotlib.lines import Line2D

    artist_kwargs = normalize_kwargs(artist_kwargs, Line2D)
    if color is not None:
        artist_kwargs["color"] = color
    elif fmt is None:
        artist_kwargs.setdefault("color", get_style()["palette"]["data"])
    if fmt is None:
        artist_kwargs.setdefault("linestyle", "-")
    lc: Optional[Any] = None
    hdul: Optional[fits.HDUList] = None

    if (hasattr(src, 'kind') and getattr(src, 'kind') == 'lc'):
        lc = src  # type: ignore[assignment]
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
        if stairs and bin_edges is not None:
            lo, hi = bin_edges
            for indices in np.split(np.arange(t.size), np.flatnonzero(lo[1:] != hi[:-1]) + 1):
                if indices.size:
                    ax_.stairs(y[indices], np.r_[lo[indices], hi[indices[-1]]],
                               baseline=None, label=lab, **kwargs)
                    lab = None
        else:
            xerr = None
            if show_bin_width and bin_edges is not None:
                lo, hi = bin_edges
                xerr = (t - lo, hi - t)
            if yerr is not None or xerr is not None:
                ax_.errorbar(t, y, yerr=yerr, xerr=xerr, fmt=fmt if fmt is not None else "", label=lab, **kwargs)
            else:
                ax_.plot(t, y, *([fmt] if fmt is not None else []), label=lab, **kwargs)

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
            narrow = ax_.figure.get_figwidth() * 72 / mpl.rcParams["font.size"] < 38
            xlabel += ("\n[" if narrow else "  [") + " | ".join(extra_parts) + "]"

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
        layout = resolve_layout("stack", nrows=nb, figsize=figsize, fallback=(8.0, 1.9 * nb))
        fig, axes = plt.subplots(nb, 1, sharex=True, **layout["figure_kwargs"])
        axes_to_return: Union[List[Axes], Axes] = list(axes)
    else:
        axes_to_return = _ensure_axes(ax, figsize=figsize)
    axes_list = axes_to_return if isinstance(axes_to_return, list) else [axes_to_return]
    for i, axis in enumerate(axes_list):
        yi = y[:, i] if split_bands else y.reshape(-1)
        if split_bands:
            yerri = yerr[:, i] if yerr is not None and yerr.ndim == 2 and yerr.shape[1] == nb else None
        else:
            yerri = yerr.reshape(-1) if yerr is not None else None
        band_label = label_eff
        if split_bands:
            band_label = f"{label_eff} · Band {i + 1}" if label_eff else f"Band {i + 1}"
        _draw(axis, t, yi, yerri, band_label,
              tz, ylab, timezero_obj=timezero_obj_lc, instrume=instrume,
              binsize=binsize_val, lc_kind=lc_kind, bin_edges=bin_edges)
        if split_bands and i < nb - 1:
            axis.set_xlabel("")
        if split_bands:
            axis.legend(loc="upper right")
        elif label_eff and ax is None:
            place_legend(axis, grow=figsize is None)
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
    set_plot_title(axes_list[0], title)
    _share_ylabel(axes_list)
    if not grid:
        for axis in axes_list:
            axis.grid(False)
    if split_bands or ax is None:
        fit_panel_aspect(axes_list[0], figsize=figsize)
    if out is not None:
        fig = cast(Figure, axes_list[0].get_figure())
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,))
    return axes_to_return


def _require_event(event: Any, *, background: bool = False) -> Any:
    """Validate an already loaded event input without opening any file."""
    if getattr(event, "kind", None) == "evt":
        return event
    if background:
        raise TypeError("background 需要 EventData 或事件文件路径")
    raise TypeError("plot_event_txx 需要 EventData 或事件文件路径作为输入")


def _render_event_txx(
    evt: Any,
    txx_result: dict,
    *,
    bkg_evt: Optional[Any] = None,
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
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Render Txx from already loaded source and background events."""

    apply_style()
    palette = get_style()["palette"]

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

        if isinstance(value, AstroTime):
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

        if isinstance(value, AstroTimeDelta):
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
            bkg_label_top = "Scaled background"
        else:
            bkg_counts_lc = bkg_hist_lc_raw.astype(float)
            bkg_err_counts_lc = np.sqrt(np.maximum(bkg_hist_lc_raw.astype(float), 0.0))
            bkg_var_for_net = np.maximum(bkg_hist_lc_raw.astype(float), 0.0)
            bkg_label_top = "Raw background"
    else:
        bkg_counts_lc = bkg_model_lc.astype(float)
        bkg_err_counts_lc = np.sqrt(np.maximum(bkg_model_lc.astype(float), 0.0))
        bkg_var_for_net = np.maximum(bkg_model_lc.astype(float), 0.0)
        bkg_label_top = "Model background"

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

    layout = resolve_layout("txx", nrows=2 if forpaper else 3, figsize=figsize,
                            height_ratios=[3.0, 0.9] if forpaper else [2.25, 2.1, 0.72],
                            fallback=(11.0, 7.0) if forpaper else (10.5, 8.2))
    if forpaper:
        # Only the panel layout differs; typography follows the current style.
        fig, (ax_mid, ax_blocks) = plt.subplots(
            2,
            1,
            sharex=True,
            **layout["figure_kwargs"],
            gridspec_kw=layout["gridspec_kw"],
        )
        ax_top: Optional[Axes] = None
    else:
        fig, (ax_top, ax_mid, ax_blocks) = plt.subplots(
            3,
            1,
            sharex=True,
            **layout["figure_kwargs"],
            gridspec_kw=layout["gridspec_kw"],
        )
    title_fontsize = mpl.rcParams["axes.titlesize"]
    label_fontsize = mpl.rcParams["axes.labelsize"]
    tick_fontsize = None  # Axes already inherit separate x/y tick defaults.
    block_text_fontsize = mpl.rcParams["font.size"]

    err_src_color = palette["data"]
    err_bkg_color = palette["background"]
    err_net_color = palette["model"]
    key = {}

    # 上面板：原始 Source vs Background（柱状 + 误差）。论文版式有意移除。
    if ax_top is not None:
        key["Source counts"] = ax_top.bar(
            x_lc_center, src_hist_lc.astype(float), width=lc_width * 0.82,
            alpha=0.72, label="Source counts", color=palette["data"],
            edgecolor=palette["data"], hatch=series_style(0)["hatch"])
        key[bkg_label_top] = ax_top.bar(
            x_lc_center, bkg_counts_lc, width=lc_width * 0.82,
            alpha=0.50, label=bkg_label_top, color=palette["background"],
            edgecolor=palette["background"], hatch=series_style(1)["hatch"])
        ax_top.errorbar(
            x_lc_center,
            src_hist_lc.astype(float),
            yerr=src_err_counts_lc,
            fmt="none",
            ecolor=err_src_color,
            elinewidth=mpl.rcParams["lines.linewidth"],
            capsize=mpl.rcParams["errorbar.capsize"],
            alpha=0.75,
        )
        ax_top.errorbar(
            x_lc_center,
            bkg_counts_lc,
            yerr=bkg_err_counts_lc,
            fmt="none",
            ecolor=err_bkg_color,
            elinewidth=mpl.rcParams["lines.linewidth"],
            capsize=mpl.rcParams["errorbar.capsize"],
            alpha=0.72,
        )
        ax_top.set_ylabel("Counts")
        if title is not None:
            top_title = str(title)
        else:
            top_title = f"{srcname} Duration Diagnostic" if srcname is not None else "Duration Diagnostic"
        heading = set_plot_title(fig, top_title)

        if np.isfinite(bs_lc) and bs_lc > 0.0:
            binsize_text = f"Bin size: {bs_lc:.3f} s"
        else:
            binsize_text = "Bin size: adaptive"

        info_lines = [f"Burst window: [{x_t100_start:.3f}, {x_t100_stop:.3f}] s", binsize_text]
        if srcname and str(srcname) not in top_title:
            info_lines.insert(0, f"Source: {srcname}")
        if np.isfinite(t90_val):
            info_lines[-1] += f"    T90: {t90_text}"
        if has_real_bkg and np.isfinite(alpha_eff) and alpha_eff >= 0:
            info_lines[-1] += rf"    $\alpha={alpha_eff:.4g}$"
        if heading is not None:
            ax_top.text(
                0.5,
                1.06,
                "\n".join(info_lines),
                transform=ax_top.transAxes,
                va="bottom",
                ha="center",
                color=palette["text"],
            )

    # 中间面板：原始 step 光变 + 误差 + 分块/SNR + T0/T100/T90
    if src_rate_lc.size > 0:
        rate_linewidth = mpl.rcParams["lines.linewidth"]
        key["Source rate"], = ax_mid.step(
            x_lc_edges[:-1], src_rate_lc, where="post", color=palette["data"],
            linewidth=rate_linewidth, label="Source rate")
        ax_mid.hlines(src_rate_lc[-1], x_lc_edges[-2], x_lc_edges[-1], colors=palette["data"], linewidth=rate_linewidth)
        ax_mid.fill_between(x_lc_edges[:-1], 0.0, src_rate_lc, step="post", alpha=0.28,
                            color=palette["data"], edgecolor=palette["data"], linewidth=rate_linewidth)
    ax_mid.errorbar(
        x_lc_center,
        src_rate_lc,
        yerr=src_err_rate_lc,
        fmt="none",
        ecolor=err_src_color,
        elinewidth=mpl.rcParams["lines.linewidth"],
        capsize=mpl.rcParams["errorbar.capsize"],
        alpha=0.76,
    )
    key["Net rate"] = ax_mid.errorbar(
        x_lc_center,
        net_rate_lc,
        yerr=net_err_rate_lc,
        label="Net rate",
        fmt="none",
        ecolor=err_net_color,
        elinewidth=mpl.rcParams["lines.linewidth"],
        capsize=mpl.rcParams["errorbar.capsize"],
        alpha=0.74,
    )

    for e in x_bb_edges:
        ax_mid.axvline(float(e), color=palette["net"], linestyle="-", alpha=0.45, label="_nolegend_")

    sig_mask = np.isfinite(snr_arr) & np.isfinite(snr_thr) & (snr_arr > snr_thr)
    for i in range(n_bb):
        if sig_mask[i]:
            ax_mid.axvspan(float(x_bb_edges[i]), float(x_bb_edges[i + 1]), alpha=0.25,
                           facecolor=palette["band"], edgecolor=palette["block_sig_edge"],
                           linewidth=mpl.rcParams["patch.linewidth"], hatch="///", label="_nolegend_")

    # Keep both boundaries identifiable on the Axes, with one key for the pair.
    for edge, name in ((x_t100_start, "start"), (x_t100_stop, "end")):
        if np.isfinite(edge):
            key["T100"] = ax_mid.axvline(edge, color=palette["secondary"],
                                        linestyle="--", label=f"T100 {name}")
    if np.isfinite(x_t90_start) and np.isfinite(x_t90_stop) and (x_t90_stop > x_t90_start):
        key["T90"] = ax_mid.axvspan(
            x_t90_start, x_t90_stop, alpha=0.20, facecolor=palette["band"],
            edgecolor=palette["reference"], linewidth=mpl.rcParams["patch.linewidth"],
            linestyle="--", label="T90 interval")

    ax_mid.set_ylabel("Rate (counts/s)", fontsize=label_fontsize)
    if not forpaper:
        set_plot_title(ax_mid, "Light Curve and Duration", fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax_mid.tick_params(axis="both", labelsize=tick_fontsize)

    # 下面板：贝叶斯分块区间色带（独立子图）
    sig_label_added = False
    other_label_added = False
    x_span = max(float(x_bb_edges[-1] - x_bb_edges[0]), 1e-9)
    for i in range(n_bb):
        is_sig = bool(sig_mask[i]) if i < sig_mask.size else False
        if is_sig:
            block_color = palette["block_sig"]
            label = (rf"Significant blocks (Li-Ma $> {snr_thr:.1f}\sigma$)"
                     if np.isfinite(snr_thr) and not sig_label_added else "_nolegend_")
            sig_label_added = sig_label_added or np.isfinite(snr_thr)
            edge_col = palette["block_sig_edge"]
            hatch_pat = "///"
        else:
            block_color = palette["block_alt_a"] if (i % 2 == 0) else palette["block_alt_b"]
            label = "Non-significant Bayesian blocks" if not other_label_added else "_nolegend_"
            other_label_added = True
            edge_col = palette["block_alt_edge"]
            hatch_pat = None
        block = ax_blocks.axvspan(
            float(x_bb_edges[i]),
            float(x_bb_edges[i + 1]),
            ymin=0.08,
            ymax=0.92,
            facecolor=block_color,
            alpha=0.94,
            edgecolor=edge_col,
            linewidth=mpl.rcParams["patch.linewidth"],
            hatch=hatch_pat,
            label=label,
        )
        if ax_top is not None and label != "_nolegend_":
            key["Significant blocks" if is_sig else "Other blocks"] = block

        x_left = float(x_bb_edges[i])
        x_right = float(x_bb_edges[i + 1])
        x_mid = 0.5 * (x_left + x_right)
        block_w = max(x_right - x_left, 0.0)
        snr_txt = rf"{snr_arr[i]:.1f}$\sigma$" if (i < snr_arr.size and np.isfinite(snr_arr[i])) else "--"
        txt = f"B{i+1}\n{snr_txt}"
        rotate_txt = 90 if (block_w < 0.06 * x_span) else 0
        ax_blocks.text(
            x_mid,
            0.5,
            txt,
            ha="center",
            va="center",
            fontsize=block_text_fontsize,
            color=(palette["block_sig_text"] if is_sig else palette["block_alt_text"]),
            rotation=rotate_txt,
            alpha=0.95,
            fontweight=("bold" if is_sig else "normal"),
            clip_on=True,
            zorder=5,
        )

    for e in x_bb_edges:
        ax_blocks.axvline(float(e), color=palette["block_edge"], alpha=0.68, label="_nolegend_")

    if np.isfinite(x_t100_start):
        ax_blocks.axvline(x_t100_start, color=palette["secondary"], linestyle="--", alpha=0.9, label="_nolegend_")
    if np.isfinite(x_t100_stop):
        ax_blocks.axvline(x_t100_stop, color=palette["secondary"], linestyle="--", alpha=0.9, label="_nolegend_")
    if np.isfinite(x_t90_start) and np.isfinite(x_t90_stop) and (x_t90_stop > x_t90_start):
        ax_blocks.axvspan(x_t90_start, x_t90_stop, ymin=0.0, ymax=1.0,
                          facecolor=palette["band"], edgecolor=palette["reference"],
                          linewidth=mpl.rcParams["patch.linewidth"], linestyle="--",
                          alpha=0.16, label="_nolegend_")

    ax_blocks.set_ylim(0.0, 1.0)
    ax_blocks.set_yticks([])
    # ax_blocks.set_ylabel("Bayesian Blocks", fontsize=label_fontsize)
    if not forpaper:
        threshold = rf" $> {snr_thr:g}\sigma$" if np.isfinite(snr_thr) else ""
        set_plot_title(ax_blocks, f"Bayesian Blocks (Li-Ma{threshold})", fontsize=title_fontsize)
    ax_blocks.set_xlabel(x_label, fontsize=label_fontsize)
    if tick_fontsize is not None:
        ax_blocks.tick_params(axis="x", labelsize=tick_fontsize)

    # Bursts span both edges of the rate panel. Reserve space for the key
    # instead of drawing it over error bars and the shaded duration window.
    place_legend(fig, key.values(), key.keys(), ncols=4, grow=figsize is None,
                 handlelength=1.4, columnspacing=1, handletextpad=0.4, labelspacing=0.3)

    if focus_t100 and x_lc_edges.size >= 2:
        x_lo = float(x_lc_edges[0])
        x_hi = float(x_lc_edges[-1])
        ax_mid.set_xlim(x_lo, x_hi)
        ax_blocks.set_xlim(x_lo, x_hi)

    fit_panel_aspect(fig.axes[0], figsize=figsize)
    if out is not None:
        suffix = Path(str(out)).suffix.lstrip(".") or "png"
        save_figure(fig, Path(str(out)).with_suffix(""), formats=(suffix,), **layout["savefig_kwargs"])

    if ax_top is None:
        return fig, (ax_mid, ax_blocks)
    return fig, (ax_top, ax_mid)
