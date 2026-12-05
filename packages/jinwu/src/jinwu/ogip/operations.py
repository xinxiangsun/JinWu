"""Slice native events and operate on OGIP channel grids."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING, cast

import numpy as np

from jinwu.gti import merge_gti

if TYPE_CHECKING:
    from .data import EventData, PhaData


def _masked_event_columns(ev: EventData, mask: np.ndarray, *, integer_pi: bool = False) -> dict[str, Any]:
    """Return the masked column payload shared by EventData filters."""
    def column(name: str, dtype: Any = None):
        values = getattr(ev, name, None)
        return None if values is None else np.asarray(values, dtype=dtype)[mask]

    return {
        "time": np.asarray(ev.time, dtype=float)[mask],
        "pi": column("pi", int if integer_pi else None),
        "channel": column("channel", int if integer_pi else None),
        "x": column("x"),
        "y": column("y"),
        "energy": column("energy"),
    }


def _new_event_like(ev: EventData, **updates: Any) -> EventData:
    """Build a filtered event object with the original type and metadata."""
    payload: dict[str, Any] = {
        'path': ev.path,
        'time': ev.time,
        'timezero': ev.timezero,
        'timezero_obj': ev.timezero_obj,
        'telescop': ev.telescop,
        'pi': ev.pi,
        'channel': ev.channel,
        'x': ev.x,
        'y': ev.y,
        'gti_start': ev.gti_start,
        'gti_stop': ev.gti_stop,
        'gti_start_obj': ev.gti_start_obj,
        'gti_stop_obj': ev.gti_stop_obj,
        'gti': ev.gti,
        'raw_columns': ev.raw_columns,
        'colmap': ev.colmap,
        'energy': ev.energy,
        'ebounds': ev.ebounds,
        'header': ev.header,
        'meta': ev.meta,
        'columns': ev.columns,
        'headers_dump': ev.headers_dump,
    }
    payload.update(updates)
    ev_cls = type(ev)
    return ev_cls(**payload)


def _read_column_from_evt(path: str | Path, colname: str):
    """从事件 FITS 文件中读取指定列，若不存在返回 None。"""
    from astropy.io import fits

    p = Path(path)
    try:
        with fits.open(p) as h:
            hevt = None
            for ext in h:
                d = getattr(ext, 'data', None)
                if d is None:
                    continue
                cols = getattr(d, 'columns', None)
                if cols is not None and 'TIME' in cols.names:
                    hevt = ext
                    break
            if hevt is None:
                return None
            d = cast(Any, hevt).data
            if colname in d.columns.names:
                return np.asarray(d[colname])
    except Exception:
        return None
    return None


def estimate_exposure_from_eventdata(
    ev: object,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
) -> float:
    """Estimate EventData exposure, optionally clipped to ``[tmin, tmax]``.

    Uses the merged GTI total first, then ``OgipMeta`` TSTART/TSTOP, then the
    event time span. Clipping keeps only the overlapping part of each interval
    and never counts negative widths.
    """
    def clipped_width(starts: object, stops: object) -> float:
        start_arr = np.asarray(starts, dtype=float)
        stop_arr = np.asarray(stops, dtype=float)
        if tmin is not None:
            start_arr = np.maximum(start_arr, float(tmin))
        if tmax is not None:
            stop_arr = np.minimum(stop_arr, float(tmax))
        return float(np.maximum(stop_arr - start_arr, 0.0).sum())

    gti_start = getattr(ev, "gti_start", None)
    gti_stop = getattr(ev, "gti_stop", None)
    if gti_start is not None and gti_stop is not None:
        merged_start, merged_stop = merge_gti(gti_start, gti_stop)
        if merged_start is not None and merged_stop is not None and merged_start.size > 0:
            return clipped_width(merged_start, merged_stop)
    meta = getattr(ev, "meta", None)
    if meta is not None:
        from .base import OgipMeta

        if isinstance(meta, OgipMeta):
            tstart = getattr(meta, "tstart", None)
            tstop = getattr(meta, "tstop", None)
            if tstart is not None and tstop is not None:
                return clipped_width([tstart], [tstop])
    time = getattr(ev, "time", None)
    if time is not None and getattr(time, "size", 0) > 0:
        return clipped_width([np.min(time)], [np.max(time)])
    return 0.0


def slice_pha(
    pha: 'PhaData',
    *,
    emin: Optional[float] = None,
    emax: Optional[float] = None,
    ch_lo: Optional[int] = None,
    ch_hi: Optional[int] = None,
) -> 'PhaData':
    """按能量或道范围筛选 PHA，返回新实例。

    参数
    - pha: 输入 PHA 数据
    - emin/emax: 能量范围(keV); 需 ebounds 存在
    - ch_lo/ch_hi: 道范围（优先级低于能量）

    返回
    - 新的 PhaData 实例

    English
    Filter PHA by energy (needs ebounds) or channel range; returns new instance.
    """
    mask = np.ones(pha.channels.size, dtype=bool)

    if emin is not None or emax is not None:
        if pha.ebounds is None:
            raise ValueError(
                "Energy-based slicing requires EBOUNDS; use ch_lo/ch_hi instead."
            )
        ch, e_lo, e_hi = pha.ebounds
        if emin is not None:
            mask &= (e_hi > float(emin))
        if emax is not None:
            mask &= (e_lo < float(emax))

        # ebounds 与 channels 对齐
        idx_map = {int(c): i for i, c in enumerate(pha.channels)}
        sel_ch = ch[mask]
        sel_idx = np.array(
            [idx_map[int(c)] for c in sel_ch if int(c) in idx_map],
            dtype=int
        )
    else:
        if ch_lo is not None:
            mask &= (pha.channels >= int(ch_lo))
        if ch_hi is not None:
            mask &= (pha.channels <= int(ch_hi))
        sel_idx = np.where(mask)[0]

    sliced_ebounds = None
    if pha.ebounds is not None:
        eb_ch, eb_lo, eb_hi = (np.asarray(part) for part in pha.ebounds)
        lookup = {int(channel): index for index, channel in enumerate(eb_ch)}
        selected = np.asarray(pha.channels)[sel_idx]
        if any(int(channel) not in lookup for channel in selected):
            raise ValueError("EBOUNDS does not cover every selected PHA channel")
        eb_idx = np.asarray([lookup[int(channel)] for channel in selected], dtype=int)
        sliced_ebounds = (eb_ch[eb_idx], eb_lo[eb_idx], eb_hi[eb_idx])

    pha_cls = type(pha)
    return pha_cls(
        path=pha.path,
        channels=pha.channels[sel_idx],
        counts=pha.counts[sel_idx],
        stat_err=pha.stat_err[sel_idx] if pha.stat_err is not None else None,
        exposure=pha.exposure,
        backscal=pha.backscal,
        areascal=pha.areascal,
        quality=pha.quality[sel_idx] if pha.quality is not None else None,
        grouping=pha.grouping[sel_idx] if pha.grouping is not None else None,
        ebounds=sliced_ebounds,
        header=pha.header,
        meta=pha.meta,
        headers_dump=pha.headers_dump,
    )


def rebin_pha(pha: 'PhaData', *, factor: Optional[int] = None, min_counts: Optional[float] = None) -> 'PhaData':
    """道聚合（rebinning）：按固定因子或最小计数阈值合并道。

    参数
    - pha: 输入 PHA 数据
    - factor: 固定聚合因子（如 2 表示两两合并）；与 min_counts 互斥
    - min_counts: 基于最小计数阈值在 Python 内聚合；若既未提供 factor 也未提供 min_counts，
                  将使用 pha.grouping 若存在，否则默认 factor=1（不聚合）

    返回
    - 新实例，channels/counts 长度取决于聚合方式

    English
    Rebin PHA by grouping channels (fixed factor, min counts, or existing grouping); returns new instance.
    """
    from jinwu.ogip.grouping import (
        _group_flags_to_ids, _min_counts_grouping, _min_counts_quality,
        _sum_group_columns, fold_group_quality,
    )

    ch = pha.channels
    cnt = pha.counts
    err = pha.stat_err

    if factor is not None and min_counts is not None:
        raise ValueError("factor 与 min_counts 互斥")
    if factor is not None:
        if isinstance(factor, (bool, np.bool_)) or not isinstance(factor, (int, np.integer)) or factor <= 0:
            raise ValueError("factor 必须为正整数")
        if factor == 1:
            return pha

    # 确定分组数组
    grouping = None
    generated_group_ids = False
    # 逐通道有效质量：min_counts 路径叠加"尾组 QUALITY=2"（HEASoft loadMin），
    # 其余路径沿用输入 quality；随后按组折叠（rebinChannels 规则）。
    per_ch_quality = None
    if min_counts is not None:
        # 基于最小计数阈值的贪心聚合
        grouping, tail_start = _min_counts_grouping(cnt, min_counts)
        per_ch_quality = _min_counts_quality(grouping.size, tail_start, pha.quality)
    elif factor is not None:
        # 固定因子聚合
        n = ch.size
        grouping = np.zeros(n, dtype=int)
        gid = 1
        for i in range(n):
            grouping[i] = gid
            if (i + 1) % int(factor) == 0 and i < n - 1:
                gid += 1
        generated_group_ids = True
    elif getattr(pha, 'grouping', None) is not None:
        # 使用已有的 grouping 数组
        grouping = np.asarray(pha.grouping, dtype=int)
    else:
        # 默认：不聚合（factor=1）
        return pha

    if per_ch_quality is None and pha.quality is not None:
        per_ch_quality = np.asarray(pha.quality, dtype=int).ravel()

    # grouping 兼容：支持 OGIP 标志位(1/-1/0) 与历史组号编码(1,2,3...)
    g_arr = np.asarray(grouping, dtype=int)
    if generated_group_ids:
        # factor 路径的组号可能恰好全为 1（factor >= nch），不能按 OGIP 标志位解读
        gid_arr = np.where(g_arr > 0, g_arr, 0)
    else:
        gid_arr = _group_flags_to_ids(g_arr)

    # 按 grouping 数组聚合
    gids = np.unique(gid_arr[gid_arr > 0])
    if gids.size == 0:
        return pha

    new_ch, new_counts = _sum_group_columns(ch, cnt, gid_arr, gids)
    if err is not None:
        new_err = np.asarray([np.sqrt(np.sum(err[gid_arr == int(gid)] ** 2))
                              for gid in gids], dtype=float)
    else:
        new_err = np.sqrt(new_counts)
    # 组质量折叠：组首质量起步、其后最后一个非零成员覆盖（HEASoft
    # pha::rebinChannels 的 "any bad quality in a bin makes the bin bad" 规则）
    new_quality = fold_group_quality(per_ch_quality, gid_arr, gids)

    # 聚合 EBOUNDS（若存在）
    new_ebounds = None
    if pha.ebounds is not None:
        ch_all, e_lo, e_hi = pha.ebounds
        eb_ch = []
        eb_lo = []
        eb_hi = []
        for gid in gids:
            mask = gid_arr == int(gid)
            idxs = np.where(mask)[0]
            eb_ch.append(int(ch[idxs][0]))
            eb_lo.append(float(np.min(e_lo[idxs])))
            eb_hi.append(float(np.max(e_hi[idxs])))
        new_ebounds = (np.asarray(eb_ch, dtype=int), np.asarray(eb_lo, dtype=float), np.asarray(eb_hi, dtype=float))

    pha_cls = type(pha)
    return pha_cls(
        path=pha.path,
        channels=new_ch,
        counts=new_counts,
        stat_err=new_err if new_err is not None and new_err.size > 0 else None,
        exposure=pha.exposure,
        backscal=pha.backscal,
        areascal=pha.areascal,
        quality=new_quality,
        grouping=None,
        ebounds=new_ebounds if new_ebounds is not None else pha.ebounds,
        header=pha.header,
        meta=pha.meta,
        headers_dump=pha.headers_dump,
    )



# ==================== Event Operations ====================

def slice_events(
    evt: 'EventData',
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    *,
    pi_min: Optional[int] = None,
    pi_max: Optional[int] = None,
    ch_min: Optional[int] = None,
    ch_max: Optional[int] = None,
) -> 'EventData':
    """按时间和/或能量范围筛选事件，返回新实例。

    参数 (Parameters)
    ----------------
    evt : EventData
        输入事件数据
    tmin, tmax : float, optional
        时间下/上界（闭区间）；None 表示不限
    pi_min, pi_max : int, optional
        PI 通道范围（闭区间）；需 evt.pi 存在
    ch_min, ch_max : int, optional
        CHANNEL 范围（闭区间）；需 evt.channel 存在；优先级低于 PI

    返回 (Returns)
    -------------
    EventData
        筛选后的新事件实例

    示例 (Example)
    -------------
    >>> # 仅时间筛选
    >>> evt_t = evt.slice(tmin=100, tmax=500)
    >>>
    >>> # 时间 + PI 能段筛选（例如 0.5-4 keV 对应 PI 50-400）
    >>> evt_filtered = evt.slice(tmin=100, tmax=500, pi_min=50, pi_max=400)
    >>>
    >>> # 仅能段筛选
    >>> evt_energy = evt.slice(pi_min=50, pi_max=400)

    English
    -------
    Filter events by time and/or energy (PI/CHANNEL) range; returns new instance.
    """
    mask = np.ones(evt.time.size, dtype=bool)

    # 时间筛选
    if tmin is not None:
        mask &= (evt.time >= float(tmin))
    if tmax is not None:
        mask &= (evt.time <= float(tmax))

    # 能量筛选：优先 PI，其次 CHANNEL
    if pi_min is not None or pi_max is not None:
        if evt.pi is None:
            raise ValueError("PI-based slicing requires evt.pi; use ch_min/ch_max instead.")
        if pi_min is not None:
            mask &= (evt.pi >= int(pi_min))
        if pi_max is not None:
            mask &= (evt.pi <= int(pi_max))
    elif ch_min is not None or ch_max is not None:
        if evt.channel is None:
            raise ValueError("CHANNEL-based slicing requires evt.channel.")
        if ch_min is not None:
            mask &= (evt.channel >= int(ch_min))
        if ch_max is not None:
            mask &= (evt.channel <= int(ch_max))

    evt_cls = type(evt)
    return evt_cls(
        path=evt.path,
        time=evt.time[mask],
        pi=evt.pi[mask] if evt.pi is not None else None,
        channel=evt.channel[mask] if evt.channel is not None else None,
        gti_start=evt.gti_start,
        gti_stop=evt.gti_stop,
        header=evt.header,
        meta=evt.meta,
        headers_dump=evt.headers_dump,
    )
