"""In-memory event filtering and time-bin labels."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional, Tuple, TypeVar, cast
import warnings

import numpy as np

from jinwu import gti as gtimod

from .base import EventDataBase

_EventT = TypeVar("_EventT", bound=EventDataBase)


def _masked_raw_event_columns(ev: EventDataBase, mask: np.ndarray) -> dict[str, np.ndarray] | None:
    """Retain only auxiliary event columns aligned with the current rows."""
    if ev.raw_columns is None:
        return None
    return {
        name: values[mask]
        for name, column in ev.raw_columns.items()
        if (values := np.asarray(column)).ndim > 0 and len(values) == mask.size
    }


def _masked_event_columns(ev: EventDataBase, mask: np.ndarray, *, integer_pi: bool = False) -> dict[str, Any]:
    """Return the masked column payload shared by EventData filters."""
    def column(name: str, dtype: Any = None):
        values = getattr(ev, name, None)
        return None if values is None else np.asarray(values, dtype=dtype)[mask]

    return {
        "time": np.asarray(ev.time, dtype=float)[mask],
        "time_raw": ev.time_raw[mask] if ev.time_raw.shape == mask.shape else ev.time_raw[:0],
        "time_rel": ev.time_rel[mask] if ev.time_rel.shape == mask.shape else ev.time_rel[:0],
        "pi": column("pi", int if integer_pi else None),
        "channel": column("channel", int if integer_pi else None),
        "x": column("x"),
        "y": column("y"),
        "energy": column("energy"),
    }


def _new_event_like(ev: _EventT, **updates: Any) -> _EventT:
    """Build a filtered event object with the original type and metadata."""
    payload: dict[str, Any] = {
        'path': ev.path,
        'time': ev.time,
        'time_raw': ev.time_raw,
        'time_rel': ev.time_rel,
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
        merged_start, merged_stop = gtimod.merge_gti(gti_start, gti_stop)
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


def slice_events(
    evt: _EventT,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    *,
    pi_min: Optional[int] = None,
    pi_max: Optional[int] = None,
    ch_min: Optional[int] = None,
    ch_max: Optional[int] = None,
) -> _EventT:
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
    >>> # 先用本次响应的 EBOUNDS 确定完整带内道。
    >>> # 例如 PI 50 从 0.50 keV 开始、PI 399 到 4.00 keV 结束。
    >>> evt_filtered = evt.slice(tmin=100, tmax=500, pi_min=50, pi_max=399)
    >>>
    >>> # 仅能段筛选
    >>> evt_energy = evt.slice(pi_min=50, pi_max=399)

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

    return _new_event_like(
        evt,
        **_masked_event_columns(evt, mask),
        raw_columns=_masked_raw_event_columns(evt, mask),
    )


def _coerce_time_bound(val: Optional[float | Any], ev: Optional[EventDataBase] = None) -> Optional[float]:
    """将 tmin/tmax 归一化为 float 秒（相对时间），支持 astropy/jinwu 的 Time/TimeDelta。

    - 若为 None，直接返回 None；
    - 若为 float/int，直接视为相对时间秒数；
    - 若为 Time 对象且提供了 ev.timezero_obj，则转换为相对时间：
      相对时间 = (Time - timezero_obj).sec
    - 若为 TimeDelta，则直接取 .sec
    """
    if val is None:
        return None

    # 检查是否为 Time 对象（非 TimeDelta）
    # 优先检查是否有 timezero_obj 可用于转换
    if ev is not None and getattr(ev, 'timezero_obj', None) is not None:
        timezero_obj = cast(Any, ev.timezero_obj)
        # 尝试判断 val 是否为 Time 对象（有 jd 属性但非 TimeDelta）
        has_jd = hasattr(val, 'jd')
        is_timedelta = hasattr(val, 'to_value') and not has_jd

        if has_jd and not is_timedelta:
            # val 是 Time 对象，转换为相对时间
            try:
                # 相对时间 = (val - timezero_obj) 的秒数
                diff = cast(Any, val) - timezero_obj
                if hasattr(diff, 'sec'):
                    return float(diff.sec)
                elif hasattr(diff, 'to_value'):
                    return float(cast(Any, diff).to_value('sec'))
            except Exception:
                pass

    # astropy.time.TimeDelta 或其他有 to_value 的对象
    try:
        if hasattr(val, 'to_value'):
            try:
                return float(cast(Any, val).to_value('sec'))
            except Exception:
                pass
        # 某些 Time-like 对象可能有 .sec 属性
        sec_attr = getattr(val, 'sec', None)
        if sec_attr is not None and not isinstance(sec_attr, (list, tuple, np.ndarray)):
            try:
                return float(sec_attr)
            except Exception:
                pass
    except Exception:
        pass

    # 回退：尝试当作标量秒数（相对时间）
    try:
        return float(val)  # type: ignore[arg-type]
    except Exception as exc:
        raise TypeError("tmin/tmax must be float seconds (relative time) or Time-like object") from exc


def bin_event_rows(
    ev: _EventT,
    binsize: float,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
) -> _EventT:
    """Return the same kind of event table, labelled with half-open time bins.

    Width and optional bounds are in seconds, with numeric bounds relative to
    the event object's time zero. FITS stores the window as BINSTART/BINSTOP
    offsets from BINZERO in the event time system, and BINSIZE in seconds.
    """
    width = float(binsize)
    zero = float(ev.timezero)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("binsize must be positive and finite")
    if not np.isfinite(zero):
        raise ValueError("The event time zero must be finite")
    unit = ev.get_keyword_ci("TIMEUNIT")
    if unit is not None and str(unit).strip().casefold() not in {"s", "sec", "second", "seconds"}:
        raise ValueError("Event bin labels require TIME in seconds")

    times = np.asarray(ev.time, dtype=float)
    if times.ndim != 1:
        raise ValueError("Event TIME must be a one-dimensional array")
    valid_time = np.isfinite(times)
    starts, stops = ev.gti_start, ev.gti_stop
    has_gti = starts is not None or stops is not None
    if has_gti:
        if starts is None or stops is None:
            raise ValueError("Event GTI requires both START and STOP")
        starts, stops = np.asarray(starts, dtype=float), np.asarray(stops, dtype=float)
        if (starts.ndim != 1 or starts.shape != stops.shape
                or not np.all(np.isfinite(starts) & np.isfinite(stops) & (stops > starts))):
            raise ValueError("Event GTIs must have finite, increasing endpoints")
        starts, stops = gtimod.merge_gti(starts, stops, tol=0.0)

    start, stop = _coerce_time_bound(tmin, ev), _coerce_time_bound(tmax, ev)
    if starts is not None and stops is not None:
        if start is None:
            start = float(starts[0])
        if stop is None:
            stop = float(stops[-1])
    elif np.any(valid_time):
        finite_times = times[valid_time]
        first, last = float(np.min(finite_times)), float(np.max(finite_times))
        if start is None:
            start = first
        if stop is None:
            # Without a GTI, include the last arrival in the half-open window.
            stop = last + width if first == last else float(np.nextafter(last, np.inf))
    if start is None or stop is None:
        raise ValueError("Provide tmin and tmax for an empty event table without GTIs")
    if not (np.isfinite(start) and np.isfinite(stop) and stop > start):
        raise ValueError("Event bin bounds must be finite with tmin < tmax")
    if (stop - start) / width >= 2**53 or width < np.spacing(max(abs(start), abs(stop))):
        raise ValueError("binsize is below the floating-point resolution of the event bin grid")

    selected = valid_time & (times >= start) & (times < stop)
    if starts is not None and stops is not None:
        interval = np.searchsorted(starts, times, side="right") - 1
        selected &= (interval >= 0) & (times < stops[np.maximum(interval, 0)])
    elif has_gti:
        # An explicitly empty GTI table contributes no good times.
        selected[:] = False

    samples = times[selected]
    indices = np.floor((samples - start) / width).astype(np.int64)
    # A rounded quotient can land on the wrong side of an integer. Compare
    # with the left/right edges represented by the same saved grid.
    indices -= samples < start + indices * width
    indices += samples >= start + (indices + 1) * width
    labels = np.full(times.shape, -1, dtype=np.int64)
    labels[selected] = indices

    raw_columns = {name: values for name, values in (ev.raw_columns or {}).items()
                   if name.upper() != "TIME_BIN"}
    raw_columns["TIME_BIN"] = labels
    columns = tuple(name for name in ev.columns if name.upper() != "TIME_BIN") + ("TIME_BIN",)
    header = dict(ev.header or {}, BINZERO=zero, BINSTART=start, BINSTOP=stop, BINSIZE=width)
    result = replace(ev, header=header, columns=columns, raw_columns=raw_columns)
    warnings.warn(
        f"事件表重分箱按 TIME 和 GTI 分配 TIME_BIN，箱宽 {width:g} s。"
        f" Event rebin labelled the original rows by TIME and GTI with {width:g} s bins.",
        RuntimeWarning, stacklevel=3,
    )
    return result


def filter_time(ev: _EventT, *, tmin: Optional[float] = None, tmax: Optional[float] = None) -> _EventT:
    """按时间范围过滤 EventData（闭区间）。

    参数
    ----
    ev : EventData
        事件数据（time 为相对时间）
    tmin/tmax : float | Time | TimeDelta, optional
        时间范围限制：
        - float: 相对时间（秒），直接与 ev.time 比较
        - Time 对象: 自动转换为相对时间（需要 ev.timezero_obj）
        - TimeDelta: 取秒数作为相对时间

    返回
    ----
    EventData
        过滤后的副本（不修改原数据）

    示例
    ----
    >>> # 使用相对时间（秒）
    >>> ev_filtered = filter_time(ev, tmin=0, tmax=1000)
    >>> # 使用 Time 对象
    >>> from astropy.time import Time
    >>> t0 = Time('2024-01-01T00:00:00', format='isot')
    >>> t1 = Time('2024-01-01T00:10:00', format='isot')
    >>> ev_filtered = filter_time(ev, tmin=t0, tmax=t1)
    """
    t = np.asarray(ev.time, dtype=float)
    if t.size == 0:
        return ev
    mask = np.ones(t.size, dtype=bool)

    # 转换时间边界（支持 Time 对象）
    tmin_f = _coerce_time_bound(tmin, ev)
    tmax_f = _coerce_time_bound(tmax, ev)

    if tmin_f is not None:
        mask &= (t >= tmin_f)
    if tmax_f is not None:
        mask &= (t <= tmax_f)

    return _new_event_like(
        ev,
        **_masked_event_columns(ev, mask),
        raw_columns=_masked_raw_event_columns(ev, mask),
    )


def filter_energy(ev: _EventT, *, pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> _EventT:
    """Filter EventData by PI/CHANNEL range (inclusive). Prefer PI column if present."""
    # prefer PI then CHANNEL
    if ev.pi is not None:
        arr = np.asarray(ev.pi, dtype=int)
    elif ev.channel is not None:
        arr = np.asarray(ev.channel, dtype=int)
    else:
        # nothing to filter
        return ev
    if arr.size == 0:
        return ev
    mask = np.ones(arr.size, dtype=bool)
    if pi_min is not None:
        mask &= (arr >= int(pi_min))
    if pi_max is not None:
        mask &= (arr <= int(pi_max))
    return _new_event_like(
        ev,
        **_masked_event_columns(ev, mask, integer_pi=True),
        raw_columns=_masked_raw_event_columns(ev, mask),
    )


def merge_gti(gti_start: Optional[np.ndarray], gti_stop: Optional[np.ndarray], *, tol: float = 1e-9) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """兼容包装：委托到 `gtimod.merge_gti`。"""
    return gtimod.merge_gti(gti_start, gti_stop, tol=tol)


def trim_events_to_gti(ev: _EventT, *, tol: float = 1e-9) -> _EventT:
    """根据 EventData 中的 GTI 裁剪事件。如果没有 GTI，返回原始对象副本。

    返回的新 `EventData` 会把 `gti_start/gti_stop` 规范化为合并后的区间。
    """
    if ev.gti_start is None or ev.gti_stop is None:
        return ev
    ms, me = merge_gti(ev.gti_start, ev.gti_stop, tol=tol)
    if ms is None or me is None:
        return ev

    t = np.asarray(ev.time, dtype=float)

    # 重新计算合并后 GTI 的 Time 对象
    gti_start_obj_new = None
    gti_stop_obj_new = None
    if ev.timezero_obj is not None and ms is not None and me is not None:
        try:
            from astropy.time import TimeDelta
            gti_start_obj_new = ev.timezero_obj + TimeDelta(ms, format='sec')
            gti_stop_obj_new = ev.timezero_obj + TimeDelta(me, format='sec')
        except Exception:
            pass

    if t.size == 0:
        # empty events, but update GTI fields
        return _new_event_like(
            ev,
            time=t,
            gti_start=ms,
            gti_stop=me,
            gti_start_obj=gti_start_obj_new,
            gti_stop_obj=gti_stop_obj_new,
            gti=[(float(s), float(e)) for s, e in zip(ms, me)],
            raw_columns=_masked_raw_event_columns(ev, np.zeros(0, dtype=bool)),
        )

    mask = np.zeros(t.size, dtype=bool)
    for s, e in zip(ms, me):
        mask |= (t >= float(s)) & (t <= float(e))

    return _new_event_like(
        ev,
        **_masked_event_columns(ev, mask),
        gti_start=ms,
        gti_stop=me,
        gti_start_obj=gti_start_obj_new,
        gti_stop_obj=gti_stop_obj_new,
        gti=[(float(s), float(e)) for s, e in zip(ms, me)],
        raw_columns=_masked_raw_event_columns(ev, mask),
    )


def _infer_time_bounds(
    ev: EventDataBase | None,
    tmin: Optional[float],
    tmax: Optional[float],
) -> tuple[Optional[float], Optional[float]]:
    """Keep the current time window when bounds were not supplied."""
    if ev is None or tmin is not None:
        return tmin, tmax
    time = getattr(ev, 'time', None)
    if time is None or len(time) == 0:
        return tmin, tmax
    t = np.asarray(time, dtype=float)
    return float(t.min()), float(t.max()) if tmax is None else tmax


def _infer_pi_bounds(
    ev: EventDataBase | None,
    pi_min: Optional[int],
    pi_max: Optional[int],
) -> tuple[Optional[int], Optional[int]]:
    """Keep the current PI bounds when bounds were not supplied."""
    if ev is None or pi_min is not None:
        return pi_min, pi_max
    pi = getattr(ev, 'pi', None)
    if pi is None:
        return pi_min, pi_max
    arr = np.asarray(pi, dtype=int)
    if arr.size == 0:
        return pi_min, pi_max
    return int(arr.min()), int(arr.max()) if pi_max is None else pi_max
