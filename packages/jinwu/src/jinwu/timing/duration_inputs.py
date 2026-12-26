"""Resolve file-backed event views and check GTIs and timing reference frames."""

from __future__ import annotations

from pathlib import Path as _Path
from typing import Optional

import numpy as np

from jinwu.ogip.base import LightcurveDataBase, EventDataBase
from jinwu.ogip.bins import _positive_scalar_or_none as _txx54_positive_scalar


def _txx54_read_evt_file(path: _Path) -> dict:
    from astropy.io import fits
    from jinwu.io.events import _decode_evt

    # Use the same TIMEZERO/relative-GTI contract as object inputs.
    event = _txx54_read_event_object(EventDataBase(path=path, **_decode_evt(path)), arg_name=str(path))

    with fits.open(path, memmap=True) as hdul:
        if 'EVENTS' not in hdul:
            raise ValueError(f"事件文件缺少 EVENTS 扩展: {path}")

        evt_hdu = hdul['EVENTS']
        if evt_hdu.data is None or 'TIME' not in evt_hdu.columns.names:
            raise ValueError(f"EVENTS 扩展缺少 TIME 列: {path}")

        backscal = None
        backscal_raw = evt_hdu.header.get('BACKSCAL', None)
        if backscal_raw is not None:
            try:
                b = float(backscal_raw)
                if np.isfinite(b) and b > 0.0:
                    backscal = b
            except Exception:
                backscal = None

        area = None
        if 'REG00101' in hdul and hdul['REG00101'].data is not None and len(hdul['REG00101'].data) > 0:
            reg = hdul['REG00101'].data[0]
            try:
                shape = reg['SHAPE']
                if isinstance(shape, (bytes, bytearray)):
                    shape = shape.decode(errors='ignore')
                shape_u = str(shape).strip().upper()
                r = np.asarray(reg['R'], dtype=float).reshape(-1)
                if shape_u.startswith('CIRCLE') and r.size >= 1:
                    area = float(np.pi * r[0] ** 2)
                elif shape_u.startswith('ANNULUS') and r.size >= 2:
                    area = float(np.pi * (r[1] ** 2 - r[0] ** 2))
            except Exception:
                area = None

        # 无 region 时，退化为把 BACKSCAL 作为面积代理
        if area is None and backscal is not None:
            area = backscal

    event.update(area=area, backscal=backscal)
    return event


def _duration_time_reference(ev: EventDataBase, *, arg_name: str) -> dict:
    from jinwu.io.fits import _combine_mjdref

    meta = ev.meta
    header = ev.header or {}
    column_unit = next(
        (header.get('TUNIT'+str(key)[5:]) for key, value in header.items()
         if str(key).startswith('TTYPE') and str(value).upper() == 'TIME'),
        None,
    )
    unit = getattr(meta, 'timeunit', None) or header.get('TIMEUNIT') or column_unit or 's'
    if str(unit).strip().lower() not in {'s', 'sec', 'second', 'seconds'}:
        raise ValueError(f"{arg_name}: TIMEUNIT={unit!r}; txx requires seconds")
    mjdref = getattr(meta, 'mjdref', None)
    return {
        'timesys': getattr(meta, 'timesys', None) or header.get('TIMESYS'),
        'mjdref': _combine_mjdref(header) if mjdref is None else mjdref,
        'trefpos': getattr(meta, 'trefpos', None) or header.get('TREFPOS'),
    }


def _txx54_read_event_object(ev: EventDataBase, *, arg_name: str) -> dict:
    """将 EventDataBase/EventData 统一抽取为 txx 内部事件字典。"""
    time_reference = _duration_time_reference(ev, arg_name=arg_name)
    meta = getattr(ev, 'meta', None)
    header = getattr(ev, 'header', {}) or {}
    try:
        if hasattr(ev, 'absolute_time'):
            times = np.asarray(getattr(ev, 'absolute_time'), dtype=float)
        else:
            time_raw = np.asarray(getattr(ev, 'time', None), dtype=float)
            tz = float(getattr(ev, 'timezero', 0.0) or 0.0)
            times = time_raw + tz
    except Exception as exc:
        raise ValueError(f"{arg_name}: 读取事件时间失败") from exc

    times = np.asarray(times, dtype=float)
    times = times[np.isfinite(times)]
    if times.size == 0:
        raise ValueError(f"{arg_name}: 事件数据为空，无法计算 Txx")

    gti_start = None
    gti_stop = None
    gti_s = getattr(ev, 'gti_start', None)
    gti_e = getattr(ev, 'gti_stop', None)
    if gti_s is not None and gti_e is not None:
        gs = np.asarray(gti_s, dtype=float).reshape(-1)
        ge = np.asarray(gti_e, dtype=float).reshape(-1)
        if gs.size != ge.size or np.any(~np.isfinite(gs)) or np.any(~np.isfinite(ge)) or np.any(ge <= gs):
            raise ValueError(f'{arg_name}: invalid GTI')
        if gs.size:
            tz = float(getattr(ev, 'timezero', 0.0) or 0.0)
            gti_start, gti_stop = gs+tz, ge+tz

    if gti_start is None or gti_stop is None:
        raw_zero = float(getattr(meta, 'timezero', None) or header.get('TIMEZERO', 0.0))
        start = getattr(meta, 'tstart', None)
        stop = getattr(meta, 'tstop', None)
        start = header.get('TSTART') if start is None else start
        stop = header.get('TSTOP') if stop is None else stop
        gti_start = np.asarray([float(start)+raw_zero if start is not None else float(np.min(times))])
        gti_stop = np.asarray([float(stop)+raw_zero if stop is not None else float(np.max(times))])

    backscal = _txx54_positive_scalar(getattr(ev, 'backscal', None))
    if backscal is None:
        try:
            backscal = _txx54_positive_scalar(getattr(ev, 'get_keyword_ci')('BACKSCAL', None))
        except Exception:
            backscal = None
    if backscal is None:
        hdr = getattr(ev, 'header', None)
        if isinstance(hdr, dict):
            backscal = _txx54_positive_scalar(hdr.get('BACKSCAL', hdr.get('backscal', None)))

    ev_path = getattr(ev, 'path', None)
    return {
        'path': str(ev_path) if ev_path is not None else f"<{type(ev).__name__}>",
        'time': np.asarray(times, dtype=float),
        'gti_start': np.asarray(gti_start, dtype=float),
        'gti_stop': np.asarray(gti_stop, dtype=float),
        'area': None,
        'backscal': backscal,
        'time_reference': time_reference,
    }


def _verify_event_view(selected: EventDataBase, original: EventDataBase, role: str) -> None:
    """Check that a selected in-memory view belongs to the stated event file."""
    for key in ('OBS_ID', 'DETNAM', 'INSTRUME', 'TIMESYS', 'MJDREF', 'MJDREFI', 'MJDREFF', 'TREFPOS'):
        a, b = selected.get_keyword_ci(key), original.get_keyword_ci(key)
        if a is not None and b is not None and str(a).strip().upper() != str(b).strip().upper():
            raise ValueError(f"{role}: event file does not match the selected {key}")

    def absolute(evt: EventDataBase) -> np.ndarray:
        return np.asarray(evt.time, dtype=float) + float(evt.timezero or 0.0)

    selected_columns = [absolute(selected)]
    original_columns = [absolute(original)]
    for field in ('pi', 'channel'):
        src, disk = getattr(selected, field), getattr(original, field)
        if src is not None and disk is not None:
            selected_columns.append(np.asarray(src))
            original_columns.append(np.asarray(disk))
    for field in ('EVENT_ID', 'CCDID', 'RAWX', 'RAWY', 'DETX', 'DETY', 'X', 'Y'):
        src = (selected.raw_columns or {}).get(field)
        disk = (original.raw_columns or {}).get(field)
        if (src is not None and disk is not None and src.ndim == disk.ndim == 1
                and src.dtype.kind in 'biuf' and disk.dtype.kind in 'biuf'):
            if np.all(np.isfinite(src)) and np.all(np.isfinite(disk)):
                selected_columns.append(src)
                original_columns.append(disk)
    wanted, wanted_counts = np.unique(np.rec.fromarrays(selected_columns), return_counts=True)
    available, available_counts = np.unique(np.rec.fromarrays(original_columns), return_counts=True)
    offsets = np.searchsorted(available, wanted)
    if (np.any(offsets >= len(available)) or np.any(available[offsets] != wanted)
            or np.any(available_counts[offsets] < wanted_counts)):
        raise ValueError(f"{role}: selected event rows do not match the event file; provide the matching EVT")

    if original.gti_start is not None and original.gti_stop is not None:
        from jinwu.gti import merge_gti

        gs, ge = merge_gti(original.gti_start, original.gti_stop)
        if selected.gti_start is None or selected.gti_stop is None or gs is None or ge is None:
            raise ValueError(f"{role}: selected event GTI does not match the event file")
        shift = float(selected.timezero or 0.0) - float(original.timezero or 0.0)
        starts, stops = selected.gti_start + shift, selected.gti_stop + shift
        tol = max(1e-9, 2 * abs(np.spacing(float(original.timezero or 0.0))))
        idx = np.searchsorted(gs, starts + tol, side='right') - 1
        if (np.any(idx < 0) or np.any(stops > ge[idx] + tol)
                or np.any(~np.isfinite(starts) | ~np.isfinite(stops) | (stops <= starts))):
            raise ValueError(f"{role}: selected event GTI extends outside the event file GTI")


def _resolve_duration_event(
    obj: EventDataBase | LightcurveDataBase | str | _Path,
    *,
    event_path: str | _Path | None,
    role: str,
) -> EventDataBase:
    """Resolve a duration input to a file-backed event selection."""
    from jinwu.io.events import read_event
    from jinwu.io.lightcurve import _decode_lc
    from jinwu.io.fits import _guess_ogip_kind
    from jinwu.ogip.rebin import resolve_curve_events

    if isinstance(obj, (str, _Path)):
        input_path = _Path(obj).expanduser()
        if not input_path.is_file():
            raise FileNotFoundError(f"{role}: file not found: {input_path}")
        kind = _guess_ogip_kind(input_path)
        if kind == 'evt':
            if event_path is not None and _Path(event_path).expanduser().resolve() != input_path.resolve():
                raise ValueError(f"{role}: two different EVT files were supplied")
            return read_event(input_path, EventDataBase)
        if kind != 'lc':
            raise TypeError(f"{role}: an EVT file is required, got {kind!r}: {input_path}")
        obj = LightcurveDataBase(path=input_path, **_decode_lc(input_path))
    if isinstance(obj, LightcurveDataBase):
        events = resolve_curve_events(obj, event_path)
        if events is None:
            raise ValueError(f"{role}: a matching filtered EVT file is required to measure Txx")
        obj = events
        event_path = None
    if not isinstance(obj, EventDataBase):
        raise TypeError(f"{role}: an EVT file or a file-backed event selection is required")
    backing = event_path if event_path is not None else obj.path
    path = None if backing is None else _Path(backing).expanduser()
    if path is None or not path.is_file() or _guess_ogip_kind(path) != 'evt':
        raise ValueError(f"{role}: a matching filtered EVT file is required to measure Txx")
    _verify_event_view(obj, read_event(path, EventDataBase), role)
    return obj


def _txx54_event_input_to_dict(
    obj: EventDataBase | LightcurveDataBase | str | _Path,
    *,
    arg_name: str,
    event_path: str | _Path | None = None,
) -> dict:
    from jinwu.io.fits import _guess_ogip_kind

    if isinstance(obj, (str, _Path)):
        path = _Path(obj).expanduser()
        agrees = event_path is None or path.resolve() == _Path(event_path).expanduser().resolve()
        if agrees and path.is_file() and _guess_ogip_kind(path) == 'evt':
            return _txx54_read_evt_file(path)
    event = _resolve_duration_event(obj, event_path=event_path, role=arg_name)
    return _txx54_read_event_object(event, arg_name=arg_name)


def _require_matching_duration_clock(src: dict, bkg: dict) -> None:
    for key in ('timesys', 'mjdref', 'trefpos'):
        a = src.get(key)
        b = bkg.get(key)
        if a is not None and b is not None:
            equal = np.isclose(a, b, rtol=0, atol=1e-10) if key == 'mjdref' else str(a).upper() == str(b).upper()
            if not equal:
                raise ValueError(f'ON/OFF time reference differs: {key}')


def _txx54_convert_event_inputs(
    lc_src,
    background,
    alpha: Optional[float],
    *,
    evt_binsize: float,
    event_path: str | _Path | None = None,
    background_event_path: str | _Path | None = None,
) -> tuple[dict, Optional[dict], Optional[float]]:
    # evt_binsize 在事件直输模式下不参与输入转换；保留参数仅为兼容签名
    _ = float(evt_binsize)

    src_evt = _txx54_event_input_to_dict(lc_src, arg_name='lc_src', event_path=event_path)
    if background is None and background_event_path is not None:
        background = background_event_path
    bkg_evt = None if background is None else _txx54_event_input_to_dict(
        background, arg_name='background', event_path=background_event_path,
    )

    # 事件输入下，若未显式传 alpha，则优先用事件元信息估计
    if bkg_evt is not None and alpha is None:
        bs_src = _txx54_positive_scalar(src_evt.get('backscal', None))
        bs_bkg = _txx54_positive_scalar(bkg_evt.get('backscal', None))
        if bs_src is not None and bs_bkg is not None:
            alpha = float(bs_src / bs_bkg)
        else:
            a_src = src_evt.get('area', None)
            a_bkg = bkg_evt.get('area', None)
            if a_src is not None and a_bkg is not None and np.isfinite(a_src) and np.isfinite(a_bkg) and a_bkg > 0:
                alpha = float(a_src / a_bkg)

    return src_evt, bkg_evt, alpha


def _duration_fixed_edges(start: float, stop: float, width: float) -> np.ndarray:
    """Uniform edges in seconds, with a possibly short final bin; never overshoot."""
    if not (np.isfinite(start) and np.isfinite(stop) and stop > start
            and np.isfinite(width) and width > 0):
        raise ValueError('Invalid duration interval or evt_binsize')
    if start + width <= start:
        raise ValueError('evt_binsize is below the resolution of the time grid')
    inner = np.arange(start + width, stop, width)
    tol = 2 * np.spacing(max(abs(start), abs(stop), width))
    if inner.size and stop - inner[-1] <= tol:
        inner = inner[:-1]
    return np.r_[start, inner, stop]
