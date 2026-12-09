"""Python XSELECT-compatible event selection, sessions and product extraction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Generic, Optional, TypeVar, cast
import warnings

import numpy as np
from astropy.time import Time, TimeDelta

from jinwu import gti as gtimod
from jinwu.ftools import ftselect as exprmod
from jinwu.ftools import region as regionmod
from jinwu.ftools import xselect_mdb

from jinwu.io.events import _read_column_from_evt, read_event

from .base import EventDataBase
from .lightcurve import LightcurveData
from .selection import (
    _coerce_time_bound,
    _infer_pi_bounds,
    _infer_time_bounds,
    _masked_event_columns,
    _masked_raw_event_columns,
    _new_event_like,
    estimate_exposure_from_eventdata,
    filter_energy,
    filter_time,
    merge_gti,
    slice_events,
)
from .spectrum import PhaData

_EventT = TypeVar("_EventT", bound=EventDataBase)


class _XSelectSession(Generic[_EventT]):
    """Interactive-style session holding original events and current filters.

    Usage:
      sess = XSelectSession('events.evt')
      sess.apply_time(tmin=0, tmax=100)
      sess.apply_region({'type':'circle','x':10,'y':10,'r':5})
      sess.clear_region()
      ev = sess.current  # EventData

    Implementation notes:
    - The session stores `original` (the unfiltered EventData) and `current`.
    - Filters are tracked in `state` and any change recomputes `current`
      by calling the module-level `select_events` against `original`.
    - An EventData input supplies the initial rows. Pass its file path to
      explicitly start a session from the full original event file.
    """

    _event_type: type[_EventT]

    def __init__(self, source: str | Path | _EventT, *, keep_original: bool = True):
        # read original events when a path is provided; otherwise use provided EventData
        if isinstance(source, self._event_type):
            self.provided_ev = source
            self.path = getattr(source, 'path', None)
            # An EventData can have the original filename but already contain
            # selected rows. A path input explicitly starts from the full file.
            self.original = source
        else:
            self.path = Path(cast(str | Path, source))
            self.original = read_event(self.path, self._event_type)

        # current view and state
        self.current = self.original
        self.state: dict = {
            'tmin': None, 'tmax': None,
            'pi_min': None, 'pi_max': None,
            'region': None, 'invert_region': False,
            'expr': None,
        }

    def recompute(self):
        """Recompute `current` from `original` using tracked state."""
        invert_region_val = self.state.get('invert_region', False)
        if invert_region_val is None:
            invert_region_val = False
        self.current = select_events(
            self._event_type, self.original,
            tmin=self.state.get('tmin'),
            tmax=self.state.get('tmax'),
            pi_min=self.state.get('pi_min'),
            pi_max=self.state.get('pi_max'),
            region=self.state.get('region'),
            invert_region=bool(invert_region_val),
            expr=self.state.get('expr')
        )

        # apply helpers
    def apply_time(self, *, tmin: Optional[float] = None, tmax: Optional[float] = None):
        """应用时间过滤；支持 float（相对时间秒）或 astropy/jinwu Time 对象。

        参数
        ----
        tmin/tmax : float | Time | TimeDelta, optional
            - float: 相对时间（秒），直接与事件 time 比较
            - Time 对象: 自动转换为相对时间（使用 original.timezero_obj）
            - TimeDelta: 取秒数作为相对时间
        """
        tmin_f = _coerce_time_bound(tmin, self.original)
        tmax_f = _coerce_time_bound(tmax, self.original)
        self.state['tmin'] = tmin_f
        self.state['tmax'] = tmax_f
        self.recompute()

    def apply_energy(self, *, pi_min: Optional[int] = None, pi_max: Optional[int] = None):
        self.state['pi_min'] = pi_min
        self.state['pi_max'] = pi_max
        self.recompute()

    def apply_region(self, region: dict | str | Path | None, *, invert: bool = False):
        self.state['region'] = region
        self.state['invert_region'] = bool(invert)
        self.recompute()

    def apply_expr(self, expr: Optional[str]):
        self.state['expr'] = expr
        self.recompute()

    # clear helpers
    def clear_region(self):
        self.state['region'] = None
        self.state['invert_region'] = False
        self.recompute()

    def clear_time(self):
        self.state['tmin'] = None
        self.state['tmax'] = None
        self.recompute()

    def clear_energy(self):
        self.state['pi_min'] = None
        self.state['pi_max'] = None
        self.recompute()

    def clear_all(self):
        self.state = {k: None for k in ('tmin', 'tmax', 'pi_min', 'pi_max', 'region', 'expr')}
        self.state['invert_region'] = False
        self.current = self.original

    # convenience accessors
    @property
    def meta(self):
        return getattr(self.current, 'meta', None)

    @property
    def header(self):
        return getattr(self.current, 'header', None)

    # Extract methods for convenience
    def extract_spectrum(self, **kwargs):
        """从当前过滤后的事件提取能谱。"""
        return extract_spectrum(self._event_type, self.current, **kwargs)

    def extract_curve(self, binsize: float, **kwargs):
        """从当前过滤后的事件提取光变曲线。"""
        return extract_curve(self._event_type, self.current, binsize=binsize, **kwargs)

    def extract_image(self, **kwargs):
        """从当前过滤后的事件提取图像。"""
        return extract_image(self._event_type, self.current, **kwargs)


def _infer_adjustgti_timepixr_and_frame(ev: EventDataBase, tree) -> tuple[bool, Optional[float], Optional[float]]:
    """Wrapper: call into `xselect_mdb.infer_adjustgti_timepixr_and_frame` for inference."""
    return xselect_mdb.infer_adjustgti_timepixr_and_frame(tree, getattr(ev, 'header', None), getattr(ev, 'meta', None))


def select_events(
    event_type: type[_EventT], /, path: str | Path | _EventT, *, tmin: Optional[float] = None, tmax: Optional[float] = None,
                  pi_min: Optional[int] = None, pi_max: Optional[int] = None,
                  region: Optional[dict | str | Path] = None, invert_region: bool = False,
                  expr: Optional[str] = None) -> _EventT:
    """读取并按简单条件筛选事件表。

    参数
    - path: 事件 FITS 文件路径
    - tmin/tmax: 时间区间（闭区间）
    - pi_min/pi_max: PI/CHANNEL 范围（闭区间），若文件中没有 PI 列会尝试 CHANNEL

    返回
    - EventData（筛选后的副本，不会修改源文件）
    """
    ev = path if isinstance(path, event_type) else read_event(cast(str | Path, path), event_type)

    # apply time, energy, region in xselect-like order: TIME -> ENERGY -> REGION
    ev2 = ev
    if (tmin is not None) or (tmax is not None):
        ev2 = filter_time(ev2, tmin=tmin, tmax=tmax)
        start, stop = ev2.gti_start, ev2.gti_stop
        if start is not None and stop is not None:
            lower, upper = _coerce_time_bound(tmin, ev), _coerce_time_bound(tmax, ev)
            start = np.maximum(start, lower) if lower is not None else start
            stop = np.minimum(stop, upper) if upper is not None else stop
            observed = stop > start
            start, stop = start[observed], stop[observed]
            start_obj = stop_obj = None
            if isinstance(ev2.timezero_obj, Time):
                start_obj = ev2.timezero_obj + TimeDelta(start, format='sec')
                stop_obj = ev2.timezero_obj + TimeDelta(stop, format='sec')
            ev2 = replace(
                ev2, gti_start=start, gti_stop=stop,
                gti_start_obj=start_obj, gti_stop_obj=stop_obj,
                gti=list(zip(start.tolist(), stop.tolist())) if ev2.gti is not None else None,
            )
    if (pi_min is not None) or (pi_max is not None):
        ev2 = filter_energy(ev2, pi_min=pi_min, pi_max=pi_max)

    # optional ftselect-like expression filtering (applies after energy filter)
    if expr is not None and str(expr).strip() != '':
        mask = exprmod.expression_to_mask(ev2, expr)
        ev2 = _new_event_like(
            ev2,
            **_masked_event_columns(ev2, mask, integer_pi=True),
            raw_columns=_masked_raw_event_columns(ev2, mask),
        )

    if region is not None:
        # region may be a dict (inline), a path to one or more region files, or a list of shapes
        shapes = []
        if isinstance(region, dict):
            shapes = [region]
        elif isinstance(region, (str, Path)):
            # Allow multiple files separated by whitespace (xselect permits multiple region files)
            s = str(region)
            parts = s.split()
            files = [Path(p) for p in parts]
            for f in files:
                if not f.exists():
                    raise FileNotFoundError(f"Region file not found: {f}")
                shapes.extend(regionmod.parse_ds9_region_file(f))
        else:
            # assume it's a list-like of shapes or file paths
            try:
                for item in region:
                    if isinstance(item, dict):
                        shapes.append(item)
                    elif isinstance(item, (str, Path)):
                        p = Path(item)
                        if not p.exists():
                            raise FileNotFoundError(f"Region file not found: {p}")
                        shapes.extend(regionmod.parse_ds9_region_file(p))
                    else:
                        shapes.append(item)
            except Exception:
                shapes = [region]

        # Determine preferred X/Y columns based on mission DB and file metadata.
        try:
            tree = xselect_mdb.load_bundled_mdb()
            mission = None
            instr = None
            mode = None
            if ev2.meta is not None:
                mission = getattr(ev2.meta, 'telescop', None)
                instr = getattr(ev2.meta, 'instrume', None)
            if mission is None and ev2.header is not None:
                mission = ev2.header.get('TELESCOP')
            if instr is None and ev2.header is not None:
                instr = ev2.header.get('INSTRUME')
            defaults = xselect_mdb.get_defaults(tree, str(mission).upper() if mission is not None else '', str(instr).upper() if instr is not None else None, mode)
        except Exception:
            defaults = {}

        # If defaults provide explicit column names, prefer them when parsing/ applying regions.
        # We'll attach preferred column names into shapes if they are simple dict regions lacking explicit column keys.
        col_x = defaults.get('x') or defaults.get('rawx') or defaults.get('detx')
        col_y = defaults.get('y') or defaults.get('rawy') or defaults.get('dety')
        # Normalize None
        col_x = None if col_x in (None, '') else col_x
        col_y = None if col_y in (None, '') else col_y

        # If region shapes don't include an explicit 'coord' or reference frame, set preferred columns
        for shp in shapes:
            if isinstance(shp, dict):
                if ('coord' not in shp) and (col_x is not None and col_y is not None):
                    # annotate so region apply can interpret which columns to use when needed
                    shp.setdefault('xcol', col_x)
                    shp.setdefault('ycol', col_y)

        out = regionmod.apply_region_mask_to_events(ev2, cast(list, shapes), invert=invert_region)
        return out
    return ev2


def _clear_source(event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, operation: str) -> tuple[_EventT | None, Path]:
    """Resolve the original event path for a ``clear_*`` operation."""
    ev = ev_or_path if isinstance(ev_or_path, event_type) else None
    if ev is not None:
        path = ev.path
    elif isinstance(ev_or_path, (str, Path)):
        path = Path(ev_or_path)
    else:
        path = None
    if path is None:
        raise ValueError(f'{operation} requires a file path (pass EventData with .path or a file path)')
    return ev, path


def clear_region(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, tmin: Optional[float] = None, tmax: Optional[float] = None,
                 pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> _EventT:
    """Remove any region selection by re-reading the original event file and
    re-applying only time/energy filters.

    Notes:
    - If `ev_or_path` is an `EventData` and has a `path`, the full original
      events will be re-read from that file. If `ev_or_path` is a path string
      or `Path`, that file will be used.
    - If `tmin`/`tmax` or `pi_min`/`pi_max` are not provided and an
      `EventData` was passed, the function will infer them from the current
      `EventData` (i.e. keep the current time/energy constraints).
    - If no file path can be determined (in-memory `EventData` without
      `path`), a `ValueError` is raised because we cannot recover events
      excluded by the region filter.
    """
    ev, path = _clear_source(event_type, ev_or_path, 'clear_region')
    tmin, tmax = _infer_time_bounds(ev, tmin, tmax)
    pi_min, pi_max = _infer_pi_bounds(ev, pi_min, pi_max)
    return select_events(event_type, read_event(path, event_type), tmin=tmin, tmax=tmax, pi_min=pi_min, pi_max=pi_max)


def clear_time(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, region: Optional[dict | str | Path] = None,
               pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> _EventT:
    """Remove any time selection by re-reading the original event file and
    re-applying only region/energy filters.

    If `region` is not provided, the region cannot be inferred from a
    filtered `EventData` — in that case the returned EventData will have no
    region applied (only energy filters if provided or inferred).
    """
    ev, path = _clear_source(event_type, ev_or_path, 'clear_time')
    pi_min, pi_max = _infer_pi_bounds(ev, pi_min, pi_max)
    return select_events(event_type, read_event(path, event_type), region=region, pi_min=pi_min, pi_max=pi_max)


def clear_energy(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, region: Optional[dict | str | Path] = None,
                 tmin: Optional[float] = None, tmax: Optional[float] = None) -> _EventT:
    """Remove any energy selection by re-reading the original event file and
    re-applying only region/time filters.
    """
    ev, path = _clear_source(event_type, ev_or_path, 'clear_energy')
    tmin, tmax = _infer_time_bounds(ev, tmin, tmax)
    return select_events(event_type, read_event(path, event_type), tmin=tmin, tmax=tmax, region=region)


def clear_all(event_type: type[_EventT], /, ev_or_path: _EventT | str | Path) -> _EventT:
    """Return the complete unfiltered EventData by re-reading the source file.

    If `ev_or_path` is an `EventData` with a `path` attribute, that file will
    be re-read; if a path is provided it will be used directly. If neither is
    available, a `ValueError` is raised because the original full event set
    cannot be reconstructed from an in-memory, filtered `EventData`.
    """
    ev = ev_or_path if isinstance(ev_or_path, event_type) else None
    if ev is not None:
        path = ev.path
    elif isinstance(ev_or_path, (str, Path)):
        path = Path(ev_or_path)
    else:
        path = None
    if path is None:
        raise ValueError('clear_all requires a file path (pass EventData with .path or a file path)')
    return read_event(path, event_type)


def filter_region(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, region: dict) -> _EventT:
    """按给定 region（dict）过滤事件并返回新的 EventData。

    region 支持基本形式：
      - {'type':'circle', 'x': X, 'y': Y, 'r': R}
      - {'type':'annulus', 'x': X, 'y': Y, 'r_in': R1, 'r_out': R2}
      - {'type':'box', 'x': Xc, 'y': Yc, 'width': W, 'height': H}

    如果传入的是文件路径，会从 FITS 中读取必要列（默认尝试 'X'/'Y', 'RAWX'/'RAWY', 'DETX'/'DETY'）。
    """
    # normalize to EventData
    ev = None
    if isinstance(ev_or_path, (str, Path)):
        ev = read_event(ev_or_path, event_type)
    else:
        ev = ev_or_path

    # discover X/Y columns; consult xselect.mdb defaults for instrument-specific mappings
    xs = None
    ys = None
    try:
        tree = xselect_mdb.load_bundled_mdb()
        mission = None
        instr = None
        mode = None
        hdr = ev.header
        if hdr is not None:
            mission = hdr.get('TELESCOP')
            instr = hdr.get('INSTRUME')
        defaults = xselect_mdb.get_defaults(tree, str(mission).upper() if mission is not None else '', str(instr).upper() if instr is not None else None, mode)
    except Exception:
        defaults = {}

    # order of preference: explicit mdb mappings, then common column names
    x_candidates = []
    y_candidates = []
    if defaults.get('x'):
        x_candidates.append(str(defaults.get('x')))
    if defaults.get('rawx'):
        x_candidates.append(str(defaults.get('rawx')))
    if defaults.get('detx'):
        x_candidates.append(str(defaults.get('detx')))
    x_candidates.extend(['X', 'X_IMAGE', 'RAWX', 'DETX', 'DET_X', 'XDET'])

    if defaults.get('y'):
        y_candidates.append(str(defaults.get('y')))
    if defaults.get('rawy'):
        y_candidates.append(str(defaults.get('rawy')))
    if defaults.get('dety'):
        y_candidates.append(str(defaults.get('dety')))
    y_candidates.extend(['Y', 'Y_IMAGE', 'RAWY', 'DETY', 'DET_Y', 'YDET'])

    xcol_used = None
    ycol_used = None
    for xc in x_candidates:
        if ev.path is None:
            break
        try:
            xs = _read_column_from_evt(ev.path, xc)
        except Exception:
            xs = None
        if xs is not None:
            xcol_used = xc
            break
    for yc in y_candidates:
        if ev.path is None:
            break
        try:
            ys = _read_column_from_evt(ev.path, yc)
        except Exception:
            ys = None
        if ys is not None:
            ycol_used = yc
            break

    # If EventData has attributes (unlikely), prefer them
    if hasattr(ev, 'x') and hasattr(ev, 'y'):
        xs = np.asarray(getattr(ev, 'x'))
        ys = np.asarray(getattr(ev, 'y'))

    if xs is None or ys is None:
        raise ValueError('Event file lacks X/Y columns required for region filtering')

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    typ = region.get('type', 'circle').lower()
    mask = np.zeros(xs.size, dtype=bool)
    if typ == 'circle':
        cx = float(region.get('x', 0.0))
        cy = float(region.get('y', 0.0))
        r = float(region['r'])
        dx = xs - cx
        dy = ys - cy
        mask = (dx * dx + dy * dy) <= (r * r)
    elif typ == 'annulus':
        cx = float(region.get('x', 0.0))
        cy = float(region.get('y', 0.0))
        rin = float(region['r_in'])
        rout = float(region['r_out'])
        dx = xs - cx
        dy = ys - cy
        rr = dx * dx + dy * dy
        mask = (rr >= rin * rin) & (rr <= rout * rout)
    elif typ == 'box':
        cx = float(region.get('x', 0.0))
        cy = float(region.get('y', 0.0))
        w = float(region.get('width', region.get('w', 1.0)))
        h = float(region.get('height', region.get('h', 1.0)))
        mask = (np.abs(xs - cx) <= (w / 2.0)) & (np.abs(ys - cy) <= (h / 2.0))
    else:
        raise ValueError(f'Unsupported region type: {typ}')

    # apply mask to build new EventData
    return _new_event_like(
        ev,
        **_masked_event_columns(ev, mask),
        raw_columns=_masked_raw_event_columns(ev, mask),
    )


def extract_spectrum(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, region: dict | None = None,
                     tmin: Optional[float] = None, tmax: Optional[float] = None,
                     channel_col: str = 'pi', ch_min: Optional[int] = None, ch_max: Optional[int] = None,
                     nbins: Optional[int] = None) -> PhaData:
    """从事件（或事件文件）提取 PHA。支持时间与区域筛选。
    返回 PhaData。
    """
    return _extract_pha(event_type, ev_or_path, region=region, tmin=tmin, tmax=tmax,
                        ch_min=ch_min, ch_max=ch_max, nbins=nbins, channel_col=channel_col)


def _exposure_per_bins(ms: np.ndarray, me: np.ndarray, bins: np.ndarray) -> np.ndarray:
    return gtimod.exposure_per_bins(ms, me, bins)


def extract_curve(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, binsize: float, tmin: Optional[float] = None,
                  tmax: Optional[float] = None) -> 'LightcurveData':
    """从事件生成光变曲线（counts per bin + per-bin exposure），返回 LightcurveData。

    binsize: bin 宽度（秒）
    """
    if isinstance(ev_or_path, (str, Path)):
        ev = read_event(ev_or_path, event_type)
    else:
        ev = ev_or_path

    # time filter
    if tmin is not None or tmax is not None:
        ev = select_events(event_type, ev, tmin=tmin, tmax=tmax)

    t = np.asarray(ev.time, dtype=float)
    if t.size == 0:
        # 空事件集时返回空的 LightcurveData，保持字段兼容
        empty = np.array([])
        return LightcurveData(
            path=ev.path,
            time=empty,
            value=empty,
            error=None,
            dt=binsize,
            # 时间字段
            timezero=getattr(ev, 'timezero', 0.0),
            timezero_obj=getattr(ev, 'timezero_obj', None),
            bin_lo=empty,
            bin_hi=empty,
            tstart=None,
            tseg=None,
            # 数据字段
            is_rate=False,
            counts=empty,
            rate=None,
            counts_err=None,
            rate_err=None,
            err_dist='poisson',
            # GTI 与质量
            gti_start=ev.gti_start,
            gti_stop=ev.gti_stop,
            quality=None,
            fracexp=None,
            backscal=None,
            areascal=None,
            # 曝光
            exposure=0.0,
            bin_exposure=None,
            # 时间系统元数据
            telescop=getattr(ev.meta, 'telescop', None) if ev.meta else None,
            timesys=getattr(ev.meta, 'timesys', None) if ev.meta else None,
            mjdref=getattr(ev.meta, 'mjdref', None) if ev.meta else None,
            # 其他
            region=None,
            header=ev.header,
            meta=ev.meta,
            headers_dump=ev.headers_dump,
            columns=("TIME", "COUNTS"),
            ratio=None,
        )

    tmin_eff = float(t.min())
    tmax_eff = float(t.max())
    nbins = max(1, int(np.ceil((tmax_eff - tmin_eff) / float(binsize))))
    edges = tmin_eff + np.arange(nbins + 1) * float(binsize)
    counts, _ = np.histogram(t, bins=edges)
    counts = counts.astype(float)

    # exposure per bin: use GTI if present
    if ev.gti_start is not None and ev.gti_stop is not None:
        ms, me = merge_gti(ev.gti_start, ev.gti_stop)
        if ms is None or me is None:
            expo = np.full(nbins, float(binsize))
        else:
            # attempt to apply adjustgti/frame alignment based on xselect.mdb defaults
            try:
                tree = xselect_mdb.load_bundled_mdb()
                # infer mission/instrument/mode from metadata/header
                adj, tp, frame_dt = _infer_adjustgti_timepixr_and_frame(ev, tree)
                if adj:
                    if frame_dt is None:
                        warnings.warn('adjustgti requested by xselect.mdb but frame_dt could not be inferred; skipping adjustgti')
                    else:
                        ms_adj, me_adj = gtimod.adjust_gti_to_frame(ms, me, frame_dt, timepixr=float(tp or 0.0))
                        if ms_adj is not None and me_adj is not None:
                            ms, me = ms_adj, me_adj
            except Exception:
                # conservative: if mdb parsing fails, proceed without adjust
                pass
            expo = _exposure_per_bins(ms, me, edges)
    else:
        expo = np.full(nbins, float(binsize))

    # 为了与当前 LightcurveData 设计兼容，这里同时填充 counts/counts_err、bin_lo/bin_hi、GTI 等字段
    # 从 EventData 继承时间参考和元数据
    return LightcurveData(
        path=ev.path,
        time=edges[:-1],
        value=counts,
        error=np.sqrt(counts),
        dt=binsize,
        # 时间字段
        timezero=getattr(ev, 'timezero', 0.0),
        timezero_obj=getattr(ev, 'timezero_obj', None),
        bin_lo=edges[:-1],
        bin_hi=edges[1:],
        tstart=float(edges[0]) if edges.size > 0 else None,
        tseg=float(edges[-1] - edges[0]) if edges.size > 0 else None,
        # 数据字段
        is_rate=False,
        counts=counts,
        rate=None,
        counts_err=np.sqrt(counts),
        rate_err=None,
        err_dist='poisson',
        # GTI 与质量
        gti_start=ev.gti_start,
        gti_stop=ev.gti_stop,
        quality=None,
        fracexp=None,
        backscal=None,
        areascal=None,
        # 曝光
        exposure=float(np.sum(expo)),
        bin_exposure=expo,
        # 时间系统元数据
        telescop=getattr(ev.meta, 'telescop', None) if ev.meta else None,
        timesys=getattr(ev.meta, 'timesys', None) if ev.meta else None,
        mjdref=getattr(ev.meta, 'mjdref', None) if ev.meta else None,
        # 其他
        region=None,
        header=ev.header,
        meta=ev.meta,
        headers_dump=ev.headers_dump,
        columns=("TIME", "COUNTS"),
        ratio=None,
    )


def extract_image(
    event_type: type[_EventT], /, ev_or_path: _EventT | str | Path, *, xcol: str | None = None, ycol: str | None = None,
                  bins: tuple[int, int] = (64, 64), xrange: tuple[float, float] | None = None, yrange: tuple[float, float] | None = None,
                  tmin: Optional[float] = None, tmax: Optional[float] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从事件生成 2D 图像（numpy ndarray, xedges, yedges）。

    - xcol/ycol 可指定 FITS 中的列名；否则尝试常见列名。
    - bins: (nx, ny)
    - xrange/yrange: 可选范围，否则基于数据范围自动。
    """
    if isinstance(ev_or_path, (str, Path)):
        ev = read_event(ev_or_path, event_type)
    else:
        ev = ev_or_path

    # time filter
    if tmin is not None or tmax is not None:
        ev = select_events(event_type, ev, tmin=tmin, tmax=tmax)

    def coordinate(name: str | None, axis: str):
        if name is None or name.upper() == axis:
            values = getattr(ev, axis.lower(), None)
            if values is not None:
                return values
        raw = getattr(ev, 'raw_columns', None) or {}
        candidates = (name,) if name is not None else (
            ('X', 'X_IMAGE', 'RAWX', 'DETX') if axis == 'X'
            else ('Y', 'Y_IMAGE', 'RAWY', 'DETY')
        )
        for candidate in candidates:
            values = raw.get(candidate)
            if values is not None and len(values) == len(ev.time):
                return values
        # A file fallback is safe only when no filtering changed the row count.
        if ev.path is not None:
            for candidate in candidates:
                values = _read_column_from_evt(ev.path, candidate)
                if values is not None and len(values) == len(ev.time):
                    return values
        return None

    xval = coordinate(xcol, 'X')
    yval = coordinate(ycol, 'Y')

    if xval is None or yval is None:
        raise ValueError('Cannot find X/Y columns for image extraction')

    x = np.asarray(xval, dtype=float)
    y = np.asarray(yval, dtype=float)

    if xrange is None:
        xmin, xmax = float(x.min()) if x.size else 0.0, float(x.max()) if x.size else 1.0
    else:
        xmin, xmax = float(xrange[0]), float(xrange[1])
    if yrange is None:
        ymin, ymax = float(y.min()) if y.size else 0.0, float(y.max()) if y.size else 1.0
    else:
        ymin, ymax = float(yrange[0]), float(yrange[1])

    nx, ny = int(bins[0]), int(bins[1])
    xedges = np.linspace(xmin, xmax, nx + 1)
    yedges = np.linspace(ymin, ymax, ny + 1)
    img, xe, ye = np.histogram2d(y, x, bins=[yedges, xedges])
    # note: histogram2d returns array shape (ny, nx) with first axis y
    return img, xedges, yedges


def accumulate_spectrum_from_events(ev: EventDataBase, *, channel_col: str = 'pi',
                                    ch_min: Optional[int] = None, ch_max: Optional[int] = None,
                                    nbins: Optional[int] = None) -> PhaData:
    """从 EventData 累积 PHA（计数直方）。

    参数
    - ev: 已读取或筛选的 EventData
    - channel_col: 首选的能道列，'pi' 或 'channel'
    - ch_min/ch_max: 道号截断范围（包含）
    - nbins: 如果提供，输出为 [0..nbins-1] 的道计数（否则基于数据自动）

    返回
    - PhaData 实例（未自动写入磁盘）
    """
    if channel_col not in ('pi', 'channel'):
        raise ValueError("channel_col must be 'pi' or 'channel'")

    arr = None
    if channel_col == 'pi' and ev.pi is not None:
        arr = np.asarray(ev.pi, dtype=int)
    elif channel_col == 'channel' and ev.channel is not None:
        arr = np.asarray(ev.channel, dtype=int)
    else:
        # try the other one
        if ev.pi is not None:
            arr = np.asarray(ev.pi, dtype=int)
        elif ev.channel is not None:
            arr = np.asarray(ev.channel, dtype=int)
        else:
            raise ValueError('EventData contains no PI or CHANNEL column')

    if arr.size == 0:
        # empty spectrum
        channels = np.array([], dtype=int)
        counts = np.array([], dtype=float)
        exposure = estimate_exposure_from_eventdata(ev)
        return PhaData(path=ev.path, channels=channels, counts=counts,
                   stat_err=None, exposure=exposure, backscal=None, areascal=None,
                   quality=None, grouping=None, ebounds=None, header=ev.header, meta=ev.meta,
                   headers_dump=ev.headers_dump, columns=())

    # apply optional truncation
    if ch_min is not None:
        arr = arr[arr >= int(ch_min)]
    if ch_max is not None:
        arr = arr[arr <= int(ch_max)]

    if nbins is None:
        # choose bins from min..max inclusive
        ch_lo = int(arr.min())
        ch_hi = int(arr.max())
        nbins = ch_hi - ch_lo + 1
        bins = np.arange(ch_lo, ch_hi + 2, dtype=int)
        channels = np.arange(ch_lo, ch_hi + 1, dtype=int)
        counts, _ = np.histogram(arr, bins=bins)
    else:
        # fixed nbins: assume channels start at 0
        bins = np.arange(0, int(nbins) + 1, dtype=int)
        channels = np.arange(0, int(nbins), dtype=int)
        counts, _ = np.histogram(arr, bins=bins)

    # poisson stat error (sqrt) as default
    stat_err = np.sqrt(counts.astype(float))
    exposure = estimate_exposure_from_eventdata(ev)

    pha = PhaData(
        path=ev.path,
        channels=channels, counts=counts.astype(float), stat_err=stat_err,
        exposure=exposure, backscal=None, areascal=None,
        quality=None, grouping=None, ebounds=None,
        header=ev.header, meta=ev.meta, headers_dump=ev.headers_dump, columns=('CHANNEL','COUNTS')
    )
    return pha


def _extract_pha(
    event_type: type[_EventT], /, path_or_ev: str | Path | _EventT, *, region: Optional[dict] = None,
            tmin: Optional[float] = None, tmax: Optional[float] = None,
            ch_min: Optional[int] = None, ch_max: Optional[int] = None,
            nbins: Optional[int] = None, channel_col: str = 'pi') -> PhaData:
    """从事件文件或 EventData 提取 PHA（返回 PhaData）。

    参数与行为尽量与 fextract 保持一致的简单子集。
    """
    if isinstance(path_or_ev, (str, Path)):
        ev = read_event(path_or_ev, event_type)
    else:
        ev = path_or_ev

    # 时间过滤
    if tmin is not None or tmax is not None:
        if tmin is not None and tmax is not None and tmin > tmax:
            raise ValueError('tmin must not exceed tmax')
        ev = slice_events(ev, tmin=tmin, tmax=tmax)

    # region 过滤（简单 dict 区域）
    if region is not None:
        ev = regionmod.apply_region_mask_to_events(ev, [region], invert=False)

    # 选择通道数组
    arr = None
    if channel_col == 'pi' and ev.pi is not None:
        arr = np.asarray(ev.pi, dtype=int)
    elif channel_col == 'channel' and ev.channel is not None:
        arr = np.asarray(ev.channel, dtype=int)
    else:
        if ev.pi is not None:
            arr = np.asarray(ev.pi, dtype=int)
        elif ev.channel is not None:
            arr = np.asarray(ev.channel, dtype=int)
        else:
            raise ValueError('No PI/CHANNEL column available for extraction')

    if ch_min is not None:
        arr = arr[arr >= int(ch_min)]
    if ch_max is not None:
        arr = arr[arr <= int(ch_max)]

    if arr.size == 0 and nbins is None:
        exposure = estimate_exposure_from_eventdata(ev, tmin=tmin, tmax=tmax)
        # PhaData.kind 是 ClassVar，不需要在构造函数中传入
        return PhaData(path=ev.path, channels=np.array([], dtype=int), counts=np.array([], dtype=float),
                       stat_err=None, exposure=exposure, backscal=None, areascal=None,
                       quality=None, grouping=None, ebounds=None, header=ev.header, meta=ev.meta,
                       headers_dump=ev.headers_dump, columns=())

    if nbins is None:
        ch_lo = int(arr.min())
        ch_hi = int(arr.max())
        bins = np.arange(ch_lo, ch_hi + 2, dtype=int)
        channels = np.arange(ch_lo, ch_hi + 1, dtype=int)
        counts, _ = np.histogram(arr, bins=bins)
    else:
        bins = np.arange(0, int(nbins) + 1, dtype=int)
        channels = np.arange(0, int(nbins), dtype=int)
        counts, _ = np.histogram(arr, bins=bins)

    stat_err = np.sqrt(counts.astype(float))
    exposure = estimate_exposure_from_eventdata(ev, tmin=tmin, tmax=tmax)

    # 构造 PhaData 时同样不需要传入 kind
    pha = PhaData(path=ev.path, channels=channels, counts=counts.astype(float), stat_err=stat_err,
                  exposure=exposure, backscal=None, areascal=None, quality=None, grouping=None, ebounds=None,
                  header=ev.header, meta=ev.meta, headers_dump=ev.headers_dump, columns=('CHANNEL', 'COUNTS'))
    return pha
