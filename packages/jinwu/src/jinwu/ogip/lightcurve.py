"""OGIP light curves."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar, Union, cast

import numpy as np

from jinwu.time import Time, TimeDelta

from .base import LightcurveDataBase
from .rebin import RebinBackend, rebin_curve
from .validation import ValidationReport, _validate_time_series_like

__all__ = ["LightcurveData"]


def _normalize_gti(gti: Any) -> np.ndarray:
    arr = np.asarray(gti, dtype=float)
    if arr.size == 0:
        return np.asarray([], dtype=float).reshape(0, 2)
    arr = arr.reshape(-1, 2)
    good = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 1] > arr[:, 0])
    arr = arr[good]
    if arr.size == 0:
        return np.asarray([], dtype=float).reshape(0, 2)
    order = np.argsort(arr[:, 0])
    return arr[order]


def _merge_gti(gti: np.ndarray) -> np.ndarray:
    arr = _normalize_gti(gti)
    if arr.shape[0] <= 1:
        return arr
    merged: list[list[float]] = [[float(arr[0, 0]), float(arr[0, 1])]]
    for s, e in arr[1:]:
        ls, le = merged[-1]
        if float(s) <= le:
            if float(e) > le:
                merged[-1][1] = float(e)
        else:
            merged.append([float(s), float(e)])
    return np.asarray(merged, dtype=float)


def _create_gti_mask_fallback(time: Any, gti: Any, dt: Optional[float] = None) -> np.ndarray:
    t = np.asarray(time, dtype=float).reshape(-1)
    mask = np.zeros(t.shape, dtype=bool)
    g = _normalize_gti(gti)
    if t.size == 0 or g.size == 0:
        return mask

    dt_val = None
    if dt is not None:
        try:
            dt_f = float(dt)
            if np.isfinite(dt_f) and dt_f > 0:
                dt_val = dt_f
        except Exception:
            dt_val = None

    if dt_val is None:
        for s, e in g:
            mask |= (t >= float(s)) & (t < float(e))
    else:
        t1 = t + dt_val
        for s, e in g:
            # bin 与 GTI 有重叠即保留
            mask |= (t1 > float(s)) & (t < float(e))
    return mask


def _create_gti_mask(time: Any, gti: Any, dt: Optional[float] = None) -> np.ndarray:
    try:
        mod = importlib.import_module('stingray.gti')
        sr_create_gti_mask = getattr(mod, 'create_gti_mask')
        return np.asarray(sr_create_gti_mask(time, gti, dt=dt), dtype=bool)
    except Exception:
        return _create_gti_mask_fallback(time, gti, dt=dt)


def _join_gtis_fallback(gti_a: Any, gti_b: Any) -> np.ndarray:
    a = _normalize_gti(gti_a)
    b = _normalize_gti(gti_b)
    if a.size == 0 and b.size == 0:
        return np.asarray([], dtype=float).reshape(0, 2)
    if a.size == 0:
        return b
    if b.size == 0:
        return a
    return _merge_gti(np.vstack([a, b]))


def _join_gtis(gti_a: Any, gti_b: Any) -> np.ndarray:
    try:
        mod = importlib.import_module('stingray.gti')
        sr_join_gtis = getattr(mod, 'join_gtis')
        joined = np.asarray(sr_join_gtis(np.asarray(gti_a), np.asarray(gti_b)), dtype=float)
        if joined.size == 0:
            return np.asarray([], dtype=float).reshape(0, 2)
        return joined.reshape(-1, 2)
    except Exception:
        return _join_gtis_fallback(gti_a, gti_b)


class LightcurveData(LightcurveDataBase):
    """Concrete lightcurve data class with local behavior implementation."""

    def validate(self) -> ValidationReport:  # type: ignore[override]
        rpt = _validate_time_series_like(self)
        colset = {c.upper() for c in self.columns}
        if "TIME" not in colset:
            rpt.add('ERROR', 'MISSING_COLUMN', "Lightcurve missing TIME column")
        if not any(x in colset for x in ["RATE", "COUNTS"]):
            rpt.add('ERROR', 'MISSING_COLUMN', "Lightcurve missing RATE/COUNTS column")
        if self.time is None or len(self.time) == 0:
            rpt.add('ERROR', 'MISSING_TIME', "time array is empty or None")
        if self.time_raw is not None and self.time is not None and len(self.time_raw) != len(self.time):
            rpt.add('ERROR', 'LENGTH_MISMATCH', f"time_raw ({len(self.time_raw)}) and time ({len(self.time)}) length mismatch")
        if self.time_rel is not None and self.time is not None and len(self.time_rel) != len(self.time):
            rpt.add('ERROR', 'LENGTH_MISMATCH', f"time_rel ({len(self.time_rel)}) and time ({len(self.time)}) length mismatch")
        if self.value is None or len(self.value) == 0:
            rpt.add('ERROR', 'MISSING_VALUE', "value array is empty or None")
        if self.time is not None and self.value is not None and len(self.time) != len(self.value):
            rpt.add('ERROR', 'LENGTH_MISMATCH', f"time ({len(self.time)}) and value ({len(self.value)}) length mismatch")
        if self.gti_start is not None and self.gti_stop is not None:
            if len(self.gti_start) != len(self.gti_stop):
                rpt.add('ERROR', 'GTI_MISMATCH', "gti_start and gti_stop must have same length")
            if len(self.gti_start) > 0 and not np.all(self.gti_start < self.gti_stop):
                rpt.add('ERROR', 'GTI_ORDER', "gti_start must be < gti_stop")
        if self.time is not None and len(self.time) > 1 and not np.all(np.diff(self.time) > 0):
            rpt.add('WARN', 'TIME_NOT_SORTED', "time array is not strictly increasing")
        if self.exposure is not None and self.exposure <= 0:
            rpt.add('WARN', 'BAD_EXPOSURE', f"exposure must be > 0, got {self.exposure}")
        try:
            _, _, width = self._resolve_bin_geometry()
            if self.time is not None and len(self.time) != len(width):
                rpt.add('ERROR', 'BIN_LENGTH_MISMATCH', "time and bin geometry length mismatch")
            if np.any(~np.isfinite(width)) or np.any(width <= 0):
                rpt.add('ERROR', 'BAD_BIN_WIDTH', "bin widths must be finite and > 0")
        except Exception as e:
            rpt.add('WARN', 'BIN_GEOMETRY_UNRESOLVED', f"failed to resolve bin geometry: {e}")
        if self.bin_exposure is not None and self.time is not None and len(self.bin_exposure) != len(self.time):
            rpt.add('ERROR', 'BIN_EXPOSURE_MISMATCH', "bin_exposure length must match time length")
        rpt.ok = len(rpt.errors()) == 0
        return rpt

    @property
    def n(self) -> int:
        return len(self.time) if self.time is not None else 0

    @property
    def absolute_time(self) -> np.ndarray:
        tref = self.time_rel if self.time_rel is not None else self.time
        if tref is None:
            return np.asarray([], dtype=float)
        return np.asarray(tref, dtype=float) + float(self.timezero)

    @property
    def gti(self) -> Optional[list[tuple[float, float]]]:
        if self.gti_start is None or self.gti_stop is None:
            return None
        return [(float(s), float(e)) for s, e in zip(self.gti_start, self.gti_stop)]

    def get_time_object(self, index: Optional[int] = None) -> Optional[Any]:
        if self.timezero_obj is None:
            return None
        # timezero_obj already represents the first retained sample in UTC.
        # Adding absolute_time would apply the MET timezero a second time.
        relative_times = self.time_rel if self.time_rel is not None else self.time
        dt = TimeDelta(relative_times[index], format='sec') if index is not None else TimeDelta(relative_times, format='sec')
        return self.timezero_obj + dt

    @property
    def bin_centers(self) -> Optional[np.ndarray]:
        try:
            left, right, _ = self._resolve_bin_geometry()
            return 0.5 * (left + right)
        except Exception:
            return None

    def _resolve_bin_geometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.time is None:
            return np.asarray([], float), np.asarray([], float), np.asarray([], float)
        # Local import avoids the data <-> ops import cycle.
        from .bins import _infer_bin_geometry

        return _infer_bin_geometry(self)

    @property
    def mean_rate(self) -> Optional[float]:
        if self.rate is None or len(self.rate) == 0:
            return None
        return float(np.mean(self.rate))

    @property
    def mean_counts(self) -> Optional[float]:
        if self.counts is None or len(self.counts) == 0:
            return None
        return float(np.mean(self.counts))

    @property
    def total_counts(self) -> Optional[float]:
        if self.counts is None:
            return None
        return float(np.sum(self.counts))

    @property
    def _legacy_value(self) -> Optional[np.ndarray]:
        import warnings

        warnings.warn("LightcurveData.value is deprecated; use counts or rate instead.", DeprecationWarning, stacklevel=2)
        if self.counts is not None:
            return self.counts
        if self.rate is not None and self.dt is not None and np.any(self.dt > 0):
            return self.rate * (self.dt if isinstance(self.dt, np.ndarray) else self.dt)
        return None

    @property
    def _legacy_error(self) -> Optional[np.ndarray]:
        import warnings

        warnings.warn("LightcurveData.error is deprecated; use counts_err or rate_err instead.", DeprecationWarning, stacklevel=2)
        if self.counts_err is not None:
            return self.counts_err
        if self.rate_err is not None and self.dt is not None:
            return self.rate_err * self.dt
        return None

    @property
    def _legacy_is_rate(self) -> bool:
        import warnings

        warnings.warn("LightcurveData.is_rate is deprecated; check counts/rate fields instead.", DeprecationWarning, stacklevel=2)
        return self.rate is not None and (self.counts is None or self.counts.sum() == 0)

    def apply_gti(self, inplace: bool = False) -> 'LightcurveData':
        if self.gti is None:
            return self if inplace else self._copy()

        gti_arr = np.array(self.gti)
        bin_lo, _, _ = self._resolve_bin_geometry()
        mask = _create_gti_mask(bin_lo, gti_arr, dt=self.dt if isinstance(self.dt, float) else None)
        return self.apply_mask(np.asarray(mask, dtype=bool), inplace=inplace)

    def split_by_gti(self, min_points: int = 1) -> list['LightcurveData']:
        if self.gti is None or len(self.gti) == 0:
            return [self]

        result = []
        for start, stop in self.gti:
            gti_arr = np.array([[start, stop]])
            bin_lo, _, _ = self._resolve_bin_geometry()
            mask = _create_gti_mask(bin_lo, gti_arr, dt=self.dt if isinstance(self.dt, float) else None)
            mask = np.asarray(mask, dtype=bool)
            if np.sum(mask) < min_points:
                continue
            lc_segment = self.apply_mask(mask, inplace=False)
            lc_segment.gti_start = np.array([start])
            lc_segment.gti_stop = np.array([stop])
            result.append(lc_segment)
        return result if result else [self]

    def apply_mask(self, mask: np.ndarray, inplace: bool = False, filtered_attrs: Optional[list[str]] = None) -> 'LightcurveData':
        all_array_attrs = [
            'bin_lo', 'bin_hi', 'bin_width', 'counts', 'rate', 'counts_err', 'rate_err',
            'quality', 'fracexp', 'bin_exposure'
        ]
        if filtered_attrs is None:
            filtered_attrs = all_array_attrs
        lc_new = self if inplace else self._copy()
        if lc_new.time is not None:
            lc_new.time = np.asanyarray(lc_new.time)[mask]
        if lc_new.value is not None:
            lc_new.value = np.asanyarray(lc_new.value)[mask]
        if lc_new.error is not None:
            lc_new.error = np.asanyarray(lc_new.error)[mask]
        for attr in all_array_attrs:
            val = getattr(lc_new, attr, None)
            if val is None:
                continue
            if attr not in filtered_attrs:
                setattr(lc_new, attr, None)
            else:
                try:
                    setattr(lc_new, attr, np.asanyarray(val)[mask])
                except (IndexError, TypeError):
                    pass
        try:
            lo, hi, bw = lc_new._resolve_bin_geometry()
            if lo.size > 0:
                lc_new.tstart = float(lo[0])
                lc_new.tseg = float(hi[-1] - lo[0])
                lc_new.bin_lo = lo
                lc_new.bin_hi = hi
                lc_new.bin_width = bw
                if np.allclose(bw, float(np.median(bw)), rtol=1e-8, atol=1e-12):
                    lc_new.binning = 'uniform'
                else:
                    lc_new.binning = 'variable'
        except Exception:
            pass
        return lc_new

    def join(self, other: 'LightcurveData', skip_checks: bool = False) -> 'LightcurveData':
        import copy
        import warnings

        if self.mjdref is not None and other.mjdref is not None and self.mjdref != other.mjdref:
            warnings.warn(
                f"MJDref mismatch: self={self.mjdref}, other={other.mjdref}. Converting other to self's mjdref.",
                UserWarning,
            )
            other = copy.deepcopy(other)
            assert other.mjdref is not None and self.mjdref is not None
            time_offset = (other.mjdref - self.mjdref) * 86400.0
            o_lo, o_hi, o_bw = other._resolve_bin_geometry()
            other.bin_lo = o_lo + time_offset
            other.bin_hi = o_hi + time_offset
            other.bin_width = o_bw
            if other.gti_start is not None:
                other.gti_start = other.gti_start + time_offset
            if other.gti_stop is not None:
                other.gti_stop = other.gti_stop + time_offset
            other.mjdref = self.mjdref
        if self.tstart is not None and other.tstart is not None and self.tstart < other.tstart:
            first_lc, second_lc = self, other
        else:
            first_lc, second_lc = other, self
        self_lo, _, _ = self._resolve_bin_geometry()
        other_lo, _, _ = other._resolve_bin_geometry()
        if len(np.intersect1d(self_lo, other_lo)) > 0:
            warnings.warn("The two light curves have overlapping time ranges. In overlapping regions, counts will be summed.", UserWarning)
        lo1, hi1, bw1 = first_lc._resolve_bin_geometry()
        lo2, hi2, bw2 = second_lc._resolve_bin_geometry()
        new_bin_lo = np.concatenate([lo1, lo2])
        new_bin_hi = np.concatenate([hi1, hi2])
        new_bin_width = np.concatenate([bw1, bw2])
        new_counts = np.concatenate([first_lc.counts, second_lc.counts]) if (first_lc.counts is not None and second_lc.counts is not None) else None
        new_rate = np.concatenate([first_lc.rate, second_lc.rate]) if (first_lc.rate is not None and second_lc.rate is not None) else None
        new_counts_err = np.concatenate([first_lc.counts_err, second_lc.counts_err]) if (first_lc.counts_err is not None and second_lc.counts_err is not None) else None
        new_rate_err = np.concatenate([first_lc.rate_err, second_lc.rate_err]) if (first_lc.rate_err is not None and second_lc.rate_err is not None) else None
        if first_lc.gti is not None and second_lc.gti is not None:
            new_gti = _join_gtis(np.array(first_lc.gti), np.array(second_lc.gti))
            new_gti_start = new_gti[:, 0]
            new_gti_stop = new_gti[:, 1]
        else:
            new_gti_start = None
            new_gti_stop = None
        lc_cls = type(self)
        lc_new = lc_cls(
            path=self.path,
            bin_lo=new_bin_lo,
            bin_hi=new_bin_hi,
            bin_width=new_bin_width,
            counts=new_counts,
            rate=new_rate,
            counts_err=new_counts_err,
            rate_err=new_rate_err,
            dt=self.dt,
            tstart=float(new_bin_lo[0]),
            gti_start=new_gti_start,
            gti_stop=new_gti_stop,
            mjdref=self.mjdref,
            timesys=self.timesys,
            exposure=self.exposure,
            header=self.header,
            meta=self.meta,
            headers_dump=self.headers_dump,
            columns=self.columns,
        )
        lc_new.binning = 'variable' if (new_bin_width.size > 1 and not np.allclose(new_bin_width, np.median(new_bin_width))) else 'uniform'
        lc_new.tseg = float(new_bin_hi[-1] - new_bin_lo[0]) if len(new_bin_hi) > 0 else None
        return lc_new

    def truncate(self, tmin: Optional[float] = None, tmax: Optional[float] = None) -> 'LightcurveData':
        lo, hi, _ = self._resolve_bin_geometry()
        tmin_val = tmin if tmin is not None else (lo[0] if len(lo) > 0 else 0.0)
        tmax_val = tmax if tmax is not None else (hi[-1] if len(hi) > 0 else float(np.inf))
        mask = (lo >= tmin_val) & (hi <= tmax_val)
        lc_truncated = self.apply_mask(mask, inplace=False)
        if lc_truncated.gti is not None:
            gti_filtered = [
                (max(float(s), tmin_val), min(float(e), tmax_val))
                for s, e in lc_truncated.gti
                if min(float(e), tmax_val) > max(float(s), tmin_val)
            ]
            if gti_filtered:
                lc_truncated.gti_start = np.array([s for s, _ in gti_filtered])
                lc_truncated.gti_stop = np.array([e for _, e in gti_filtered])
            else:
                lc_truncated.gti_start = None
                lc_truncated.gti_stop = None
        return lc_truncated

    def sort(self, inplace: bool = False) -> 'LightcurveData':
        lo, _, _ = self._resolve_bin_geometry()
        sort_idx = np.argsort(lo)
        mask = np.zeros(len(lo), dtype=bool)
        mask[sort_idx] = True
        return self.apply_mask(mask, inplace=inplace)

    def _copy(self) -> 'LightcurveData':
        import copy

        return copy.copy(self)

    def slice(self, tmin: Optional[Union[float, Any]] = None, tmax: Optional[Union[float, Any]] = None) -> 'LightcurveData':
        return _slice_lightcurve(self, tmin=tmin, tmax=tmax)

    def rebin(
        self,
        binsize: float,
        method: Literal['auto', 'sum', 'mean'] = 'auto',
        *,
        align_ref: Optional[float] = None,
        empty_bin: Literal['zero', 'nan'] = 'zero',
        backend: RebinBackend = "auto",
        event_path: str | Path | None = None,
    ) -> 'LightcurveData':
        """Rebin in seconds, preferring a matched event source.

        Use XSELECT for its native event grid or a direct event histogram for
        an explicit alignment. With a light curve alone, coadd whole old bins
        and use lcurve whenever it supports the request.
        """
        return rebin_curve(self, binsize, method, align_ref=align_ref, empty_bin=empty_bin,
                           backend=backend, event_path=event_path)

    def save(
        self,
        outpath: str | Path | None = None,
        *,
        directory: str | Path | None = None,
        prefix: str | None = None,
        label: str | None = None,
        role: str = "all",
        overwrite: bool = False,
    ) -> Path:
        """Write this light curve, generating an OGIP filename if needed."""
        from jinwu.io.product import product_path
        from jinwu.io.lightcurve import write_lc

        dt = np.asarray(self.dt)
        scalar_dt = float(dt) if dt.ndim == 0 and self.dt is not None else None
        source = getattr(self, "_extraction_source", None) or self.path
        event_source = getattr(self, "event_source", None)
        if source is None and event_source is not None:
            source = event_source if isinstance(event_source, Path) else event_source.path
        path = product_path("lightcurve", outpath, source=source, directory=directory,
                            prefix=prefix, label=label, role=role, binsize=scalar_dt)
        return write_lc(self, path, overwrite=overwrite)

    def __sub__(
        self,
        other: 'LightcurveData',
        *,
        ratio: Optional[float] = None,
        use_exposure_weighted_ratio: bool = True,
    ) -> 'LightcurveData':
        from jinwu.ogip.datasets import netdata

        result = netdata(cast(Any, self), cast(Any, other), ratio=ratio, use_exposure_weighted_ratio=use_exposure_weighted_ratio)
        if getattr(result, "kind", None) != "lc":
            raise TypeError(f"netdata must return LightcurveData-like object, got {type(result).__name__}")
        return cast(LightcurveData, result)

    def __add__(self, other: 'LightcurveData'):
        from jinwu.ogip.datasets import LightcurveDataset

        return LightcurveDataset(data=cast(Any, [self, other]))

    def plot(self, **kwargs):
        from jinwu.plotting.libogip import _render_lightcurve

        return _render_lightcurve(self, **kwargs)


_LightcurveT = TypeVar("_LightcurveT", bound=LightcurveDataBase)


def _slice_lightcurve(
    lc: _LightcurveT,
    tmin: Optional[float | Time | TimeDelta] = None,
    tmax: Optional[float | Time | TimeDelta] = None,
) -> _LightcurveT:
    """Slice a light curve while retaining its concrete class."""
    if lc.time is None:
        raise ValueError("Lightcurve time array is None; cannot slice.")

    # 统一将时间轴转换为相对秒，便于混合类型比较。
    anchor_timezero_obj = getattr(lc, 'timezero_obj', None)
    time_data = lc.time
    if isinstance(time_data, Time):
        if anchor_timezero_obj is None:
            if time_data.size == 0:
                raise ValueError("Cannot infer anchor for Time axis because it is empty and timezero_obj is missing.")
            anchor_timezero_obj = time_data[0]
        time_seconds = (time_data - anchor_timezero_obj).to_value('sec')
    elif isinstance(time_data, TimeDelta):
        time_seconds = time_data.to_value('sec')
    else:
        time_seconds = np.asarray(time_data, dtype=float)

    def _bound_to_seconds(bound: Optional[float | Time | TimeDelta]) -> Optional[float]:
        if bound is None:
            return None
        if isinstance(bound, Time):
            if anchor_timezero_obj is None:
                raise ValueError("tmin/tmax given as Time requires lc.timezero_obj or a Time axis anchor.")
            return float((bound - anchor_timezero_obj).to_value('sec'))
        if isinstance(bound, TimeDelta):
            return float(bound.to_value('sec'))
        return float(bound)

    tmin_sec = _bound_to_seconds(tmin)
    tmax_sec = _bound_to_seconds(tmax)

    mask = np.ones(time_seconds.size, dtype=bool)
    if tmin_sec is not None:
        mask &= (time_seconds >= tmin_sec)
    if tmax_sec is not None:
        mask &= (time_seconds <= tmax_sec)

    sliced_seconds = time_seconds[mask]

    # 重新计算 timezero 和 timezero_obj（让切片后的时间从 0 开始）
    if sliced_seconds.size > 0:
        t0 = float(sliced_seconds[0])
        new_time_sec = sliced_seconds - t0
        if isinstance(time_data, (Time, TimeDelta)):
            new_time = TimeDelta(new_time_sec, format='sec')
        else:
            new_time = new_time_sec
        new_timezero = getattr(lc, 'timezero', 0.0) + t0
        if anchor_timezero_obj is not None:
            new_timezero_obj = anchor_timezero_obj + TimeDelta(t0, format='sec')
        else:
            new_timezero_obj = getattr(lc, 'timezero_obj', None)
    else:
        if isinstance(time_data, (Time, TimeDelta)):
            new_time = time_data[mask]
        else:
            new_time = time_seconds[mask]
        new_timezero = getattr(lc, 'timezero', 0.0)
        new_timezero_obj = getattr(lc, 'timezero_obj', None)

    lc_cls = type(lc)
    return lc_cls(
        path=lc.path,
        time=new_time,
        value=lc.value[mask] if lc.value.ndim == 1 else lc.value[mask, :],
        error=(
            lc.error[mask] if (lc.error is not None and lc.error.ndim == 1)
            else (lc.error[mask, :] if lc.error is not None else None)
        ),
        dt=(lc.dt[mask] if isinstance(lc.dt, np.ndarray) and lc.dt.shape[0] == mask.shape[0] else lc.dt),
        # 时间字段
        timezero=new_timezero,
        timezero_obj=new_timezero_obj,
        bin_lo=(lc.bin_lo[mask] if getattr(lc, 'bin_lo', None) is not None else None),
        bin_hi=(lc.bin_hi[mask] if getattr(lc, 'bin_hi', None) is not None else None),
        bin_width=(lc.bin_width[mask] if getattr(lc, 'bin_width', None) is not None else None),
        binning=getattr(lc, 'binning', 'unknown'),
        tstart=getattr(lc, 'tstart', None),
        tseg=getattr(lc, 'tseg', None),
        # 数据字段
        is_rate=lc.is_rate,
        counts=(lc.counts[mask] if getattr(lc, 'counts', None) is not None else None),
        rate=(lc.rate[mask] if getattr(lc, 'rate', None) is not None else None),
        counts_err=(lc.counts_err[mask] if getattr(lc, 'counts_err', None) is not None else None),
        rate_err=(lc.rate_err[mask] if getattr(lc, 'rate_err', None) is not None else None),
        err_dist=getattr(lc, 'err_dist', None),
        # GTI 与质量
        gti_start=getattr(lc, 'gti_start', None),
        gti_stop=getattr(lc, 'gti_stop', None),
        quality=(lc.quality[mask] if getattr(lc, 'quality', None) is not None else None),
        fracexp=(lc.fracexp[mask] if getattr(lc, 'fracexp', None) is not None else None),
        backscal=getattr(lc, 'backscal', None),
        areascal=getattr(lc, 'areascal', None),
        # 曝光
        exposure=lc.exposure,
        bin_exposure=(lc.bin_exposure[mask] if getattr(lc, 'bin_exposure', None) is not None else None),
        # 时间系统元数据
        telescop=getattr(lc, 'telescop', None),
        timesys=getattr(lc, 'timesys', None),
        mjdref=getattr(lc, 'mjdref', None),
        # 其他
        header=lc.header,
        meta=lc.meta,
        headers_dump=lc.headers_dump,
        region=lc.region,
        columns=getattr(lc, 'columns', ()),
        ratio=getattr(lc, 'ratio', None),
    )
