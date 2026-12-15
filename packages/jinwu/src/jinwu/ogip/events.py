"""OGIP event data and its convenience methods."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Self, Tuple, Union

import numpy as np

from jinwu.timing.duration import DurationAnalyzer, EventLike as EventLike

from . import extract as _extract
from . import xselect as _xselect
from .base import EventDataBase
from jinwu.io.events import write_evt
from jinwu.io.product import product_path
from jinwu.io.events import read_event
from jinwu.io.product import write_image as write_image
from jinwu.io.lightcurve import write_lc as write_curve
from .lightcurve import LightcurveData
from .selection import slice_events
from .response import RmfData
from .selection import (
    bin_event_rows,
    filter_energy as filter_energy,
    filter_time as filter_time,
    merge_gti as merge_gti,
    trim_events_to_gti as trim_events_to_gti,
)
from .spectrum import PhaData
from .validation import ValidationReport, _validate_time_series_like

__all__ = [
    "EventData", "timescale", "XSelectSession", "select_events", "filter_time", "filter_energy",
    "filter_region", "merge_gti", "trim_events_to_gti", "clear_region", "clear_time", "clear_energy",
    "clear_all", "extract_spectrum", "extract_lightcurve", "extract_curve", "extract_image",
    "accumulate_spectrum_from_events",
    "write_curve", "write_image",
]

timescale = DurationAnalyzer
accumulate_spectrum_from_events = _xselect.accumulate_spectrum_from_events


class EventData(EventDataBase):
    """Concrete event data class with local behavior implementation."""

    _xselect_session: XSelectSession | None
    _selection_replay: _extract.Replay

    def validate(self) -> ValidationReport:  # type: ignore[override]
        rpt = _validate_time_series_like(self)
        colset = {c.upper() for c in self.columns}
        if "TIME" not in colset:
            rpt.add('ERROR', 'MISSING_COLUMN', "EVENTS missing TIME column")
        rpt.ok = len(rpt.errors()) == 0
        return rpt

    @property
    def n(self) -> int:
        return len(self.time) if self.time is not None else 0

    @property
    def duration(self) -> Optional[float]:
        if self.time.size:
            return float(self.time.max() - self.time.min())
        return None

    @property
    def absolute_time(self) -> np.ndarray:
        tref = self.time_rel if self.time_rel.size > 0 else self.time
        return np.asarray(tref, dtype=float) + float(self.timezero)

    @property
    def gti_exposure(self) -> Optional[float]:
        if self.gti_start is None or self.gti_stop is None:
            return None
        return float(np.sum(self.gti_stop - self.gti_start))

    def get_time_object(self, index: Optional[int] = None) -> Optional[Any]:
        if self.timezero_obj is None:
            return None
        from astropy.time import TimeDelta

        # timezero_obj already represents the first retained event in UTC.
        # Adding absolute_time would apply the MET timezero a second time.
        relative_times = self.time_rel if self.time_rel.size > 0 else self.time
        dt = TimeDelta(relative_times[index], format='sec') if index is not None else TimeDelta(relative_times, format='sec')
        return self.timezero_obj + dt

    def get_energy(self, rmf: Optional[RmfData] = None) -> Optional[np.ndarray]:
        if getattr(self, 'energy', None) is not None:
            return self.energy
        if rmf is not None:
            try:
                dm = np.asarray(rmf.dense_matrix) if hasattr(rmf, 'dense_matrix') else np.asarray(rmf.rebuild_dense())
                if getattr(rmf, 'energ_lo', None) is not None and getattr(rmf, 'energ_hi', None) is not None:
                    e_centers = 0.5 * (np.asarray(rmf.energ_lo) + np.asarray(rmf.energ_hi))
                elif getattr(rmf, 'e_min', None) is not None and getattr(rmf, 'e_max', None) is not None:
                    e_centers = 0.5 * (np.asarray(rmf.e_min) + np.asarray(rmf.e_max))
                else:
                    e_centers = None
                if dm.ndim == 2:
                    if e_centers is not None and dm.shape[0] == e_centers.size and dm.shape[1] != e_centers.size:
                        dm_t = dm.T
                    else:
                        dm_t = dm
                else:
                    dm_t = np.asarray(dm)
                if getattr(self, 'channel', None) is not None:
                    ch_ev = np.asarray(self.channel).astype(int)
                elif getattr(self, 'pi', None) is not None:
                    ch_ev = np.asarray(self.pi).astype(int)
                else:
                    ch_ev = None
                if (ch_ev is not None) and (e_centers is not None):
                    from jinwu.ftools.rmf_mapping import map_channels_to_energy

                    mapped = map_channels_to_energy(dm_t, e_centers, ch_ev, method='expected')
                    self.energy = np.asarray(mapped, dtype=float)
                    return self.energy
            except Exception:
                pass
        if getattr(self, 'ebounds', None) is not None:
            ebounds_tuple = self.ebounds
            if ebounds_tuple is not None and len(ebounds_tuple) == 3:
                ch, e_lo, e_hi = ebounds_tuple
                emid = 0.5 * (np.asarray(e_lo) + np.asarray(e_hi))
                if getattr(self, 'channel', None) is not None:
                    ch_ev = np.asarray(self.channel)
                elif getattr(self, 'pi', None) is not None:
                    ch_ev = np.asarray(self.pi)
                else:
                    return None
                cmap = {int(c): float(e) for c, e in zip(np.asarray(ch, int), emid)}
                mapped = np.array([cmap.get(int(cc), np.nan) for cc in ch_ev], dtype=float)
                self.energy = mapped
                return self.energy
        return None

    def plot(
        self,
        ax: Optional[Any] = None,
        *,
        figsize: Optional[Tuple[float, float]] = None,
        bins: Union[int, Tuple[int, int]] = 300,
        cmap: Optional[str] = None,
        title: Optional[str] = None,
        invert_ra: bool = True,
        show_grid: Optional[bool] = None,
        show_colorbar: bool = True,
        **kwargs,
    ):
        import matplotlib.pyplot as _plt
        from jinwu.plotting.plotstyle import (
            apply_style, fit_panel_aspect, get_style, resolve_layout, set_plot_title,
        )

        apply_style()
        if cmap is None:
            cmap = get_style()["cmap"]

        def _get_raw_col(name: Optional[str]) -> Optional[np.ndarray]:
            if name is None or self.raw_columns is None:
                return None
            if name in self.raw_columns:
                return np.asarray(self.raw_columns[name], float)
            return None

        def _find_name(cands: Tuple[str, ...]) -> Optional[str]:
            if self.raw_columns is None:
                return None
            upper_to_orig = {str(k).upper(): str(k) for k in self.raw_columns.keys()}
            for c in cands:
                if c.upper() in upper_to_orig:
                    return upper_to_orig[c.upper()]
            return None

        def _to_ra_dec_from_xy(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            hdr = self.header or {}
            try:
                from astropy.wcs import WCS

                w = WCS(hdr)
                if getattr(w, 'has_celestial', False):
                    world = np.asarray(w.all_pix2world(np.column_stack([x, y]), 1), float)
                    ra_w = np.asarray(world[..., 0], float)
                    dec_w = np.asarray(world[..., 1], float)
                    if np.isfinite(ra_w).any() and np.isfinite(dec_w).any():
                        return ra_w, dec_w
            except Exception:
                pass

            def _pick_float(keys: Tuple[str, ...], default: Optional[float] = None) -> Optional[float]:
                for k in keys:
                    if k in hdr:
                        try:
                            return float(hdr[k])
                        except Exception:
                            continue
                return default

            crval1 = _pick_float(('TCRVL11', 'CRVAL1', 'TCRVL1'))
            crval2 = _pick_float(('TCRVL12', 'CRVAL2', 'TCRVL2'))
            crpix1 = _pick_float(('TCRPX11', 'CRPIX1', 'TCRPX1'), default=0.0)
            crpix2 = _pick_float(('TCRPX12', 'CRPIX2', 'TCRPX2'), default=0.0)
            cdelt1 = _pick_float(('TCDLT11', 'CDELT1', 'TCDLT1'))
            cdelt2 = _pick_float(('TCDLT12', 'CDELT2', 'TCDLT2'))
            if (crval1 is None) or (crval2 is None) or (cdelt1 is None) or (cdelt2 is None):
                raise ValueError('Cannot build RA/DEC: missing RA/DEC columns and WCS keywords')
            cos_dec0 = np.cos(np.deg2rad(crval2))
            if np.abs(cos_dec0) < 1e-8:
                cos_dec0 = 1.0
            crpix1_f = float(0.0 if crpix1 is None else crpix1)
            crpix2_f = float(0.0 if crpix2 is None else crpix2)
            ra_l = crval1 + (x - crpix1_f) * float(cdelt1) / cos_dec0
            dec_l = crval2 + (y - crpix2_f) * float(cdelt2)
            return np.asarray(ra_l, float), np.asarray(dec_l, float)

        ra_name = self.colmap.get('ra') if self.colmap is not None else None
        dec_name = self.colmap.get('dec') if self.colmap is not None else None
        ra = _get_raw_col(ra_name)
        dec = _get_raw_col(dec_name)
        if (ra is None) or (dec is None):
            if ra is None:
                ra = _get_raw_col(_find_name(('RA', 'RA_OBJ', 'RAX', 'RA_DEG')))
            if dec is None:
                dec = _get_raw_col(_find_name(('DEC', 'DEC_OBJ', 'DECX', 'DEC_DEG')))
        if (ra is None) or (dec is None):
            x = np.asarray(self.x, float) if self.x is not None else None
            y = np.asarray(self.y, float) if self.y is not None else None
            if (x is None) or (y is None):
                key_x = self.colmap.get('x') if self.colmap is not None else None
                key_y = self.colmap.get('y') if self.colmap is not None else None
                x = _get_raw_col(key_x)
                y = _get_raw_col(key_y)
            if (x is None) or (y is None):
                raise ValueError('No RA/DEC columns and no X/Y columns available for sky plotting')
            ra, dec = _to_ra_dec_from_xy(np.asarray(x, float), np.asarray(y, float))
        ra = np.asarray(ra, float)
        dec = np.asarray(dec, float)
        mask = np.isfinite(ra) & np.isfinite(dec)
        if not np.any(mask):
            raise ValueError('No finite RA/DEC values available for plotting')
        ra = ra[mask]
        dec = dec[mask]
        standalone = ax is None and not _plt.get_fignums()
        if ax is None:
            if not standalone:
                ax = _plt.gca()
            else:
                _, ax = _plt.subplots(**resolve_layout("single", figsize=figsize)["figure_kwargs"])
        assert ax is not None
        h = ax.hist2d(ra, dec, bins=bins, cmap=cmap, **kwargs)
        if show_colorbar:
            _plt.colorbar(h[3], ax=ax, label='Counts')
        ax.set_xlabel('Right ascension (deg)')
        ax.set_ylabel('Declination (deg)')
        if invert_ra:
            ax.invert_xaxis()
        if title is None:
            fname = Path(str(getattr(self, 'path', ''))).name
            title = f'{fname} sky image' if fname else 'Sky image'
        set_plot_title(ax, title)
        if show_grid is not None:
            ax.grid(show_grid)
        if standalone:
            fit_panel_aspect(ax, figsize=figsize)
        return ax

    def timescale(
        self,
        *,
        background: Optional[Union['EventDataBase', str, Path]] = None,
        alpha: Optional[float] = None,
    ) -> DurationAnalyzer:
        """Return an analyzer for these events."""
        if isinstance(background, EventData):
            background = background._current_for_products()
        return DurationAnalyzer(self._current_for_products(), background=background, alpha=alpha)

    def slice(
        self,
        tmin: Optional[float] = None,
        tmax: Optional[float] = None,
        *,
        pi_min: Optional[int] = None,
        pi_max: Optional[int] = None,
        ch_min: Optional[int] = None,
        ch_max: Optional[int] = None,
    ) -> 'EventData':
        return slice_events(self, tmin=tmin, tmax=tmax, pi_min=pi_min, pi_max=pi_max, ch_min=ch_min, ch_max=ch_max)

    def rebin(
        self, binsize: float, *, tmin: Optional[float] = None, tmax: Optional[float] = None,
    ) -> Self:
        """Label each current row with a zero-based TIME_BIN, or -1 outside good time.

        Bins are half-open and use seconds relative to this event table.
        The original TIME and instrument columns are preserved. To bin the
        current XSELECT selection, call ``session.current.rebin(...)``.
        """
        result = bin_event_rows(self, binsize, tmin=tmin, tmax=tmax)
        replay = getattr(self, "_selection_replay", None)
        if replay is not None:
            result._selection_replay = replay
        return result

    def xselect(self) -> XSelectSession:
        session: XSelectSession | None = getattr(self, "_xselect_session", None)
        if session is None:
            session = XSelectSession(self)
            self._xselect_session = session
        return session

    def filter_time(self, tmin: Optional[float] = None, tmax: Optional[float] = None) -> 'EventData':
        session = self.xselect()
        session.apply_time(tmin=tmin, tmax=tmax)
        cur = getattr(session, 'current', None)
        return cur if cur is not None else self

    def filter_region(self, region) -> 'EventData':
        session = self.xselect()
        session.apply_region(region)
        cur = getattr(session, 'current', None)
        return cur if cur is not None else self

    def filter_energy(self, pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> 'EventData':
        session = self.xselect()
        session.apply_energy(pi_min=pi_min, pi_max=pi_max)
        cur = getattr(session, 'current', None)
        return cur if cur is not None else self

    def _current_for_products(self) -> 'EventData':
        sess = getattr(self, '_xselect_session', None)
        if sess is not None:
            cur = getattr(sess, 'current', None)
            if cur is not None:
                return cur
        return self

    def _extraction_selection(self) -> _extract.Replay | None:
        session = getattr(self, "_xselect_session", None)
        if session is not None:
            return session.original, session.state
        return getattr(self, "_selection_replay", None)

    def extract_spectrum(self, **kwargs) -> PhaData:
        return _extract.extract_spectrum(
            EventData, self._current_for_products(), replay=self._extraction_selection(), **kwargs,
        )

    def extract_lightcurve(self, binsize: float, **kwargs) -> LightcurveData:
        """Extract a light curve on the mission grid using the current selection."""
        return _extract.extract_lightcurve(
            EventData, self._current_for_products(), binsize=binsize, replay=self._extraction_selection(), **kwargs,
        )

    extract_curve = extract_lightcurve

    def extract_image(self, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _extract.extract_image(
            EventData, self._current_for_products(), replay=self._extraction_selection(), **kwargs,
        )

    def save(
        self, outpath: str | Path | None = None, kind: str = "evt", overwrite: bool = False,
        *, directory: str | Path | None = None, prefix: str | None = None, label: str | None = None,
        role: str = "all", **kwargs,
    ) -> Path:
        """Save the current event table as FITS."""
        if kind != "evt":
            migration = {
                "lc": "events.extract_lightcurve(binsize=...).save(...)",
                "pha": "events.extract_spectrum(...).save(...)",
                "img": "io.write_image(*events.extract_image(...), ...)",
            }
            if kind in migration:
                raise ValueError(f"EventData.save writes EVT only. Use {migration[kind]}.")
            raise ValueError(f"unknown kind: {kind}")
        if kwargs:
            raise TypeError(f"Unexpected EVT save arguments: {', '.join(kwargs)}")
        src = self._current_for_products()
        path = product_path("events", outpath, source=src.path, directory=directory,
                            prefix=prefix, label=label, role=role)
        return write_evt(src, path, overwrite=overwrite)

    def _clear_source(self, use_original: bool, operation: str) -> 'EventData':
        """Return the pre-filter events backing a ``clear_*`` operation."""
        if use_original and getattr(self, '_original_events', None) is not None:
            return getattr(self, '_original_events')
        if self.path is not None:
            return read_event(self.path, EventData)
        raise ValueError(f'No original events available to clear {operation}')

    def _current_time_bounds(self) -> Tuple[Optional[float], Optional[float]]:
        """Infer the current time window from the event array, if present."""
        time_arr = getattr(self, 'time', None)
        if time_arr is not None and isinstance(time_arr, np.ndarray) and time_arr.size:
            t = np.asarray(time_arr, dtype=float)
            return float(t.min()), float(t.max())
        return None, None

    def _current_pi_bounds(self) -> Tuple[Optional[int], Optional[int]]:
        """Infer the current PI (or channel) bounds from the event array."""
        arr = getattr(self, 'pi', None)
        if arr is None:
            arr = getattr(self, 'channel', None)
        if arr is None:
            return None, None
        values = np.asarray(arr, dtype=int)
        if not values.size:
            return None, None
        return int(values.min()), int(values.max())

    def clear_region(self, *, use_original: bool = True) -> 'EventData':
        sess = getattr(self, '_xselect_session', None)
        if sess is not None:
            sess.clear_region()
            return self._current_for_products()
        src = self._clear_source(use_original, 'region')
        tmin, tmax = self._current_time_bounds()
        pi_min, pi_max = self._current_pi_bounds()
        return _xselect.select_events(EventData, src, tmin=tmin, tmax=tmax, pi_min=pi_min, pi_max=pi_max)

    def clear_time(self, *, use_original: bool = True) -> 'EventData':
        sess = getattr(self, '_xselect_session', None)
        if sess is not None:
            sess.clear_time()
            return self._current_for_products()
        src = self._clear_source(use_original, 'time')
        pi_min, pi_max = self._current_pi_bounds()
        return _xselect.select_events(EventData, src, region=None, pi_min=pi_min, pi_max=pi_max)

    def clear_energy(self, *, use_original: bool = True) -> 'EventData':
        sess = getattr(self, '_xselect_session', None)
        if sess is not None:
            sess.clear_energy()
            return self._current_for_products()
        src = self._clear_source(use_original, 'energy')
        tmin, tmax = self._current_time_bounds()
        return _xselect.select_events(EventData, src, tmin=tmin, tmax=tmax, region=None)

    def clear_all(self, *, use_original: bool = True) -> 'EventData':
        sess = getattr(self, '_xselect_session', None)
        if sess is not None:
            sess.clear_all()
            return self._current_for_products()
        if use_original and getattr(self, '_original_events', None) is not None:
            return getattr(self, '_original_events')
        if self.path is not None:
            return read_event(self.path, EventData)
        raise ValueError('No original events available to clear all')


class XSelectSession(_xselect._XSelectSession[EventData]):
    """Python XSELECT session backed by concrete EventData objects."""

    _event_type = EventData

    def __init__(self, source: str | Path | EventData, *, keep_original: bool = True):
        super().__init__(source, keep_original=keep_original)

    def recompute(self):
        super().recompute()
        # Retain the selection when a user works directly with session.current.
        if self.current is not self.original:
            self.current._selection_replay = self.original, deepcopy(self.state)

    def extract_spectrum(self, **kwargs) -> PhaData:
        return _extract.extract_spectrum(EventData, self.current, replay=(self.original, self.state), **kwargs)

    def extract_lightcurve(self, binsize: float, **kwargs) -> LightcurveData:
        """Extract a light curve on the mission grid using the current selection."""
        return _extract.extract_lightcurve(
            EventData, self.current, binsize=binsize, replay=(self.original, self.state), **kwargs,
        )

    extract_curve = extract_lightcurve

    def extract_image(self, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _extract.extract_image(EventData, self.current, replay=(self.original, self.state), **kwargs)

    def save_current(
        self, outpath: str | Path | None = None, *, kind: str = "evt", overwrite: bool = False, **kwargs,
    ) -> Path:
        """Save the currently selected event table."""
        return self.current.save(outpath, kind=kind, overwrite=overwrite, **kwargs)


# Historical XSELECT helpers bind the path input to EventData.
def select_events(path: str | Path | EventData, *, tmin: Optional[float] = None, tmax: Optional[float] = None,
                  pi_min: Optional[int] = None, pi_max: Optional[int] = None,
                  region: Optional[dict | str | Path] = None, invert_region: bool = False,
                  expr: Optional[str] = None) -> EventData:
    """读取并按简单条件筛选事件表。"""
    return _xselect.select_events(
        EventData, path, tmin=tmin, tmax=tmax, pi_min=pi_min, pi_max=pi_max, region=region,
        invert_region=invert_region, expr=expr,
    )


def clear_region(ev_or_path: EventData | str | Path, *, tmin: Optional[float] = None, tmax: Optional[float] = None,
                 pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> EventData:
    """Clear the region filter and reapply only time and energy filters to the original events."""
    return _xselect.clear_region(
        EventData, ev_or_path, tmin=tmin, tmax=tmax, pi_min=pi_min, pi_max=pi_max,
    )


def clear_time(ev_or_path: EventData | str | Path, *, region: Optional[dict | str | Path] = None,
               pi_min: Optional[int] = None, pi_max: Optional[int] = None) -> EventData:
    """Clear the time filter and reapply only region and energy filters to the original events."""
    return _xselect.clear_time(
        EventData, ev_or_path, region=region, pi_min=pi_min, pi_max=pi_max,
    )


def clear_energy(ev_or_path: EventData | str | Path, *, region: Optional[dict | str | Path] = None,
                 tmin: Optional[float] = None, tmax: Optional[float] = None) -> EventData:
    """Clear the energy filter and reapply only region and time filters to the original events."""
    return _xselect.clear_energy(EventData, ev_or_path, region=region, tmin=tmin, tmax=tmax)


def clear_all(ev_or_path: EventData | str | Path) -> EventData:
    """Return the complete unfiltered EventData by re-reading the source file."""
    return _xselect.clear_all(EventData, ev_or_path)


def filter_region(ev_or_path: EventData | str | Path, region: dict) -> EventData:
    """按给定 region（dict）过滤事件并返回新的 EventData。"""
    return _xselect.filter_region(EventData, ev_or_path, region)


def extract_spectrum(
    ev_or_path: EventData | str | Path, *, region: _extract.Region | None = None,
    tmin: Optional[float] = None, tmax: Optional[float] = None, channel_col: str = "pi",
    ch_min: Optional[int] = None, ch_max: Optional[int] = None, nbins: Optional[int] = None,
    backend: _extract.Backend = "auto",
) -> PhaData:
    """Extract PHA in the instrument channel grid by default."""
    options: dict[str, Any] = dict(region=region, tmin=tmin, tmax=tmax, channel_col=channel_col,
                   ch_min=ch_min, ch_max=ch_max, nbins=nbins, backend=backend)
    if isinstance(ev_or_path, EventData):
        return ev_or_path.extract_spectrum(**options)
    return _extract.extract_spectrum(EventData, ev_or_path, **options)


def extract_lightcurve(
    ev_or_path: EventData | str | Path, *, binsize: float, tmin: Optional[float] = None,
    tmax: Optional[float] = None, backend: _extract.Backend = "auto",
) -> LightcurveData:
    """Extract a light curve with per-bin exposure."""
    if isinstance(ev_or_path, EventData):
        return ev_or_path.extract_lightcurve(binsize, tmin=tmin, tmax=tmax, backend=backend)
    return _extract.extract_lightcurve(EventData, ev_or_path, binsize=binsize, tmin=tmin, tmax=tmax, backend=backend)


extract_curve = extract_lightcurve


def extract_image(
    ev_or_path: EventData | str | Path, *, xcol: str | None = None, ycol: str | None = None,
    bins: tuple[int, int] | None = None, xrange: tuple[float, float] | None = None,
    yrange: tuple[float, float] | None = None, tmin: Optional[float] = None, tmax: Optional[float] = None,
    backend: _extract.Backend = "auto", image_binsize: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract an image as (counts, detector x edges, detector y edges)."""
    options: dict[str, Any] = dict(xcol=xcol, ycol=ycol, bins=bins, xrange=xrange, yrange=yrange,
                   tmin=tmin, tmax=tmax, backend=backend, image_binsize=image_binsize)
    if isinstance(ev_or_path, EventData):
        return ev_or_path.extract_image(**options)
    return _extract.extract_image(EventData, ev_or_path, **options)


def _extract_pha(path_or_ev: str | Path | EventData, *, region: Optional[dict] = None,
            tmin: Optional[float] = None, tmax: Optional[float] = None,
            ch_min: Optional[int] = None, ch_max: Optional[int] = None,
            nbins: Optional[int] = None, channel_col: str = 'pi') -> PhaData:
    """从事件文件或 EventData 提取 PHA（返回 PhaData）。"""
    return _xselect._extract_pha(
        EventData, path_or_ev, region=region, tmin=tmin, tmax=tmax, ch_min=ch_min, ch_max=ch_max,
        nbins=nbins, channel_col=channel_col,
    )
