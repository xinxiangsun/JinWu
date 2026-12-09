"""Backend selection for event extraction and detached products."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any, Literal, Mapping, Sequence, TypeVar, cast
import warnings

import numpy as np
from astropy.io import fits

from jinwu.ftools import xselect_mdb
from jinwu.integrations import libxselect as hea

from jinwu.io.events import read_event, write_evt
from jinwu.io.lightcurve import read_extracted_curve
from jinwu.io.product import NativeImage, retain_native
from jinwu.io.spectrum import read_spectrum

from . import xselect as python
from .base import EventDataBase
from .lightcurve import LightcurveData
from .selection import _coerce_time_bound
from .spectrum import PhaData

Backend = Literal["auto", "heasoft", "python"]
Region = dict | str | Path | Sequence[dict | str | Path]
_Event = TypeVar("_Event", bound=EventDataBase)
Replay = tuple[EventDataBase, Mapping]
_PRODUCTS = {"spectrum": ("光谱", "Spectrum"), "lightcurve": ("光变", "Light curve"), "image": ("图像", "Image")}


class _UnsupportedExtraction(ValueError):
    """A valid request cannot be represented by the configured external runner."""

    def __init__(self, chinese: str, english: str):
        self.chinese = chinese
        self.english = english
        super().__init__(f"{chinese} / {english}")


def _warn(kind: str, reason: _UnsupportedExtraction, *, rebin: bool = False) -> None:
    chinese, english = _PRODUCTS[kind]
    recommendation = (
        " 建议在可行时使用 HEASoft/XSELECT 从原始事件重建。"
        " Prefer rebuilding from event files with HEASoft/XSELECT when available."
        if rebin else ""
    )
    warnings.warn(
        f"{chinese}{'重分箱' if rebin else '提取'}已使用 Python：{reason.chinese}。"
        f"{english} {'rebin' if rebin else 'extraction'} used Python: {reason.english}.{recommendation}",
        RuntimeWarning, stacklevel=4,
    )


def _extraction_metadata(event: EventDataBase) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    header, columns = event.header or {}, event.raw_columns or {}
    bin_keys = {"BINZERO", "BINSTART", "BINSTOP", "BINSIZE"}
    # JinWu's event bin labels carry no selection or instrument information.
    if "TIME_BIN" in columns and bin_keys <= header.keys():
        return (
            {key: value for key, value in header.items() if key not in bin_keys},
            {key: value for key, value in columns.items() if key != "TIME_BIN"},
        )
    return header, columns


def _same_event_rows(left: EventDataBase, right: EventDataBase) -> bool:
    for name in ("time", "pi", "channel", "x", "y", "energy", "gti_start", "gti_stop"):
        a, b = getattr(left, name), getattr(right, name)
        if a is None or b is None:
            if a is not b:
                return False
        elif not np.array_equal(a, b, equal_nan=True):
            return False
    a_header, a_raw = _extraction_metadata(left)
    b_header, b_raw = _extraction_metadata(right)
    if left.timezero != right.timezero or a_header != b_header or a_raw.keys() != b_raw.keys():
        return False
    for name, a in a_raw.items():
        b = b_raw[name]
        if a.dtype.kind == "O":
            if len(a) != len(b) or any(not np.array_equal(x, y) for x, y in zip(a, b)):
                return False
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return False
    return True


def _original_path(event_type: type[_Event], event: EventDataBase) -> Path | None:
    path = Path(event.path).expanduser() if event.path else None
    if path is not None and path.is_file() and _same_event_rows(event, read_event(path, event_type)):
        return path
    return None


def _mission_defaults(event: EventDataBase, environment: Mapping[str, str]) -> dict:
    telescope = getattr(event.meta, "telescop", None) or (event.header or {}).get("TELESCOP")
    instrument = getattr(event.meta, "instrume", None) or (event.header or {}).get("INSTRUME")
    if not telescope or not instrument or event.gti_start is None or event.gti_stop is None or not len(event.gti_start):
        raise _UnsupportedExtraction(
            "事件缺少仪器标识或 GTI，无法交给 XSELECT",
            "the event input lacks instrument identity or GTIs required by XSELECT",
        )
    mdb = Path(environment["XSELECT_MDB"])
    if not mdb.is_file():
        raise _UnsupportedExtraction("XSELECT 任务数据库不存在", f"the XSELECT mission database does not exist ({mdb})")
    tree = xselect_mdb.load_mdb(str(mdb), use_cache=False)
    mission = str(telescope).upper()
    matched = [key for key in tree if key and key[0].upper() == mission]
    if not matched:
        raise _UnsupportedExtraction(
            f"XSELECT 任务数据库没有 {mission} 的配置",
            f"the XSELECT mission database has no configuration for {mission}",
        )
    return xselect_mdb.get_defaults(tree, mission, str(instrument).upper(), (event.header or {}).get("DATAMODE"))


def _ds9_regions(region: Region | None, directory: Path, defaults: Mapping) -> tuple[Path, ...]:
    if region is None:
        return ()
    entries: Sequence[dict | str | Path]
    if isinstance(region, str) and not Path(region).expanduser().is_file():
        entries = region.split()
    else:
        entries = (region,) if isinstance(region, (str, Path, dict)) else region
    paths = []
    for i, entry in enumerate(entries):
        if isinstance(entry, dict):
            kind = str(entry.get("type", "")).lower()
            props = {
                "circle": ("x", "y", "r"),
                "annulus": ("x", "y", "r_in", "r_out"),
                "box": ("x", "y", "width", "height"),
                "ellipse": ("x", "y", "a", "b"),
            }
            frame = str(entry.get("coordsys", entry.get("coord", "physical"))).lower()
            if kind not in {*props, "polygon"} or frame not in {"physical", "image"} or any(
                entry.get(axis) is not None
                and str(entry[axis]).upper() != str(defaults.get(axis[:-3], "")).upper()
                for axis in ("xcol", "ycol")
            ):
                raise _UnsupportedExtraction(
                    "指定的区域形状或坐标列没有可重放的 DS9 表达",
                    "the requested region shape or coordinate columns cannot be replayed as DS9 input",
                )
            if kind == "polygon":
                values = [float(coord) for point in entry["points"] for coord in point]
            else:
                aliases = {"width": "w", "height": "h"}
                values = [float(entry[key] if key in entry else entry[aliases.get(key, key)]) for key in props[kind]]
                if kind in {"box", "ellipse"}:
                    values.append(float(entry.get("angle", 0.0)))
            if not all(np.isfinite(v) for v in values):
                raise ValueError("DS9 region coordinates must be finite")
            path = directory / f"region{i}.reg"
            sign = "" if entry.get("include", True) else "-"
            coords = ",".join(f"{value:.16g}" for value in values)
            path.write_text(f"{frame}\n{sign}{kind}({coords})\n", encoding="utf-8")
        else:
            path = Path(entry).expanduser().resolve(strict=True)
            if any(character.isspace() for character in str(path)):
                copied = directory / f"region{i}.reg"
                shutil.copyfile(path, copied)
                path = copied
        paths.append(path)
    return tuple(paths)


def _intersect(first, second, edge):
    if first is None:
        return second
    if second is None:
        return first
    return edge(first, second)


def _verified_replay(event_type: type[_Event], event: _Event, replay: Replay | None):
    """Compose selected rows back to a file when each selection is reproducible."""
    filters: dict[str, Any] = {}
    can_replay = True
    spatial = False
    while replay is not None:
        before, state = replay
        applied = python.select_events(event_type, cast(_Event, before), **deepcopy(dict(state)))
        can_replay &= (
            event.timezero == before.timezero and _same_event_rows(event, applied)
            and not state.get("expr") and not state.get("invert_region")
        )
        if state.get("region") is not None or state.get("invert_region"):
            can_replay &= not spatial
            filters["region"] = state.get("region")
            spatial = True
        for key, edge in (("tmin", max), ("tmax", min), ("pi_min", max), ("pi_max", min)):
            filters[key] = _intersect(filters.get(key), state.get(key), edge)
        event = cast(_Event, before)
        replay = getattr(before, "_selection_replay", None)
    return event, filters, can_replay, spatial


def _stage_event(event: EventDataBase, directory: Path) -> Path:
    if not len(event.time) or event.gti_start is None or event.gti_stop is None or not len(event.gti_start):
        raise _UnsupportedExtraction("当前选择没有事件或 GTI", "the current selection contains no events or GTIs")
    # XSELECT receives spacecraft seconds even for an EventData rebased to its first row.
    clock = event.timezero
    return write_evt(replace(
        event, time=np.asarray(event.time) + clock, timezero=0.0,
        gti_start=np.asarray(event.gti_start) + clock, gti_stop=np.asarray(event.gti_stop) + clock,
    ), directory / "selected.evt")


def _time_range(event: EventDataBase, low: float | None, high: float | None):
    if low is None and high is None:
        return None
    assert event.gti_start is not None and event.gti_stop is not None
    lo = low if low is not None else float(np.min(event.gti_start))
    hi = high if high is not None else float(np.max(event.gti_stop))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Time selection bounds must be finite")
    if hi <= lo:
        raise _UnsupportedExtraction(
            "请求的时间窗不能表示为正宽度 XSELECT 时间过滤",
            "the requested time window cannot be expressed as a positive-width XSELECT filter",
        )
    return event.timezero + lo, event.timezero + hi


def _read_image(path: Path) -> tuple[NativeImage, np.ndarray, np.ndarray]:
    with fits.open(path) as hdus:
        hdu = next(hdu for hdu in hdus if getattr(hdu.data, "ndim", None) == 2)
        image = cast(NativeImage, np.asarray(hdu.data).copy().view(NativeImage))
        coords = []
        for axis, count in enumerate(image.shape[::-1], start=1):
            indices = np.arange(count + 1, dtype=float) + 0.5
            physical = (f"CRVAL{axis}P", f"CRPIX{axis}P", f"CDELT{axis}P")
            if all(key in hdu.header for key in physical):
                refval, refpix, scale = (float(hdu.header[key]) for key in physical)
                edges = refval + (indices - refpix) * scale
            else:
                shift = float(hdu.header.get(f"LTV{axis}", 0.0))
                scale = float(hdu.header.get(f"LTM{axis}_{axis}", 1.0))
                edges = (indices - shift) / scale
            coords.append(edges)
    xedges, yedges = coords
    image._native_header = hdu.header.copy()
    image._native_edges = (xedges.copy(), yedges.copy())
    return image, xedges, yedges


def _check_rebin_coverage(
    curve: LightcurveData, event: EventDataBase, start: np.ndarray, stop: np.ndarray, binsize: float,
) -> None:
    """Refuse a successful-looking native result that lost exposure or photons."""
    times = np.sort(np.asarray(event.time, dtype=float))
    count = np.sum(np.searchsorted(times, stop) - np.searchsorted(times, start))
    exposure = float(np.sum(stop - start))
    offset = event.timezero - curve.timezero
    if (
        curve.bin_exposure is None or curve.bin_width is None or curve.counts is None
        or not np.allclose(curve.bin_width, binsize, rtol=1e-7, atol=1e-7)
        or not np.isclose(np.sum(curve.bin_exposure), exposure, rtol=1e-7, atol=5e-6)
        or not np.isclose(np.nansum(curve.counts), count, rtol=0.0, atol=5e-5)
        or curve.gti_start is None or curve.gti_stop is None
        or curve.gti_start.shape != start.shape or curve.gti_stop.shape != stop.shape
        or not np.allclose(curve.gti_start, start + offset, rtol=0.0, atol=1e-6)
        or not np.allclose(curve.gti_stop, stop + offset, rtol=0.0, atol=1e-6)
    ):
        raise ValueError(
            "XSELECT did not preserve the event GTIs, counts or effective exposure. "
            "Re-run with backend='python' to histogram the screened events."
        )


def _preserve_failure(error: hea.XSelectExecutionError) -> hea.XSelectExecutionError:
    """Keep the XSELECT transcript and command file beyond temporary cleanup."""
    failure = Path(mkdtemp(prefix="jinwu_xselect_failed_"))
    for suffix in (".log", ".xco"):
        detail = error.log_path.with_suffix(suffix)
        if detail.is_file():
            shutil.copyfile(detail, failure / detail.name)
    return hea.XSelectExecutionError(
        error.message, log_path=failure / error.log_path.name, returncode=error.returncode,
    )


def _run(
    kind: hea.XSelectProductKind,
    event_type: type[_Event], /,
    ev_or_path: _Event | str | Path,
    *,
    backend: Backend,
    run_python,
    tmin=None, tmax=None, channel_col="pi", ch_min=None, ch_max=None, region=None,
    binsize=None, image_binsize=None, replay: Replay | None = None,
    unsupported: _UnsupportedExtraction | None = None, rebin: bool = False,
):
    if backend not in ("auto", "heasoft", "python"):
        raise ValueError("backend must be 'auto', 'heasoft', or 'python'")
    if backend == "python":
        _warn(kind, _UnsupportedExtraction("用户指定 Python", "Python was explicitly requested"), rebin=rebin)
        return run_python()
    try:
        if unsupported is not None:
            raise unsupported
        env = os.environ.copy()
        try:
            exe = hea._resolve_xselect_executable(None, env)
        except RuntimeError as exc:
            raise _UnsupportedExtraction(
                "当前环境找不到 xselect", "the xselect executable was not found",
            ) from exc
        with TemporaryDirectory(prefix="jw_extract_") as work, xselect_mdb.xselect_mdb_environment(env) as env:
            directory = Path(work)
            source: Path | None
            if isinstance(ev_or_path, (str, Path)):
                source = Path(ev_or_path).expanduser()
                event = read_event(source, event_type)
            else:
                event = ev_or_path
                source = _original_path(event_type, event)
            original: EventDataBase = event
            lo, hi = _coerce_time_bound(tmin, event), _coerce_time_bound(tmax, event)
            if lo is not None and hi is not None and hi < lo:
                raise ValueError("tmax must be at least tmin")
            if replay is not None:
                before, filters, possible, has_region = _verified_replay(event_type, event, replay)
                initial_path = _original_path(event_type, before) if possible else None
                if initial_path is not None and not (has_region and region is not None):
                    source, original = initial_path, before
                    region = filters.get("region") if region is None else region
                    lo = _intersect(lo, filters.get("tmin"), max)
                    hi = _intersect(hi, filters.get("tmax"), min)
                    ch_min = _intersect(ch_min, filters.get("pi_min"), max)
                    ch_max = _intersect(ch_max, filters.get("pi_max"), min)
                elif kind == "spectrum" and has_region:
                    raise _UnsupportedExtraction(
                        "组合区域筛选无法重放并保留谱的 BACKSCAL",
                        "the combined spatial selection cannot be replayed with its spectrum BACKSCAL",
                    )
            defaults = _mission_defaults(original, env)
            if source is None:
                source = _stage_event(event, directory)
            if any(char.isspace() for char in str(source)):
                staged = directory / "input.evt"
                shutil.copyfile(source, staged)
                source = staged
            if kind == "spectrum" and str(defaults.get("ecol", "PI")).lower() != channel_col.lower():
                raise _UnsupportedExtraction(
                    "指定的谱通道列与 XSELECT 使用的列不同",
                    "the requested spectrum channel column differs from the XSELECT mission column",
                )
            if ch_min is not None or ch_max is not None:
                chan = original.pi if original.pi is not None else original.channel
                if chan is None or not len(chan):
                    raise _UnsupportedExtraction(
                        "事件缺少有效通道列", "the event input lacks the channel data required for this cut",
                    )
                low = ch_min if ch_min is not None else int(np.min(chan))
                high = ch_max if ch_max is not None else int(np.max(chan))
                if high <= low:
                    raise _UnsupportedExtraction(
                        "当前 XSELECT 入口不能表示单通道或空通道截取",
                        "the XSELECT runner cannot express a single-channel or empty channel cut",
                    )
                pha_range = (low, high)
            else:
                pha_range = None
            if binsize is not None:
                _, resolution = hea._xselect_safe_lc_binsize(source, None)
                if resolution is not None and binsize < resolution:
                    raise _UnsupportedExtraction(
                        f"请求箱宽 {binsize:g} s 小于事件 TIMEDEL {resolution:g} s",
                        f"the requested bin width {binsize:g} s is below event TIMEDEL {resolution:g} s",
                    )
            if rebin:
                from .rebin import _event_gti

                if event.gti_start is None or event.gti_stop is None:
                    raise _UnsupportedExtraction(
                        "事件缺少 GTI，无法保留重分箱曝光",
                        "the events have no GTIs to preserve when rebinning",
                    )
                start, stop = _event_gti(event, 0.0)
                span = float(stop[0] - start[0]) if start.size == 1 else 0.0
                if span < binsize - 1e-7 or not np.isclose(
                    span, round(span / binsize) * binsize, atol=1e-7, rtol=0.0,
                ):
                    raise _UnsupportedExtraction(
                        "XSELECT 原生网格可能丢失末端短箱或不连续的事件 GTI",
                        "the native XSELECT grid could drop a partial bin or disjoint event GTI",
                    )
            products = ("lightcurve", "events") if kind == "lightcurve" else (kind,)
            try:
                result = hea.extract_products_with_xselect(
                    source, directory, products=products,
                    time_range=_time_range(original, lo, hi), pha_range=pha_range,
                    region=_ds9_regions(region, directory, defaults), lc_binsize=binsize, image_binsize=image_binsize,
                    xselect_executable=exe, env=env, strict=True,
                )
            except hea.XSelectExecutionError as exc:
                raise _preserve_failure(exc) from exc

            try:
                target = result.outputs.selected()[kind]
                data: PhaData | LightcurveData
                if kind == "spectrum":
                    data = read_spectrum(target, PhaData)
                elif kind == "lightcurve":
                    curve = read_extracted_curve(target, LightcurveData)
                    if rebin:
                        _check_rebin_coverage(curve, event, start, stop, binsize)
                    if result.events is None:
                        raise ValueError("XSELECT did not supply EVENTS to associate with this light curve")
                    selected = read_event(result.events, event_type)
                    selected.path = event.path
                    curve.event_source = selected
                    data = curve
                else:
                    image, xedges, yedges = _read_image(target)
                    image._extraction_source = event.path
                    return image, xedges, yedges
                retain_native(data, target)
                data.path = None
                setattr(data, "_extraction_source", event.path)
                return data
            except (OSError, KeyError, IndexError, ValueError, TypeError, StopIteration) as exc:
                error = hea.XSelectExecutionError(
                    f"Could not decode XSELECT {kind} output for {source.name}: {exc}",
                    log_path=result.outputs.log_file, returncode=result.returncode,
                )
                raise _preserve_failure(error) from exc
    except _UnsupportedExtraction as reason:
        if backend == "heasoft":
            raise
        _warn(kind, reason, rebin=rebin)
        return run_python()


def extract_spectrum(
    event_type: type[_Event], /, ev_or_path: _Event | str | Path, *, region: Region | None = None,
    tmin=None, tmax=None, channel_col: str = "pi", ch_min: int | None = None,
    ch_max: int | None = None, nbins: int | None = None, backend: Backend = "auto", replay: Replay | None = None,
) -> PhaData:
    """Extract PHA using the instrument's native channels unless specified."""
    if nbins is not None and (int(nbins) != nbins or nbins <= 0):
        raise ValueError("nbins must be a positive integer")
    if ch_min is not None and ch_max is not None and ch_min > ch_max:
        raise ValueError("ch_min must not exceed ch_max")
    def python_product():
        event = read_event(ev_or_path, event_type) if isinstance(ev_or_path, (str, Path)) else ev_or_path
        if region is not None:
            event = python.select_events(event_type, event, region=region)
        return python.extract_spectrum(event_type, event, tmin=tmin, tmax=tmax,
                                       channel_col=channel_col, ch_min=ch_min, ch_max=ch_max, nbins=nbins)
    unsupported = None if nbins is None else _UnsupportedExtraction(
        "XSELECT 使用原生网格，无法满足显式 nbins", "XSELECT's native grid cannot satisfy the requested nbins",
    )
    return _run("spectrum", event_type, ev_or_path, backend=backend, run_python=python_product, tmin=tmin, tmax=tmax,
                channel_col=channel_col, ch_min=ch_min, ch_max=ch_max, region=region, replay=replay, unsupported=unsupported)


def extract_lightcurve(
    event_type: type[_Event], /, ev_or_path: _Event | str | Path, *, binsize: float,
    tmin=None, tmax=None, backend: Backend = "auto", replay: Replay | None = None, rebin: bool = False,
) -> LightcurveData:
    """Extract one light curve; XSELECT retains the mission time and exposure conventions."""
    if not np.isfinite(binsize) or binsize <= 0:
        raise ValueError("binsize must be positive and finite")
    def python_product():
        event = read_event(ev_or_path, event_type) if isinstance(ev_or_path, (str, Path)) else ev_or_path
        low, high = _coerce_time_bound(tmin, event), _coerce_time_bound(tmax, event)
        if (low is not None and not np.isfinite(low)) or (high is not None and not np.isfinite(high)):
            raise ValueError("Time selection bounds must be finite")
        if low is not None and high is not None and high < low:
            raise ValueError("tmax must be at least tmin")
        selected = python.select_events(event_type, event, tmin=low, tmax=high)
        if rebin:
            if selected.gti_start is not None and selected.gti_stop is not None:
                from .rebin import _edges, _event_gti, event_lightcurve_on_grid

                start, stop = _event_gti(selected, 0.0)
                begin = low if low is not None else float(start[0]) if start.size else 0.0
                end = high if high is not None else float(stop[-1]) if stop.size else begin + binsize
                grid = _edges(begin, end, binsize)
                template = LightcurveData(path=event.path, header=event.header, meta=event.meta,
                                          headers_dump=event.headers_dump, timezero=event.timezero,
                                          timezero_obj=event.timezero_obj)
                curve = event_lightcurve_on_grid(selected, grid[:-1], grid[1:], template=template)
            else:
                from .rebin import _rebin_events_to_lightcurve

                curve = _rebin_events_to_lightcurve(selected, binsize, tmin=low, tmax=high, lightcurve_cls=LightcurveData)
        else:
            curve = python.extract_curve(event_type, selected, binsize=binsize)
        curve.event_source = deepcopy(replace(selected))
        setattr(curve, "_extraction_source", event.path)
        return curve

    unsupported = None
    if rebin and (tmin is not None or tmax is not None):
        unsupported = _UnsupportedExtraction(
            "XSELECT 无法确保指定的网格起止", "XSELECT cannot guarantee the requested grid bounds",
        )
    curve = _run("lightcurve", event_type, ev_or_path, backend=backend, run_python=python_product,
                 tmin=tmin, tmax=tmax, binsize=binsize, replay=replay, rebin=rebin, unsupported=unsupported)
    if rebin and getattr(curve, "_native_fits", None) is not None:
        warnings.warn(
            "光变重分箱已通过 HEASoft/XSELECT 从事件重建。建议保留筛选后的事件 FITS 以便复核。"
            " Light curve rebin rebuilt from events with HEASoft/XSELECT. Keep the screened EVENTS FITS for replay.",
            RuntimeWarning, stacklevel=3,
        )
    return curve


extract_curve = extract_lightcurve


def extract_image(
    event_type: type[_Event], /, ev_or_path: _Event | str | Path, *, xcol: str | None = None,
    ycol: str | None = None, bins: tuple[int, int] | None = None, xrange=None, yrange=None,
    tmin=None, tmax=None, backend: Backend = "auto", replay: Replay | None = None, image_binsize: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract an image and return its original detector/image pixel edges."""
    if bins is not None and (len(bins) != 2 or any(int(n) != n or n <= 0 for n in bins)):
        raise ValueError("bins must contain two positive integer sizes")
    for axis in (xrange, yrange):
        if axis is not None and (len(axis) != 2 or not np.all(np.isfinite(axis)) or axis[1] <= axis[0]):
            raise ValueError("image coordinate ranges must be finite and increasing")
    if image_binsize is not None and (int(image_binsize) != image_binsize or image_binsize <= 0):
        raise ValueError("image_binsize must be a positive integer")
    if image_binsize is not None and any(value is not None for value in (xcol, ycol, bins, xrange, yrange)):
        raise ValueError("image_binsize cannot be combined with a custom image grid")
    def python_product():
        if image_binsize is not None:
            raise ValueError("image_binsize uses the native XSELECT grid; initialize HEASoft or use bins=(nx, ny)")
        image, xedges, yedges = python.extract_image(event_type, ev_or_path, xcol=xcol, ycol=ycol,
                                    bins=bins or (64, 64), xrange=xrange, yrange=yrange,
                                    tmin=tmin, tmax=tmax)
        image = cast(NativeImage, image.view(NativeImage))
        image._extraction_source = ev_or_path if isinstance(ev_or_path, (str, Path)) else ev_or_path.path
        return image, xedges, yedges
    unsupported = None
    if any(value is not None for value in (xcol, ycol, bins, xrange, yrange)):
        unsupported = _UnsupportedExtraction(
            "指定了自定义图像网格或坐标列，XSELECT 入口只能保持原生网格",
            "a custom image grid or coordinate column was requested; this XSELECT entry point uses the native grid",
        )
    return _run("image", event_type, ev_or_path, backend=backend, run_python=python_product,
                tmin=tmin, tmax=tmax, replay=replay, unsupported=unsupported, image_binsize=image_binsize)
