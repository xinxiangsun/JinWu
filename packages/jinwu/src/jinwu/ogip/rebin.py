"""Event-based light-curve reconstruction and whole-bin coaddition."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import warnings
from typing import Any, Literal, Optional, TypeVar

import numpy as np
from astropy.io import fits

from jinwu import gti as gtimod
from jinwu.ftools import xselect_mdb
from jinwu.integrations.commands import ensure_headas_env

from jinwu.io.events import _decode_evt

from .base import EventDataBase, LightcurveDataBase
from .bins import _effective_exposure_from_lc, _infer_bin_geometry
from .selection import _masked_event_columns, _masked_raw_event_columns

_LightcurveT = TypeVar("_LightcurveT", bound=LightcurveDataBase)
RebinBackend = Literal["auto", "heasoft", "python"]


def _series_keyword(series: EventDataBase | LightcurveDataBase, attr: str, key: str) -> Any:
    value = getattr(series, attr, None)
    if value is None:
        value = getattr(series.meta, attr, None)
    if value is None:
        value = (series.header or {}).get(key)
    return value


def _verify_clock(evt: EventDataBase, curve: LightcurveDataBase, *, strict: bool = False) -> None:
    for attr, key in (("timesys", "TIMESYS"), ("trefpos", "TREFPOS"),
                      ("timeref", "TIMEREF"), ("timeunit", "TIMEUNIT")):
        event_value = _series_keyword(evt, attr, key)
        curve_value = _series_keyword(curve, attr, key)
        if key != "TIMEUNIT" and event_value is not None and curve_value is not None:
            if str(event_value).strip().upper() != str(curve_value).strip().upper():
                raise ValueError(f"Event and light curve have different {key} values")
        if strict and key == "TIMESYS" and (event_value is None) != (curve_value is None):
            raise ValueError("Cannot verify the event and light-curve TIMESYS")
        if key == "TIMEUNIT":
            for unit in (event_value, curve_value):
                if unit is not None and str(unit).strip().lower() not in {"s", "sec", "second", "seconds"}:
                    raise ValueError("Event and light-curve times must be in seconds")
    event_ref = _series_keyword(evt, "mjdref", "MJDREF")
    curve_ref = _series_keyword(curve, "mjdref", "MJDREF")
    if event_ref is not None and curve_ref is not None and not np.isclose(event_ref, curve_ref, atol=1e-10, rtol=0):
        raise ValueError("Event and light curve have different MJDREF values")
    if strict and (event_ref is None) != (curve_ref is None):
        raise ValueError("Cannot verify the event and light-curve MJDREF")


def _event_gti(evt: EventDataBase, offset: float) -> tuple[np.ndarray, np.ndarray]:
    if evt.gti_start is None or evt.gti_stop is None:
        raise ValueError("Rebinning from events requires valid GTIs for exposure")
    starts = np.asarray(evt.gti_start, dtype=float)
    stops = np.asarray(evt.gti_stop, dtype=float)
    if starts.ndim != 1 or starts.shape != stops.shape or not (
        np.all(np.isfinite(starts) & np.isfinite(stops) & (stops > starts))
    ):
        raise ValueError("Event GTIs must have finite, increasing endpoints")
    merged_start, merged_stop = gtimod.merge_gti(starts, stops, tol=0.0)
    if merged_start is None or merged_stop is None:
        return np.empty(0), np.empty(0)
    return merged_start + offset, merged_stop + offset


def _grid_exposure(
    start: np.ndarray, stop: np.ndarray, left: np.ndarray, right: np.ndarray,
) -> np.ndarray:
    if len(start) == 0:
        return np.zeros_like(left)
    if np.array_equal(right[:-1], left[1:]):
        return gtimod.exposure_per_bins(start, stop, np.append(left, right[-1]))
    # Noncontiguous input bins arise when verifying a screened legacy curve.
    cumulative = np.r_[0.0, np.cumsum(stop - start)]
    def elapsed(times: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(stop, times, side="right")
        current = np.minimum(pos, len(start) - 1)
        partial = np.maximum(0.0, np.minimum(times, stop[current]) - start[current])
        return cumulative[pos] + np.where(pos < len(start), partial, 0.0)
    return elapsed(right) - elapsed(left)


def _curve_result(
    template: _LightcurveT, left: np.ndarray, right: np.ndarray,
    counts: np.ndarray, count_error: np.ndarray, exposure: np.ndarray, *,
    is_rate: bool, empty_bin: Literal["zero", "nan"] = "zero",
    gti_start: np.ndarray | None = None, gti_stop: np.ndarray | None = None,
    event_source: EventDataBase | Path | None = None,
) -> _LightcurveT:
    width = right - left
    time = left + 0.5 * width
    empty_value = 0.0 if empty_bin == "zero" else np.nan
    observed = exposure > 0.0
    counts = np.where(observed, counts, empty_value)
    count_error = np.where(observed, count_error, empty_value)
    rate = np.divide(counts, exposure, out=np.full_like(counts, empty_value), where=observed)
    rate_error = np.divide(count_error, exposure, out=np.full_like(counts, empty_value), where=observed)
    uniform = np.allclose(width, width[0], rtol=0, atol=1e-8)
    header = dict(template.header or {})
    for key in ("TSTART", "TSTOP", "EXPOSURE", "EXPTIME", "TIMEDEL", "TIMEPIXR", "EVTFILE", "EVTSHA"):
        header.pop(key, None)
    if uniform:
        header["TIMEDEL"] = float(width[0])
    bad = ~np.isfinite(counts) | ~np.isfinite(count_error)
    columns: tuple[str, ...] = ("TIME", "RATE" if is_rate else "COUNTS", "ERROR", "FRACEXP")
    if np.any(bad & observed):
        columns += ("QUALITY",)
    scales: dict[str, Any] = {}
    for name in ("backscal", "areascal"):
        scale = getattr(template, name)
        if scale is not None:
            array = np.asarray(scale, dtype=float)
            if not array.size or np.any(array != array.flat[0]):
                raise ValueError(f"Cannot rebin varying per-bin {name.upper()} without its calibration model")
            scales[name] = float(array.flat[0])
    curve = replace(
        template, path=None, time=time, time_raw=time, time_rel=time,  # type: ignore[arg-type]
        dt=float(width[0]) if uniform else width, bin_lo=left, bin_hi=right, bin_width=width,
        binning="uniform" if uniform else "variable", tstart=template.timezero + float(left[0]),
        tseg=float(right[-1] - left[0]), value=rate if is_rate else counts,
        error=rate_error if is_rate else count_error, is_rate=is_rate, counts=counts, rate=rate,
        counts_err=count_error, rate_err=rate_error, fracexp=exposure / width,
        bin_exposure=exposure, exposure=float(np.sum(exposure)),
        gti_start=gti_start, gti_stop=gti_stop, quality=bad.astype(int) if np.any(bad & observed) else None,
        event_source=event_source, columns=columns, header=header, **scales,
    )
    if hasattr(curve, "__dict__"):
        setattr(curve, "_extraction_source", getattr(template, "_extraction_source", None) or template.path)
    return curve


def event_lightcurve_on_grid(
    evt: EventDataBase, left: np.ndarray, right: np.ndarray, *, template: _LightcurveT,
) -> _LightcurveT:
    """Count events in half-open bins and intersect each bin with the event GTIs.

    Bounds are in seconds relative to template.timezero. Preserve its concrete
    light-curve class and time reference. An event at a shared bin edge goes
    into the following bin. GTI gaps have zero exposure.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.ndim != 1 or not left.size or left.shape != right.shape or not (
        np.all(np.isfinite(left) & np.isfinite(right) & (right > left))
        and np.all(left[1:] >= right[:-1])
    ):
        raise ValueError("Event bins must be sorted nonoverlapping intervals with finite bounds")
    _verify_clock(evt, template)
    offset = float(evt.timezero) - float(template.timezero)
    samples = np.asarray(evt.time, dtype=float) + offset
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise ValueError("Event samples must be finite relative seconds")
    start, stop = _event_gti(evt, offset)
    if start.size:
        idx = np.searchsorted(start, samples, side="right") - 1
        selected = (idx >= 0) & (samples < stop[np.maximum(idx, 0)])
        samples = np.sort(samples[selected])
    else:
        samples = np.empty(0)
    counts = (np.searchsorted(samples, right) - np.searchsorted(samples, left)).astype(float)
    exposure = _grid_exposure(start, stop, left, right)
    observed = (stop > left[0]) & (start < right[-1])
    result = _curve_result(
        template, left, right, counts, np.sqrt(counts), exposure, is_rate=template.is_rate,
        gti_start=np.maximum(start[observed], left[0]), gti_stop=np.minimum(stop[observed], right[-1]),
        event_source=evt,
    )
    result.err_dist = "poisson"
    return result


def _uses_legacy_fits_axis(curve: LightcurveDataBase) -> bool:
    header = curve.header or {}
    return (
        "TIMEDEL" not in curve.columns and curve.path is not None
        and str(header.get("EXTNAME", "")).strip().upper() in {"RATE", "LIGHTCURVE", "COUNTS"}
        and curve.time_raw is not None and len(curve.time_raw) > 0
        and curve.bin_lo is not None and np.array_equal(curve.time_raw - curve.time_raw[0], curve.bin_lo)
    )


def _native_geometry(
    curve: LightcurveDataBase, left: np.ndarray, right: np.ndarray, width: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Honor TIMEPIXR for scalar legacy FITS curves with the same original axis."""
    if _uses_legacy_fits_axis(curve):
        position = float((curve.header or {}).get("TIMEPIXR", 0.0))
        if not 0.0 <= position <= 1.0:
            raise ValueError("FITS TIMEPIXR must be between 0 and 1")
        offset = position * width
        return left - offset, right - offset
    return left, right


def _input_exposure(curve: LightcurveDataBase, width: np.ndarray) -> np.ndarray:
    if curve.bin_exposure is not None:
        exposure = np.asarray(curve.bin_exposure, dtype=float)
    elif curve.fracexp is not None:
        exposure = np.asarray(curve.fracexp, dtype=float) * width
    else:
        exposure = width.copy()
    if exposure.shape != width.shape or np.any(~np.isfinite(exposure) | (exposure < 0.0)):
        raise ValueError("Light-curve effective exposures must be finite nonnegative seconds")
    return exposure


def _read_event_path(path: Path) -> EventDataBase:
    with fits.open(path, memmap=False) as hdus:
        events = [
            hdu for hdu in hdus if isinstance(hdu, fits.BinTableHDU) and
            hdu.name.upper() == "EVENTS" and "TIME" in hdu.columns.names
        ]
        if len(events) != 1:
            raise ValueError(f"Expected one EVENTS table with TIME in {path}")
    data = _decode_evt(path)
    if (data.get("header") or {}).get("EXTNAME", "").upper() != "EVENTS":
        raise ValueError(f"An EVENTS table must precede other TIME tables in {path}")
    return EventDataBase(path=path, **data)


def _matches_counts(
    evt: EventDataBase, curve: LightcurveDataBase, left: np.ndarray, right: np.ndarray,
    observed: np.ndarray, counts: np.ndarray, expected: np.ndarray,
) -> bool:
    if np.allclose(expected[observed], counts[observed], atol=5e-5, rtol=1e-6):
        return True
    header = curve.header or {}
    native = header.get("JWREBIN") == "XSELECT" or "EXTRACTOR" in str(header.get("CREATOR", "")).upper()
    frame = (evt.header or {}).get("TIMEDEL")
    if not native or frame is None or not np.all(observed) or not np.allclose(right[:-1], left[1:], atol=1e-8, rtol=0):
        return False
    tolerance = 0.5 * float(frame) + 1e-7
    if not np.isfinite(tolerance) or tolerance < 0.0:
        return False
    rounded = np.rint(counts)
    if not np.allclose(counts, rounded, atol=5e-5, rtol=1e-6) or rounded.sum() != expected.sum():
        return False
    # XSELECT may associate a boundary event with the neighboring frame. Allow
    # only the corresponding cumulative count difference at each native edge.
    offset = float(evt.timezero) - float(curve.timezero)
    samples = np.sort(evt.time + offset)
    start, stop = _event_gti(evt, offset)
    idx = np.searchsorted(start, samples, side="right") - 1
    samples = samples[(idx >= 0) & (samples < stop[np.maximum(idx, 0)])]
    first = np.searchsorted(samples, left[0])
    before = np.searchsorted(samples, right - tolerance) - first
    after = np.searchsorted(samples, right + tolerance) - first
    cumulative = np.cumsum(rounded)
    return bool(np.all((before <= cumulative) & (cumulative <= after)))


def resolve_curve_events(
    curve: LightcurveDataBase, event_path: str | Path | None = None,
) -> EventDataBase | None:
    """Resolve a selected event snapshot or an explicitly associated event FITS file.

    A supplied file must reproduce the light curve's counts and exposure with
    matching observation and time metadata. Missing or invalid explicit files
    raise. With no verified association, return None. The light-curve path
    cannot be used to infer the source events.
    """
    source = event_path if event_path is not None else getattr(curve, "event_source", None)
    if source is None:
        return None
    try:
        if curve.ratio is not None or (curve.quality is not None and np.any(curve.quality != 0)):
            raise ValueError("Cannot replace a background-subtracted curve or quality-flagged bins using one event file")
        evt = source if isinstance(source, EventDataBase) else _read_event_path(Path(source))
        _verify_clock(evt, curve, strict=not isinstance(source, EventDataBase))
        for attr, key in (("telescop", "TELESCOP"), ("instrume", "INSTRUME"),
                          ("detnam", "DETNAM"), ("obs_id", "OBS_ID")):
            a = _series_keyword(evt, attr, key)
            b = _series_keyword(curve, attr, key)
            if a is not None and b is not None and str(a).strip().upper() != str(b).strip().upper():
                raise ValueError(f"Event and light curve have different {key} values")
        left, right, width = _infer_bin_geometry(curve)
        left, right = _native_geometry(curve, left, right, width)
        replay = event_lightcurve_on_grid(evt, left, right, template=curve)
        exposure = _input_exposure(curve, width)
        values = curve.value if curve.value is not None else (curve.rate if curve.is_rate else curve.counts)
        if values is None:
            raise ValueError("Light curve has no values to verify against the events")
        counts = np.asarray(values, dtype=float) * exposure if curve.is_rate else np.asarray(values, dtype=float)
        good = exposure > 0
        if not (
            np.any(good) and np.allclose(np.asarray(replay.bin_exposure), exposure, rtol=1e-6, atol=5e-6)
            and _matches_counts(evt, curve, left, right, good, counts, np.asarray(replay.counts))
        ):
            raise ValueError("The selected event rows or GTI do not reproduce the light curve")
    except (ValueError, OSError) as exc:
        if event_path is not None:
            raise ValueError(f"Cannot use event_path={event_path!s}. {exc}. Supply the matching screened EVENTS FITS file.") from exc
        return None
    return _restrict_events(evt, curve, left, right)


def _warn_rebin(
    method: str, zh_method: str, reason: tuple[str, str], width: float,
    original_width: np.ndarray, *, stacklevel: int = 4,
) -> None:
    en, zh = reason
    shortest, longest = np.min(original_width), np.max(original_width)
    old_width = f"{shortest:g}" if np.isclose(shortest, longest) else f"{shortest:g}–{longest:g}"
    warnings.warn(
        f"Rebin ({old_width} s → {width:g} s) used {method}. {en} "
        "Recommended: use HEASoft XSELECT with the matching screened EVENTS FITS file "
        "and its native grid. If an exact phase is required, histogram the screened events. "
        f"重分箱（原箱宽 {old_width} 秒 → 目标 {width:g} 秒）采用{zh_method}。{zh}"
        "推荐使用匹配的筛选后 EVENTS FITS 文件和 HEASoft XSELECT 原生网格。"
        "若必须精确对齐，请对筛选后的事件直接分箱。",
        UserWarning, stacklevel=stacklevel,
    )


def _edges(start: float, stop: float, width: float) -> np.ndarray:
    n = max(1, int(np.ceil((stop - start) / width - 1e-10)))
    return start + np.arange(n + 1, dtype=float) * width


def _restrict_events(
    evt: EventDataBase, curve: LightcurveDataBase, left: np.ndarray, right: np.ndarray,
) -> EventDataBase:
    """Restrict the event snapshot to the union of original curve bins."""
    delta = float(evt.timezero) - float(curve.timezero)
    start, stop = _event_gti(evt, 0.0)
    lo, hi = gtimod.merge_gti(left - delta, right - delta, tol=0.0)
    assert lo is not None and hi is not None
    intervals = [(max(s, lo[i]), min(e, hi[i]))
                 for s, e in zip(start, stop)
                 for i in range(np.searchsorted(hi, s, side="right"), np.searchsorted(lo, e))]
    new_start, new_stop = np.asarray(intervals, dtype=float).reshape(-1, 2).T
    t = evt.time
    if len(new_start):
        idx = np.searchsorted(new_start, t, side="right") - 1
        keep = (idx >= 0) & (t < new_stop[np.maximum(idx, 0)])
    else:
        keep = np.zeros(len(t), dtype=bool)
    return replace(
        evt, **_masked_event_columns(evt, keep), raw_columns=_masked_raw_event_columns(evt, keep),
        gti_start=new_start, gti_stop=new_stop, gti=list(zip(new_start, new_stop)),
        gti_start_obj=None, gti_stop_obj=None,
    )


def _load_headas(directory: Path, task: str) -> tuple[str, dict[str, str]]:
    env = ensure_headas_env(home=directory / "home", pfiles=directory / "pfiles")
    env["PFILES"] = f"{directory / 'pfiles'};{Path(env['HEADAS']) / 'syspfiles'}"
    executable = shutil.which(task, path=env.get("PATH"))
    if executable is None:
        raise FileNotFoundError(f"HEASoft {task} was not found")
    return executable, env


def _xselect_curve(
    evt: EventDataBase, curve: _LightcurveT, width: float,
    empty_bin: Literal["zero", "nan"], is_rate: bool,
    directory: Path, executable: str, env: dict[str, str],
) -> _LightcurveT:
    from jinwu.integrations.libxselect import extract_products_with_xselect

    from jinwu.io.lightcurve import read_extracted_curve
    from jinwu.io.events import write_evt

    path = write_evt(evt, directory / "selected.evt")
    with xselect_mdb.xselect_mdb_environment(env) as task_env:
        result = extract_products_with_xselect(
            path, directory / "products", products="lightcurve", lc_binsize=width,
            xselect_executable=executable, env=task_env,
        )
    if result.lightcurve is None:
        raise RuntimeError("HEASoft XSELECT returned no light curve")
    native = read_extracted_curve(result.lightcurve, type(curve))
    native_left, native_right, native_width = _infer_bin_geometry(native)
    if not len(native_width) or not np.allclose(native_width, width, atol=1e-7, rtol=1e-7):
        raise RuntimeError("HEASoft XSELECT returned an unexpected bin width")
    offset = float(native.timezero) - float(curve.timezero)
    left = native_left + offset
    right = native_right + offset
    exposure = _input_exposure(native, native_width)
    vals, errors = _input_counts(native, exposure)
    start, stop = _event_gti(evt, float(evt.timezero) - float(curve.timezero))
    rebinned = _curve_result(
        curve, left, right, vals, errors, exposure, is_rate=is_rate, empty_bin=empty_bin,
        gti_start=start, gti_stop=stop, event_source=evt,
    )
    rebinned.err_dist = "poisson"
    assert rebinned.header is not None
    rebinned.header["JWREBIN"] = "XSELECT"
    expected = event_lightcurve_on_grid(evt, left, right, template=rebinned)
    if not (
        np.allclose(exposure, np.asarray(expected.bin_exposure), atol=5e-6, rtol=1e-6)
        and np.isclose(exposure.sum(), np.sum(stop - start), atol=5e-6, rtol=1e-6)
        and _matches_counts(evt, rebinned, left, right, exposure > 0, vals, np.asarray(expected.counts))
    ):
        raise RuntimeError("HEASoft XSELECT output does not preserve the selected event counts and exposure")
    return rebinned


def _input_counts(curve: LightcurveDataBase, exposure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = curve.value
    if values is None:
        values = curve.rate if curve.is_rate else curve.counts
    if values is None or np.shape(values) != exposure.shape:
        raise ValueError("Rebin requires one-dimensional light-curve values matching the time bins")
    errors = curve.error
    if errors is None:
        errors = curve.rate_err if curve.is_rate else curve.counts_err
    if errors is not None and np.shape(errors) != exposure.shape:
        raise ValueError("Light-curve errors must match the time bins")
    counts = np.asarray(values, dtype=float) * exposure if curve.is_rate else np.asarray(values, dtype=float)
    if errors is None:
        return counts, np.sqrt(np.maximum(counts, 0))
    return counts, np.asarray(errors, dtype=float) * exposure if curve.is_rate else np.asarray(errors, dtype=float)


def _lcurve_coadd(
    directory: Path, executable: str, env: dict[str, str],
    centers: np.ndarray, width: float, edges: np.ndarray,
    counts: np.ndarray, errors: np.ndarray, exposure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = exposure > 0
    # XRONOS needs a regular OGIP light-curve description. Give it only the
    # measured rows; the artificial epoch is removed when mapping its output.
    center = centers[keep] - edges[0]
    cols = [
        fits.Column(name="TIME", format="D", unit="s", array=center),
        fits.Column(name="RATE", format="D", unit="count/s", array=counts[keep] / exposure[keep]),
        fits.Column(name="ERROR", format="D", unit="count/s", array=errors[keep] / exposure[keep]),
        fits.Column(name="FRACEXP", format="D", array=exposure[keep] / width),
    ]
    table = fits.BinTableHDU.from_columns(cols, name="RATE")
    table.header.update(
        HDUCLASS="OGIP", HDUCLAS1="LIGHTCURVE", HDUCLAS2="TOTAL", HDUCLAS3="RATE",
        TSTART=float(center[0] - 0.5 * width), TSTOP=float(center[-1] + 0.5 * width),
        MJDREF=50000.0, TIMESYS="TT", TIMEUNIT="s", TIMEZERO=0.0, TIMEPIXR=0.5, TIMEDEL=width,
    )
    table.writeto(directory / "input.lc")
    target_width = float(edges[1] - edges[0])
    args = [
        executable, "nser=1", "cfile1=input.lc", "window=NONE", f"dtnb={target_width:.16g}",
        f"nbint={max(3, len(edges) + 1)}", "outfile=output.flc", "outfiletype=2",
        "tunits=1", "plot=no", "plotdev=/NULL", "clobber=no",
    ]
    process = subprocess.run(args, cwd=directory, env=env, capture_output=True, text=True)
    detail = "\n".join((process.stderr, process.stdout)).strip()
    if process.returncode or not (directory / "output.flc").is_file():
        raise RuntimeError(f"HEASoft lcurve failed (exit {process.returncode}).\n{detail}")
    try:
        with fits.open(directory / "output.flc") as hdus:
            rate_hdu = hdus["RATE"]
            rows = rate_hdu.data
            if str(rate_hdu.header.get("TIMEUNIT", "")).lower() != "d" or rate_hdu.columns["TIME"].unit != "s":
                raise ValueError("unexpected lcurve time units")
            origin = ((float(rate_hdu.header["TIMEZERI"]) - 10000.0) + float(rate_hdu.header["TIMEZERF"])) * 86400.0
            width_out = float(rate_hdu.header["TIMEDEL"]) * 86400.0
            if not np.isclose(width_out, target_width, rtol=2e-7, atol=1e-8):
                raise ValueError("lcurve changed the requested output width")
            centers_out = np.asarray(rows["TIME"], dtype=float) + origin
            index = np.rint((centers_out - 0.5 * target_width) / target_width).astype(int)
            valid = np.isfinite(rows["RATE1"]) & (rows["RATE1"] > -1e34) & (rows["FRACEXP"] > 0)
            if np.any(~np.isfinite(rows["ERROR1"][valid]) | (rows["ERROR1"][valid] < 0)):
                raise ValueError("lcurve produced invalid uncertainty values")
            if not np.any(valid) or np.any(index[valid] < 0) or np.any(index[valid] >= len(edges) - 1):
                raise ValueError("lcurve produced no usable data or used an unexpected time range")
            expected = (index[valid] + 0.5) * target_width
            if len(set(index[valid])) != np.count_nonzero(valid) or not np.allclose(centers_out[valid], expected, rtol=0, atol=2e-5):
                raise ValueError("lcurve produced an unexpected grid phase")
            effective = np.zeros(len(edges) - 1)
            total = np.zeros_like(effective)
            sigma = np.zeros_like(total)
            effective[index[valid]] = np.asarray(rows["FRACEXP"][valid], dtype=float) * width_out
            total[index[valid]] = rows["RATE1"][valid] * effective[index[valid]]
            sigma[index[valid]] = rows["ERROR1"][valid] * effective[index[valid]]
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise RuntimeError(f"Cannot interpret HEASoft lcurve output. {exc}\n{detail}") from exc
    if not (
        np.isclose(effective.sum(), exposure.sum(), rtol=1e-6, atol=1e-6)
        and np.isclose(total.sum(), counts[keep].sum(), rtol=1e-6, atol=1e-6)
        and np.isclose(np.square(sigma).sum(), np.square(errors[keep]).sum(), rtol=1e-6, atol=1e-6)
    ):
        raise RuntimeError("HEASoft lcurve did not preserve exposure, counts or variance")
    return total, sigma, effective


def _coadd_lc(
    curve: _LightcurveT, left: np.ndarray, right: np.ndarray, width: np.ndarray, target_width: float,
    *, is_rate: bool, backend: RebinBackend, align_ref: float | None, empty_bin: Literal["zero", "nan"],
) -> _LightcurveT:
    if target_width < np.max(width) and not np.isclose(target_width, np.max(width), rtol=0, atol=1e-8):
        raise ValueError(
            f"{target_width:g} s is finer than the longest input bin ({np.max(width):g} s). "
            "Use the matching screened EVENTS FITS file to recover finer bins. "
            "目标箱宽短于原曲线的最长箱宽。请提供匹配的筛选后事件文件来生成更细的分箱。"
        )
    exposure = _input_exposure(curve, width)
    counts, errors = _input_counts(curve, exposure)
    if curve.quality is not None:
        flagged = np.asarray(curve.quality) != 0
        counts = np.where(flagged, np.nan, counts)
        errors = np.where(flagged, np.nan, errors)
    observed = exposure > 0
    centers = left + 0.5 * width
    start = float(left[np.flatnonzero(observed)[0]]) if np.any(observed) else float(left[0])
    if align_ref is not None:
        start = align_ref
    edges = _edges(start, float(right[-1]), target_width)
    reason: tuple[str, str] | None = None
    if backend == "python":
        reason = ("Python was requested explicitly.", "调用者指定了 Python。")
    elif align_ref is not None:
        reason = ("An exact grid phase was requested.", "调用者指定了精确网格相位。")
    elif not np.allclose(width, width[0], rtol=0, atol=1e-8):
        reason = ("HEASoft lcurve requires constant input bin widths.", "HEASoft lcurve 要求输入箱等宽。")
    elif np.count_nonzero(observed) < 2 or target_width >= right[-1] - start:
        reason = ("HEASoft lcurve requires a longer input time span.", "HEASoft lcurve 要求更长的输入时间跨度。")
    elif np.any(observed & (~np.isfinite(counts) | ~np.isfinite(errors) | (exposure > width))):
        reason = ("HEASoft lcurve cannot safely preserve these nonfinite rows or effective exposures.",
                  "HEASoft lcurve 无法可靠保留这些非有限值或有效曝光。")

    if reason is None:
        with TemporaryDirectory(prefix="jinwu-lcurve-") as tmp:
            directory = Path(tmp)
            try:
                executable, env = _load_headas(directory, "lcurve")
            except FileNotFoundError as exc:
                reason = (str(exc) + ".", "未找到 HEASoft lcurve。")
            else:
                _warn_rebin(
                    "HEASoft lcurve on whole input bins", " HEASoft lcurve 合并完整旧箱",
                    ("No matching event file was available. Summed old-bin exposure can exceed the nominal output width.",
                     "没有可用的匹配事件文件。累加的旧箱曝光可能大于名义输出箱宽。"),
                    target_width, width, stacklevel=5,
                )
                total, sigma, effective = _lcurve_coadd(
                    directory, executable, env, centers, float(width[0]), edges, counts, errors, exposure,
                )
    if reason is not None:
        if backend == "heasoft":
            raise ValueError(f"Cannot run HEASoft lcurve. {' '.join(reason)}")
        _warn_rebin(
            "Python whole-bin coaddition", " Python 合并完整旧箱",
            (reason[0] + " Summed old-bin exposure can exceed the nominal output width.",
             reason[1] + "累加的旧箱曝光可能大于名义输出箱宽。"), target_width, width, stacklevel=5,
        )
        ratios = (centers - edges[0]) / target_width
        nearest = np.rint(ratios)
        # Match XRONOS's correction for coordinates close to an exact tie.
        index = np.floor(np.where(np.abs(ratios - nearest) <= 1e-7, nearest, ratios)).astype(int)
        inside = observed & (index >= 0) & (index < len(edges) - 1)
        bins = index[inside]
        total = np.bincount(bins, weights=counts[inside], minlength=len(edges) - 1)
        sigma = np.sqrt(np.bincount(bins, weights=errors[inside] ** 2, minlength=len(edges) - 1))
        effective = np.bincount(bins, weights=exposure[inside], minlength=len(edges) - 1)
    gti_start, gti_stop = curve.gti_start, curve.gti_stop
    if gti_start is not None and gti_stop is not None:
        if _uses_legacy_fits_axis(curve):
            extensions = curve.headers_dump.extensions if curve.headers_dump is not None else []
            gti_header: dict[str, Any] = next((ext.header for ext in extensions if ext.name.upper() == "GTI"), {})
            offset = float(gti_header.get("TIMEZERO", 0.0)) - curve.timezero
            gti_start, gti_stop = gti_start + offset, gti_stop + offset
        good = (gti_stop > edges[0]) & (gti_start < edges[-1])
        gti_start = np.maximum(gti_start[good], edges[0])
        gti_stop = np.minimum(gti_stop[good], edges[-1])
    return _curve_result(
        curve, edges[:-1], edges[1:], total, sigma, effective, is_rate=is_rate, empty_bin=empty_bin,
        gti_start=gti_start, gti_stop=gti_stop,
    )


def rebin_curve(
    curve: _LightcurveT, binsize: float, method: Literal["auto", "sum", "mean"] = "auto", *,
    align_ref: float | None = None, empty_bin: Literal["zero", "nan"] = "zero",
    backend: RebinBackend = "auto", event_path: str | Path | None = None,
) -> _LightcurveT:
    """Rebuild from matched events, or coadd whole original light-curve bins."""
    if backend not in {"auto", "heasoft", "python"} or method not in {"auto", "sum", "mean"}:
        raise ValueError("Choose backend auto/heasoft/python and method auto/sum/mean")
    if empty_bin not in {"zero", "nan"}:
        raise ValueError("empty_bin must be zero or nan")
    binsize = float(binsize)
    if not np.isfinite(binsize) or binsize <= 0 or (align_ref is not None and not np.isfinite(align_ref)):
        raise ValueError("Rebin requires a positive finite bin width and a finite alignment reference")
    left, right, width = _infer_bin_geometry(curve)
    left, right = _native_geometry(curve, left, right, width)
    if not left.size or not (
        np.all(np.isfinite(left) & np.isfinite(right) & (width > 0))
        and np.all(left[1:] >= right[:-1] - 1e-8)
    ):
        raise ValueError("Rebin requires sorted, finite, nonoverlapping input bins")
    is_rate = curve.is_rate if method == "auto" else method == "mean"
    evt = resolve_curve_events(curve, event_path)
    if evt is None:
        return _coadd_lc(
            curve, left, right, width, binsize, is_rate=is_rate, backend=backend,
            align_ref=align_ref, empty_bin=empty_bin,
        )

    reason: tuple[str, str] | None = None
    if backend == "python":
        reason = ("Python was requested explicitly.", "调用者指定了 Python。")
    elif align_ref is not None:
        reason = ("XSELECT cannot guarantee the requested phase.", "XSELECT 无法保证指定的网格相位。")
    else:
        telescope = str(_series_keyword(evt, "telescop", "TELESCOP") or "").upper()
        instrument = str(_series_keyword(evt, "instrume", "INSTRUME") or "").upper()
        native_width = (evt.header or {}).get("TIMEDEL")
        gti_span = float(evt.gti_stop[0] - evt.gti_start[0]) if evt.gti_start is not None and len(evt.gti_start) == 1 and evt.gti_stop is not None else 0.0
        if not len(evt.time) or not instrument or not any(key[0] == telescope for key in xselect_mdb.load_bundled_mdb() if key):
            reason = ("The selected events have no supported XSELECT instrument configuration.",
                      "所选事件缺少支持的 XSELECT 仪器配置。")
        elif native_width is not None and binsize < float(native_width):
            reason = ("The target width is shorter than the event TIMEDEL.", "目标箱宽小于事件文件的 TIMEDEL。")
        elif gti_span < binsize - 1e-7 or not np.isclose(gti_span, round(gti_span / binsize) * binsize, atol=1e-7, rtol=0):
            reason = ("A native XSELECT grid could drop partial or disjoint event GTIs.",
                      "XSELECT 原生网格可能丢失末端短箱或不连续的事件 GTI。")
    if reason is None:
        with TemporaryDirectory(prefix="jinwu-rebin-events-") as tmp:
            directory = Path(tmp)
            try:
                executable, env = _load_headas(directory, "xselect")
            except FileNotFoundError as exc:
                reason = (str(exc) + ".", "未找到 HEASoft XSELECT。")
            else:
                _warn_rebin(
                    "HEASoft XSELECT from selected events", " HEASoft XSELECT 对所选事件分箱",
                    ("Using the native HEASoft time grid.", "使用 HEASoft 原生时间网格。"), binsize, width,
                )
                return _xselect_curve(evt, curve, binsize, empty_bin, is_rate, directory, executable, env)
    if backend == "heasoft":
        raise ValueError(f"Cannot run HEASoft XSELECT. {' '.join(reason or ())}")
    assert reason is not None
    _warn_rebin("Python event histogram with event-GTI exposure", " Python 事件直方图与事件 GTI 曝光", reason, binsize, width)
    grid = _edges(float(left[0]) if align_ref is None else align_ref, float(right[-1]), binsize)
    replay = event_lightcurve_on_grid(evt, grid[:-1], grid[1:], template=replace(curve, is_rate=is_rate))
    if empty_bin == "nan":
        gap = np.asarray(replay.bin_exposure) == 0
        for values in (replay.counts, replay.counts_err, replay.rate, replay.rate_err):
            if values is not None:
                values[gap] = np.nan
    return replay


def _rebin_lightcurve(
    lc: _LightcurveT,
    binsize: float,
    method: Literal['auto', 'sum', 'mean'] = 'auto',
    *,
    align_ref: Optional[float] = None,
    empty_bin: Literal['zero', 'nan'] = 'zero',
) -> _LightcurveT:
    """Resample a light curve onto a fixed time grid."""
    lc_cls = type(lc)

    if method == 'auto':
        method = 'mean' if lc.is_rate else 'sum'

    if lc.value.ndim > 1:
        raise NotImplementedError("Rebin for multi-band LC not yet supported; slice bands first.")

    # Determine original bin edges. If lc.dt is provided, assume `lc.time` are
    # bin centers and construct edges accordingly. Otherwise treat times as
    # instantaneous and use small epsilon half-width equal to median spacing.
    t = np.asarray(lc.time, dtype=float)
    if t.size == 0:
        return lc_cls(path=lc.path, time=np.array([], dtype=float), value=np.array([], dtype=float), error=None, dt=binsize, exposure=lc.exposure, bin_exposure=None, is_rate=lc.is_rate, header=lc.header, meta=lc.meta, headers_dump=lc.headers_dump, region=lc.region, bin_width=np.array([], dtype=float), binning='unknown')

    orig_left, orig_right, orig_width = _infer_bin_geometry(lc)

    # Per-bin宽度（允许非均匀）

    # XRONOS 要求 newbin 不得短于最长原始 bin
    max_bin = float(np.max(orig_width)) if orig_width.size else float(binsize)
    if binsize < max_bin:
        binsize = max_bin

    # 对齐参考点：优先 align_ref，否则按数据本身的最左边缘。
    if align_ref is not None:
        ref = float(align_ref)
    else:
        ref = float(orig_left.min())

    # Compute number of bins so that range [ref, last_edge] covers original data
    tmax = float(orig_right.max())
    nbins = max(1, int(np.ceil((tmax - ref) / binsize)))
    edges = ref + np.arange(nbins + 1, dtype=float) * binsize
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Convert original values to counts for safe aggregation
    vals = np.asarray(lc.value, dtype=float)
    errs = np.asarray(lc.error, dtype=float) if lc.error is not None else None
    orig_eff_expo = _effective_exposure_from_lc(lc, orig_width)
    if lc.is_rate:
        orig_counts = vals * orig_eff_expo
        orig_err_counts = errs * orig_eff_expo if errs is not None else None
    else:
        orig_counts = vals.copy()
        orig_err_counts = errs.copy() if errs is not None else None

    # If no explicit errors, assume Poisson on counts
    if orig_err_counts is None:
        # small safeguard: counts may be float; ensure non-negative
        orig_err_counts = np.sqrt(np.maximum(orig_counts, 0.0))

    new_counts = np.zeros(nbins, dtype=float)
    new_var = np.zeros(nbins, dtype=float)
    # accumulate new-bin effective exposure (seconds)
    new_exposure = np.zeros(nbins, dtype=float)

    # original per-bin exposure if provided
    orig_bin_expos = getattr(lc, 'bin_exposure', None)
    if orig_bin_expos is not None:
        orig_bin_expos = np.asarray(orig_bin_expos, dtype=float)
        # If MDB requests adjustgti, attempt to rebuild original per-bin exposures
        try:
            from jinwu.ftools import xselect_mdb

            adj_flag, tp_val, frame_dt = xselect_mdb.infer_adjustgti_timepixr_and_frame(
                xselect_mdb.load_bundled_mdb(), getattr(lc, 'header', None), getattr(lc, 'meta', None),
            )
            if adj_flag and (frame_dt is not None):
                # build GTI intervals from original per-bin exposures: contiguous bins with exposure>0
                pos = orig_bin_expos > 0.0
                if np.any(pos):
                    # orig_left/right computed above
                    starts = []
                    stops = []
                    i = 0
                    n = pos.size
                    while i < n:
                        if not pos[i]:
                            i += 1
                            continue
                        j = i
                        while j + 1 < n and pos[j + 1]:
                            j += 1
                        starts.append(float(orig_left[i]))
                        stops.append(float(orig_right[j]))
                        i = j + 1
                    if starts:
                        ms = np.asarray(starts, dtype=float)
                        me = np.asarray(stops, dtype=float)
                        ms_adj, me_adj = gtimod.adjust_gti_to_frame(ms, me, float(frame_dt), timepixr=float(tp_val or 0.0))
                        if ms_adj is not None and me_adj is not None:
                            # recompute per-original-bin exposures based on adjusted GTIs
                            new_orig_expos = np.zeros_like(orig_eff_expo, dtype=float)
                            for idx in range(orig_bin_expos.size):
                                a = float(orig_left[idx])
                                b = float(orig_right[idx])
                                ov = 0.0
                                for s, e in zip(ms_adj, me_adj):
                                    ov += max(0.0, min(b, float(e)) - max(a, float(s)))
                                new_orig_expos[idx] = ov
                            orig_eff_expo = new_orig_expos
        except Exception:
            # conservative: if anything fails, keep original exposures
            pass

    # For each original bin, distribute its counts into overlapping new bins
    for i in range(orig_counts.size):
        a = orig_left[i]
        b = orig_right[i]
        if b <= edges[0] or a >= edges[-1]:
            continue
        # find overlapping new bin indices
        j0 = int(np.searchsorted(edges, a, side='right') - 1)
        j1 = int(np.searchsorted(edges, b, side='left') - 1)
        j0 = max(0, min(nbins - 1, j0))
        j1 = max(0, min(nbins - 1, j1))
        for j in range(j0, j1 + 1):
            new_l = edges[j]
            new_r = edges[j + 1]
            overlap = max(0.0, min(b, new_r) - max(a, new_l))
            if overlap <= 0.0:
                continue
            frac = overlap / float(orig_width[i])
            contrib = orig_counts[i] * frac
            new_counts[j] += contrib
            new_var[j] += (orig_err_counts[i] * frac) ** 2
            # exposure contribution: if original per-bin exposure present,
            # scale it by the overlap fraction; else treat exposure as overlap length
            if orig_bin_expos is not None:
                new_exposure[j] += float(orig_eff_expo[i]) * frac
            else:
                new_exposure[j] += overlap

    # Build outputs
    out_counts = new_counts
    out_err_counts = np.sqrt(new_var)
    out_dt = binsize

    # Convert back to desired value space (counts or rate) and handle empty bins
    if method == 'sum':
        out_is_rate = False
        out_value = out_counts.copy()
        out_err = out_err_counts.copy()
    else:
        out_is_rate = True
        # XRONOS/lcurve-style: rate = counts / effective exposure.
        # If we have per-bin exposures, use accumulated effective exposure;
        # otherwise fall back to binsize.
        denom = new_exposure if orig_bin_expos is not None else np.full_like(out_counts, binsize, dtype=float)
        denom_safe = np.where(denom > 0.0, denom, np.nan)
        out_value = out_counts / denom_safe
        out_err = out_err_counts / denom_safe
    # Decide gap/empty-bin based on exposure when possible (GTI-aware). If
    # original LC provided per-bin exposures, use accumulated new_exposure;
    # otherwise fall back to zero counts.
    if orig_bin_expos is not None:
        zero_mask = (new_exposure == 0.0)
    else:
        zero_mask = (out_counts == 0.0)

    if empty_bin == 'nan':
        out_value = out_value.astype(float)
        out_value[zero_mask] = np.nan
        out_err = out_err.astype(float)
        out_err[zero_mask] = np.nan

    # 始终返回累积的新 bin 曝光，用于下游转换/筛选
    ret_bin_exposure = new_exposure

    return lc_cls(
        path=lc.path,
        time=centers,
        value=out_value,
        error=out_err,
        dt=out_dt,
        # 时间与参考点
        timezero=getattr(lc, 'timezero', -1),
        timezero_obj=getattr(lc, 'timezero_obj', None),
        bin_lo=edges[:-1],
        bin_hi=edges[1:],
        tstart=getattr(lc, 'tstart', None),
        tseg=getattr(lc, 'tseg', None),
        bin_width=np.diff(edges),
        binning='uniform',
        # 曝光
        exposure=(float(np.sum(ret_bin_exposure)) if ret_bin_exposure is not None else lc.exposure),
        bin_exposure=(ret_bin_exposure if ret_bin_exposure is not None else None),
        is_rate=out_is_rate,
        # 误差分布与分离存储占位
        err_dist=getattr(lc, 'err_dist', None),
        counts=None if out_is_rate else out_value,
        rate=out_value if out_is_rate else None,
        counts_err=None if out_is_rate else out_err,
        rate_err=out_err if out_is_rate else None,
        # GTI 及元数据
        gti_start=getattr(lc, 'gti_start', None),
        gti_stop=getattr(lc, 'gti_stop', None),
        quality=getattr(lc, 'quality', None),
        fracexp=getattr(lc, 'fracexp', None),
        backscal=getattr(lc, 'backscal', None),
        areascal=getattr(lc, 'areascal', None),
        telescop=getattr(lc, 'telescop', None),
        timesys=getattr(lc, 'timesys', None),
        mjdref=getattr(lc, 'mjdref', None),
        header=lc.header,
        meta=lc.meta,
        headers_dump=lc.headers_dump,
        region=lc.region,
        columns=getattr(lc, 'columns', ()),
        ratio=getattr(lc, 'ratio', None),
    )


def _rebin_events_to_lightcurve(
    evt: EventDataBase,
    binsize: float,
    *,
    lightcurve_cls: type[_LightcurveT],
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
) -> _LightcurveT:
    """Bin events onto a fixed grid and construct a counts light curve."""
    t = evt.time
    if tmin is None:
        tmin = float(t.min()) if t.size > 0 else 0.0
    if tmax is None:
        tmax = float(t.max()) if t.size > 0 else tmin + binsize

    nbins = max(1, int(np.ceil((tmax - tmin) / binsize)))
    edges = tmin + np.arange(nbins + 1) * binsize
    edges = tmin + np.arange(nbins + 1) * binsize
    centers = 0.5 * (edges[:-1] + edges[1:])

    # If GTI present, only keep events inside GTIs and compute per-bin exposure
    bin_exposure = np.zeros(nbins, dtype=float)
    if (evt.gti_start is not None) and (evt.gti_stop is not None):
        gti_s = np.asarray(evt.gti_start, dtype=float)
        gti_e = np.asarray(evt.gti_stop, dtype=float)
        # Attempt to apply adjustgti/frame alignment based on xselect.mdb
        try:
            from jinwu.ftools import xselect_mdb

            adj_flag, tp_val, fd_val = xselect_mdb.infer_adjustgti_timepixr_and_frame(
                xselect_mdb.load_bundled_mdb(), getattr(evt, 'header', None), getattr(evt, 'meta', None),
            )
            if adj_flag and fd_val is not None:
                ms_adj, me_adj = gtimod.adjust_gti_to_frame(gti_s, gti_e, fd_val, timepixr=float(tp_val or 0.0))
                if ms_adj is not None and me_adj is not None:
                    gti_s, gti_e = ms_adj, me_adj
            elif adj_flag and fd_val is None:
                warnings.warn('adjustgti requested by xselect.mdb but frame_dt not found in event header/meta; skipping adjust')
        except Exception:
            # fallback: proceed without adjustgti
            pass
        # Filter events to those inside any GTI
        if t.size > 0:
            evt_mask = np.zeros(t.size, dtype=bool)
            for s, e in zip(gti_s, gti_e):
                evt_mask |= (t >= s) & (t < e)
            t_filt = t[evt_mask]
        else:
            t_filt = t
        # Compute exposure for each new bin as sum of overlaps with GTIs
        for i in range(nbins):
            a = edges[i]
            b = edges[i + 1]
            # sum overlap of [a,b) with each GTI
            ov = 0.0
            for s, e in zip(gti_s, gti_e):
                ov += max(0.0, min(b, e) - max(a, s))
            bin_exposure[i] = ov
    else:
        # No GTI: exposure equals full bin width
        t_filt = t
        bin_exposure[:] = binsize

    hist, _ = np.histogram(t_filt, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    err = np.sqrt(hist)

    return lightcurve_cls(
        path=evt.path,
        time=centers, value=hist.astype(float), error=err, dt=binsize,
        exposure=float(np.sum(bin_exposure)), is_rate=False,
        header=evt.header, meta=evt.meta, headers_dump=evt.headers_dump,
        region=None, bin_exposure=bin_exposure,
        bin_lo=edges[:-1], bin_hi=edges[1:],
        bin_width=np.diff(edges),
        binning='uniform',
        # 透传绝对时间零点：evt.time 已重定基，绝对时刻保存在 timezero
        # （absolute_time = time + timezero），下游据此还原绝对 MET
        timezero=getattr(evt, 'timezero', 0.0) or 0.0,
        timezero_obj=getattr(evt, 'timezero_obj', None),
    )
