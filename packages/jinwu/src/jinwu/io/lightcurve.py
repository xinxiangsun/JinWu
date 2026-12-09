"""FITS decoding and serialization for light curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional, TypeVar, cast

from astropy.io import fits
from astropy.table import Table
import numpy as np

from jinwu.ogip.base import LightcurveDataBase, RegionArea
from jinwu.ogip.validation import _read_gti_table

from .fits import (
    _OgipWriter,
    _build_meta,
    _collect_headers_dump,
    _copy_header,
    _mission_timezero_object,
    _reject_existing_file,
    _restore_column_metadata,
    _write_series,
)
from .product import save_native


def _extract_gti(hdul: fits.HDUList) -> Optional[list[tuple[float, float]]]:
    """读取第一个可解析 GTI 表 / Extract the first parseable GTI table.

    匹配 GTI 扩展名，START/STOP 优先于 TSTART/TSTOP；返回 float 起止
    元组列表。无合适扩展返回 None；数值转换失败也返回 None。不排序、
    合并、校验区间或施加 TIMEZERO，结果保留表内时间参考与单位。
    空 GTI 扩展会被跳过，继续寻找后续有效表。
    Match GTI name and prefer START/STOP over TSTART/TSTOP. Return float boundary
    tuples or None for absent/unparseable data. Empty GTI extensions are skipped
    to keep scanning. No sorting, merging, interval validation or TIMEZERO shift."""
    return _read_gti_table(hdul, continue_on_empty=True)


def _load_regions(hdul: fits.HDUList) -> Optional[RegionArea]:
    """从 REG00101 推断代表区域 / Infer a representative region from REG00101.

    仅处理圆/环面积（半径原单位的平方），根据 COMPONENT 或形状/大小
    启发式分类；优先返回首个 src，再 bkg，再首个未知区域。返回 RegionArea
    或 None，并非全部区域并集，不读取单位换算、重叠或遮挡校正。
    Compute circle/annulus area in squared native radius units and infer roles by
    COMPONENT or shape/size heuristics. Prefer first source, then background, then
    unknown; return RegionArea or None. This is not a union of all regions and
    performs no unit conversion, overlap handling or detector-mask correction."""
    reg_hdu = None
    for ext in hdul:
        name = (getattr(ext, 'name', '') or '').upper()
        if name == 'REG00101':
            reg_hdu = ext
            break
    if reg_hdu is None or getattr(reg_hdu, 'data', None) is None:
        return None
    reg_any = cast(Any, reg_hdu)
    if getattr(reg_any, 'data', None) is None:
        return None
    data = reg_any.data
    cols = getattr(data, 'columns', None)
    colnames = [str(n).upper() for n in (cols.names if cols is not None else [])]

    def _get_col(name_variants: list[str]) -> Optional[str]:
        """查找首个存在的候选列 / Return the first candidate in uppercase column names.

        无匹配返回 None / Return None if absent."""
        for nn in name_variants:
            if nn in colnames:
                return nn
        return None

    shape_col = _get_col(['SHAPE'])
    component_col = _get_col(['COMPONENT'])
    r_col = _get_col(['R', 'RADIUS', 'R0'])
    rin_col = _get_col(['R_IN', 'RIN', 'R1'])
    rout_col = _get_col(['R_OUT', 'ROUT', 'R2'])
    nrows = len(data)
    rows_info: list[Dict[str, Any]] = []

    def _as_float(v: Any) -> Optional[float]:
        """读取标量或数组首项 / Parse the first scalar/array element as float.

        None、空值或转换异常返回 None，不验证有限性。
        Return None for missing/empty/unconvertible input; no finiteness validation."""
        if v is None:
            return None
        try:
            arr = np.asarray(v)
            if arr.size == 0:
                return None
            return float(arr.reshape(-1)[0])
        except Exception:
            return None

    for i in range(nrows):
        shape_val = ''
        if shape_col and shape_col in colnames:
            try:
                shape_val = str(data[shape_col][i]).upper().strip()
            except Exception:
                shape_val = ''
        comp_val = None
        if component_col and component_col in colnames:
            tmp = _as_float(data[component_col][i])
            comp_val = int(tmp) if tmp is not None else None
        area = None
        if (shape_val == 'CIRCLE') or (shape_col is None and r_col is not None and (rin_col is None or rout_col is None)):
            rv = data[r_col][i] if r_col else None
            radius = _as_float(rv) if rv is not None else None
            if radius is not None and radius > 0:
                area = np.pi * (radius ** 2)
        elif shape_val == 'ANNULUS' or (rin_col is not None and rout_col is not None):
            rin = _as_float(data[rin_col][i]) if rin_col else None
            rout = _as_float(data[rout_col][i]) if rout_col else None
            if rin is None and rout is None and r_col:
                rv = data[r_col][i]
                try:
                    rv_arr = np.asarray(rv).reshape(-1)
                    rin = _as_float(rv_arr[0]) if rv_arr.size >= 1 else None
                    rout = _as_float(rv_arr[1]) if rv_arr.size >= 2 else None
                except Exception:
                    rin = None
                    rout = None
            if (rin is not None) and (rout is not None) and rout > rin:
                area = np.pi * (rout ** 2 - rin ** 2)
        rows_info.append({'shape': shape_val, 'area': area, 'component': comp_val, 'role': 'unknown'})
    if not rows_info:
        return None
    annuli = [r for r in rows_info if r['shape'] == 'ANNULUS' and r['area']]
    circles = [r for r in rows_info if r['shape'] == 'CIRCLE' and r['area']]
    if component_col and any(r['component'] is not None for r in rows_info):
        for r in rows_info:
            comp = r['component']
            if comp == 1:
                r['role'] = 'source'
            elif comp is not None:
                r['role'] = 'background'
    if not component_col:
        if annuli:
            for r in annuli:
                if r['role'] == 'unknown':
                    r['role'] = 'background'
            if circles:
                for r in circles:
                    if r['role'] == 'unknown':
                        r['role'] = 'source'
        elif len(circles) >= 1:
            sorted_c = sorted(circles, key=lambda x: x['area'] or 0)
            if sorted_c:
                if sorted_c[0]['role'] == 'unknown':
                    sorted_c[0]['role'] = 'source'
                for r in sorted_c[1:]:
                    if r['role'] == 'unknown':
                        r['role'] = 'background'
    if len(rows_info) == 1 and rows_info[0]['role'] == 'unknown':
        rows_info[0]['role'] = 'source'

    def _normalize_role(role: str) -> Literal['src', 'bkg', 'unk']:
        """统一区域角色字符串 / Map source/background to src/bkg, all others to unk."""
        if role == 'source':
            return 'src'
        if role == 'background':
            return 'bkg'
        return 'unk'

    regions = [
        RegionArea(role=_normalize_role(cast(Any, r['role'])), shape=r['shape'] or None, area=r['area'], component=r['component'])
        for r in rows_info
    ]
    if not regions:
        return None
    src_region = next((r for r in regions if r.role == 'src'), None)
    if src_region is not None:
        return src_region
    bkg_region = next((r for r in regions if r.role == 'bkg'), None)
    if bkg_region is not None:
        return bkg_region
    return regions[0]


def _decode_lc(path: Path) -> dict[str, Any]:
    """Decode light-curve fields without constructing a public data object."""
    with fits.open(path) as h:
        hdu = None
        for ext in h:
            ext_any = cast(Any, ext)
            if getattr(ext_any, 'data', None) is None:
                continue
            names = getattr(ext_any.data, 'columns', None)
            if names is not None and ('TIME' in [n.upper() for n in names.names]):
                hdu = ext_any
                break
        if hdu is None:
            raise ValueError('No suitable lightcurve HDU with TIME column found')
        d = cast(Any, hdu.data)
        col_names_upper = [n.upper() for n in d.columns.names]
        header = dict(cast(Any, hdu.header))
        time_raw = np.asarray(d['TIME'], dtype=float)
        primary_header = dict(cast(Any, h[0]).header) if len(h) > 0 else {}
        # Per-row geometry written by OGIP I/O is explicitly referenced to TIME.
        # Preserve the historical frame and left-edge convention for scalar-only products.
        explicit_geometry = 'TIMEDEL' in col_names_upper and 'TIMEPIXR' in header
        try:
            timezero_raw = float(header.get('TIMEZERO', 0.0) or 0.0)
        except (ValueError, TypeError):
            timezero_raw = 0.0
        time_offset = float(time_raw[0]) if len(time_raw) > 0 else 0.0
        time = time_raw - time_offset
        time_rel = time
        timezero = timezero_raw + time_offset
        telescop = None
        for hdr in [header, primary_header]:
            if 'TELESCOP' in hdr:
                telescop = str(hdr['TELESCOP']).strip().upper()
                break
        timezero_obj = _mission_timezero_object(telescop, timezero, allow_unix_fallback=False)
        dt: float | np.ndarray | None = None
        if explicit_geometry:
            widths = np.asarray(d['TIMEDEL'], dtype=float)
            dt = float(widths[0]) if widths.size and np.all(widths == widths[0]) else widths
            if not widths.size and 'TIMEDEL' in header:
                dt = float(header['TIMEDEL'])
        elif 'TIMEDEL' in header:
            try:
                dt = float(header['TIMEDEL'])
            except (ValueError, TypeError):
                pass
        if dt is None and time.size >= 2:
            dt = float(np.median(np.diff(time)))
        if dt is None:
            raise ValueError('binsize未被正确加载')
        pixel = float(header['TIMEPIXR']) if explicit_geometry else 0.0
        bin_lo = time - pixel * dt
        bin_hi = time + (1.0 - pixel) * dt
        positive_width = np.all(np.asarray(dt) > 0.0)
        rate = None
        counts = None
        is_rate = False
        value = None
        if 'RATE' in col_names_upper:
            rate = np.asarray(d['RATE'], dtype=float)
            value = rate
            is_rate = True
            if 'COUNTS' not in col_names_upper and positive_width:
                counts = rate * dt
        if 'COUNTS' in col_names_upper:
            counts = np.asarray(d['COUNTS'], dtype=float)
            if value is None:
                value = counts
                is_rate = False
            if rate is None and positive_width:
                rate = counts / dt
        if value is None:
            raise ValueError('Lightcurve HDU lacks RATE/COUNTS column')
        error = None
        rate_err = None
        counts_err = None
        if 'ERROR' in col_names_upper:
            error = np.asarray(d['ERROR'], dtype=float)
            if is_rate:
                rate_err = error
                if counts is not None and positive_width:
                    counts_err = error * dt
            else:
                counts_err = error
                if rate is not None and positive_width:
                    rate_err = error / dt
        fracexp = np.asarray(d['FRACEXP'], dtype=float) if 'FRACEXP' in col_names_upper else None
        quality = np.asarray(d['QUALITY'], dtype=int) if 'QUALITY' in col_names_upper else None
        backscal_col = d['BACKSCAL'] if 'BACKSCAL' in col_names_upper else (d['BACK_SCAL'] if 'BACK_SCAL' in col_names_upper else None)
        areascal_col = d['AREASCAL'] if 'AREASCAL' in col_names_upper else (d['AREA_SCAL'] if 'AREA_SCAL' in col_names_upper else None)
        gti_start = None
        gti_stop = None
        try:
            gti_list = _extract_gti(h)
            if gti_list is not None:
                offset = time_offset if explicit_geometry else 0.0
                gti_start = np.array([s for s, _ in gti_list], dtype=float) - offset
                gti_stop = np.array([e for _, e in gti_list], dtype=float) - offset
        except Exception:
            pass
        tstart = timezero
        if time.size:
            if explicit_geometry:
                tstart = float(timezero + np.min(bin_lo))
                tstop = float(timezero + np.max(bin_hi))
            else:
                tstop = timezero + time[-1] + float(dt)
            tseg = float(tstop - tstart)
        else:
            tseg = None
        headers_dump = _collect_headers_dump(h)
        meta = _build_meta(headers_dump, header)
        # Relative light curves remain useful without mission time metadata.
        # Their absolute-time object is intentionally unavailable.
        exposure = None
        if 'EXPOSURE' in header:
            try:
                exposure = float(header['EXPOSURE'])
            except (ValueError, TypeError):
                pass
        if exposure is None and 'EXPTIME' in header:
            try:
                exposure = float(header['EXPTIME'])
            except (ValueError, TypeError):
                pass
        bin_exposure = np.asarray(d['BINEXPOS'], dtype=float) if 'BINEXPOS' in col_names_upper else None
        bin_width = None
        if (bin_lo is not None) and (bin_hi is not None) and (len(bin_lo) == len(bin_hi)):
            try:
                bin_width = np.asarray(bin_hi, dtype=float) - np.asarray(bin_lo, dtype=float)
            except Exception:
                bin_width = None
        if bin_width is None and len(time) > 0:
            dt_arr = np.asarray(dt, dtype=float) if dt is not None else np.asarray([], dtype=float)
            if dt_arr.ndim == 0 and dt_arr.size != 0 and np.isfinite(float(dt_arr)) and float(dt_arr) > 0:
                bin_width = np.full(len(time), float(dt_arr), dtype=float)
            elif dt_arr.ndim == 1 and dt_arr.size == len(time):
                bin_width = dt_arr
        if bin_exposure is None and fracexp is not None and len(time) > 0:
            fracexp_arr = np.asarray(fracexp, dtype=float)
            if fracexp_arr.shape == (len(time),):
                fracexp_arr = np.where(np.isfinite(fracexp_arr), fracexp_arr, 1.0)
                fracexp_arr = np.clip(fracexp_arr, 0.0, 1.0)
                if bin_width is not None:
                    bin_exposure = fracexp_arr * np.asarray(bin_width, dtype=float)
        if bin_exposure is None and bin_width is not None:
            bin_exposure = np.asarray(bin_width, dtype=float)
        if bin_exposure is None and exposure is not None and len(time) > 0:
            bin_exposure = np.full(len(time), exposure / len(time), dtype=float)
        if explicit_geometry and bin_exposure is not None:
            if is_rate and 'COUNTS' not in col_names_upper:
                counts = value * bin_exposure
                if error is not None:
                    counts_err = error * bin_exposure
            elif not is_rate:
                exp = np.asarray(bin_exposure, dtype=float)
                rate = np.divide(value, exp, out=np.where(exp == 0.0, value, np.nan), where=exp > 0)
                if error is not None:
                    rate_err = np.divide(error, exp, out=np.where(exp == 0.0, error, np.nan), where=exp > 0)
        err_dist = 'poisson' if counts is not None else ('gauss' if rate is not None else None)
        try:
            region = _load_regions(h)
        except Exception:
            region = None
        timesys = str(header['TIMESYS']) if 'TIMESYS' in header else (meta.timesys if meta and meta.timesys else None)
        mjdref = meta.mjdref if meta is not None else None
        return dict(
            time=time,
            time_raw=time_raw,
            time_rel=time_rel,
            timezero=timezero,
            timezero_obj=timezero_obj,
            dt=dt,
            bin_lo=bin_lo,
            bin_hi=bin_hi,
            bin_width=bin_width if explicit_geometry else None,
            binning=('variable' if not np.allclose(dt, np.median(dt)) else 'uniform')
            if explicit_geometry and time.size else 'unknown',
            tstart=tstart,
            tseg=tseg,
            value=value,
            error=error,
            is_rate=is_rate,
            counts=counts,
            rate=rate,
            counts_err=counts_err,
            rate_err=rate_err,
            err_dist=err_dist,
            gti_start=gti_start,
            gti_stop=gti_stop,
            quality=quality,
            fracexp=fracexp,
            exposure=exposure,
            bin_exposure=bin_exposure,
            backscal=backscal_col,
            areascal=areascal_col,
            telescop=telescop,
            timesys=timesys,
            mjdref=mjdref,
            region=region,
            header=header,
            meta=meta,
            headers_dump=headers_dump,
            columns=tuple(d.columns.names),
        )


_Curve = TypeVar("_Curve", bound=LightcurveDataBase)


def read_curve(path: str | Path, curve_type: type[_Curve], *, native_xselect: bool = False) -> _Curve:
    """Read an OGIP curve, using physical bin geometry for native XSELECT products."""
    path = Path(path)
    values = _decode_lc(path)
    header = values["header"]
    native_xselect = native_xselect or (
        str(header.get("CREATOR", "")).lower().startswith("extractor ")
        and "TIMEPIXR" in header and "TIMEDEL" not in values["columns"]
        and {"RATE", "FRACEXP"} <= set(values["columns"])
    )
    if not native_xselect:
        return curve_type(path=path, **values)
    position = float(values["header"].get("TIMEPIXR", 0.5))
    if not np.isfinite(position) or not 0.0 <= position <= 1.0:
        raise ValueError("Invalid XSELECT TIMEPIXR")
    width = np.broadcast_to(values["dt"], values["time"].shape).copy()
    lo = values["time"] - position * width
    hi = values["time"] + (1.0 - position) * width
    binning = "variable" if width.size and not np.all(width == width[0]) else "uniform"
    values.update(bin_lo=lo, bin_hi=hi, bin_width=width, binning=binning)
    # Use the same convention when a modified curve is saved through the OGIP writer.
    values["header"]["TIMEPIXR"] = position
    if lo.size:
        values["tstart"] = values["timezero"] + float(lo.min())
        values["tseg"] = float(hi.max() - lo.min())
    with fits.open(path) as hdus:
        for hdu in hdus:
            if not isinstance(hdu, fits.BinTableHDU) or "GTI" not in hdu.name.upper():
                continue
            names = set(hdu.columns.names)
            endpoints = next(((a, b) for a, b in (("START", "STOP"), ("TSTART", "TSTOP"))
                              if {a, b} <= names), None)
            if endpoints and hdu.data is not None and len(hdu.data):
                # Native XSELECT GTIs without a separate TIMEZERO use mission
                # seconds, while the RATE table can use an offset relative to it.
                origin = float(hdu.header.get("TIMEZERO", 0)) - values["timezero"]
                values["gti_start"], values["gti_stop"] = (
                    np.asarray(hdu.data[key], dtype=float) + origin for key in endpoints
                )
                break
    exposure = values["bin_exposure"]
    if values["fracexp"] is not None:
        fractions = values["fracexp"]
        if np.any(~np.isfinite(fractions) | (fractions < 0.0) | (fractions > 1.0)):
            raise ValueError("Invalid XSELECT FRACEXP")
        exposure = values["bin_exposure"] = fractions * width
    if values["is_rate"] and exposure is not None and "COUNTS" not in values["columns"]:
        counts = values["rate"] * exposure
        # The extractor stores rates in float32 even when event counts are integral.
        nearest = np.rint(counts)
        values["counts"] = np.where(np.isclose(counts, nearest, atol=1e-6, rtol=5e-7), nearest, counts)
        if values["rate_err"] is not None:
            values["counts_err"] = values["rate_err"] * exposure
    return curve_type(path=path, **values)


def read_extracted_curve(path: str | Path, curve_type: type[_Curve]) -> _Curve:
    """Decode a RATE product known to have come from XSELECT."""
    return read_curve(path, curve_type, native_xselect=True)


class LightcurveWriter(_OgipWriter):
    def write(self, *, overwrite: bool = False) -> Path:
        return write_lc(self.data, self.outpath, overwrite=overwrite)


def _lightcurve_bins(
    data: LightcurveDataBase, time: np.ndarray
) -> tuple[float | np.ndarray | None, float]:
    """Return bin widths and the fractional location of the TIME sample."""
    width = data.bin_width if data.bin_width is not None else data.dt
    location = 0.0
    if data.bin_lo is not None and data.bin_hi is not None and time.size:
        width = np.asarray(data.bin_hi) - np.asarray(data.bin_lo)
        if width.shape != time.shape or np.any(width <= 0):
            raise ValueError("Light curve bin edges must give one positive width per TIME")
        locations = (time - data.bin_lo) / width
        location = float(locations[0])
        if not np.allclose(locations, location, atol=1e-9, rtol=0):
            raise ValueError("Light curve TIME must have a consistent position within its bins")
    if isinstance(width, np.ndarray) and width.ndim:
        if width.shape != time.shape:
            raise ValueError("Light curve bin widths must align with TIME")
        if width.size and np.all(width == width[0]):
            width = float(width[0])
    if width is None and time.size > 1:
        width = float(np.median(np.diff(time)))
    return width, location


def write_lc(data: LightcurveDataBase, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """Write the primary count/rate representation, bin geometry and metadata."""
    path = Path(outpath)
    _reject_existing_file(path, overwrite)
    if save_native(data, path, overwrite=overwrite):
        return path
    time = np.asarray(data.time if data.time is not None else [], dtype=float)
    width, position = _lightcurve_bins(data, time)
    columns: dict[str, np.ndarray] = {"TIME": time}
    is_rate = (data.is_rate and (data.rate is not None or data.value is not None)) or (
        data.rate is not None and data.counts is None and data.value is None
    )
    values = data.rate if is_rate else data.counts
    error = data.rate_err if is_rate else data.counts_err
    if values is None:
        values = data.value
    if error is None and is_rate == data.is_rate:
        error = data.error
    if values is None:
        raise ValueError("Light curve requires counts, rate, or legacy value")
    columns["RATE" if is_rate else "COUNTS"] = np.asarray(values, dtype=float)
    if error is not None:
        columns["ERROR"] = np.asarray(error, dtype=float)
    if width is not None:
        columns["TIMEDEL"] = np.broadcast_to(np.asarray(width, dtype=float), time.shape)
    fracexp = data.fracexp
    if fracexp is None and data.bin_exposure is not None and width is not None:
        fracexp = np.asarray(data.bin_exposure, dtype=float) / width
    if data.bin_exposure is not None and width is not None:
        exposure = np.asarray(data.bin_exposure, dtype=float)
        # Whole-bin coaddition can have greater exposure than the nominal bin
        # width. Preserve the measured seconds alongside the portable FRACEXP.
        expected = np.asarray(width) * np.clip(np.asarray(fracexp, dtype=float), 0.0, 1.0)
        if not np.array_equal(exposure, expected):
            columns["BINEXPOS"] = np.broadcast_to(exposure, time.shape)
    for name, column in (("FRACEXP", fracexp), ("QUALITY", data.quality),
                         ("BACKSCAL", data.backscal), ("AREASCAL", data.areascal)):
        if column is not None:
            columns[name] = np.broadcast_to(np.asarray(column), time.shape)

    # A curve extracted from events can carry the EVENTS header. Transfer
    # observation fields but let LIGHTCURVE establish its own HDU classification.
    cards = data.header or {}
    header = _copy_header(cards)
    for key in ("EXTNAME", "EXTVER", "HDUCLASS", "HDUCLAS1", "HDUCLAS2", "HDUCLAS3", "HDUVERS",
                "TIMEDEL", "TIMEPIXR", "EXPOSURE", "EXPTIME"):
        header.pop(key, None)
    if data.exposure is not None:
        header["EXPOSURE"] = float(data.exposure)
    header["TIMEPIXR"] = position
    if width is not None and not np.ndim(width):
        header["TIMEDEL"] = float(width)
    hdu = fits.BinTableHDU(Table(columns), header=header, name="LIGHTCURVE")
    _restore_column_metadata(hdu, cards)
    if "BINEXPOS" in columns:
        hdu.header[f"TUNIT{list(columns).index('BINEXPOS') + 1}"] = "s"
    start: float | None = None
    stop: float | None = None
    if time.size and width is not None:
        start = float(np.min(time - position * width))
        stop = float(np.max(time + (1 - position) * width))
    elif time.size:
        start, stop = float(time.min()), float(time.max())
    return _write_series(path, data, hdu, start, stop, overwrite=overwrite)
