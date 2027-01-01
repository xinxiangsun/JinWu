"""Shared FITS headers, time-series serialization and OGIP product identification."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Generic, Literal, Optional, TypeVar, cast

from astropy import units as u
from astropy.io import fits
import numpy as np

from jinwu.ogip.base import EventDataBase, FitsHeaderDump, HduHeader, LightcurveDataBase, OgipMeta
from jinwu.ogip.validation import OgipFitsBase, ValidationReport


_Product = TypeVar('_Product', bound=OgipFitsBase)


class _OgipReader(Generic[_Product]):
    """Shared lazy-read/cache/validate scaffolding for OGIP readers."""

    def __init__(self, path: str | Path):
        """保存读取路径 / Initialize a reader with a local path.

        只检查路径存在，否则 FileNotFoundError；不展开 ~、读取表或验证类型。
        Check path existence only, raising FileNotFoundError. No tilde expansion,
        table reading or product-type validation; initialize the cached data as None."""
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        self._data: _Product | None = None

    def read(self) -> _Product:
        raise NotImplementedError

    def validate(self) -> ValidationReport:
        """读取后委托对象校验 / Read if needed, then delegate to the data object's validate.

        已有 _data 时不重新读取文件；返回 ValidationReport，具体检查由数据类
        定义。校验通过不证明响应、时间系统或科学结果普遍有效。
        Reuse cached data if present without rereading disk. Return ValidationReport
        from the data class; passing its checks is not general scientific certification."""
        if self._data is None:
            self.read()
        assert self._data is not None
        return self._data.validate()


class _OgipWriter:
    """Bind data and an output path without reading or writing."""

    def __init__(self, data, outpath: str | Path):
        self.data = data
        self.outpath = Path(outpath)

    def _reject_existing(self, overwrite: bool) -> None:
        _reject_existing_file(self.outpath, overwrite)


def _opt_int(value: Any) -> Optional[int]:
    """宽容解析整数头字段 / Parse an optional integer keyword tolerantly.

    先 float 再 int，小数会截断；空值或转换失败返回 None，不验证整值性。
    Convert float then int, truncating fractions. Empty/invalid values return None;
    this is not an integer-value validation."""
    try:
        if value is None or str(value).strip() == '':
            return None
        return int(float(value))
    except Exception:
        return None


def _reject_existing_file(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(str(path))


_MJDREF_KEYS = ("MJDREF", "MJDREFI", "MJDREFF")
_TIMEZERO_KEYS = ("TIMEOFFS", "TIMEZERO", "TIMEZERI", "TIMEZERF")


def _time_unit(value):
    # WXTDAS STDGTI files use the legacy "sec" spelling in TUNITn.
    return u.s if str(value).strip().lower() == "sec" else u.Unit(value)


def _time_offset_seconds(header):
    """Read the inherited FITS offset, keeping the two parts for TimeDelta."""
    if "TIMEOFFS" in header:
        zero = (header["TIMEOFFS"], 0)
    elif "TIMEZERI" in header or "TIMEZERF" in header:
        zero = (header.get("TIMEZERI", 0), header.get("TIMEZERF", 0))
    else:
        zero = (header.get("TIMEZERO", 0), 0)
    return _time_unit(header.get("TIMEUNIT", "s")).to(u.s, np.asarray(zero, dtype=float))


def inherit_time_header(parent: fits.Header, extension: fits.Header) -> fits.Header:
    """Overlay an extension, replacing each time keyword group as a unit."""
    header = parent.copy()
    for keys in (_MJDREF_KEYS, _TIMEZERO_KEYS):
        if any(key in extension for key in keys):
            for key in keys:
                header.pop(key, None)
    header.update(extension)
    return header


def mjdref_components(header: fits.Header | dict[str, Any]) -> tuple[float, ...]:
    """Read the FITS MJD reference without rounding the split representation."""
    if any(key in header for key in _MJDREF_KEYS[1:]):
        return tuple(float(header.get(key, 0.0)) for key in _MJDREF_KEYS[1:])
    return (float(header["MJDREF"]),)


def _combine_mjdref(header: Dict[str, Any]) -> Optional[float]:
    """读取合并的 MJDREF / Read a combined MJD reference from a header.

    MJDREFI/MJDREFF 任一存在时优先相加，缺项按 0；否则尝试 MJDREF。
    无字段或单字段转换失败返回 None；分拆字段转换异常可能向上传递。
    不进行 UTC/TT 等时间尺度转换。
    Prefer split MJDREFI+MJDREFF with absent components as 0, otherwise MJDREF.
    Missing/direct-conversion failure returns None; split-field conversion errors
    may propagate. No UTC/TT or other time-scale conversion is performed."""
    if header is None:
        return None
    if ("MJDREFI" in header) or ("MJDREFF" in header):
        return sum(mjdref_components(header))
    if "MJDREF" in header:
        try:
            return mjdref_components(header)[0]
        except Exception:
            return None
    return None


def _first_non_empty(keys: tuple[str, ...], headers: list[Dict[str, Any]]) -> Optional[Any]:
    """按键优先级读取首个非空值 / Find the first nonempty value by key priority.

    先遍历 keys，再按 headers 顺序；排除 None、空串和单个空格。
    键大小写敏感，零值保留；无匹配返回 None，不校验数值有效性。
    Iterate keys first, then headers. Exclude None, empty string and one space;
    keep zero. Lookup is case-sensitive, with None if absent and no value validation."""
    for key in keys:
        for hdr in headers:
            value = hdr.get(key)
            if value not in (None, "", " "):
                return value
    return None


def _collect_headers_dump(hdul: fits.HDUList) -> FitsHeaderDump:
    """保存各 HDU 头的字典快照 / Collect primary/extension header dictionary snapshots.

    返回 FitsHeaderDump，扩展保留名称及可解析 EXTVER；无法解析版本为 None。
    不读取表内容，不承诺保留重复 FITS 卡片、顺序和注释的无损表示。
    Return FitsHeaderDump with extension names and parsed EXTVER or None. No table
    reading; dict conversion is not a lossless preservation of repeated cards,
    header order or card comments."""
    hdr0 = cast(Any, getattr(hdul[0], 'header', {})) if len(hdul) > 0 else {}
    primary = dict(hdr0) if hdr0 else {}
    exts: list[HduHeader] = []
    for hdu in hdul[1:]:
        hdu_any = cast(Any, hdu)
        name = str(getattr(hdu, 'name', '') or '')
        ver_val = cast(Any, hdu_any.header).get('EXTVER', None)
        try:
            ver = int(ver_val) if ver_val is not None else None
        except Exception:
            ver = None
        exts.append(HduHeader(name=name, ver=ver, header=dict(cast(Any, hdu_any.header))))
    return FitsHeaderDump(primary=primary, extensions=exts)


def _build_meta(dump: FitsHeaderDump, prefer_header: Optional[Dict[str, Any]]) -> OgipMeta:
    """按优先头提取 OGIP 元数据 / Build OGIP metadata from prioritized headers.

    prefer_header 优先于 primary 和其他扩展；具体别名由键优先级决定。
    返回 OgipMeta，尽量解析任务、时间和观测字段，缺失值为 None；
    不把 TIMEUNIT/TIMESYS/MJDREF 转换为统一时间对象，也不证明字段一致。
    Prefer the supplied header, then primary and remaining extensions, with key
    aliases ordered by priority. Return OgipMeta with parsed identity/time fields
    or None. No unified time conversion or cross-header consistency validation;
    some malformed split-reference conversions can still raise."""
    headers = [
        header for header in (prefer_header, dump.primary, *(ext.header for ext in dump.extensions))
        if header is not None and header
    ]

    def header_text(*keys: str) -> Optional[str]:
        value = _first_non_empty(keys, headers)
        return str(value) if value is not None else None

    def optional_float(value: Any) -> Optional[float]:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError, OverflowError):
            return None

    mjdref = None
    for hdr in headers:
        mjdref = _combine_mjdref(hdr)
        if mjdref is not None:
            break

    tstart = None
    tstop = None
    # Time bounds fall through invalid values; BIN_SIZE and TIMEZERO do not.
    for hdr in headers:
        if tstart is None:
            tstart = optional_float(hdr.get("TSTART"))
        if tstop is None:
            tstop = optional_float(hdr.get("TSTOP"))
        if tstart is not None and tstop is not None:
            break

    return OgipMeta(
        telescop=header_text("TELESCOP"),
        instrume=header_text("INSTRUME"),
        detnam=header_text("DETNAM", "DETNAME"),
        timesys=header_text("TIMESYS"),
        timeunit=header_text("TIMEUNIT"),
        mjdref=mjdref,
        tstart=tstart,
        tstop=tstop,
        object=header_text("OBJECT"),
        obs_id=header_text("OBS_ID"),
        binsize=optional_float(_first_non_empty(
            ("BIN_SIZE", "BINSIZE", "TIMEDEL", "DELTAT", "TBIN", "TIMEBIN"), headers
        )),
        timezero=optional_float(_first_non_empty(("TIMEZERO",), headers)),
        trefpos=header_text("TREFPOS", "TREFDIR"),
        dateobs=header_text("DATE-OBS", "DATE_OBS"),
    )


def _mission_timezero_object(telescop: Optional[str], timezero: float, *, allow_unix_fallback: bool = False):
    """由任务秒数构造绝对时间 / Construct a mission TIMEZERO object.

    已知 telescop 委托 time_from_mission_seconds；无任务名返回 None。
    未知任务在 allow_unix_fallback=True 时尝试 Unix UTC，否则 RuntimeError。
    回退只是兼容解释，不证明秒数确实是 Unix，调用方须核实时间元数据。
    Delegate known missions to time_from_mission_seconds; absent name returns None.
    Unknown missions may use Unix UTC when allowed, otherwise raise RuntimeError.
    A fallback interpretation does not prove the input is Unix; callers verify metadata."""
    if telescop is None:
        return None
    from jinwu.time import Time, time_from_mission_seconds

    mission_time = time_from_mission_seconds(telescop, timezero)
    if mission_time is not None:
        return mission_time
    if allow_unix_fallback:
        try:
            return Time(timezero, format='unix', scale='utc')
        except Exception:
            return None
    raise RuntimeError(f"Unknown telescope '{telescop}' for time conversion; "
                       "please report the related header keywords to the authors")


OgipKind = Literal['arf', 'rmf', 'rsp', 'rsp2', 'pha', 'lc', 'evt']


def _response_matrices(hdul: fits.HDUList) -> list[fits.BinTableHDU]:
    """Locate response tables in file order without loading their matrix rows."""
    return [
        hdu for hdu in hdul
        if isinstance(hdu, fits.BinTableHDU)
        and (
            hdu.name.upper() in ('MATRIX', 'SPECRESP MATRIX')
            or {'ENERG_LO', 'ENERG_HI', 'MATRIX'} <= set(hdu.columns.names or ())
        )
    ]


def _column_keyword(header: dict[str, Any], column: str, keyword: str) -> Any:
    for key, value in header.items():
        if key.startswith('TTYPE') and key[5:].isdigit() and str(value).upper() == column:
            return header.get(f'{keyword}{key[5:]}')
    return None


def _column_unit_scale(header: dict[str, Any], column: str, unit: u.UnitBase) -> float:
    native = _column_keyword(header, column, 'TUNIT')
    return float(u.Unit(str(native), format='fits').to(unit)) if native else 1.0


def _matrix_area_scale(header: dict[str, Any]) -> Optional[float]:
    """Return the MATRIX-to-cm² factor when the header identifies a full response."""
    klass = str(header.get('HDUCLAS3', '')).strip().upper()
    unit_text = _column_keyword(header, 'MATRIX', 'TUNIT')
    area_scale = None
    if unit_text:
        try:
            unit = u.Unit(str(unit_text), format='fits')
            if unit.is_equivalent(u.cm**2):
                area_scale = float(unit.to(u.cm**2))
        except ValueError:
            pass
    if klass in ('REDIST', 'DETECTOR') and area_scale is not None:
        raise ValueError(f"HDUCLAS3={klass} conflicts with MATRIX area units {unit_text!r}")
    if klass == 'FULL':
        if unit_text and area_scale is None:
            raise ValueError(f"HDUCLAS3=FULL requires MATRIX in area units, got {unit_text!r}")
        return area_scale if area_scale is not None else 1.0
    return area_scale


def _guess_ogip_kind(path: str | Path) -> OgipKind:
    """Guess by suffix and content. Identify response kind from the actual HDUs."""
    p = Path(path)
    name = p.name.lower().removesuffix('.gz')
    if name.endswith('.arf'):
        return 'arf'
    if name.endswith(('.pha', '.pi')):
        return 'pha'
    with fits.open(p) as h:
        matrices = _response_matrices(h)
        if len(matrices) > 1:
            return 'rsp2'
        if matrices:
            return 'rsp' if _matrix_area_scale(dict(matrices[0].header)) is not None else 'rmf'
        if name.endswith(('.rmf', '.rsp', '.rsp2')):
            return 'rmf'
        extnames = {getattr(x, 'name', '').upper() for x in h}
        if 'SPECRESP' in extnames:
            return 'arf'
        if 'SPECTRUM' in extnames:
            return 'pha'
        table_columns = [set(x.columns.names) for x in h if isinstance(x, fits.BinTableHDU)]
        if 'EVENTS' in extnames or any('TIME' in names for names in table_columns):
            if any(names & {'RATE', 'COUNTS'} for names in table_columns):
                return 'lc'
            return 'evt'
    return 'pha'


def _copy_header(cards: dict[str, Any] | None) -> fits.Header:
    """Keep observation metadata while allowing Astropy to rebuild the layout."""
    header = fits.Header()
    for key, value in (cards or {}).items():
        if key in {
            "", "COMMENT", "HISTORY", "SIMPLE", "XTENSION", "BITPIX", "EXTEND",
            "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "CHECKSUM", "DATASUM",
        } or re.fullmatch(r"NAXIS\d*|[0-9]*T[A-Z]+\d+[A-Z]?|T[A-Z]+\d+_[A-Z0-9]+", key):
            continue
        header[key] = value
    return header


def _restore_column_metadata(hdu: fits.BinTableHDU, cards: dict[str, Any]) -> None:
    """Copy units and calibration cards by column name, without reapplying scaling."""
    old_indices = {str(value).upper(): key[5:] for key, value in cards.items()
                   if key.startswith("TTYPE") and key[5:].isdigit()}
    for new_index, name in enumerate(hdu.columns.names, start=1):
        old_index = old_indices.get(name.upper())
        if old_index is None:
            continue
        for prefix in ("TUNIT", "TLMIN", "TLMAX", "TDMIN", "TDMAX", "TCTYP", "TCUNI",
                       "TCRPX", "TCRVL", "TCDLT"):
            key = prefix + old_index
            if key in cards and (name.upper() != "TIME" or prefix == "TUNIT"):
                hdu.header[f"{prefix}{new_index}"] = cards[key]


def _gti_hdu(
    starts: np.ndarray, stops: np.ndarray, header: fits.Header,
    keys: tuple[str, ...], *, unit: str | None = None,
) -> fits.BinTableHDU:
    if np.shape(starts) != np.shape(stops):
        raise ValueError("GTI START and STOP arrays must have equal length")
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name="START", format="D", array=starts, unit=unit),
        fits.Column(name="STOP", format="D", array=stops, unit=unit),
    ], name="GTI")
    for key in keys:
        if key in header:
            gti.header[key] = header[key]
    return gti


def _write_series(
    path: Path,
    data: EventDataBase | LightcurveDataBase,
    hdu: fits.BinTableHDU,
    start: float | None,
    stop: float | None,
    *,
    overwrite: bool,
) -> Path:
    """Put the data table and its GTI in the object's current time frame."""
    dump = data.headers_dump
    primary = fits.PrimaryHDU(header=_copy_header(dump.primary if dump is not None else None))
    header = hdu.header
    meta = data.meta
    for key, value in (
        ("TELESCOP", data.telescop or getattr(meta, "telescop", None)),
        ("INSTRUME", getattr(meta, "instrume", None)),
        ("TIMESYS", getattr(data, "timesys", None)),
        ("TREFPOS", getattr(meta, "trefpos", None)),
        ("TIMEUNIT", getattr(meta, "timeunit", None)),
    ):
        if value is not None:
            header[key] = value
    timesys = getattr(meta, "timesys", None)
    if timesys is not None:
        header.setdefault("TIMESYS", timesys)
    ref_keys = _MJDREF_KEYS
    clock_keys = ("TELESCOP", "INSTRUME", "TIMESYS", "TIMEUNIT", "TREFPOS", "TIMEREF")
    for key in clock_keys:
        if key not in header and key in primary.header:
            header[key] = primary.header[key]
    if not any(key in header for key in ref_keys):
        for key in ref_keys:
            if key in primary.header:
                header[key] = primary.header[key]
    object_ref = getattr(data, "mjdref", None)
    header_ref = _combine_mjdref(dict(header))
    if object_ref is not None and object_ref != header_ref:
        for key in ref_keys:
            header.pop(key, None)
        header["MJDREF"] = object_ref
    elif header_ref is None:
        mjdref = getattr(meta, "mjdref", None)
        if mjdref is not None:
            header["MJDREF"] = mjdref
    for key in (*ref_keys, "TSTART", "TSTOP", "TIMEZERI", "TIMEZERF"):
        if key not in ref_keys:
            header.pop(key, None)
        primary.header.pop(key, None)
    for key in ref_keys:
        if key in header:
            primary.header[key] = header[key]
    header["TIMEZERO"] = primary.header["TIMEZERO"] = float(data.timezero or 0.0)
    if start is not None and stop is not None:
        header["TSTART"] = primary.header["TSTART"] = start
        header["TSTOP"] = primary.header["TSTOP"] = stop

    extensions = [primary, hdu]
    if data.gti_start is not None or data.gti_stop is not None:
        if data.gti_start is None or data.gti_stop is None:
            raise ValueError("GTI requires both START and STOP arrays")
        extensions.append(_gti_hdu(data.gti_start, data.gti_stop, header, (*clock_keys, *ref_keys, "TIMEZERO")))
    if isinstance(data, EventDataBase) and data.ebounds is not None:
        channels, lower, upper = data.ebounds
        original: dict[str, Any] = next((ext.header for ext in dump.extensions if ext.name == "EBOUNDS"), {}) if dump else {}
        bounds = fits.BinTableHDU.from_columns([
            fits.Column(name="CHANNEL", format="J", array=channels),
            fits.Column(name="E_MIN", format="D", array=lower),
            fits.Column(name="E_MAX", format="D", array=upper),
        ], name="EBOUNDS", header=_copy_header(original))
        _restore_column_metadata(bounds, original)
        extensions.append(bounds)
    with fits.HDUList(extensions) as hdus:
        hdus.writeto(path, overwrite=overwrite)
    return path


def guess_ogip_kind(path: str | Path) -> OgipKind:
    """Guess a FITS product kind, using HDU count and area metadata for responses."""
    return _guess_ogip_kind(path)


def celestial_image(hdus: fits.HDUList, *, survey=False):
    """Return image, celestial WCS and usable-pixel mask for grayscale or CDS RGB(A) FITS.

    With survey=True reject blank optical cutouts and report missing survey
    pixels via NoImageCoverage. A uniform ROSAT image may still be valid.
    """
    from astropy.wcs import WCS

    for hdu in hdus:
        data = hdu.data
        if data is None:
            continue
        grayscale = data.ndim == 2
        rgb = data.ndim == 3 and data.shape[0] in (3, 4) and data.dtype == np.uint8 and "CTYPE3" not in hdu.header
        if not (grayscale or rgb):
            continue
        wcs = WCS(hdu.header)
        if not wcs.has_celestial:
            continue
        if grayscale:
            usable = np.isfinite(data)
        else:
            data = np.moveaxis(data, 0, -1)
            usable = data[..., 3] > 0 if data.shape[-1] == 4 else np.any(data != 0, axis=-1)
        if survey:
            from jinwu.localization.catalogs import NoImageCoverage

            if not usable.any():
                raise NoImageCoverage("No usable survey pixels cover this field")
            if hdu.header.get("INSTRUME") != "ROSAT":
                visible = data[..., :3] if data.ndim == 3 else data
                if np.all(np.ptp(visible[usable], axis=0) == 0):
                    raise NoImageCoverage("Blank optical cutout")
        elif not usable.any():
            raise ValueError("No usable pixels cover this field")
        return data, wcs.celestial, usable
    raise ValueError("Finding chart requires a celestial WCS FITS image")
