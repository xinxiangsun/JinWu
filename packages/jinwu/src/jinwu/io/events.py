"""FITS decoding and serialization for event tables."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Optional, TypeVar, cast

from astropy.io import fits
from astropy.table import Table
import numpy as np

from jinwu.ogip.base import EventDataBase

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


def _decode_evt(path: Path) -> dict[str, Any]:
    """Read the fields of the first FITS table containing TIME."""
    with fits.open(path) as h:
        hevt = None
        for ext in h:
            ext_any = cast(Any, ext)
            if getattr(ext_any, 'data', None) is None:
                continue
            names = getattr(ext_any.data, 'columns', None)
            if names is not None and ('TIME' in names.names):
                hevt = ext_any
                break
        if hevt is None:
            raise ValueError('No EVENTS-like HDU with TIME column found')
        de = cast(Any, hevt.data)
        colnames = list(getattr(de, 'columns').names) if getattr(de, 'columns', None) is not None else []
        raw_columns: Dict[str, np.ndarray] = {}
        for cn in colnames:
            try:
                raw_columns[cn] = np.asarray(de[cn])
            except Exception:
                try:
                    raw_columns[cn] = np.asarray([r[cn] for r in de])
                except Exception:
                    raw_columns[cn] = np.asarray([])
        time_raw = np.asarray(raw_columns.get('TIME') if 'TIME' in raw_columns else de['TIME'], float)
        header = dict(cast(Any, hevt.header))
        primary_header = dict(cast(Any, h[0]).header) if len(h) > 0 else {}
        timezero_raw = 0.0
        raw_timezero = header.get('TIMEZERO', primary_header.get('TIMEZERO', 0.0))
        if raw_timezero is not None:
            try:
                timezero_raw = float(raw_timezero)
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
        timezero_obj = _mission_timezero_object(telescop, timezero, allow_unix_fallback=True) if telescop is not None and timezero != 0.0 else None
        pi = np.asarray(raw_columns['PI'], int) if 'PI' in raw_columns else None
        channel = np.asarray(raw_columns['CHANNEL'], int) if 'CHANNEL' in raw_columns else None
        headers_dump = _collect_headers_dump(h)
        meta = _build_meta(headers_dump, header)
        ebounds = None
        try:
            if 'EBOUNDS' in h:
                de_eb = cast(Any, h['EBOUNDS']).data
                ebounds = (
                    np.asarray(de_eb['CHANNEL'], int),
                    np.asarray(de_eb['E_MIN'], float),
                    np.asarray(de_eb['E_MAX'], float),
                )
        except Exception:
            ebounds = None
        gti_start = None
        gti_stop = None
        gti_start_obj = None
        gti_stop_obj = None
        gti_list = None
        try:
            for hdu in h:
                if getattr(hdu, 'name', '').upper() == 'GTI':
                    gti_data = getattr(hdu, 'data', None)
                    if gti_data is not None and 'START' in gti_data.columns.names and 'STOP' in gti_data.columns.names:
                        gti_start_raw = np.asarray(gti_data['START'], float)
                        gti_stop_raw = np.asarray(gti_data['STOP'], float)
                        gti_zero = float(hdu.header.get('TIMEZERO', timezero_raw))
                        offset = (gti_zero - timezero_raw) - time_offset
                        gti_start = gti_start_raw + offset
                        gti_stop = gti_stop_raw + offset
                        gti_list = [(float(s), float(e)) for s, e in zip(gti_start, gti_stop)]
                        if timezero_obj is not None:
                            try:
                                from astropy.time import TimeDelta

                                gti_start_obj = timezero_obj + TimeDelta(gti_start, format='sec')
                                gti_stop_obj = timezero_obj + TimeDelta(gti_stop, format='sec')
                            except Exception:
                                gti_start_obj = gti_stop_obj = None
                        break
        except Exception:
            gti_start = gti_stop = None
            gti_start_obj = gti_stop_obj = None
            gti_list = None
        u2orig = {cn.upper(): cn for cn in colnames}

        def _find(*cands: str) -> Optional[str]:
            """映射候选列到原名称 / Return the first case-insensitive candidate's original name.

            无匹配返回 None，不读取或转换列值。
            Return None if absent, without reading/converting values."""
            for c in cands:
                if c is None:
                    continue
                uc = c.upper()
                if uc in u2orig:
                    return u2orig[uc]
            return None

        colmap: Dict[str, Optional[str]] = {}
        colmap['x'] = _find('X', 'XRAW', 'RAWX', 'DETX', 'DET_X', 'SKX', 'XDET')
        colmap['y'] = _find('Y', 'YRAW', 'RAWY', 'DETY', 'DET_Y', 'SKY', 'YDET')
        colmap['ra'] = _find('RA', 'RA_OBJ', 'RAX', 'RA_DEG')
        colmap['dec'] = _find('DEC', 'DEC_OBJ', 'DECX', 'DEC_DEG')
        colmap['energy'] = _find('ENERGY', 'E', 'ENERG', 'PHOTON_ENERGY')
        colmap['pha'] = _find('PHA', 'PI')
        key_x = colmap.get('x')
        key_y = colmap.get('y')
        key_energy = colmap.get('energy')
        xarr = np.asarray(raw_columns[key_x]) if (key_x is not None and key_x in raw_columns) else None
        yarr = np.asarray(raw_columns[key_y]) if (key_y is not None and key_y in raw_columns) else None
        energy = np.asarray(raw_columns[key_energy]) if (key_energy is not None and key_energy in raw_columns) else None
    return dict(
        time=time,
        time_raw=time_raw,
        time_rel=time_rel,
        timezero=timezero,
        timezero_obj=timezero_obj,
        telescop=telescop,
        pi=pi,
        channel=channel,
        x=xarr,
        y=yarr,
        gti_start=gti_start,
        gti_stop=gti_stop,
        gti_start_obj=gti_start_obj,
        gti_stop_obj=gti_stop_obj,
        gti=gti_list,
        raw_columns=raw_columns,
        colmap=colmap,
        energy=energy,
        ebounds=ebounds,
        header=header,
        meta=meta,
        headers_dump=headers_dump,
        columns=tuple(colnames),
    )


_Event = TypeVar("_Event", bound=EventDataBase)


def read_event(path: str | Path, event_type: type[_Event]) -> _Event:
    """Decode a local event file and construct the supplied event type."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    return event_type(path=path, **_decode_evt(path))


class EventWriter(_OgipWriter):
    def write(self, *, overwrite: bool = False) -> Path:
        return write_evt(self.data, self.outpath, overwrite=overwrite)


def write_evt(data: EventDataBase, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """Write current event rows, aligned instrument columns and the current GTI."""
    path = Path(outpath)
    _reject_existing_file(path, overwrite)
    time = np.asarray(data.time, dtype=float)
    columns: dict[str, np.ndarray] = {}
    for name, values in (data.raw_columns or {}).items():
        column = np.asarray(values)
        if column.ndim > 0 and len(column) == len(time):
            columns[name] = column
    names = {name.upper(): name for name in columns}
    mapping = data.colmap or {}
    for field in ("time", "pi", "channel", "x", "y", "energy"):
        values = time if field == "time" else getattr(data, field)
        if values is not None:
            name = mapping.get(field) or field.upper()
            column = np.asarray(values)
            if column.ndim == 0 or len(column) != len(time):
                raise ValueError(f"EVENTS field {field!r} is not aligned with TIME")
            columns[names.get(name.upper(), name)] = column

    cards = data.header or {}
    schema = {
        str(value).upper(): str(cards.get(f"TFORM{key[5:]}", "")).strip()
        for key, value in cards.items() if key.startswith("TTYPE") and key[5:].isdigit()
    }
    variable = {
        name: fits.Column(name=name, format=schema[name.upper()], array=column)
        for name, column in columns.items()
        if column.dtype.kind == "O" and re.match(r"\d*[PQ]", schema.get(name.upper(), ""))
    }
    fixed = fits.BinTableHDU(Table({
        name: column for name, column in columns.items() if name not in variable
    }))
    table_columns = [variable[name] if name in variable else fixed.columns[name] for name in columns]
    hdu = fits.BinTableHDU.from_columns(table_columns, header=_copy_header(cards), name="EVENTS")
    _restore_column_metadata(hdu, cards)
    start: float | None = None
    stop: float | None = None
    if data.gti_start is not None and data.gti_stop is not None and len(data.gti_start):
        start, stop = float(np.min(data.gti_start)), float(np.max(data.gti_stop))
    elif time.size:
        start, stop = float(time.min()), float(time.max())
    return _write_series(path, data, hdu, start, stop, overwrite=overwrite)


def _read_column_from_evt(path: str | Path, colname: str):
    """从事件 FITS 文件中读取指定列，若不存在返回 None。"""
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
