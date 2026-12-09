"""FITS decoding and serialization for PHA spectra."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, TypeVar, cast

from astropy.io import fits
import numpy as np

from jinwu.ogip.base import ChannelBand, EnergyBand, PhaBase

from .fits import _OgipWriter, _build_meta, _collect_headers_dump, _gti_hdu, _opt_int, _reject_existing_file
from .product import save_native


def _normalize_grouping_to_flags(grouping: np.ndarray) -> np.ndarray:
    """把旧组号转为 OGIP 标记 / Convert legacy group IDs to OGIP grouping flags.

    若非零值已全为 +/-1，原样返回整数数组。其他编码下，正组号变化
    记 +1，同组记 -1，非正值记 0；零项不会重置此前组号。返回数组，
    不合并通道或计数；调用者须确认输入编码符合该规则。
    Return an integer array unchanged when nonzero values are already +/-1.
    Otherwise positive group-ID changes start +1, repeats continue -1, nonpositive
    entries become 0 without resetting the previous ID. No channel/count aggregation;
    callers ensure the legacy coding fits these rules."""
    g = np.asarray(grouping, dtype=int)
    if g.size == 0:
        return g
    nz = g[g != 0]
    if nz.size == 0:
        return g
    if np.all(np.isin(nz, [-1, 1])):
        return g
    out = np.zeros_like(g)
    prev_gid = None
    for i, gid in enumerate(g):
        if gid <= 0:
            continue
        if prev_gid != int(gid):
            out[i] = 1
            prev_gid = int(gid)
        else:
            out[i] = -1
    return out


def _write_pha(pha: PhaBase, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """Write a PHA from an OGIP data method using the standard overwrite policy."""
    outp = Path(outpath)
    _reject_existing_file(outp, overwrite)
    return _write_pha_fits(pha, outp, overwrite=overwrite)


def _write_pha_fits(
    pha: PhaBase, outp: Path, *, overwrite: bool, integer_counts: bool = False,
    gti: tuple[np.ndarray, np.ndarray] | None = None, checksum: bool = False,
) -> Path:
    """Serialize selected OGIP PHA fields after the caller checks the output path."""
    cols: list[fits.Column] = []

    channels = np.asarray(pha.channels, dtype=int)
    counts = np.asarray(pha.counts, dtype=None if integer_counts else float)
    cols.append(fits.Column(name='CHANNEL', format='J', array=channels))
    rate_only = (
        pha.rate is not None
        and (pha.exposure is None or not np.isfinite(pha.exposure) or pha.exposure <= 0)
    )
    if rate_only and integer_counts:
        raise ValueError("Cannot write integer COUNTS from a rate-only PHA")
    if not rate_only:
        if integer_counts:
            if (not np.isfinite(counts).all() or np.any(counts < 0)
                    or np.any(counts > np.iinfo(np.int32).max) or np.any(counts != np.trunc(counts))):
                raise ValueError("Integer PHA COUNTS must be nonnegative 32-bit integers")
        cols.append(fits.Column(name='COUNTS', format='J' if integer_counts else 'E', array=counts))

    if getattr(pha, 'rate', None) is not None:
        cols.append(fits.Column(name='RATE', format='E', array=np.asarray(pha.rate, dtype=float)))
    if pha.stat_err is not None:
        cols.append(fits.Column(name='STAT_ERR', format='E', array=np.asarray(pha.stat_err, dtype=float)))
    if pha.quality is not None:
        cols.append(fits.Column(name='QUALITY', format='J', array=np.asarray(pha.quality, dtype=int)))
    if pha.grouping is not None:
        # 方法：GROUPING 列采用 OGIP 分组标记：+1=新分组起始道，-1=同组延续道，
        #       0=未分组/忽略；写出前把旧版"组号编码"归一化为该标记。
        # 参考：OGIP/92-007 "The OGIP Spectral File Format" §3.1.2
        #       （Grpg=+1 为新 bin 起始，-1 为延续，0 为未定义分组）。
        g = _normalize_grouping_to_flags(np.asarray(pha.grouping, dtype=int))
        cols.append(fits.Column(name='GROUPING', format='J', array=g))

    hdu_spec = fits.BinTableHDU.from_columns(cols, name='SPECTRUM')
    hdr = hdu_spec.header
    hdr['EXTNAME'] = 'SPECTRUM'
    hdr['HDUCLASS'] = 'OGIP'
    hdr['HDUCLAS1'] = 'SPECTRUM'
    hdr['CHANTYPE'] = str(getattr(pha.header, 'get', lambda *_: None)('CHANTYPE') or 'PI') if pha.header is not None else 'PI'

    # 通道编号三件套（HEASoft 6.37 heasp::pha 写入约定：总是写全）。
    # 优先用读入时解析的结构化字段；否则以本文件实际通道数组为准。
    # 方法：总是写出 TLMIN1=首道、TLMAX1=末道、DETCHANS=道数，并写
    #       HDUCLASS=OGIP、HDUCLAS1=SPECTRUM、CHANTYPE（见上方写出）。
    # 参考：HEASoft 6.37 heacore/heasp/pha.cxx pha::write（SPwriteKey：
    #       DETCHANS、TLMIN1=FirstChannel、TLMAX1=FirstChannel+DetChans-1，
    #       HDUCLASS="OGIP"、HDUCLAS1="SPECTRUM"、CHANTYPE）。
    if channels.size > 0:
        _tlmin1 = getattr(pha, 'tlmin', None)
        _tlmax1 = getattr(pha, 'tlmax', None)
        _detch = getattr(pha, 'det_chans', None)
        hdr['TLMIN1'] = int(_tlmin1 if _tlmin1 is not None else channels[0])
        hdr['TLMAX1'] = int(_tlmax1 if _tlmax1 is not None else channels[-1])
        hdr['DETCHANS'] = int(_detch if _detch is not None else channels.size)

    if pha.meta is not None and getattr(pha.meta, 'telescop', None) is not None:
        hdr['TELESCOP'] = str(pha.meta.telescop)
    elif pha.header is not None and 'TELESCOP' in pha.header:
        hdr['TELESCOP'] = str(pha.header['TELESCOP'])
    if pha.meta is not None and getattr(pha.meta, 'instrume', None) is not None:
        hdr['INSTRUME'] = str(pha.meta.instrume)
    elif pha.header is not None and 'INSTRUME' in pha.header:
        hdr['INSTRUME'] = str(pha.header['INSTRUME'])

    if pha.exposure is not None and np.isfinite(pha.exposure) and pha.exposure > 0:
        hdr['EXPOSURE'] = float(pha.exposure)
    if pha.backscal is not None:
        hdr['BACKSCAL'] = float(pha.backscal)
    if pha.areascal is not None:
        hdr['AREASCAL'] = float(pha.areascal)
    if getattr(pha, 'respfile', None) is not None:
        hdr['RESPFILE'] = str(pha.respfile)
    if getattr(pha, 'ancrfile', None) is not None:
        hdr['ANCRFILE'] = str(pha.ancrfile)

    if pha.header is not None:
        for k, v in dict(pha.header).items():
            key = str(k).upper()
            if key in hdr:
                continue
            if key in {'SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND'} or (rate_only and key in {'EXPOSURE', 'EXPTIME'}):
                continue
            try:
                hdr[key] = v
            except Exception:
                continue

    prih = fits.PrimaryHDU()
    if pha.header is not None:
        for key in ('TELESCOP', 'INSTRUME', 'OBS_ID', 'OBJECT'):
            if key in pha.header:
                try:
                    prih.header[key] = pha.header[key]
                except Exception:
                    pass
    if pha.meta is not None:
        if getattr(pha.meta, 'tstart', None) is not None:
            prih.header['TSTART'] = float(pha.meta.tstart)
        if getattr(pha.meta, 'tstop', None) is not None:
            prih.header['TSTOP'] = float(pha.meta.tstop)

    hdul = fits.HDUList([prih, hdu_spec])

    if getattr(pha, 'ebounds', None) is not None:
        ebounds = pha.ebounds
        if ebounds is not None and len(ebounds) == 3:
            ch_eb, emin, emax = ebounds
            cols_eb = [
                fits.Column(name='CHANNEL', format='J', array=np.asarray(ch_eb, dtype=int)),
                fits.Column(name='E_MIN', format='E', array=np.asarray(emin, dtype=float)),
                fits.Column(name='E_MAX', format='E', array=np.asarray(emax, dtype=float)),
            ]
            hdul.append(fits.BinTableHDU.from_columns(cols_eb, name='EBOUNDS'))

    if gti is not None:
        clock_keys = ("TSTART", "TSTOP", "EXPOSURE", "MJDREF", "MJDREFI", "MJDREFF",
                      "TIMESYS", "TIMEZERO", "TIMEZERI", "TIMEZERF", "TIMEUNIT", "TREFPOS", "TIMEREF")
        hdul.append(_gti_hdu(*gti, hdr, clock_keys, unit=hdr.get("TIMEUNIT")))
    hdul.writeto(outp, overwrite=overwrite, checksum=checksum)
    return outp


_Pha = TypeVar("_Pha", bound=PhaBase)


def read_spectrum(path: str | Path, pha_type: type[_Pha]) -> _Pha:
    """Decode one PHA and construct the supplied spectrum type."""
    path = Path(path)
    with fits.open(path) as h:
        hs = cast(Any, h["SPECTRUM"])
        ds = hs.data
        spectrum_columns = tuple(getattr(ds.columns, 'names', ()) or ())
        channels = np.asarray(ds["CHANNEL"], int)
        rate = np.asarray(ds["RATE"], float) if "RATE" in spectrum_columns else None
        counts = np.asarray(ds["COUNTS"], float) if "COUNTS" in spectrum_columns else None
        stat_err = np.asarray(ds["STAT_ERR"], float) if "STAT_ERR" in spectrum_columns else None
        header_map = cast(Any, hs.header)
        # 通道编号三件套：优先读文件声明，缺失时由通道数组回退。
        pha_tlmin = _opt_int(header_map.get("TLMIN1"))
        pha_tlmax = _opt_int(header_map.get("TLMAX1"))
        pha_det_chans = _opt_int(header_map.get("DETCHANS"))
        if channels.size > 0:
            if pha_tlmin is None:
                pha_tlmin = int(channels[0])
            if pha_tlmax is None:
                pha_tlmax = int(channels[-1])
            if pha_det_chans is None:
                pha_det_chans = int(channels.size)
        exposure = float(header_map.get("EXPOSURE", header_map.get("EXPTIME", np.nan)))
        if counts is None:
            if rate is None:
                raise ValueError("PHA SPECTRUM lacks both COUNTS and RATE columns")
            if np.isfinite(exposure) and exposure > 0:
                counts = np.asarray(rate, float) * float(exposure)
            else:
                counts = np.asarray(rate, float)
        backscal = float(header_map.get("BACKSCAL")) if "BACKSCAL" in header_map else None
        areascal = float(header_map.get("AREASCAL")) if "AREASCAL" in header_map else None
        quality = np.asarray(ds["QUALITY"], int) if "QUALITY" in spectrum_columns else None
        grouping = np.asarray(ds["GROUPING"], int) if "GROUPING" in spectrum_columns else None
        raw_spectrum_columns: Dict[str, np.ndarray] = {}
        for cn in spectrum_columns:
            try:
                raw_spectrum_columns[cn] = np.asarray(ds[cn])
            except Exception:
                continue

        ebounds = None
        ebounds_columns: tuple[str, ...] = ()
        if "EBOUNDS" in h:
            de = cast(Any, h["EBOUNDS"]).data
            ebounds_columns = tuple(getattr(de.columns, 'names', ()) or ())
            ebounds = (
                np.asarray(de["CHANNEL"], int),
                np.asarray(de["E_MIN"], float),
                np.asarray(de["E_MAX"], float),
            )

        header = dict(header_map)
        headers_dump = _collect_headers_dump(h)
        meta = _build_meta(headers_dump, header)

    respfile = None
    ancrfile = None
    try:
        if 'RESPFILE' in header and header.get('RESPFILE') not in (None, '', ' '):
            respfile = str(header.get('RESPFILE'))
    except Exception:
        respfile = None
    try:
        if 'ANCRFILE' in header and header.get('ANCRFILE') not in (None, '', ' '):
            ancrfile = str(header.get('ANCRFILE'))
    except Exception:
        ancrfile = None

    columns = spectrum_columns + tuple(name for name in ebounds_columns if name not in spectrum_columns)
    return pha_type(
        path=path,
        channels=channels,
        counts=counts,
        rate=rate,
        stat_err=stat_err,
        exposure=exposure,
        backscal=backscal,
        areascal=areascal,
        respfile=respfile,
        ancrfile=ancrfile,
        quality=quality,
        grouping=grouping,
        ebounds=ebounds,
        raw_spectrum_columns=raw_spectrum_columns,
        columns=columns,
        header=header,
        meta=meta,
        headers_dump=headers_dump,
        tlmin=pha_tlmin,
        tlmax=pha_tlmax,
        det_chans=pha_det_chans,
    )


class PhaWriter(_OgipWriter):
    def write(self, *, overwrite: bool = False) -> Path:
        return write_pha(self.data, self.outpath, overwrite=overwrite)


def write_pha(
    data: PhaBase, outpath: str | Path, *, overwrite: bool = False, integer_counts: bool = False,
    gti: tuple[np.ndarray, np.ndarray] | None = None, checksum: bool = False,
) -> Path:
    """Write a PHA, optionally with integer counts and an explicit GTI.

    GTI START/STOP use the same units, reference and offset as the spectrum
    header. Explicit encoding options construct the file from the data object.
    """
    path = Path(outpath)
    _reject_existing_file(path, overwrite)
    if not integer_counts and gti is None and not checksum and save_native(data, path, overwrite=overwrite):
        return path
    return _write_pha_fits(data, path, overwrite=overwrite, integer_counts=integer_counts,
                           gti=gti, checksum=checksum)


def channel_mask_from_ebounds(
    ebounds: tuple[np.ndarray, np.ndarray, np.ndarray],
    band: EnergyBand,
    ch_band: Optional[ChannelBand] = None,
) -> np.ndarray:
    """按能量交叠与可选通道范围选道 / Select channels overlapping an energy band.

    ebounds=(channel, e_lo, e_hi)；采用 e_hi>emin 且 e_lo<emax 的严格
    交叠规则，再按包含端点的 ch_band 限制。返回同形状 bool 数组。
    band 数值须与 EBOUNDS 已同单位；不读取 band 的单位字符串换算。
    Use e_hi>emin and e_lo<emax, then optional inclusive channel limits. Return
    boolean mask of matching shape. Band numbers must already match EBOUNDS
    units; the band's unit strings are not converted here."""
    ch, e_lo, e_hi = ebounds
    mask = (e_hi > float(band.emin)) & (e_lo < float(band.emax))
    if ch_band is not None:
        mask &= (ch >= int(ch_band.ch_lo)) & (ch <= int(ch_band.ch_hi))
    return mask
