"""FITS readers and writers for effective areas and response matrices."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from typing import Any, TypeVar, cast

from astropy import units as u
from astropy.io import fits
import numpy as np

from jinwu.ogip.base import EnergyBand
from jinwu.ogip.response import ArfData, RmfData, RspData, Rsp2Data

from .fits import (
    _OgipReader,
    _OgipWriter,
    _build_meta,
    _collect_headers_dump,
    _column_keyword,
    _column_unit_scale,
    _matrix_area_scale,
    _opt_int,
    _reject_existing_file,
    _response_matrices,
)


def band_from_arf_bins(arf_path: str | Path, bin_lo: int = 81, bin_hi: int = 780) -> EnergyBand:
    """按 ARF 行号取能段 / Derive an energy band from ARF row indices.

    bin_lo/bin_hi 为包含端点的 1-based 行号，默认 81/780；分别取
    ENERG_LO 的下界与 ENERG_HI 的上界。只对下界负索引与上界过大作
    单侧截断，调用者须提供有效非空范围。返回 EnergyBand 并标记 keV，
    不读取 TUNIT 或自动转换能量单位。读取/索引异常向上传递。
    Use inclusive 1-based rows (defaults 81/780), selecting lower/upper energy
    edges. Only low-index underflow/high-index overflow are clipped on one side;
    callers ensure a valid nonempty range. Return EnergyBand labeled keV without
    TUNIT conversion. FITS/indexing errors propagate."""
    with fits.open(arf_path) as h:
        hd = cast(Any, h["SPECRESP"])
        d = hd.data
        elo = np.asarray(d["ENERG_LO"], float)
        ehi = np.asarray(d["ENERG_HI"], float)
    i0 = max(0, int(bin_lo) - 1)
    i1 = min(ehi.size - 1, int(bin_hi) - 1)
    emin = float(elo[i0])
    emax = float(ehi[i1])
    return EnergyBand(emin=emin, emin_unit="keV", emax=emax, emax_unit="keV")


class OgipArfReader(_OgipReader[ArfData]):
    """Lazy OGIP ARF reader; see read() for field semantics."""

    def read(self) -> ArfData:
        """读取 ARF 并缓存数据对象 / Read the SPECRESP ARF and cache ArfData.

        提取 ENERG_LO/HI、SPECRESP、头与元数据；裸数沿用文件单位约定，
        不做 TUNIT 换算。每次调用重新打开文件并替换 _data，不自动 validate。
        Read energy bounds, effective area and metadata using native file-unit values;
        no TUNIT conversion. Each call reopens the file and replaces _data without
        calling validate. Missing required extensions/columns and FITS errors propagate."""
        with fits.open(self.path) as h:
            hd = cast(Any, h["SPECRESP"])
            d = hd.data
            columns = tuple(getattr(d.columns, 'names', ()) or ())
            energ_lo = np.asarray(d["ENERG_LO"], float)
            energ_hi = np.asarray(d["ENERG_HI"], float)
            specresp = np.asarray(d["SPECRESP"], float)
            header = dict(cast(Any, hd.header))
            headers_dump = _collect_headers_dump(h)
            meta = _build_meta(headers_dump, header)

        self._data = ArfData(
            path=self.path,
            energ_lo=energ_lo,
            energ_hi=energ_hi,
            specresp=specresp,
            columns=columns,
            header=header,
            meta=meta,
            headers_dump=headers_dump,
            hduvers=(str(header.get("HDUVERS")).strip() or None) if header.get("HDUVERS") is not None else None,
        )
        return self._data


_Response = TypeVar('_Response', RmfData, RspData)


def _read_response_matrix(
    path: Path,
    hdul: fits.HDUList,
    matrix: fits.BinTableHDU,
    cls: type[_Response],
    *,
    read_matrix: bool,
) -> _Response:
    matrix_columns = tuple(matrix.columns.names)
    header = dict(matrix.header)
    headers_dump = _collect_headers_dump(hdul)
    meta = _build_meta(headers_dump, header)
    area_scale = _matrix_area_scale(header) if cls is RspData else None
    if cls is RspData and area_scale is None:
        raise ValueError(f"{path}: MATRIX is not identified as a full response (HDUCLAS3=FULL or area units required)")
    response = cls(
        path=path,
        matrix_loaded=read_matrix,
        header=header,
        headers_dump=headers_dump,
        meta=meta,
        hduvers=str(header['HDUVERS']).strip() if 'HDUVERS' in header else None,
        det_chans=_opt_int(header.get('DETCHANS')),
    )

    def energy(data, col_header: dict[str, Any], column: str) -> np.ndarray:
        values = np.asarray(data[column], dtype=float)
        return values * _column_unit_scale(col_header, column, u.keV) if cls is RspData else values

    if read_matrix:
        dm = matrix.data
        response.energ_lo = energy(dm, header, 'ENERG_LO')
        response.energ_hi = energy(dm, header, 'ENERG_HI')
        response.matrix = np.asarray(dm['MATRIX'], dtype=object)
        for attr, name in (('n_grp', 'N_GRP'), ('f_chan', 'F_CHAN'), ('n_chan', 'N_CHAN')):
            if name in matrix_columns:
                setattr(response, attr, np.asarray(dm[name]))
        if area_scale is not None and area_scale != 1.0:
            response.matrix = response.matrix * area_scale

    ebounds_columns: tuple[str, ...] = ()
    label_origin = None
    if 'EBOUNDS' in hdul:
        bounds = cast(fits.BinTableHDU, hdul['EBOUNDS'])
        de = bounds.data
        bounds_header = dict(bounds.header)
        ebounds_columns = tuple(bounds.columns.names)
        channel = np.asarray(de['CHANNEL'])
        if cls is RspData and (np.any(~np.isfinite(channel)) or np.any(channel != np.trunc(channel))):
            raise ValueError(f"{path}: RSP EBOUNDS requires integer CHANNEL labels")
        response.channel = np.asarray(channel, dtype=int)
        response.e_min = energy(de, bounds_header, 'E_MIN')
        response.e_max = energy(de, bounds_header, 'E_MAX')
        label_origin = int(response.channel[0]) if response.channel.size else None
        if response.det_chans is None:
            response.det_chans = _opt_int(bounds_header.get('DETCHANS'))
            if response.det_chans is None:
                response.det_chans = int(response.channel.size)
    elif cls is RspData:
        raise ValueError(f"{path}: RSP requires EBOUNDS")
    # Fermi GBM starts its sparse groups at 1 even when EBOUNDS starts at 0.
    # Other files fall back to the first EBOUNDS label, never the smallest
    # populated group (leading zero probabilities are normal).
    origin_card = _column_keyword(header, 'F_CHAN', 'TLMIN')
    origin = _opt_int(origin_card)
    if cls is RspData and origin_card is not None and (origin is None or float(origin_card) != origin):
        raise ValueError(f"{path}: RSP requires an integer F_CHAN TLMIN")
    if origin is None:
        origin = 1 if str(meta.instrume).strip().upper() == 'GBM' else label_origin
    if isinstance(response, RspData):
        response.f_chan_origin = origin
        response.tlmin = label_origin
    else:
        response.tlmin = origin
    response.columns = matrix_columns + tuple(name for name in ebounds_columns if name not in matrix_columns)
    return response


def _read_single_response(path: Path, cls: type[_Response], *, read_matrix: bool) -> _Response:
    with fits.open(path) as hdul:
        matrices = _response_matrices(hdul)
        if not matrices:
            raise KeyError(f"{path}: no MATRIX or SPECRESP MATRIX extension")
        if len(matrices) != 1:
            raise ValueError(f"{path}: found {len(matrices)} MATRIX extensions; use read_rsp2 and select one response")
        return _read_response_matrix(path, hdul, matrices[0], cls, read_matrix=read_matrix)


class OgipRmfReader(_OgipReader[RmfData]):
    """Lazy reader for single-matrix RMFs and legacy single-file response callers."""

    def read(self, *, read_matrix: bool = True) -> RmfData:
        """Return a single matrix and optional EBOUNDS in native FITS units.

        With read_matrix=False, read only headers and EBOUNDS; matrix and
        incident-energy arrays remain empty. Multiple matrices require read_rsp2.
        This compatibility path does not distinguish redistribution and full responses.
        """
        response = _read_single_response(self.path, RmfData, read_matrix=read_matrix)
        self._data = response
        return response


class ArfReader(OgipArfReader):
    pass


class RmfReader(OgipRmfReader):
    pass


class RspReader(_OgipReader[RspData]):
    """Lazy reader for a single area-inclusive response."""

    def read(self, *, read_matrix: bool = True) -> RspData:
        """Read data in keV and cm² or only headers and EBOUNDS."""
        response = _read_single_response(self.path, RspData, read_matrix=read_matrix)
        self._data = response
        return response


class ArfWriter(_OgipWriter):
    """OGIP ARF writer; see write() for retained fields."""

    def write(self, *, overwrite: bool = False) -> Path:
        """写 ARF 的选定响应字段 / Write selected ARF fields to SPECRESP FITS.

        写 ENERG_LO/HI、SPECRESP 的 32-bit 浮点列与响应分类头，保留部分
        仪器字段；不换单位、不积分或重采样响应。父目录须已存在，默认
        禁止覆盖；返回输出 Path。不是原 ARF 所有扩展/头卡的无损复制。
        Write 32-bit energy/area columns and selected response/instrument metadata,
        without unit conversion/integration/rebinning. Parents must exist; default
        rejects overwrite. Return Path, not a lossless copy of every original card/HDU."""
        outp = self.outpath
        self._reject_existing(overwrite)
        arf = self.data
        cols = [
            fits.Column(name='ENERG_LO', format='E', array=np.asarray(arf.energ_lo, dtype=float)),
            fits.Column(name='ENERG_HI', format='E', array=np.asarray(arf.energ_hi, dtype=float)),
            fits.Column(name='SPECRESP', format='E', array=np.asarray(arf.specresp, dtype=float)),
        ]
        hdu = fits.BinTableHDU.from_columns(cols, name='SPECRESP')
        # 方法：ARF 写出列序 ENERG_LO/ENERG_HI/SPECRESP（32 位浮点）与关键字集
        #       EXTNAME=SPECRESP、HDUCLASS=OGIP、HDUCLAS1=RESPONSE、
        #       HDUCLAS2=SPECRESP、HDUVERS 缺省 1.1.0，与 heasp 写出约定一致。
        # 参考：HEASoft 6.37 heacore/heasp/arf.cxx arf::write（ttype 依次为
        #       ENERG_LO/ENERG_HI/SPECRESP，SPwriteKey HDUCLASS="OGIP"、
        #       HDUCLAS1="RESPONSE"、HDUCLAS2="SPECRESP"、HDUVERS="1.1.0"）；
        #       格式定义 CAL/GEN/92-002（ARF = SPECRESP 扩展）。
        hdu.header['EXTNAME'] = 'SPECRESP'
        hdu.header['HDUCLASS'] = 'OGIP'
        hdu.header['HDUCLAS1'] = 'RESPONSE'
        hdu.header['HDUCLAS2'] = 'SPECRESP'
        hdu.header['HDUVERS'] = str(getattr(arf, 'hduvers', None) or '1.1.0')
        if arf.header is not None:
            for key in ('TELESCOP', 'INSTRUME', 'DETNAM', 'FILTER'):
                if key in arf.header:
                    try:
                        hdu.header[key] = arf.header[key]
                    except Exception:
                        pass
        prih = fits.PrimaryHDU()
        hdul = fits.HDUList([prih, hdu])
        hdul.writeto(outp, overwrite=overwrite)
        return outp


class RmfWriter(_OgipWriter):
    """OGIP RMF writer; see write() for matrix semantics."""

    def write(self, *, overwrite: bool = False) -> Path:
        """写 RMF 的稀疏分组结构 / Write response groups and matrix rows to FITS.

        能量用 E，F_CHAN/N_CHAN 用可变长 PJ，MATRIX 用可变长 PE；
        写通道边界与组/元素统计头，满足字段时附 EBOUNDS。不会归一化
        矩阵或验证有效面积语义；保留部分源头，不保留全部任意扩展。
        Use E energy columns, variable-length PJ groups and PE matrix rows, adding
        channel/group-count metadata and available EBOUNDS. Do not normalize the matrix
        or validate area semantics. Preserve selected headers, not arbitrary extensions.

        父目录不自动创建，overwrite=False 拒绝已有文件；返回输出 Path，
        I/O 与字段形状错误上抛。浮点写出可能降低到 32-bit 精度。
        Parents are not created, overwrite=False rejects existing targets. Return Path;
        I/O/shape errors propagate and float storage can reduce precision to 32-bit."""
        outp = self.outpath
        self._reject_existing(overwrite)
        rmf = self.data
        if isinstance(rmf, RspData):
            raise TypeError("Use write_rsp for an area-inclusive RspData")
        if not rmf.matrix_loaded:
            raise ValueError("Writing an RMF requires read_matrix=True")

        def _vla_array(values: np.ndarray | list[Any] | tuple[Any, ...] | None, dtype: Any) -> np.ndarray:
            """规范化可变长 FITS 行 / Build object-array rows for variable-length FITS columns.

            None 转空 object 数组，缺失行转指定 dtype 空数组，其他行至少一维。
            不检查每行长度与 N_CHAN/N_GRP 一致性。
            None becomes empty object array; absent rows become empty typed arrays and
            others at least 1-D. No N_CHAN/N_GRP row-length consistency check."""
            if values is None:
                return np.asarray([], dtype=object)
            seq = np.asarray(values, dtype=object)
            out: list[np.ndarray] = []
            for item in seq:
                if item is None:
                    out.append(np.asarray([], dtype=dtype))
                else:
                    out.append(np.atleast_1d(np.asarray(item, dtype=dtype)))
            return np.asarray(out, dtype=object)

        cols: list[fits.Column] = [
            fits.Column(name='ENERG_LO', format='E', array=np.asarray(rmf.energ_lo, dtype=float)),
            fits.Column(name='ENERG_HI', format='E', array=np.asarray(rmf.energ_hi, dtype=float)),
        ]
        if rmf.n_grp is not None:
            cols.append(fits.Column(name='N_GRP', format='J', array=np.asarray(rmf.n_grp, dtype=int)))
        if rmf.f_chan is not None:
            cols.append(fits.Column(name='F_CHAN', format='PJ()', array=_vla_array(rmf.f_chan, int)))
        if rmf.n_chan is not None:
            cols.append(fits.Column(name='N_CHAN', format='PJ()', array=_vla_array(rmf.n_chan, int)))
        cols.append(fits.Column(name='MATRIX', format='PE()', array=_vla_array(rmf.matrix, float)))

        hdu_mat = fits.BinTableHDU.from_columns(cols, name='MATRIX')
        hdu_mat.header['EXTNAME'] = 'MATRIX'
        hdu_mat.header['HDUCLASS'] = 'OGIP'
        hdu_mat.header['HDUCLAS1'] = 'RESPONSE'
        hdu_mat.header['HDUCLAS2'] = 'RSP_MATRIX'

        # 响应矩阵统计与通道约定键（对齐 HEASoft 6.37 heasp::rmf 写入约定），
        # 供下游工具的 F_CHAN+N_CHAN vs TLMIN+DETCHANS 一致性校验使用。
        # 方法：写出 DETCHANS=通道数、NUMGRP=ΣN_GRP（每行组数之和）、
        #       NUMELT=矩阵元素总数、TLMINn=F_CHAN 列首道。
        # 参考：HEASoft 6.37 heacore/heasp/rmf.cxx rmf::write（SPwriteKey
        #       DETCHANS、NUMGRP、NUMELT、TLMIN4=FirstChannel）与
        #       heacore/heasp/rmf.h（NumberTotalGroups=Σ每行组数、
        #       NumberTotalElements=Σ矩阵元素数）。
        n_det = getattr(rmf, 'det_chans', None)
        if n_det is None:
            if rmf.e_min is not None:
                n_det = int(np.asarray(rmf.e_min).size)
            elif rmf.channel is not None:
                n_det = int(np.asarray(rmf.channel).size)
        if n_det is not None:
            hdu_mat.header['DETCHANS'] = int(n_det)
        if rmf.n_grp is not None:
            hdu_mat.header['NUMGRP'] = int(np.sum(np.asarray(rmf.n_grp, dtype=int)))
        try:
            mat = rmf.matrix
            if isinstance(mat, np.ndarray) and mat.dtype == object:
                n_elt = int(sum(int(np.size(row)) for row in mat))
            else:
                n_elt = int(np.size(mat))
            hdu_mat.header['NUMELT'] = n_elt
        except Exception:
            pass
        # F_CHAN 的 TLMIN（0 基/1 基约定）：优先用读入时解析的结构化字段，
        # 其次沿用源文件声明，否则从 F_CHAN 列最小值推断。
        tlmin4 = getattr(rmf, 'tlmin', None)
        if tlmin4 is None and rmf.header is not None:
            for k, v in dict(rmf.header).items():
                ku = str(k).upper()
                if ku.startswith('TLMIN') and ku != 'TLMIN1':
                    try:
                        tlmin4 = int(v)
                        break
                    except Exception:
                        pass
        if tlmin4 is None and rmf.f_chan is not None:
            try:
                fc = rmf.f_chan
                if isinstance(fc, np.ndarray) and fc.dtype == object:
                    vals = np.concatenate([np.atleast_1d(np.asarray(r, dtype=int)) for r in fc if np.size(r) > 0])
                else:
                    vals = np.atleast_1d(np.asarray(fc, dtype=int))
                if vals.size > 0:
                    tlmin4 = int(vals.min())
            except Exception:
                pass
        f_chan_column = (hdu_mat.columns.names.index('F_CHAN') + 1) if 'F_CHAN' in hdu_mat.columns.names else None
        if tlmin4 is not None and f_chan_column is not None:
            hdu_mat.header[f'TLMIN{f_chan_column}'] = tlmin4

        # 源 header 透传（与 PhaWriter 同策略；已写入的键不被覆盖）
        if rmf.header is not None:
            for k, v in dict(rmf.header).items():
                key = str(k).upper()
                if key in hdu_mat.header or (key.startswith('TLMIN') and key[5:].isdigit()):
                    continue
                if key in {'SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND'}:
                    continue
                try:
                    hdu_mat.header[key] = v
                except Exception:
                    continue

        prih = fits.PrimaryHDU()
        hdul = fits.HDUList([prih, hdu_mat])

        if rmf.channel is not None and rmf.e_min is not None and rmf.e_max is not None:
            cols_eb = [
                fits.Column(name='CHANNEL', format='J', array=np.asarray(rmf.channel, dtype=int)),
                fits.Column(name='E_MIN', format='E', array=np.asarray(rmf.e_min, dtype=float)),
                fits.Column(name='E_MAX', format='E', array=np.asarray(rmf.e_max, dtype=float)),
            ]
            hdul.append(fits.BinTableHDU.from_columns(cols_eb, name='EBOUNDS'))

        hdul.writeto(outp, overwrite=overwrite)
        return outp


def read_arf(path) -> ArfData:
    """读取本地 ARF，返回 ``ArfData``。例如 ``arf = jw.read_arf("source.arf")``。

    ``arf.energ_lo``、``arf.energ_hi`` 是入射光子能量上下界，``arf.specresp`` 是
    对应的有效面积。裸数沿用文件单位。配合 RMF 使用时核对入射能量网格，
    选探测器通道时查看 RMF 的 EBOUNDS。
    """
    return OgipArfReader(path).read()


def read_rmf(path: str | Path, *, read_matrix: bool = True) -> RmfData:
    """读取本地响应，返回 ``RmfData``。默认载入矩阵。

    仅查通道边界可用 ``rmf = jw.read_rmf("source.rmf", read_matrix=False)``。
    ``rmf.channel``、``rmf.e_min`` 和 ``rmf.e_max`` 按 EBOUNDS 的通道顺序返回，
    能量单位沿用 FITS 文件。缺少 EBOUNDS 时这三项均为 ``None``。
    若要折叠已含有效面积的单份 RSP，请用 ``jw.read_rsp``。
    """
    return OgipRmfReader(path).read(read_matrix=read_matrix)


def read_rsp(path: str | Path, *, read_matrix: bool = True) -> RspData:
    """读取一份已含有效面积的响应，返回 ``RspData``。

    用 ``rsp = jw.read_rsp("source.rsp")`` 读取响应矩阵（cm²）及能量网格（keV）。
    ``read_matrix=False`` 适合只查通道信息，调用 ``rsp.fold`` 时需要完整矩阵。
    多个时段的矩阵请用 ``jinwu.io.read_rsp2`` 读取，再按观测时段选择。
    """
    return RspReader(path).read(read_matrix=read_matrix)


def read_rsp2(path: str | Path) -> Rsp2Data:
    """Read ordered full responses with per-MATRIX TSTART/TSTOP in the FITS clock."""
    path = Path(path)
    with fits.open(path) as hdul:
        matrices = _response_matrices(hdul)
        if not matrices:
            raise ValueError(f"{path}: RSP2 has no MATRIX extensions")
        try:
            tstart = np.array([float(hdu.header['TSTART']) for hdu in matrices])
            tstop = np.array([float(hdu.header['TSTOP']) for hdu in matrices])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: every RSP2 MATRIX requires TSTART/TSTOP") from exc
        responses = tuple(
            _read_response_matrix(path, hdul, hdu, RspData, read_matrix=True)
            for hdu in matrices
        )
        first = responses[0]
        meta = first.meta
        reference = ('timesys', 'timeunit', 'mjdref', 'timezero', 'trefpos')
        if any(
            getattr(response.meta, key) != getattr(meta, key)
            for response in responses[1:] for key in reference
        ):
            raise ValueError(f"{path}: RSP2 MATRIX extensions have inconsistent time references")
        return Rsp2Data(
            path=path,
            header=first.headers_dump.primary,
            meta=replace(meta, tstart=float(tstart[0]), tstop=float(np.max(tstop))),
            headers_dump=first.headers_dump,
            responses=responses,
            tstart=tstart,
            tstop=tstop,
        )


def write_arf(data: ArfData, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """写对应 OGIP 数据 / Construct ArfWriter and write selected object fields.

    返回 outpath 的 Path，overwrite 默认 False；不创建父目录。具体列、
    精度及头字段保留范围见 writer；不是任意原始 FITS 的无损复制。
    Return output Path, default overwrite=False, without creating parents. Refer
    to the writer for columns, precision and metadata preservation; this is not
    a lossless copy of an arbitrary original FITS. Errors propagate."""
    return ArfWriter(data, outpath).write(overwrite=overwrite)


def write_rmf(data: RmfData, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """写对应 OGIP 数据 / Construct RmfWriter and write selected object fields.

    返回 outpath 的 Path，overwrite 默认 False；不创建父目录。具体列、
    精度及头字段保留范围见 writer；不是任意原始 FITS 的无损复制。
    Return output Path, default overwrite=False, without creating parents. Refer
    to the writer for columns, precision and metadata preservation; this is not
    a lossless copy of an arbitrary original FITS. Errors propagate."""
    return RmfWriter(data, outpath).write(overwrite=overwrite)


def _copy_rsp_header(values: dict[str, Any]) -> fits.Header:
    """Retain metadata, letting Astropy regenerate structural and column cards."""
    header = fits.Header()
    for key, value in values.items():
        if (
            key in {'SIMPLE', 'XTENSION', 'BITPIX', 'EXTEND', 'PCOUNT', 'GCOUNT',
                    'TFIELDS', 'THEAP', 'CHECKSUM', 'DATASUM'}
            or re.fullmatch(r'NAXIS[0-9]*|T(TYPE|FORM|UNIT|SCAL|ZERO|NULL|DIM|DISP|MIN|MAX)[0-9]+', key)
        ):
            continue
        if key in ('COMMENT', 'HISTORY', ''):
            for line in str(value).splitlines():
                header.append((key, line))
        else:
            header[key] = value
    return header


def _rsp_matrix_hdu(response: RspData, name: str) -> fits.BinTableHDU:
    dense = response.dense_matrix
    n_e, n_ch = dense.shape
    origin = response.f_chan_origin
    if origin is None:
        assert response.channel is not None
        origin = int(response.channel[0])
    values: np.ndarray | list[np.ndarray]
    if response.n_grp is None:
        n_grp = np.ones(n_e, dtype=np.int32)
        first = [np.array([origin], dtype=np.int32)] * n_e
        widths = [np.array([n_ch], dtype=np.int32)] * n_e
        values = dense
    else:
        assert response.f_chan is not None and response.n_chan is not None
        n_grp = response.n_grp
        first = [np.atleast_1d(starts)[:n] for n, starts in zip(n_grp, response.f_chan)]
        widths = [np.atleast_1d(counts)[:n] for n, counts in zip(n_grp, response.n_chan)]
        values = [
            np.atleast_1d(row)[:int(np.sum(width))]
            for row, width in zip(response.matrix, widths)
        ]
    columns = [
        fits.Column(name='ENERG_LO', format='D', unit='keV', array=response.energ_lo),
        fits.Column(name='ENERG_HI', format='D', unit='keV', array=response.energ_hi),
        fits.Column(name='N_GRP', format='J', array=n_grp),
        fits.Column(name='F_CHAN', format='PJ()', array=first),
        fits.Column(name='N_CHAN', format='PJ()', array=widths),
        fits.Column(name='MATRIX', format='PD()', unit='cm2', array=values),
    ]
    header = _copy_rsp_header(response.header)
    header.update({
        'HDUCLASS': 'OGIP', 'HDUCLAS1': 'RESPONSE', 'HDUCLAS2': 'RSP_MATRIX',
        'HDUCLAS3': 'FULL', 'HDUVERS': response.hduvers or '1.3.0',
        'DETCHANS': n_ch, 'NUMEBINS': n_e,
        'NUMGRP': int(np.sum(n_grp)), 'NUMELT': sum(len(row) for row in values),
    })
    hdu = fits.BinTableHDU.from_columns(columns, header=header, name=name)
    hdu.header['TLMIN4'] = origin
    return hdu


def _write_rsp_fits(data: RspData | Rsp2Data, outpath: str | Path, *, overwrite: bool) -> Path:
    outp = Path(outpath)
    _reject_existing_file(outp, overwrite)
    if isinstance(data, Rsp2Data):
        data._check_windows()
        responses = data.responses
        matrix_hdus = [_rsp_matrix_hdu(response, 'SPECRESP MATRIX') for response in responses]
        for i, (hdu, start, stop) in enumerate(zip(matrix_hdus, data.tstart, data.tstop), start=1):
            hdu.header['TSTART'] = float(start)
            hdu.header['TSTOP'] = float(stop)
            hdu.header['EXTVER'] = i
            hdu.header['RSP_NUM'] = i
    else:
        responses = (data,)
        matrix_hdus = [_rsp_matrix_hdu(data, 'MATRIX')]

    first = responses[0]
    dump = data.headers_dump
    primary_header = _copy_rsp_header(dump.primary if dump is not None else {})
    primary_header['DRM_NUM'] = len(responses)
    if 'FILENAME' in primary_header:
        primary_header['FILENAME'] = outp.name
    if isinstance(data, Rsp2Data):
        primary_header['TSTART'] = float(data.tstart[0])
        primary_header['TSTOP'] = float(np.max(data.tstop))
    meta = data.meta
    if meta is not None:
        for keyword, value in (
            ('TIMESYS', meta.timesys), ('TIMEUNIT', meta.timeunit),
            ('TIMEZERO', meta.timezero), ('TREFPOS', meta.trefpos),
        ):
            if value is not None and keyword not in primary_header:
                primary_header[keyword] = value
        if meta.mjdref is not None and not {'MJDREF', 'MJDREFI', 'MJDREFF'} & set(primary_header):
            primary_header['MJDREF'] = meta.mjdref
    primary = fits.PrimaryHDU(header=primary_header)

    ext = next((ext for ext in dump.extensions if ext.name.upper() == 'EBOUNDS'), None) if dump else None
    bounds_header = _copy_rsp_header(ext.header if ext is not None else {})
    assert first.channel is not None and first.e_min is not None and first.e_max is not None
    columns = [
        fits.Column(name='CHANNEL', format='J', array=first.channel),
        fits.Column(name='E_MIN', format='D', unit='keV', array=first.e_min),
        fits.Column(name='E_MAX', format='D', unit='keV', array=first.e_max),
    ]
    bounds_header.update({
        'HDUCLASS': 'OGIP', 'HDUCLAS1': 'RESPONSE', 'HDUCLAS2': 'EBOUNDS',
        'HDUVERS': bounds_header.get('HDUVERS', '1.2.0'), 'DETCHANS': first.channel.size,
        'CHANTYPE': bounds_header.get('CHANTYPE', first.header.get('CHANTYPE', 'PI')),
    })
    bounds = fits.BinTableHDU.from_columns(columns, header=bounds_header, name='EBOUNDS')
    bounds.header['TLMIN1'] = int(first.channel[0])
    bounds.header['TLMAX1'] = int(first.channel[-1])
    with fits.HDUList([primary, bounds, *matrix_hdus]) as hdul:
        hdul.writeto(outp, overwrite=overwrite, checksum=True)
    return outp


def write_rsp(data: RspData, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """Write a full response matrix and EBOUNDS in cm² and keV."""
    if not isinstance(data, RspData):
        raise TypeError("write_rsp requires RspData")
    return _write_rsp_fits(data, outpath, overwrite=overwrite)


def write_rsp2(data: Rsp2Data, outpath: str | Path, *, overwrite: bool = False) -> Path:
    """Write ordered full responses with shared EBOUNDS and FITS time metadata."""
    if not isinstance(data, Rsp2Data):
        raise TypeError("write_rsp2 requires Rsp2Data")
    return _write_rsp_fits(data, outpath, overwrite=overwrite)
