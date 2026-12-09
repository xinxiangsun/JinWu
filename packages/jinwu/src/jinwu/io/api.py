"""Typed concrete readers and dispatch across supported FITS product kinds."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union, cast, overload

import numpy as np

from jinwu.ogip.base import ChannelBand, EnergyBand
from jinwu.ogip.events import EventData
from jinwu.ogip.lightcurve import LightcurveData
from jinwu.ogip.response import ArfData, RmfData, RspData, Rsp2Data
from jinwu.ogip.spectrum import PhaData

from .events import read_event, write_evt
from .fits import OgipKind, _OgipReader, guess_ogip_kind
from .lightcurve import read_curve, write_lc
from .response import read_arf, read_rmf, read_rsp, read_rsp2, write_arf, write_rmf, write_rsp, write_rsp2
from .spectrum import channel_mask_from_ebounds, read_spectrum, write_pha


class OgipPhaReader(_OgipReader[PhaData]):
    """Lazy OGIP PHA reader; see read() for count/rate semantics."""

    def read(self) -> PhaData:
        """读取 PHA 通道谱 / Read and cache a PHA channel spectrum.

        要求 SPECTRUM/CHANNEL 与 COUNTS 或 RATE；保留 STAT_ERR、分组、质量
        及比例字段和可选 EBOUNDS。仅有 RATE 时，正有限 EXPOSURE 用于换算
        counts=rate*exposure；曝光无效时 counts 暂存 RATE 数值，不能当原始
        Poisson 计数。STAT_ERR 不在此自动按 rate/counts 的表示换算。
        Require SPECTRUM/CHANNEL and COUNTS or RATE; retain errors, grouping, quality,
        scales and optional EBOUNDS. RATE-only data become counts with valid positive
        exposure; otherwise counts retains rate numbers and must not be treated as raw
        Poisson counts. STAT_ERR is not converted between representations here.

        返回缓存的 PhaData；响应路径字符串保留，不自动读取背景或响应；
        重复调用重新读取，不自动运行 validate，FITS/字段错误上抛。
        Return/cache PhaData; response path strings do not load those files. Each call
        rereads disk without validate; FITS/required-field errors propagate."""
        self._data = read_spectrum(self.path, PhaData)
        return self._data


    def select_by_band(
        self,
        band: EnergyBand,
        rmf_chan_band: Optional[ChannelBand] = ChannelBand(51, 399),
    ) -> tuple[np.ndarray, np.ndarray]:
        """按能段与通道约束返回谱 / Return selected channels and stored count values.

        有 EBOUNDS 时按严格能量交叠及可选通道范围筛选，再匹配 PHA 通道。
        无 EBOUNDS 时仅用通道约束，band 不起能量筛选作用；默认通道 51..399，
        不是通用仪器能段。返回 (channels, counts) 数组，不更新缓存谱。
        With EBOUNDS use energy overlap and optional inclusive channel bounds, then
        match PHA channels. Without EBOUNDS only channel limits apply; band is ignored.
        Default 51..399 is a legacy range, not a universal energy calibration. Return
        channels/stored counts without changing the cached spectrum."""
        if self._data is None:
            _ = self.read()
        d = self._data
        assert d is not None
        if d.ebounds is not None:
            mask = channel_mask_from_ebounds(d.ebounds, band, rmf_chan_band)
            ch_all = d.ebounds[0]
            idx_map = {int(c): i for i, c in enumerate(d.channels)}
            sel_channels = ch_all[mask]
            sel_idx = np.array([idx_map[c] for c in sel_channels if c in idx_map], dtype=int)
            return d.channels[sel_idx], d.counts[sel_idx]
        if rmf_chan_band is None:
            return d.channels, d.counts
        mask = (d.channels >= rmf_chan_band.ch_lo) & (d.channels <= rmf_chan_band.ch_hi)
        return d.channels[mask], d.counts[mask]


class OgipLightcurveReader(_OgipReader[LightcurveData]):
    """Lazy OGIP lightcurve reader; see read() for time semantics."""

    def read(self) -> LightcurveData:
        """读取光变并构造相对时间 / Read a lightcurve with relative-time fields.

        寻找含 TIME 的表，time=TIME-TIME[0]，timezero=TIMEZERO+TIME[0]。
        TIMEDEL 列与 TIMEPIXR 同时存在时，读取显式逐箱边界；传统标量
        TIMEDEL 保留 TIME 为左边缘的解释，缺省箱宽用时间差中位数。
        Find a TIME table, set time=TIME-TIME[0] and timezero=TIMEZERO+TIME[0].
        Decode explicit bin geometry when TIMEDEL column and TIMEPIXR are present.
        Preserve the historical left-edge TIME convention for scalar-only TIMEDEL;
        infer a missing bin width from median sample spacing. Native XSELECT
        uses its declared TIMEPIXR, FRACEXP, and GTI clock.
        No TUNIT conversion; callers establish seconds/time reference.

        RATE 优先作为主 value；COUNTS 缺失时用 RATE*dt 生成。ERROR 按主
        表示解释，counts/rate 转换使用 dt；bin_exposure 则优先裁剪后的
        FRACEXP*bin_width，否则 bin_width。此读取步骤不做原生死时间校正。
        Prefer RATE as primary value, deriving absent counts as RATE*dt. ERROR follows
        that representation; count/rate conversion uses dt. Bin exposure uses clipped
        FRACEXP*width or width. No native-event-deadtime correction is performed.

        返回并缓存 LightcurveData。带显式逐箱时间信息的产品同步重定基
        GTI；旧版标量格式仍返回 GTI 表中的数值。
        Repeat calls reread disk and return/cache LightcurveData. Shift GTIs for
        explicit per-bin time products; preserve the historical raw GTI values
        for scalar-only products. Missing bin width or mission conversion may raise."""
        self._data = read_curve(self.path, LightcurveData)
        return self._data


class OgipEventReader(_OgipReader[EventData]):
    """Lazy OGIP event reader; see read() for event/GTI semantics."""

    def read(self) -> EventData:
        """读取事件及原始列 / Read events, raw columns and relative-time GTI.

        寻找 TIME 表，time=TIME-TIME[0]，timezero=TIMEZERO+TIME[0]；保留
        原始列，并按候选名字映射坐标、能量及通道，不由 PI 推断能量单位。
        支持的 GTI START/STOP 同减 TIME[0]；TIMEZERO 绝对对象按任务转换，
        未知任务可能兼容回退 Unix，不能据此认证时间系统。
        Find a TIME table, form relative times and shifted timezero; preserve raw
        columns and candidate coordinate/energy/channel mappings without PI calibration.
        Shift supported GTI START/STOP by TIME[0]. Mission absolute conversion may
        fall back to Unix for unknown missions, which does not certify the time system.

        返回缓存 EventData；不排序事件、不应用 GTI 事件筛选或死时间校正。
        重复调用重新读文件，可选字段失败可能成为 None，必需字段错误上抛。
        Return/cache EventData without sorting, GTI filtering or deadtime correction.
        Each call rereads; optional field failures may become None, required ones raise."""
        self._data = read_event(self.path, EventData)
        return self._data


class LightcurveReader(OgipLightcurveReader):
    pass


OgipData = Union[ArfData, RmfData, RspData, Rsp2Data, PhaData, LightcurveData, EventData]


OgipWritableData = OgipData


@overload
def readfits(path, kind: Literal['rsp']) -> RspData: ...


@overload
def readfits(path, kind: Literal['rsp2']) -> Rsp2Data: ...


@overload
def readfits(path, kind: Literal['arf']) -> ArfData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


@overload
def readfits(path, kind: Literal['rmf']) -> RmfData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


@overload
def readfits(path, kind: Literal['pha']) -> PhaData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


@overload
def readfits(path, kind: Literal['lc']) -> LightcurveData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


@overload
def readfits(path, kind: Literal['evt']) -> EventData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


@overload
def readfits(path, kind: None = ...) -> OgipData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    ...


def readfits(path, kind: Optional[OgipKind] = None) -> OgipData:
    """按指定或猜测类型读 OGIP / Read an OGIP product by explicit or inferred kind.

    path 为本地路径，kind 可为 arf/rmf/rsp/rsp2/pha/lc/evt；None 委托 guess_ogip_kind。
    返回相应数据类，具体读入、单位与时间契约见各 reader；不自动 validate。
    非法 kind 抛 ValueError，FITS/读取异常上抛。重载声明仅提供静态返回类型。
    Use local path and optional arf/rmf/rsp/rsp2/pha/lc/evt kind; None delegates to guessing.
    Return the corresponding data class using that reader's unit/time conventions,
    without validate. Unknown kind raises ValueError; read errors propagate.
    Overload declarations provide static return types only."""
    k = kind or guess_ogip_kind(path)
    if k == 'arf':
        return read_arf(path)
    if k == 'rmf':
        return read_rmf(path)
    if k == 'rsp':
        return read_rsp(path)
    if k == 'rsp2':
        return read_rsp2(path)
    if k == 'pha':
        return read_pha(path)
    if k == 'lc':
        return read_lc(path)
    if k == 'evt':
        return read_evt(path)
    raise ValueError(f"Unknown OGIP kind: {k}")


def read_pha(path) -> PhaData:
    """读取对应 OGIP 数据 / Construct OgipPhaReader and return its read() result.

    path 为本地文件，单位、时间和错误条件遵循该 reader；不额外 validate。
    Use a local path with that reader's unit/time/error contract. No extra validate
    call, network fetch or persistent reader object is returned."""
    return OgipPhaReader(path).read()


def read_lc(path) -> LightcurveData:
    """读取对应 OGIP 数据 / Construct OgipLightcurveReader and return its read() result.

    path 为本地文件，单位、时间和错误条件遵循该 reader；不额外 validate。
    Use a local path with that reader's unit/time/error contract. No extra validate
    call, network fetch or persistent reader object is returned."""
    return OgipLightcurveReader(path).read()


def read_evt(path) -> EventData:
    """读取对应 OGIP 数据 / Construct OgipEventReader and return its read() result.

    path 为本地文件，单位、时间和错误条件遵循该 reader；不额外 validate。
    Use a local path with that reader's unit/time/error contract. No extra validate
    call, network fetch or persistent reader object is returned."""
    return OgipEventReader(path).read()


@overload
def writefits(data: PhaData, outpath: str | Path, kind: Literal['pha'], *, overwrite: bool = ...) -> Path:
    """按类型委托 OGIP 写出 / Dispatch OGIP writing by an explicit or object kind.

    kind 优先；None 对 PhaData 用 pha，其他读取 data.kind。不运行类型转换，
    强制不匹配 kind 可能在具体 writer 报错。overwrite 默认 False。
    返回 Path，不创建父目录；选择性写出，不保证原始文件无损往返。
    Prefer explicit kind; otherwise PhaData implies pha and other objects use their
    kind field. No conversion is performed; mismatched explicit kinds can fail in
    the writer. Default overwrite=False. Return Path without parent creation; these
    writers are selective, not lossless original-file round trips."""
    ...


@overload
def writefits(data: OgipWritableData, outpath: str | Path, kind: None = ..., *, overwrite: bool = ...) -> Path:
    """按类型委托 OGIP 写出 / Dispatch OGIP writing by an explicit or object kind.

    kind 优先；None 对 PhaData 用 pha，其他读取 data.kind。不运行类型转换，
    强制不匹配 kind 可能在具体 writer 报错。overwrite 默认 False。
    返回 Path，不创建父目录；选择性写出，不保证原始文件无损往返。
    Prefer explicit kind; otherwise PhaData implies pha and other objects use their
    kind field. No conversion is performed; mismatched explicit kinds can fail in
    the writer. Default overwrite=False. Return Path without parent creation; these
    writers are selective, not lossless original-file round trips."""
    ...


@overload
def writefits(data: OgipWritableData, outpath: str | Path, kind: Literal['arf', 'rmf', 'rsp', 'rsp2', 'lc', 'evt'], *, overwrite: bool = ...) -> Path:
    """按类型委托 OGIP 写出 / Dispatch OGIP writing by an explicit or object kind.

    kind 优先；None 对 PhaData 用 pha，其他读取 data.kind。不运行类型转换，
    强制不匹配 kind 可能在具体 writer 报错。overwrite 默认 False。
    返回 Path，不创建父目录；选择性写出，不保证原始文件无损往返。
    Prefer explicit kind; otherwise PhaData implies pha and other objects use their
    kind field. No conversion is performed; mismatched explicit kinds can fail in
    the writer. Default overwrite=False. Return Path without parent creation; these
    writers are selective, not lossless original-file round trips."""
    ...


def writefits(
    data: OgipWritableData,
    outpath: str | Path,
    kind: Optional[OgipKind] = None,
    *,
    overwrite: bool = False,
) -> Path:
    """按类型委托 OGIP 写出 / Dispatch OGIP writing by an explicit or object kind.

    kind 优先；None 对 PhaData 用 pha，其他读取 data.kind。不运行类型转换，
    强制不匹配 kind 可能在具体 writer 报错。overwrite 默认 False。
    返回 Path，不创建父目录；选择性写出，不保证原始文件无损往返。
    Prefer explicit kind; otherwise PhaData implies pha and other objects use their
    kind field. No conversion is performed; mismatched explicit kinds can fail in
    the writer. Default overwrite=False. Return Path without parent creation; these
    writers are selective, not lossless original-file round trips."""
    k = kind
    if k is None:
        if isinstance(data, PhaData):
            k = 'pha'
        else:
            k = cast(Optional[OgipKind], getattr(data, 'kind', None))
    if k == 'pha':
        return write_pha(cast(PhaData, data), outpath, overwrite=overwrite)
    if k == 'arf':
        return write_arf(cast(ArfData, data), outpath, overwrite=overwrite)
    if k == 'rmf':
        return write_rmf(cast(RmfData, data), outpath, overwrite=overwrite)
    if k == 'rsp':
        return write_rsp(cast(RspData, data), outpath, overwrite=overwrite)
    if k == 'rsp2':
        return write_rsp2(cast(Rsp2Data, data), outpath, overwrite=overwrite)
    if k == 'lc':
        return write_lc(cast(LightcurveData, data), outpath, overwrite=overwrite)
    if k == 'evt':
        return write_evt(cast(EventData, data), outpath, overwrite=overwrite)
    raise ValueError(f"Unknown writefits kind: {k!r}")
