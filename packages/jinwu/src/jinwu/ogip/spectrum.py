"""OGIP pulse-height spectra."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Self, TypeVar

import numpy as np

from .base import PhaBase
from .validation import OgipSpectrumBase, ValidationReport

__all__ = ["PhaData"]

_PhaT = TypeVar("_PhaT", bound=PhaBase)


class PhaData(PhaBase):
    """Concrete PHA data class with local behavior implementation."""

    def save(
        self, outpath: str | Path | None = None, *, overwrite: bool = False,
        directory: str | Path | None = None, prefix: str | None = None,
        label: str | None = None, role: str = "all",
    ) -> Path:
        """Save this spectrum, keeping native extensions if it is unchanged."""
        from jinwu.io.product import product_path
        from jinwu.io.spectrum import write_pha

        path = product_path("spectrum", outpath, source=getattr(self, "_extraction_source", self.path),
                            directory=directory, prefix=prefix, label=label, role=role)
        return write_pha(self, path, overwrite=overwrite)

    def validate(self) -> ValidationReport:  # type: ignore[override]
        # 委托基类（含 REQUIRED_KEYS/列/EXPOSURE/HDUCLAS1/HDUVERS 检查），
        # 此处只补通道三件套自洽检查。
        rpt = OgipSpectrumBase.validate(self)
        # 通道三件套自洽（heasp 约定）：TLMAX1 = TLMIN1 + DETCHANS - 1
        if self.tlmin is not None and self.tlmax is not None and self.det_chans is not None:
            expect = int(self.tlmin) + int(self.det_chans) - 1
            if int(self.tlmax) != expect:
                rpt.add('ERROR', 'INCONSISTENT_CHANNEL_KEYS',
                        f"TLMAX1={self.tlmax} but TLMIN1={self.tlmin} + DETCHANS={self.det_chans} "
                        f"implies {expect}.")
        rpt.ok = len(rpt.errors()) == 0
        return rpt

    @property
    def count_rate(self) -> Optional[np.ndarray]:
        if self.rate is not None:
            return np.asarray(self.rate, dtype=float)
        if self.exposure and self.exposure > 0:
            return self.counts / self.exposure
        return None

    def plot(self, **kwargs):
        from jinwu.plotting.libogip import _render_spectrum

        return _render_spectrum(self, **kwargs)

    def slice(
        self,
        *,
        emin: Optional[float] = None,
        emax: Optional[float] = None,
        ch_lo: Optional[int] = None,
        ch_hi: Optional[int] = None,
    ) -> Self:
        return slice_pha(self, emin=emin, emax=emax, ch_lo=ch_lo, ch_hi=ch_hi)

    def group(
        self,
        grouptype: str,
        groupscale: float | None = None,
        *,
        channel_range: tuple[int, int] | None = None,
        background: PhaBase | str | Path | None = None,
        response: str | Path | None = None,
        template: PhaBase | str | Path | None = None,
    ) -> Self:
        """Group a Type I PHA with HEASoft while retaining its native channels.

        Use min/bmin/optmin for minimum counts, constant for a fixed number of
        channels, snmin/optsnmin for signal-to-noise, opt for optimal grouping,
        or file to copy flags from a template PHA. Channel limits are inclusive.
        Background and response use this spectrum's file references when needed
        and omitted. A template must be supplied for file grouping.
        """
        from .grouping import group_spectrum

        return group_spectrum(
            self, grouptype, groupscale, channel_range=channel_range,
            background=background, response=response, template=template,
        )

    def group_python(
        self,
        *,
        min_counts: Optional[float] = None,
        groupfile: Optional[str] = None,
        rebin: bool = False,
        outfile: Optional[str] = None,
        overwrite: bool = False,
    ) -> Self:
        """Set grouping flags with the legacy in-memory implementation."""
        if rebin:
            raise ValueError("Use pha.group() for OGIP grouping flags or "
                             "jinwu.ftools.ftrbnpha.rebin_pha() to merge channels physically.")
        from jinwu.ogip.grouping import group_pha_python

        result = group_pha_python(self, min_counts=min_counts, groupfile=groupfile)
        if outfile is not None:
            from jinwu.io.spectrum import write_pha

            write_pha(result, outfile, overwrite=overwrite)
        return result

    grppha = group_python

    def group_by_min_counts(self, min_counts: float) -> np.ndarray:
        from jinwu.ogip.grouping import compute_grouping_by_min_counts

        return compute_grouping_by_min_counts(self.counts, min_counts)


def slice_pha(
    pha: _PhaT,
    *,
    emin: Optional[float] = None,
    emax: Optional[float] = None,
    ch_lo: Optional[int] = None,
    ch_hi: Optional[int] = None,
) -> _PhaT:
    """按能量或道范围筛选 PHA，返回新实例。

    参数
    - pha: 输入 PHA 数据
    - emin/emax: 能量范围(keV); 需 ebounds 存在
    - ch_lo/ch_hi: 道范围（优先级低于能量）

    返回
    - 新的 PhaData 实例

    English
    Filter PHA by energy (needs ebounds) or channel range; returns new instance.
    """
    mask = np.ones(pha.channels.size, dtype=bool)

    if emin is not None or emax is not None:
        if pha.ebounds is None:
            raise ValueError(
                "Energy-based slicing requires EBOUNDS; use ch_lo/ch_hi instead."
            )
        ch, e_lo, e_hi = pha.ebounds
        if emin is not None:
            mask &= (e_hi > float(emin))
        if emax is not None:
            mask &= (e_lo < float(emax))

        # ebounds 与 channels 对齐
        idx_map = {int(c): i for i, c in enumerate(pha.channels)}
        sel_ch = ch[mask]
        sel_idx = np.array(
            [idx_map[int(c)] for c in sel_ch if int(c) in idx_map],
            dtype=int
        )
    else:
        if ch_lo is not None:
            mask &= (pha.channels >= int(ch_lo))
        if ch_hi is not None:
            mask &= (pha.channels <= int(ch_hi))
        sel_idx = np.where(mask)[0]

    sliced_ebounds = None
    if pha.ebounds is not None:
        eb_ch, eb_lo, eb_hi = (np.asarray(part) for part in pha.ebounds)
        lookup = {int(channel): index for index, channel in enumerate(eb_ch)}
        selected = np.asarray(pha.channels)[sel_idx]
        if any(int(channel) not in lookup for channel in selected):
            raise ValueError("EBOUNDS does not cover every selected PHA channel")
        eb_idx = np.asarray([lookup[int(channel)] for channel in selected], dtype=int)
        sliced_ebounds = (eb_ch[eb_idx], eb_lo[eb_idx], eb_hi[eb_idx])

    pha_cls = type(pha)
    return pha_cls(
        path=pha.path,
        channels=pha.channels[sel_idx],
        counts=pha.counts[sel_idx],
        stat_err=pha.stat_err[sel_idx] if pha.stat_err is not None else None,
        exposure=pha.exposure,
        backscal=pha.backscal,
        areascal=pha.areascal,
        quality=pha.quality[sel_idx] if pha.quality is not None else None,
        grouping=pha.grouping[sel_idx] if pha.grouping is not None else None,
        ebounds=sliced_ebounds,
        header=pha.header,
        meta=pha.meta,
        headers_dump=pha.headers_dump,
    )
