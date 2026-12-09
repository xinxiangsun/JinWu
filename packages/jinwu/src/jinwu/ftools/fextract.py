"""Event spectrum extraction through HEASoft or an explicit Python fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from jinwu.ogip.events import EventData, extract_spectrum
from jinwu.ogip.extract import Backend, Region
from jinwu.ogip.spectrum import PhaData


def extract(path_or_ev: str | Path | EventData, *, region: Region | None = None,
            tmin: Optional[float] = None, tmax: Optional[float] = None,
            ch_min: Optional[int] = None, ch_max: Optional[int] = None,
            nbins: Optional[int] = None, channel_col: str = 'pi', backend: Backend = 'auto') -> PhaData:
    """从事件文件或 EventData 提取 PHA（返回 PhaData）。

    参数与行为尽量与 fextract 保持一致的简单子集。
    """
    return extract_spectrum(
        path_or_ev, region=region, tmin=tmin, tmax=tmax, ch_min=ch_min, ch_max=ch_max,
        nbins=nbins, channel_col=channel_col, backend=backend,
    )
