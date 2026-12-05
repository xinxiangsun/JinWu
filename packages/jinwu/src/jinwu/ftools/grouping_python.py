"""Explicit Python implementations of PHA grouping and physical rebinning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jinwu.ogip.data import PhaData
from jinwu.ogip.grouping import group_min_counts_python, group_pha_python
from jinwu.ogip.io import read_pha, write_pha as write_pha_core

__all__ = ["grppha_python", "group_min_counts_python", "write_grouped_pha"]


def write_grouped_pha(pha: PhaData, outpath: str | Path, grouping: np.ndarray, *, overwrite: bool = False) -> Path:
    """Write grouped PHA by delegating to unified `core.io.write_pha`."""
    grouped = PhaData(
        path=pha.path,
        channels=pha.channels,
        counts=pha.counts,
        rate=pha.rate,
        stat_err=pha.stat_err,
        exposure=pha.exposure,
        backscal=pha.backscal,
        areascal=pha.areascal,
        respfile=pha.respfile,
        ancrfile=pha.ancrfile,
        quality=pha.quality,
        grouping=np.asarray(grouping, dtype=int),
        ebounds=pha.ebounds,
        raw_spectrum_columns=pha.raw_spectrum_columns,
        header=pha.header,
        meta=pha.meta,
        headers_dump=pha.headers_dump,
        columns=pha.columns,
    )
    return write_pha_core(grouped, outpath, overwrite=overwrite)


def grppha_python(
    input_pha: str | Path | PhaData,
    *,
    outfile: str | Path | None = None,
    min_counts: float | None = None,
    groupfile: str | Path | None = None,
    rebin: bool = False,
    overwrite: bool = False,
) -> PhaData:
    """Run the Python minimum-count or grouping-file path, optionally writing FITS."""
    pha = read_pha(input_pha) if isinstance(input_pha, (str, Path)) else input_pha
    result = group_pha_python(pha, min_counts=min_counts, groupfile=groupfile, rebin=rebin)
    if outfile is not None:
        write_pha_core(result, outfile, overwrite=overwrite)
    return result
