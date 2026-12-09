"""Channel grouping for OGIP pulse-height spectra."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple, TypeVar

import numpy as np

from jinwu.integrations.heasoft_grouping import (
    _BACKGROUND_MODES, _RESPONSE_MODES, _grouping_mode, _grouping_scale, group_pha_file,
)

from .base import PhaBase

_PhaT = TypeVar("_PhaT", bound=PhaBase)


def _grouping_input(pha: PhaBase, temporary: Path) -> tuple[Path, bool]:
    """Reuse a native spectrum only when it represents the current object."""
    from jinwu.io.product import _state, save_native
    from jinwu.io.spectrum import read_spectrum, write_pha

    if save_native(pha, temporary, overwrite=False):
        return temporary, True
    if pha.path is not None and (path := Path(pha.path).expanduser()).is_file():
        try:
            original = read_spectrum(path, type(pha))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        else:
            if _state(pha) == _state(original):
                return path, True
    return write_pha(pha, temporary), False


def _linked_grouping_file(pha: PhaBase, reference: object) -> Path | None:
    if reference is None or str(reference).strip().upper() in {"", "NONE", "NULL"}:
        return None
    path = Path(str(reference)).expanduser()
    if path.is_absolute() or pha.path is None:
        return path
    return Path(pha.path).expanduser().parent / path


def group_spectrum(
    pha: _PhaT, grouptype: str, groupscale: float | None = None, *,
    channel_range: tuple[int, int] | None = None,
    background: PhaBase | str | Path | None = None,
    response: str | Path | None = None,
    template: PhaBase | str | Path | None = None,
) -> _PhaT:
    """Group a spectrum using its current data and the HEASoft Type I modes."""
    from jinwu.io.product import retain_native
    from jinwu.io.spectrum import read_spectrum

    mode = _grouping_mode(grouptype)
    _grouping_scale(mode, groupscale)
    if background is None and mode in _BACKGROUND_MODES:
        background = _linked_grouping_file(pha, pha.get_keyword_ci("BACKFILE"))
    if response is None and mode in _RESPONSE_MODES:
        response = _linked_grouping_file(pha, pha.respfile or pha.get_keyword_ci("RESPFILE"))

    with TemporaryDirectory(prefix="jinwu-group-") as directory:
        work = Path(directory)
        source, native = _grouping_input(pha, work / "source.pha")
        if isinstance(background, PhaBase):
            background, _ = _grouping_input(background, work / "background.pha")
        if isinstance(template, PhaBase):
            template, _ = _grouping_input(template, work / "template.pha")
        target = work / "grouped.pha"
        outcome = group_pha_file(source, target, mode, groupscale, channel_range=channel_range,
                                 background=background, response=response, template=template)
        if not outcome["success"]:
            raise RuntimeError(f"PHA grouping failed: {outcome.get('error') or outcome['message']}")

        result = read_spectrum(target, PhaBase)
        # Preserve the caller's arrays and subclass fields. The temporary FITS
        # representation may use different storage types.
        raw = dict(pha.raw_spectrum_columns or {})
        for name in ("GROUPING", "QUALITY"):
            if result.raw_spectrum_columns is not None:
                raw[name] = result.raw_spectrum_columns[name]
        grouped = replace(
            pha, grouping=result.grouping, quality=result.quality,
            columns=tuple(dict.fromkeys((*pha.columns, *result.columns))),
            raw_spectrum_columns=raw, header=result.header,
        )
        if native:
            grouped.headers_dump = result.headers_dump
            if hasattr(grouped, "__dict__"):
                retain_native(grouped, target)
        if (source_path := getattr(pha, "_extraction_source", None)) is not None:
            setattr(grouped, "_extraction_source", source_path)
        return grouped


# 方法：min-counts 分组——从左到右贪心累计，组内和一旦 >= min_counts 立即封组；
#       末尾累计不足 min_counts 的"尾组"通道各自单列一组（GROUPING=1）并标
#       QUALITY=2（坏数据），而不是并成一个正常组（HEASoft grouping::loadMin：
#       `for i in istart..Last: m_groupingFlag[i]=1; m_qualityFlag[i]=2`）。
# 参考：HEASoft 6.37 heacore/heasp/grouping.cxx grouping::loadMin；
#       heasptools/ftgrouppha/ftgrouppha.cxx（getMinCountsGrouping 调用路径）；
#       heacore/heasp/pha.cxx pha::setGrouping（坏通道强制自成组、质量取最坏）。
def _load_min_groups(counts: np.ndarray, min_counts: float) -> tuple[list[list[int]], int]:
    """Return greedy loadMin groups and the start of the incomplete tail."""
    counts = np.asarray(counts, dtype=float)
    groups: list[list[int]] = []
    current: list[int] = []
    accumulated = 0.0
    for index, value in enumerate(counts):
        current.append(index)
        accumulated += float(value)
        if accumulated >= float(min_counts):
            groups.append(current)
            current = []
            accumulated = 0.0
    tail_start = int(counts.size) - len(current) if current else int(counts.size)
    groups.extend([index] for index in current)
    return groups, tail_start


def _min_counts_grouping(counts: np.ndarray, min_counts: float) -> tuple[np.ndarray, int]:
    """Return OGIP GROUPING flags and the incomplete tail's first channel index."""
    counts = np.asarray(counts, dtype=float)
    groups, tail_start = _load_min_groups(counts, min_counts)
    grouping = np.zeros(counts.size, dtype=int)
    for members in groups:
        grouping[members[0]] = 1
        for index in members[1:]:
            grouping[index] = -1
    return grouping, tail_start


def _min_counts_quality(size: int, tail_start: int, quality: np.ndarray | None = None) -> np.ndarray:
    """Apply the loadMin tail flag, preserving higher input QUALITY values."""
    tail_quality = np.zeros(size, dtype=int)
    tail_quality[tail_start:] = 2
    if quality is None:
        return tail_quality
    return np.maximum(np.asarray(quality, dtype=int).ravel(), tail_quality)


def compute_grouping_by_min_counts(counts: np.ndarray, min_counts: float) -> np.ndarray:
    """Compute grouping array given per-channel `counts` and `min_counts`.

    Returns an OGIP-style integer array `grouping` of same length as `counts`, where
    `1` marks the start of a group, `-1` marks continuation in the same group,
    and `0` means channel ignored (not produced by this function).

    Algorithm: greedy left-to-right accumulate counts until >= min_counts,
    then start a new group. Channels of the final incomplete group (sum <
    min_counts) each form their own single-channel group — HEASoft marks them
    QUALITY=2 via :func:`min_counts_group_quality`; use that companion to fold
    the tail flag into a QUALITY column.
    """
    grouping, _ = _min_counts_grouping(counts, min_counts)
    return grouping


def min_counts_group_quality(counts: np.ndarray, min_counts: float) -> np.ndarray:
    """Per-channel QUALITY flags accompanying :func:`compute_grouping_by_min_counts`.

    Channels of the final incomplete group (sum < min_counts) get QUALITY=2
    (bad); all others get 0 — the loadMin tail rule. Combine with any input
    per-channel quality via element-wise max before folding into output bins.
    """
    counts = np.asarray(counts, dtype=float)
    _groups, tail_start = _load_min_groups(counts, min_counts)
    return _min_counts_quality(counts.size, tail_start)


def fold_group_quality(per_channel_quality: np.ndarray | None, gid_arr: np.ndarray,
                       gids: np.ndarray) -> np.ndarray | None:
    """Fold per-channel quality into per-group quality (HEASoft rebinChannels rule).

    Group quality starts as the start channel's quality; any later member with
    a non-zero quality overrides it (last non-zero wins — "any input element
    making up a bin has bad quality then the whole bin does"). Returns None if
    the input quality is None or its length mismatches the grouping array.
    """
    if per_channel_quality is None:
        return None
    q = np.asarray(per_channel_quality, dtype=int).ravel()
    if q.size != np.asarray(gid_arr).size:
        return None
    out = np.zeros(np.asarray(gids).size, dtype=int)
    for row, gid in enumerate(np.asarray(gids).ravel()):
        members = q[np.asarray(gid_arr) == int(gid)]
        if members.size == 0:
            continue
        qg = int(members[0])
        for m in members[1:]:
            if m != 0:
                qg = int(m)
        out[row] = qg
    return out


def _sum_group_columns(channels: np.ndarray, counts: np.ndarray,
                       gid_arr: np.ndarray, gids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse channels into groups: first member channel and summed counts.

    Shared by the PHA rebin paths that merge existing channels. Error
    propagation, EBOUNDS and quality handling stay with each caller because
    they differ between those paths.
    """
    ch = np.asarray(channels, dtype=int)
    cnt = np.asarray(counts, dtype=float)
    gid_a = np.asarray(gid_arr, dtype=int)
    out_ch = np.empty(np.asarray(gids).size, dtype=int)
    out_cnt = np.empty(np.asarray(gids).size, dtype=float)
    for row, gid in enumerate(np.asarray(gids).ravel()):
        mask = gid_a == int(gid)
        out_ch[row] = int(ch[mask][0])
        out_cnt[row] = float(np.sum(cnt[mask]))
    return out_ch, out_cnt


def _derived_pha(pha: _PhaT, *, channels: np.ndarray, counts: np.ndarray,
                 stat_err: Optional[np.ndarray],
                 ebounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
                 quality: Optional[np.ndarray] = None,
                 grouping: Optional[np.ndarray] = None,
                 columns: Optional[Tuple[str, ...]] = None) -> _PhaT:
    """Build a regrouped PHA, preserving the metadata grouping/rebin paths keep.

    Copies `path`, `exposure`, `backscal`, `areascal`, `header`, `meta`,
    `headers_dump` and (by default) `columns`. RATE, response/ancillary files,
    raw columns and channel keys (TLMIN/TLMAX/DETCHANS) deliberately stay at
    their defaults. EBOUNDS is caller-supplied because the physical paths either
    keep it, drop it, or aggregate it; `columns=None` keeps `pha.columns`.
    """
    return type(pha)(
        path=pha.path, channels=channels, counts=counts, stat_err=stat_err,
        exposure=pha.exposure, backscal=pha.backscal, areascal=pha.areascal,
        quality=quality, grouping=grouping, ebounds=ebounds, header=pha.header,
        meta=pha.meta, headers_dump=pha.headers_dump,
        columns=pha.columns if columns is None else columns,
    )


def read_groupfile(path: str | Path) -> List[Tuple[int, int]]:
    """Read a simple groupfile containing `start end` channel ranges (inclusive).

    Lines starting with '#' ignored. Returns a list of (start, end) tuples.
    """
    p = Path(path)
    out: List[Tuple[int, int]] = []
    with p.open('r') as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                a = int(parts[0])
                b = int(parts[1])
            except Exception:
                continue
            if b < a:
                a, b = b, a
            out.append((a, b))
    return out


def _grouping_from_ranges(channels: np.ndarray, ranges: List[Tuple[int, int]]) -> np.ndarray:
    """Create OGIP-style grouping flags from explicit ranges; channels outside ranges get 0."""
    ch = np.asarray(channels, dtype=int)
    g = np.zeros(ch.size, dtype=int)
    for a, b in ranges:
        mask = (ch >= int(a)) & (ch <= int(b))
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        g[idx] = -1
        g[idx[0]] = 1
    return g


def _group_flags_to_ids(grouping: np.ndarray) -> np.ndarray:
    """Convert grouping (OGIP flags or legacy gid encoding) to 1-based group IDs."""
    g = np.asarray(grouping, dtype=int)
    if g.size == 0:
        return g
    nz = g[g != 0]
    if nz.size == 0:
        return np.zeros_like(g)
    is_flag = np.all(np.isin(nz, [-1, 1]))
    out = np.zeros_like(g)
    if is_flag:
        gid = 0
        for i, val in enumerate(g):
            if val == 0:
                out[i] = 0
            elif val == 1:
                gid += 1
                out[i] = gid
            elif val == -1:
                out[i] = gid if gid > 0 else 0
        return out
    # legacy group-id encoding already
    return np.where(g > 0, g, 0)


def group_pha_python(
    pha: _PhaT,
    *,
    min_counts: float | None = None,
    groupfile: str | Path | None = None,
    rebin: bool = False,
) -> _PhaT:
    """Set OGIP flags or physically merge an in-memory PHA using Python."""
    ch = np.asarray(pha.channels, dtype=int)
    cnt = np.asarray(pha.counts, dtype=float)
    tail_start = None

    if groupfile is not None:
        ranges = read_groupfile(groupfile)
        grouping = _grouping_from_ranges(ch, ranges)
    elif min_counts is not None:
        grouping, tail_start = _min_counts_grouping(cnt, min_counts)
    else:
        raise ValueError('Either min_counts or groupfile must be provided')

    # attach grouping into result
    if not rebin:
        out_quality = pha.quality
        if tail_start is not None:
            out_quality = _min_counts_quality(grouping.size, tail_start, out_quality)
        # produce PhaData with same channels but grouping array filled
        newpha = type(pha)(path=pha.path, channels=pha.channels, counts=pha.counts,
                         stat_err=pha.stat_err, exposure=pha.exposure, backscal=pha.backscal,
                         areascal=pha.areascal, quality=out_quality, grouping=grouping,
                         ebounds=pha.ebounds, header=pha.header, meta=pha.meta, headers_dump=pha.headers_dump, columns=pha.columns)
        return newpha

    # rebin: collapse channels into groups
    gid_arr = _group_flags_to_ids(grouping)
    gids = np.unique(gid_arr[gid_arr > 0])
    new_channels, new_counts = _sum_group_columns(ch, cnt, gid_arr, gids)
    new_stat = np.sqrt(new_counts)

    # 组质量折叠（rebinChannels 规则）
    per_ch_quality = pha.quality
    if tail_start is not None:
        per_ch_quality = _min_counts_quality(grouping.size, tail_start, per_ch_quality)
    new_quality = fold_group_quality(per_ch_quality, gid_arr, gids)

    newpha = _derived_pha(pha, channels=np.asarray(new_channels, dtype=int),
                          counts=np.asarray(new_counts, dtype=float),
                          stat_err=np.asarray(new_stat, dtype=float),
                          quality=new_quality, grouping=None, ebounds=None,
                          columns=('CHANNEL', 'COUNTS'))

    return newpha


# 参考：HEASoft 6.37 heasptools/ftgrouppha/ftgrouppha.cxx（getMinCountsGrouping
#       → grouping::loadMin；setGrouping 应用分组并把坏通道强制自成组）；
#       heacore/heasp/grouping.cxx grouping::loadMin（尾组：istart..Last 全部
#       GROUPING=1 且 QUALITY=2）；heacore/heasp/pha.cxx pha::setGrouping /
#       pha::rebinChannels（"任一成员质量非零则整组坏"的折叠规则）。
def group_min_counts_python(pha: _PhaT, min_counts: int) -> _PhaT:
    """Physically merge a PHA object by minimum counts using NumPy."""
    if min_counts <= 0:
        return pha

    ch = np.asarray(pha.channels, dtype=int)
    cnt = np.asarray(pha.counts, dtype=float)
    if ch.size == 0:
        return pha

    qual = pha.quality
    qual_arr = (np.zeros(ch.size, dtype=int) if qual is None
                else np.asarray(qual, dtype=int).ravel())
    if qual_arr.size != ch.size:  # 输入 quality 长度异常时按无质量处理
        qual_arr = np.zeros(ch.size, dtype=int)

    # 贪心分组：组内和 >= min_counts 即封组；尾通道各自单列一组（loadMin 语义）
    groups, tail_start = _load_min_groups(cnt, min_counts)
    qual_arr = qual_arr.copy()
    qual_arr[tail_start:] = 2
    new_channels = np.empty(len(groups), dtype=int)
    new_counts = np.empty(len(groups), dtype=float)
    new_quality = np.empty(len(groups), dtype=int)
    for row, members in enumerate(groups):
        first, stop = members[0], members[-1] + 1
        new_channels[row] = ch[first]
        new_counts[row] = cnt[first:stop].sum()
        quality = qual_arr[first:stop]
        flagged = np.flatnonzero(quality)
        new_quality[row] = quality[flagged[-1]] if flagged.size else 0

    new_stat_err = np.sqrt(new_counts)  # Poisson: var ~ counts
    return _derived_pha(pha, channels=new_channels, counts=new_counts,
                        stat_err=new_stat_err, quality=new_quality, grouping=None,
                        ebounds=pha.ebounds)
