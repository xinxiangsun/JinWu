"""简化的 ftgrouppha 功能：按最小计数合并通道（grouping）。

提供 `group_min_counts(pha: PhaData, min_counts:int) -> PhaData`。

对齐 HEASoft 6.37 语义（`heasptools/ftgrouppha/ftgrouppha.cxx` →
`heacore/heasp/grouping.cxx grouping::loadMin` + `pha.cxx pha::setGrouping`）：

- 完整组：从左到右贪心累计，一旦组内计数和 >= min_counts 立即封组（与
  loadMin 的 "sum >= Minimum 即 -1 封组" 一致）。
- 尾组（未达阈值的剩余通道）：HEASoft 不把它们并成一组好数据，而是每个
  尾通道各自单列一组（GROUPING=1）并标 QUALITY=2（坏数据），拟合时被忽略。
  本实现因 PhaData 是物理合并模型，等价处理为：每个尾通道保持独立一箱，
  quality 强制 >= 2。
- 组质量：HEASoft `pha::rebinChannels` 的折叠规则是"组内任一通道质量非零，
  整组即坏"；这里先对尾通道强制 2，再按组首质量起步、其后最后一个非零成员
  覆盖的规则折叠（`grppha.fold_group_quality`），无 quality 输入时为 0。
"""
from __future__ import annotations

import numpy as np
from ..core.data import PhaData
from .grppha import _load_min_groups, _sum_group_columns, fold_group_quality

# 参考：HEASoft 6.37 heasptools/ftgrouppha/ftgrouppha.cxx（getMinCountsGrouping
#       → grouping::loadMin；setGrouping 应用分组并把坏通道强制自成组）；
#       heacore/heasp/grouping.cxx grouping::loadMin（尾组：istart..Last 全部
#       GROUPING=1 且 QUALITY=2）；heacore/heasp/pha.cxx pha::setGrouping /
#       pha::rebinChannels（"任一成员质量非零则整组坏"的折叠规则）。
def group_min_counts(pha: PhaData, min_counts: int) -> PhaData:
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
    gid_arr = np.zeros(ch.size, dtype=int)
    for gid, members in enumerate(groups, start=1):
        gid_arr[np.asarray(members, dtype=int)] = gid
    gids = np.arange(1, len(groups) + 1, dtype=int)

    new_channels, new_counts = _sum_group_columns(ch, cnt, gid_arr, gids)
    new_stat_err = np.sqrt(new_counts)  # Poisson: var ~ counts

    # 尾通道强制 QUALITY=2（HEASoft loadMin），再按 rebinChannels 规则折叠
    per_ch_quality = qual_arr.copy()
    per_ch_quality[tail_start:] = 2
    new_quality = fold_group_quality(per_ch_quality, gid_arr, gids)

    return PhaData(path=pha.path, channels=new_channels,
                   counts=new_counts, stat_err=new_stat_err,
                   exposure=pha.exposure, backscal=pha.backscal, areascal=pha.areascal,
                   quality=new_quality, grouping=None, ebounds=pha.ebounds, header=pha.header,
                   meta=pha.meta, headers_dump=pha.headers_dump, columns=pha.columns)
