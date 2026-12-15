# JinWu 多仪器协同观测

`jinwu-coordination` 把多台仪器的观测区间画在同一条时间轴上。每台仪器一行，横条间的空白对应观测间隔。

从仓库根目录安装当前源码。

```bash
python -m pip install -e './packages/jinwu[coordination]' -e ./packages/jinwu-coordination
```

```python
import astropy.units as u
from jinwu.time import Time
from jinwu.coordination import plot_coverage_timeline
from jinwu.plotting.plotstyle import save_figure

t0 = Time("2026-01-01T00:00:00", scale="utc")  # 示意零点
windows = {
    "Swift/BAT": [(t0 - 40*u.s, t0 + 60*u.s)],
    "SVOM/ECLAIRs": [(t0 - 25*u.s, t0 + 90*u.s)],
    "Fermi/GBM": [(t0 - 45*u.s, t0 + 20*u.s), (t0 + 45*u.s, t0 + 105*u.s)],
    "SVOM/GRM": [(t0 + 10*u.s, t0 + 80*u.s)],
}

fig, ax = plot_coverage_timeline(windows, t0=t0, figsize=(8, 3))
save_figure(fig, "coverage.png")
```

用 `xmode="utc"` 改画 UTC 日期轴。传入已有的 `ax=` 可与光变曲线共享时间轴。
各端点用标量 `Time` 提供，可以来自手工整理、数据 GTI 或上游观测匹配。
上述仪器时段均为示意数据。
要展示目标覆盖，传入已经确认适用于该目标的可用时段。

## 从观测文件读取 GTI

```python
from jinwu.coordination import plot_coverage_timeline, read_gti
from jinwu.plotting.plotstyle import paper_style, save_figure
from jinwu.time import Time

t0 = Time("2026-01-19T00:13:08.8249", scale="utc")
windows = {
    "EP/WXT": read_gti("wxt_source.evt"),
    "Swift/BAT": read_gti("bat_survey.dph.gz"),
    "Fermi/GBM": read_gti("gbm_tte.fit.gz"),
    "SVOM/GRM": read_gti("grm_spectrum.pha", time_format="svom"),
}
with paper_style(template="aastex702", columns=2):
    fig, ax = plot_coverage_timeline(windows, t0=t0)
    save_figure(fig, "coverage_gti.png")
```

多个 GTI 扩展时用 `ext=` 指定。仅当文件缺少参考历元且已确认是原生 SVOM MET 时，
才需要为 GRM 指定 `time_format="svom"`。未校时的 BAT 文件走 JinWu 已有的
`swiftmet` 转换，需安装可选依赖 `swiftbat`（由 `jinwu[swift]` 提供）。
已校时文件使用 FITS 头给出的时间参考。
