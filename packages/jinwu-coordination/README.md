# JinWu 多仪器协同观测

`jinwu-coordination` 可比较多仪器天区定位与视场，也可以把观测区间画在同一条时间轴上。每台仪器一行，横条间的空白对应观测间隔。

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

t0 = Time("2025-01-01T00:00:00", scale="utc")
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

## 全天视场和局部定位

基础天图无需安装 GW、Fermi 或 EP。示意坐标如下。

```python
import astropy.units as u
from astropy.coordinates import SkyCoord
from jinwu.localization import Localization, SkyFootprint
from jinwu.coordination import plot_sky_coverage

center = SkyCoord(359.9, 20, unit="deg")
fig, (wide, local) = plot_sky_coverage(
    view="both", center=center, radius=4*u.deg,
    localizations=[Localization("Source", center, 8*u.arcmin, confidence=0.9)],
    footprints=[SkyFootprint("Camera A", center=center, radius=2*u.deg)],
)
fig.savefig("pointings.png", dpi=250)
```

单图用 `view="allsky"` 或 `view="local"`。`background="image.fits"` 指定局部图 WCS，
`colors=` 可与时间轴共用。`jinwu-coordination[sky]` 支持 HEALPix 概率图、MOC 和
`ExposureField.from_fits`。传入 `at=` 可按 GTI 筛选固定指向。`coverage_history(None, fields, time=t0)`
按完成时间报告面积，传入归一化天图后也给出覆盖概率。仅凭几何覆盖无法判断是否探测到信号。

## SVOM 历史指向

安装 `jinwu-coordination[sky,svom]` 后，用 UTC 查询 [SOQT 实际观测记录](https://soqt.smoc.ac.cn/)。

```python
from jinwu.coordination.svom import svom_pointing, svom_earth

t = "2025-10-14T11:33:23.373Z"
p = svom_pointing(t)
if p is not None:
    print(p.obs_id, p.boresight, p.roll)
    print(p.grm_centers())
    print(p.eclairs_footprint().vertices)
    masks = p.masks(svom_earth(t), order=12)
```

AFST 只给观测段指向。缺记录时返回 `None`，缺 TLE 时只返回未裁切的 ECLAIRs 边界。
几何视场和载荷有效曝光应分开报告。详见 [GW 覆盖说明](../../docs/usage/gw_coverage.rst)。
