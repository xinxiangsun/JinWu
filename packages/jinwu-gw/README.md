# jinwu-gw

## 在 Python 中查同一时刻的四台仪器

安装 `jinwu-gw[ep,svom]`。下例中请替换为有权使用的本地归档和标定目录。

```python
from jinwu.gw import GW

gw = GW("S240930aa", output="results", ep_caldb="/path/to/wxtcaldb",
        ep_archive="/path/to/obs")
report = gw.update()  # 默认 GBM、WXT、GRM、ECLAIRs，使用触发时刻
print(gw.summary())
print(gw.coverage("GBM", "WXT"), gw.coverage(), gw.area())
print(gw.grm.pointings, gw.eclairs.footprint)
print(gw.saa, gw.wxt.in_saa, gw.grm.saa_basis)
fig, ax = gw.earthmap()  # 离线复画地面轨迹、SAA 边界和状态条
print(gw.plot())
```

- 可改用 `GW(notice="alert.json")` 或 `GW(skymap="sky.fits", time=utc)`。
  只看部分仪器用 `gw.update(["GBM", "GRM"], at=utc)`。只看 GW 用 `gw.update([])`。
  不提供 EP 标定或姿态时，WXT 及相关交集为 `None`，其余结果仍可用。
- `gw.coverage(*names)` 返回交集包含的全天 GW 后验概率，`gw.area(*names)` 返回平方度。
  零概率的区域仍可能有面积。SVOM 使用执行段、TLE 和仪器几何模型，详见
  [观测段、遮挡和编码范围](../../docs/usage/gw_coverage.rst)。所有结果均未核实有效曝光。
- 一次 `update()` 检查一次来源。仅当 `report.changed` 为真时当前产品有变动。
  重复输入复用已校验的归档，迟到的旧版跳过，同版本暂缺数据不会覆盖完整结果。
  `report.current_run_id` 可与本次 `report.run_id` 不同。撤回后 `gw.plot()` 返回 `None`。
- `GW("S240930aa", output="results").load()` 只读当前报告。可指定历史 `run_id`。
  该操作不联网、不更新指针。Python 默认导出 PNG，旧管线和命令行入口保留。
- `gw.plot(gbm_detectors=["n0", "na", "b1"])` 离线重画指定探头，`True` 画全部，不影响概率。
  `gw.plot(ep="auto", at=utc)` 主动更新，优先使用实测 WXT 姿态，再查滚动计划。
  计划视场单列，不参与联合覆盖。SAA 缺测为 `None`，GBM 预测使用历史标志，
  GRM 和 ECLAIRs 依据各自的规划边界。实际曝光另查 GTI。
- `gw.earthmap(edge="edge.csv")` 可叠加自备的 EP 参考线（无表头，每行东经、纬度，单位度）。
  不提供时省略参考线，`gw.wxt.in_saa` 只读同时刻 MKF 标志。将 `edge` 传给 `GW` 构造函数会把顶点写入本地报告。

## 从公开应变回放已知事件

可选安装 `jinwu-gw[strain]`。读取 GWTC 名称或有正式星表对应项的 GraceDB 编号。
应变、后验和星表天图分别按需下载。普通 `gw.update()` 不下载应变或后验样本。

```python
from jinwu.gw import GW

gw = GW("S240930aa", output="results")   # 或 GW("GW150914")
data = gw.strain()
pe = gw.posterior()                       # 单一 IMRPhenomXPHM，保留同一行的全部参数
match = data.matched_filter(pe)
print(match.summary())
match.plot_summary(data.q_transform()).savefig("overview.png", dpi=220)
catalog_pe = gw.posterior(label="preferred")
print(catalog_pe.summary(["chirp_mass_source", "mass_1_source", "mass_2_source", "mass_ratio"]))
```

已经有同一事件的覆盖归档时，`gw.load()` 后用 `gw.reweight(gw.catalog_skymap())`
在原视场上重新积分，保留原报告。用正式星表名（例如 `GW240930_035959-v1`）
执行 `update()` 可在独立目录重新生成天图和报告。
[公开数据、质量筛选、离线复现和统计定义](../../docs/usage/gw_coverage.rst)。

## 接收单次警报

收到 LVK 的 GCN JSON 后，先核对事件号、T₀、显著性、撤回和外部符合。
事件数据仍在下传时，用历史姿态估算 GBM 的瞬时几何覆盖。

```bash
jinwu-gw brief --notice alert.json --gbm-mode predicted --gbm-cache ./gbm
jinwu-gw brief --notice alert.json --gbm-mode observed --gbm-cache ./gbm
jinwu-gw plot --notice alert.json --gbm-cache ./gbm --output results/
jinwu-gw plot --event S251014cn --output results/
jinwu-gw plot --event S251014cn --notice-version S251014cn-update.json,0 --offline --output results/
jinwu-gw plot --skymap sky.multiorder.fits --time 2025-10-14T11:33:23.373Z --layers layers.json --output results/
jinwu-gw history S251112cm --output revisions/
```

可选安装 `jinwu-gw[ep]`，设置 `JINWU_EP_ARCHIVE`（本地一级归档根目录或 `archive.example:/path/to/obs`）和 `JINWU_EP_CALDB`（WXT CALDB 根目录），运行 `jinwu-gw plot --event S250830bp --ep-auto --output results/`。ESA 按 T₀ 或 `--at` 查询候选 ObsID，再从授权归档取三份辅助文件并验证实际时间。未公开的观测可改用 `--ep-index` 或 `--ep-obs-id`。无法确认时保留未知。

已有本地姿态时，用 `--layers layers.json` 在 T₀ 或 `--at` 时刻重建 WXT 视场。
图层文件可以是 `[{"kind":"wxt_attitude","attitude":"obs.att","orbit":"obs.orb","caldb":"wxtcaldb"}]`。
`orbit` 可选，缺失时保留未扣除地球的视场并给出提示。输出逐片指向与概率、WXT 并集和 GBM 交集。
姿态越界时保留未知。详见 [WXT 图层](../../docs/usage/gw_coverage.rst)。

- `predicted` 跳过当天文件，用历史 POSHIST 回推 30 轨。`observed` 等当天姿态可用后复核。默认 `auto` 优先实测。`--no-download` 禁止 GBM 下载，`--gbm-mode none` 跳过 GBM。
- 历史状态不保证 T₀ 有有效事件数据。`unknown` 保留为未知。收到撤回后停止本候选跟进，并保留历次结果。
- `plot` 保留已发布的 PNG/PDF、JSON 和 ECSV 归档。有姿态时另存 `gbm_earth.png`，显示地面轨迹、SAA 和参考时刻前后的状态。0.6.0修正了有限距离地心坐标转到 ICRS 时的原点平移，建议复算旧版 GBM 地球遮挡和依赖它的积分。
- `--event` 接受 ID 与官方事件页面，按公告发布时间选图。锁定离线版本需要同一输出目录下已缓存的对应公告。`--at` 指定展示时刻，`--resume` 仍会复核数据源。
- `results/<event-id>/runs/<run-id>/` 保留原始输入、最终 MOC、阶段清单和校验值。`current.json` 指向当前报告。EP 视场需给出来源及有效时段，候选定位单列。几何覆盖不代表 TTE 有效曝光，事件处理和能谱均为 `not_run`。
- 默认安装包含 `jinwu-fermi`、`jinwu-coordination`、`ligo.skymap>=2.5.4` 和 `numpy>=2`。GWpy 用于可选的应变及后随分析。`jinwu-gw[followup]` 增加联合搜索、目录、应变和后随报告。独立的多仪器天图与时间轴见 `jinwu-coordination`。

详见[接警与实测复核指南](https://jinwu.readthedocs.io/en/latest/usage/gw_coverage.html)。
