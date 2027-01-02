# jinwu-ep

Einstein Probe (WXT/FXT) instrument support for the
[jinwu](https://pypi.org/project/jinwu/) analysis toolkit: observation
discovery, WXT pointing-mode data reduction orchestration, event/light-curve
products and spectral extraction helpers.

```bash
python -m pip install "jinwu[ep]>=0.7.1"
```

For local products, start with [`jw.ep.observe`](https://jinwu.readthedocs.io/en/stable/usage/ep_wxt_fxt.html#ep-local-observe).
Install `jinwu-ep[epta]` for the optional catalogue queries below.

Import the normal-pointing workflow as
`from jinwu.ep.wxt import WXTPointingInput, WXTPointingPipeline`.
Run through `exposure_arm_qc`, inspect the proposed source/background regions
and exposure diagnostics, call `approve_regions()`, then resume. Supply an
independent `output_root` so products do not land beside the input observation.

## 值班时查对应体

只知道定位时，可先查误差圈内的对象和历史 X 射线记录。WXT、FXT 地面定位默认半径分别为 3′、10″，通报另给半径时用 `radius_arcsec` 覆盖。以下示例采用 EP261122b 的 [WXT](https://gcn.nasa.gov/circulars/46343)、[FXT](https://gcn.nasa.gov/circulars/46356) 和 [NOT](https://gcn.nasa.gov/circulars/46335) 坐标。

```python
from jinwu.ep.epta import run_sky

sky = dict(
    mode="counterpart", online=True, lightcurves=True,
    localizations=[
        dict(kind="wxt", ra_deg=17.789, dec_deg=1.794, source="GCN 46343"),
        dict(kind="fxt", ra_deg=17.8019, dec_deg=1.8008, source="GCN 46356"),
    ],
    counterparts=[dict(name="NOT optical candidate", ra_deg=17.80070833,
                       dec_deg=1.80052778, source="GCN 46335")],
)
field = run_sky(sky, "analysis/EP261122b_field", target={"name": "EP261122b"})
print(field["status"], field["aladin"], field["counterpart_search"]["table"])
print(field["lightcurves"].get("plot"), field["report"])
```

用浏览器打开 `aladin.html`，切换光学和 ROSAT 底图，点选候选检查 SIMBAD 亮度、距离、Gaia 视差及历史探测。若首选巡天没有覆盖，将尝试其他底图。排序只用于安排核查顺序。DESI 与 Pan-STARRS 只提供辅助信息。

已有 `TApipeline.for_target` 工作目录时，在同一目标上调用 `ta.update(sky=sky)` 即可补查。若原来关闭了天区分析，需在 `sky` 中设 `enabled=True`。`mode="both"` 同时查宿主。巡天测光与 EP 拟合分开保存，详见[使用说明](../../docs/usage/transient_analysis.rst)。

## 从触发时间查找 WXT 辅助文件

安装 `jinwu-ep[archive]`，运行 `jinwu-ep wxt-aux --time 2025-08-30T10:24:18.852Z --archive archive.example:/path/to/obs --cache ./ep-cache`。程序按 UTC 时间查询 ESA 的候选观测，再从有权限的一级归档取回 ATT、ORB、MKF。挂载目录可以直接替代 SSH 地址。`--index` 接受含 `obs_id,t_min,t_max` 的 UTC MJD 表，`--obs-id` 可指定 11 位观测号，`--offline` 只读已校验的缓存。[接口说明](../../docs/usage/ep_wxt_fxt.rst)

## WXT 瞬时视场

安装 `jinwu-ep[sky]` 后可直接使用姿态和标定计算 48 块 CMOS 的几何视场。
`.orb` 用于扣除地球遮挡，`.mkf` 提供原始状态。时间可以改用 `--time` 和 UTC 字符串。

```bash
jinwu-ep wxt-pointing --attitude auxil/ep00000000001.att \
  --orbit auxil/ep00000000001.orb --mkf auxil/ep00000000001.mkf \
  --caldb /path/to/wxtcaldb --ep-seconds 150000000.0 \
  --source 120.0 20.0 --track --output pointing/
```

输出每块 CMOS 的 DET 中心、畸变修正后的 RAW 中心、去重的视场 MOC、编号图和来源摘要。
示例坐标仅用于演示查询。过境窗口取首末命中采样点，不能替代 GTI 或逐片曝光记录。
Python 入口见 [WXT 姿态与几何](../../docs/usage/ep_wxt_fxt.rst)。
`from jinwu.ep import saaline` 后，用 `saaline("edge.csv")` 读取自备的东经、纬度两列参考线（无表头，单位度）。
该线仅供绘图。单时刻状态使用 `EPFrame.saa`。发行包不含观测数据或边界表。

## 标准观测产品

下文的观测编号、坐标、时刻和时窗均为示例，请换成获授权的本地输入。

```python
from jinwu.ep import EPPipeline
from jinwu.ep.epta import TApipeline

ep = EPPipeline.for_target(
    name="EP-example", ra_deg=120.0, dec_deg=20.0,
    fxt_obsids="00000000002", fxt_data_root="input/fxt",
    output="analysis/EP-example_products",
)
products = ep.run()
print(products.status, products.report)
ta = TApipeline(products, output="analysis/EP-example_ta")
result = ta.run()
print(result.summary_zh)
```

`EPPipeline` 生成或索引事件、源背景谱、响应和计数光变，报告写在
`ep_products.json`。可传入 JSON/TOML、配置字典或包含 `WXTPointingInput`
及 `FXTInput` 的 `EPInput`。WXT 有待复核区域时，通过
`ep.wxt_pipelines[index].approve_regions()` 确认，再用 `ep.run(resume=True)`。
TA 复用已生成的 WXT 工作区和 FXT 谱，在指定输出目录生成汇总及观测者系
1 keV 通量密度 PNG 和 ECSV。
从原始数据开始时，使用 `LocalDockerConfig` 的仪器 runner 归约后把产物目录
交给 `EPPipeline`，或用 `cloud=True` 接入既有的 eptools 处理流程。

## 按观测号运行

`jw.ep.observe` 从指定的数据目录定位观测，将能谱拟合、计数和通量光变写入输出目录。
将示例中的观测号、坐标和路径换成自己的值。`cloud=False` 只使用本地产品。

```python
import jinwu as jw

result = jw.ep.observe(
    "00000000001",
    instrument="wxt",
    ra_deg=120.0,
    dec_deg=20.0,
    data_root="/path/to/archive",
    output="analysis/EP-example",
    cloud=False,
    spectral_models=["powerlaw_fixed_gal", "powerlaw_free_nh"],
    lightcurve_model="broken_powerlaw",
    observable="flux",
)
result["status"], result["products"], result["temporal_fits"]
```

也可以直接 `from jinwu.ep import observe`。`observe()` 返回与 `observation_result.json` 同内容的字典，`result["report"]` 提供其路径。
本地缺数据或任务暂停时，可查看 `result["pending"]`。
在终端用同一流程执行同样的分析时，使用另一个输出目录：

```bash
jinwu-ep observe --instrument wxt --obsid 00000000001 --ra 120.0 --dec 20.0 \
  --data-root /path/to/archive --output analysis/EP-example_cli \
  --spectral-model powerlaw_fixed_gal --spectral-model powerlaw_free_nh \
  --lightcurve-model broken_powerlaw --observable flux
```

- 观测号保持为 11 位字符串，多次传入 `--obsid` 可选择多个观测。坐标为 ICRS 十进制度。
  有多个 WXT CMOS 时可逐个给出 `--cmos`。准备一个独立的输出目录。
  FXT 联合拟合保留 A/B 各自的背景和响应。
  可选 `--trigger-time-utc`、`--redshift`、`--group-min`。对 FXT 或 Larry 产品，
  `--galactic-nh` 可给出固定柱密度（单位为 10²² cm⁻²）。
- `--spectral-model` 可以只选一个或重复指定多个。省略时比较下节的六个候选。
  `--selection-metric` 选择 `aic`、`aicc`、`bic`。默认以候选中的
  `powerlaw_fixed_gal` 为参考，若该候选未选则用第一个所选模型。
  可通过 `--reference-model` 指定参与比较的一个候选。Larry 用参考谱定标光变，
  TA 通量行保存实际采用的谱模型。
- `--lightcurve-model` 独立选择 `powerlaw`、`broken_powerlaw` 或
  `smoothly_broken_powerlaw`。EP 日常时间拟合使用去吸收通量。计数率输出图和表，
  图使用线性横纵轴，通常无需拟合。`--time-min` / `--time-max` 限制参与拟合的
  整个时间箱，单位为相对该曲线参考时刻的秒。输入数据不足时，仍保留谱和光变，
  时间拟合报告写出原因。
  时间模型拟合对每箱取模型平均，通量上限不参与拟合。
  时间拟合产物里的 `requires_review` 提示误差近似、参数触边或其他需检查的条件。
  省略时间模型时生成曲线和表格。
- `observation_result.json` 索引各分析产物。时间拟合位于 `temporal/`，包括拟合参数、
  使用和排除的时间箱、预测表和 PNG。多仪器联合通量表采用共同时间参考。
  WXT 归档曲线和 TA 曲线分别拟合，FXT 净计数曲线按 A/B 分开拟合。

本地缺产品时加 `--cloud` 请求处理。已有任务可用 `--name` 和 `--job-id` 恢复。
加 `--no-cloud` 时只使用本地数据及已验证的下载。WXT 远端提交需明确 CMOS 和触发时刻。FXT 的远端客户端
按目标坐标和触发时刻查询，取回后再核对请求中的观测号。任务进入区域/堆积复核或等待验证码时，
输出报告保留任务 ID 和状态。复核后沿用原分析参数与目录，加 `--resume` 继续。
默认等当前远端阶段结束，`--no-wait` 可在检查状态后返回。
WXT 转动段涉及多个 CMOS 时，可按下方远端示例明确写出观测、CMOS 和时序角色。

将以下配置保存为 `event.json`，用 `jinwu-ep run event.json` 运行。原有 TOML 事件文件仍可使用。

```json
{
  "target": {
    "name": "EP-example",
    "ra_deg": 120.0,
    "dec_deg": 20.0,
    "trigger_time_utc": "2025-01-01T00:00:00",
    "output": "analysis/EP-example"
  },
  "observation": {
    "data_root": "input",
    "wxt_obsids": ["00000000001"],
    "group_min": 2
  },
  "fit": {
    "models": ["powerlaw_fixed_gal", "powerlaw_free_nh"],
    "reference_model": "powerlaw_fixed_gal",
    "selection_metric": "aic"
  },
  "lightcurve": {
    "model": "broken_powerlaw",
    "observable": "flux"
  }
}
```

`observation.fxt_obsids` 可加入 FXT 观测，`lightcurve.time_min_s` 和 `lightcurve.time_max_s`
可限定参与拟合的时间箱。文件内的相对路径以配置文件目录为基准。

## 同一源的 WXT + FXT 分析

```python
from jinwu.ep.epta import TApipeline

pipeline = TApipeline.for_target(
    name="EP-example", ra_deg=120.0, dec_deg=20.0,
    trigger_time_utc="2025-01-01T00:00:00",
    wxt_obsids="00000000001", fxt_obsids="00000000002",
    wxt_data_root="data/wxt", fxt_data_root="data/fxt",
    output="analysis/EP-example", lightcurve_model="powerlaw",
)
result = pipeline.run(cloud=False)
print(result["summary_zh"])

from jinwu.reporting import render_ta_report
print(render_ta_report(result, fmt="md", max_intervals=None))
```

`TApipeline` 读取目标和两台仪器的观测配置，汇总共同时间轴上的通量、
可用的光子指数和吸收柱密度。CLI 使用 `jinwu-ep run target.json`，并在同一文件中设置
`transient` 对象以启用联合分析。FXT 的分段等设置可放在 `transient.fxt`。本地目录可按仪器指定。
默认使用 WXT 和 FXT 各自的谱模型候选集。光学定位图与宿主候选查询的配置见下方完整文档。
在 Notebook 用 `run(cloud=True)` 请求处理缺少的观测，用 `run(cloud=False)` 仅使用本地数据。
每版简报保存在 `summary_zh.txt`，分段谱和待复核状态可在 JSON 中核查。
`render_ta_report` 支持 `txt`、`md` 和 `latex`。用 `flux_kind="absorbed"`
输出吸收后流量，用 `notes` 补充已核实的对应体或后随计划。
历史报告可先用 `jinwu.ep.reporting.load_ta_report(path)` 读取。生成简报不会自动通知他人。

[完整配置和架构](../../docs/usage/transient_analysis.rst)

从本机原始观测开始时，可用 `LocalDockerConfig(workspace=..., context=..., wxt_image=...,
wxt_caldb=..., fxt_image=..., fxt_caldb=...)` 创建 WXT/FXT runner，归约后将产物路径
传给 `wxt_data_root` 或 `fxt_data_root`。

已有 WXT/FXT 净计数率 ECSV 或 FITS 时，Notebook 可以直接复用 JinWu 的
`LightcurveData` 绘图接口。读入后保留时间基准、分箱、有效曝光和计数率误差。

```python
from jinwu.workflows.products import load_net_lightcurve

curve = load_net_lightcurve("analysis/count_rate.ecsv").as_lightcurve()
ax = curve.plot(fmt=".", show_bin_width=True)
```

如需与其他曲线对齐，可在 `as_lightcurve(reference_time=..., timezero_obj=...)`
传入同一任务时钟的参考秒数及对应的 `Time` 对象。

## 日常光谱模型

`jinwu-ep products` 和启用拟合的 `jinwu-ep run` 默认比较六个 XSPEC 候选。
`powerlaw` 与 `bknpower` 各搭配三种吸收条件，`cflux` 给出指定观测者系能段内的去吸收通量。

| 候选后缀 | XSPEC 乘法模型 | 吸收设定 |
| --- | --- | --- |
| `fixed_gal` | `tbabs*cflux` | 仅银河柱密度，固定 |
| `free_nh` | `tbabs*ztbabs*cflux` | 银河柱密度固定，额外柱密度自由 |
| `free_single` | `tbabs*cflux` | 单一自由柱密度，由银河值初始化，表示观测者系总等效柱密度 |

已知红移用于 `ztbabs`。未知红移时附加吸收固定在 z=0，所得为观测者系等效额外柱密度。
Poisson 源谱与 Poisson 背景使用 XSPEC `cstat` 下的 W-stat。默认参数误差用
profile Δstat=1，记录误差状态和触边诊断。比较表保留 AIC、AICc、BIC、自由参数数目、
有效拟合 bins、候选失败原因以及参考/采用模型。默认按 AIC 比较，优先考虑受约束的谱形；
同谱形的近似并列候选倾向简约，折断幂律须比首选幂律改善至少 6 个 AIC 单位，
且关键参数的 profile 误差有效并远离边界，才自动取代幂律。新增吸收的边界似然比 p 值仅供描述。
谱形比较或未约束的折断能都不足以确认物理分类，结果仍需结合拟合诊断和外部证据。

## Larry 现成 WXT 产品

使用已准备好的 Larry ZIP 或目录时，可直接运行 `products`。

以 Larry 导出的 `EP-example.zip` 为例，将文件放在当前目录：

```bash
jinwu-ep products EP-example.zip -o analysis/EP-example
```

也可传入已解压的目录。流程查找同一目标的 `results.csv`、`spec_new` 和
`lc_data_new`，核对 T100 源谱、背景、RMF、ARF 和光变有效覆盖。
档案有多个目标时加 `--target EP-example`。可用 `--segment all`、`--segment peak`
或 `--segment split_001` 比较档案中的另一时段，等价的 T100 谱只运行一轮模型比较。
所有拟合与分组使用新输出目录中的副本。

- 先按 RMF EBOUNDS 通道中心挑选名义 0.5–4 keV，再用 HEASoft GRPPHA 对源 PHA
  分组，每组至少 1 个源区计数（`--group-min` 可改）。拟合核对 XSPEC 实际纳入的分组、
  W-stat 和有效能段，`products.json` 保存实际通道、计数、分组和有效能量边界。
  通量积分范围仍为观测者系 0.5–4 keV。
- 银河 NH 默认取 `results.csv`（`--nh` 可改，单位为 10²² cm⁻²），
  红移取 `results.csv` 的 `z` 或命令行 `--redshift`。吸收使用 `wilm`、`vern`。
  各成功候选有各自的谱图和拟合记录，失败也有诊断。T100 的
  `model_comparison.json` 和 `model_comparison.txt` 保存排名、采用理由和参考候选。
- `T100/spectrum.png` 与整条通量光变固定使用 T100 的 `powerlaw_fixed_gal` 参考模型。
  校准因子为该模型的去吸收通量除以 T100 平均 ARF 校正净计数率。
  图下方显示整段 photon index 和 Galactic-only 模型固定的额外 NH=0。
  所有时间箱共用一个因子，光变误差为近似计数误差，共用的通量标定不确定度见参考拟合。
- `count_rate.csv` 和 `count_rate.png` 默认用约 5 秒固定箱。`flux_curve.csv` 和
  `flux_curve.png` 默认在原始光变时间网格上用原始 ON/OFF 的局部 Li–Ma > 3 分箱，
  末箱不足阈值时向前合并。计数率使用校正后的净计数和 GTI 曝光。
  时间为 T100 起点后的观测者系秒，有触发时刻时另画标记。

已有分析只改分箱或触发标记时，直接读 `products.json` 和
`native_light_curve.npz`，无需调用 XSPEC 或重读 ZIP：

```bash
jinwu-ep replot analysis/EP-example -o analysis/EP-example_10s \
  --bin-seconds 10 --flux-bin-seconds 10 --trigger-offset 0
```

未指定的参数沿用原分析。示例把触发标记放在 T100 起点，有实际偏移时填相应秒数。
新光变及其设置写入新目录。

## 用 WXT 源区和背景区事件抽取分段谱

将所选事件、同区域的参考 PHA 和相容的响应放到 `event.json` 旁的 `input/`。
请用实测的 T90、T100 窗口替换下方示意值，并按实际文件名修改路径。

```json
{
  "target": {
    "name": "EP-example",
    "trigger_time_utc": "2025-01-01T00:00:00",
    "output": "analysis/EP-example_event"
  },
  "events": {
    "source_event": "input/source.evt",
    "background_event": "input/background.evt",
    "source_pha": "input/source.pha",
    "background_pha": "input/background.pha",
    "rmf": "input/source.rmf",
    "arf": "input/source.arf",
    "response_compatible": true,
    "time_basis": "trigger",
    "nh_1e22": 0.02,
    "intervals": {
      "T90": [5.0, 95.0],
      "T100": [0.0, 100.0]
    }
  }
}
```

```bash
jinwu-ep run event.json
```

也可通过 `--output` 从命令行指定新目录。窗口使用触发后的观测者系 SI 秒，
或将 `time_basis` 设为 `"met"` 后直接填写 EP MET 秒。
输出 PHA 和 GTI 使用同一 EP TT 参考历元与 `TIMEZERO=0`。
每个窗口从源区和背景区事件计数，要求裁剪后两者拥有相同的正 GTI 曝光。
同区域参考 PHA 提供 BACKSCAL、AREASCAL 和坏道信息。确认区域保持不变且所选窗口
均可使用相应 RMF/ARF 后，将 `response_compatible` 设为 `true`。该入口接受一对匹配的
WXT 或 FXT 源区/背景区事件，需另外处理的响应先在仪器流程生成。

`energy_band_keV` 可改光变选道、光谱拟合与通量积分的名义能段，`group_min` 可改
最小源区计数分组。`bin_seconds` 可改计数光变的固定箱宽（默认 10 秒）。给出
`nh_1e22` 后各时间窗独立比较六个候选，红移可在 `target.redshift` 给出。
省略 NH 时只抽谱和计数光变。拟合时 `fit.reference_model` 默认
`powerlaw_fixed_gal`，也可为该事件入口指定 `events.reference_model`。
`event_result.json` 保存各窗 GTI 曝光、计数、`fit_status`、`reference_flux`
和 `adopted_flux`，候选结果和失败原因见 `model_comparison`。
`reference_fit_review` 和 `adopted_fit_review` 分别记录自由度、谱形诊断与通量
误差状态。状态为 `requires_review` 的点估计保留供诊断，例如零自由度或通量误差无法求出。
各时段子目录保存光变、PHA、候选拟合和实际使用的能段。部分候选失败时仍保留已生成
的产物，并以 `partial` 汇报。重新抽谱使用新输出目录。

## 用已下载 WXT/FXT 观测运行 TA

```json
{
  "target": {
    "name": "EP_example",
    "ra_deg": 123.4,
    "dec_deg": 56.7,
    "trigger_time_utc": "2026-01-19T00:00:00",
    "output": "analysis/EP_example_ta"
  },
  "wxt": [
    {"root": "input/wxt", "obsid": "00000000001", "detector": "32", "source_id": "s1"}
  ],
  "fxt": {"root": "input/fxt"},
  "fit": {"reference_model": "powerlaw_fixed_gal"}
}
```

```bash
jinwu-ep run ta.json
```

`wxt` 数组可包含多个观测，也可仅配置一个仪器。输出目录放在输入产品树之外。
WXT 区域复核使用下文 Python API 的 `approve_regions()`。复核 daily 已生成的区域时，
在原 TA 输出目录下对应的 `wxt/obsNNN` 工作区检查区域和曝光诊断，然后对同一工作区
调用该 API。批准对应当前 `regions/regions.json`，之后运行
`jinwu-ep run ta.json --resume`。查看 `ta_result.json` 中各仪器状态，尤其是等待复核或
尚未有通量测量的情况。

daily TA 默认用六候选，符合条件的 WXT 分时谱共享吸收，每个时间箱独立拟合谱形和通量。
FXT 各观测单独比较候选，每个时间段联合 A/B 时共享该段的谱参数。
合并曲线采用观测者系 0.5–4 keV 去吸收通量，绘图输出 PNG。参考候选同时保留在比较产物中。
`fxt_options` 可指定 FXT 候选和拟合设置，FXT 非探测、响应兼容性和 pile-up 约束
见下方 TA Python API 小节。slew 时变响应和 pile-up 校准需要相应仪器流程。

## 通过 eptools 提交 WXT / FXT

安装 `jinwu-ep` 会同时安装远端客户端 `eptatools`（支持 0.4 和 0.5 系列），在 Python 中以 `eptools` 导入。
同一份分析配置只需切换 `cloud`。Notebook 使用 `TApipeline(...).run(cloud=True)`，
终端使用 `jinwu-ep run target.json --cloud`，或将文件中的 `observation.cloud` 设为 `true`。
启用后为缺少本地产物的观测提交任务。`cloud=False` 和 `--no-cloud` 只使用本地数据及已验证的下载。
分析报告会记录任务 UUID，后续沿用输出目录及 `cloud` 设置，并以 `resume=True` 或 `--resume` 继续。

如果只需要提交处理任务，在 `request.json` 填写通用的目标信息和所需仪器。以下观测号、坐标和时刻仅用于
演示参数，实际提交前换成目标值。若处理普通定点观测，在 `remote.wxt` 中改用单个 `obs_id` 和
`cmos_id`，并删除 `observations` 和 `auto_obs`。

```json
{
  "target": {
    "name": "EP_example",
    "ra_deg": 123.4,
    "dec_deg": 56.7,
    "trigger_time_utc": "2026-01-19T00:00:00"
  },
  "remote": {
    "wxt": {
      "auto_obs": true,
      "observations": [
        {"obs_id": "00000000001", "cmos_id": "32", "role": "pre_pointed"},
        {"obs_id": "00000000002", "cmos_id": "14", "role": "post_pointed"},
        {"obs_id": "00000000002", "cmos_id": "37", "role": "post_pointed"}
      ],
      "options": {"review_regions": true}
    },
    "fxt": {"options": {"review_pileup": "if_bright"}}
  }
}
```

```bash
jinwu-ep submit request.json --pipeline wxt --dry-run
jinwu-ep submit request.json --pipeline fxt --dry-run
# 确认请求参数后才实际提交。
jinwu-ep submit request.json --pipeline wxt
jinwu-ep status wxt "$JOB_ID"
# needs_review 时下载诊断，检查后准备 DS9 FK5 背景区域文件。
jinwu-ep download wxt "$JOB_ID" --output analysis/wxt_review
jinwu-ep resume wxt "$JOB_ID" --review-file background.reg
# completed 时下载结果。
jinwu-ep download wxt "$JOB_ID" --output analysis/remote_wxt
```

初次提交返回 `JOB_ID`，将其设为后续命令中的同名 shell 变量。
`--dry-run` 在本地验证请求参数并输出 JSON，无需连接服务器或输入凭据。
省略 `--pipeline` 会处理配置文件中列出的全部远程仪器。FXT 改用 `--pipeline fxt` 和 `status fxt` 等
对应命令。若需堆积审核，下载并核对 `artifacts/review/obs_with_bright_source.csv`，
用审核后的 CSV 恢复任务。若需验证码，先下载最新验证码图片，再运行
`jinwu-ep captcha fxt "$JOB_ID"`。

SSH 使用本地 SSH 配置和密钥。默认别名沿用 eptools，可用
`EPTAT_WXT_HOST`、`EPTAT_FXT_HOST` 指定自己的别名。也可将 SSH 连接与服务器任务目录保存为 `connections.json`。

```json
{
  "hosts": {
    "wxt": {"alias": "my-wxt-ssh-alias"},
    "fxt": {"alias": "my-fxt-ssh-alias"}
  },
  "remote_job_roots": {
    "wxt": "/srv/example/wxt-jobs",
    "fxt": "/srv/example/fxt-jobs"
  }
}
```

Notebook 可直接传入具名连接参数，同一个对象可用于多个事件：

```python
from jinwu.ep import HostProfile, RemoteConfig

wxt_host = HostProfile(alias="my-wxt-ssh-alias", port=2222)
remote = RemoteConfig.from_hosts(wxt=wxt_host, fxt="my-fxt-ssh-alias")
result = pipeline.run(cloud=True, remote_config=remote)
```

CLI 使用 `jinwu-ep run target.json --cloud --remote-config connections.json`。
对独立提交、查询、下载和复核命令也可传同一 `--remote-config`。

需要 SSH 密码时，加
`--ssh-password` 交互输入。提交 FXT 数据中心下载时另需 EP 数据中心凭据，可在提示
中输入，或由运行环境提供 `EPTAT_EP_USERNAME`、`EPTAT_EP_PASSWORD`。凭据留在本机
运行环境。连接配置还可设置主机名、端口、用户名和私钥路径。详见[远程连接配置](../../docs/usage/transient_analysis.rst)。

## TA Python API

在 `hea` 环境运行，输入已下载的 cleaned events / L3 产品。WXT 每项明确一个
obsid、CMOS和源；FXT可包含多次后随。输出目录必须独立于输入目录。

```python
from jinwu.ep import TAInput, TApipeline
from jinwu.ep.wxt import WXTPointingInput
from jinwu.ep.fxt import FXTInput

pipeline = TApipeline(TAInput(
    target_id="EP_source", ra_deg=123.4, dec_deg=56.7,
    output_root="/path/to/new_analysis",
    trigger_time_utc="2026-01-19T00:00:00", redshift=None,
    wxt=(WXTPointingInput(target_id="EP_source", root="/path/to/wxt",
                         ra_deg=123.4, dec_deg=56.7, source_id="s1"),),
    fxt=FXTInput(target_id="EP_source", root="/path/to/fxt",
                 ra_deg=123.4, dec_deg=56.7),
))
result = pipeline.run()
print(result.status, result.products, result.warnings)
```

WXT首先生成源/背景区域及曝光诊断。检查后调用
`pipeline.wxt_pipelines[0].approve_regions(note="已检查区域与曝光")`，再
`pipeline.run(overwrite=True)`继续。宇宙线只自动筛查并画帧诊断；确认后在相应
`WXTPointingInput.confirmed_cosmic_ray_frames`填写真实帧号，再运行。
单帧现象和APEC偏好均为候选证据，不自动完成物理分类。

- WXT新谱bin严格要求背景缩放后的净计数 >20且Li–Ma SNR >3；合并邻近不达标bin，
  不跨GTI或仪器。各bin共享吸收，Gamma/温度/flux独立；TA也链接多个WXT观测。
- WXT默认PL、BB+PL、Band、bknpower的零/自由额外吸收方案，另加裸APEC和双APEC，
  共10候选。APEC用于近邻恒星，丰度固定为所选XSPEC solar表的1倍，发射及吸收红移均固定0，
  不沿用目标的非热模型红移；吸收APEC是显式选项。
- 默认保留`cflux`拟合通量，单分量`norm=1`固定。BB+PL/双APEC只固定一个分量的
  `norm=1`，其他norm从1起步并拟合相对强度，避免锁死混合比例。不推荐省略`cflux`。
  普通联合拟合将同一分量的norm跨数据组链接到第一组，不把不同分量的norm相互链接；
  WXT时变bin仅共享吸收，形状及分量比例仍逐bin独立。
  通量拟合仅接受`吸收*cflux*(源分量之和)`：所有吸收放左边，完整源谱放右边。
  自定义`bbodyrad`、`gaussian`等带norm的加性模型同样固定一个基准norm。
  吸收位于cflux内部或只对部分源分量使用cflux时明确报错，不误标为总去吸收通量。
- FXT默认每次观测一bin、A/B联合PL，各观测独立。更小的早期bin通过
  `FXTInput.intervals`指定（相对T0秒；无T0时为EP MET秒），需事件、区域和相容响应。
  其他谱型通过`fxt_options={"candidate_keys": (...)}`明确指定。
  A/B时间交集需覆盖各自时段的至少99%；否则本epoch报错，需重抽一致时段或分别分析。
- 默认按AIC比较，保留BIC、统计量、参数数目和有效拟合bins数。带Poisson背景的
  XSPEC `cstat`实际为profile W-stat；这些信息准则分数不是Bayesian evidence。
- 主图统一observer-frame 0.5–4 keV去吸收通量；未知z固定0的额外NH不解释为宿主NH。
  汇总JSON保留完整来源，ECSV/CSV带单位；不重复加入T90/T100聚合点和已覆盖的子bin。
  表中保留参数profile置信水平、误差状态及上限构造；默认Δstat=1对应约68.27%，
  不是90%。固定上限谱形的NH必须与本次输入的红移、丰度和吸收模型一致。
- 当前L2/L3流程将pile-up保留为代办（`pileup_status="deferred"`），不因此阻断或降级运行，
  也不把它记为已核查。非探测观测与其固定谱形必须显式提供：
  `FXTInput.nondetection_obsids`及`fxt_options["upper_limit_shape"]`中的
  `photon_index`、`intrinsic_nh_1e22`，不静默假定谱形或检测阈值。

APEC表缺失时可以在`WXT(fitting=replace(WXT().fitting, apec_root="/path/apec_vX"))`
中显式指定完整AtomDB文件前缀（对应`_line.fits`、`_coco.fits`），传给
`TApipeline(..., wxt_config=config)`；不改变用户的XSPEC环境默认设置。
只有L3谱时输出其拟合/通量，并明确时标、事件与宇宙线核查缺少输入。
`overwrite=True`只允许重写选定分析目录，原始文件和既有分析结果保留。

当前自动流程针对已有L2/L3定点产品；FXT pile-up处理和slew时变响应保留为代办，
本入口不自动生成校准后的挖孔响应或重建slew响应。

## EPTools 署名

WXT 单帧筛查参考 EPTools 的 `utils.check_cosmic_ray`，源级流程参考其 EPTA。
上游署名为 Copyright (c) 2024 LAujust，MIT。完整许可和各引用位置随包分发。
[MIT 许可](LICENSE-EPTools.txt) · [署名与来源](NOTICE)
