# REUSABLE_FUNCTIONS — jinwu 公共 API 索引

> jinwu 是跨项目**可复用库**（monorepo：`packages/jinwu` 为核心，`packages/jinwu-ep`、
> `packages/jinwu-fermi`、`packages/jinwu-swift` 为按仪器拆分的发行包；editable 安装，
> 改源码即时生效）。从领域模块导入公开对象，例如 `from jinwu.time import Time` 和 `from jinwu.io import read_pha`。
> 本索引列出高频公共入口，供所有 AI 代理（Codex / Claude / Hermes）在写任何分析
> 代码前快速定位："库里已有 X，别重复造"。
> 日常脚本与 Notebook 推荐 `import jinwu as jw`。按任务查短名见 `docs/api.rst`，
> 可运行示例见 `docs/quickstart.py`。包内部仍直接导入定义模块。
>
> 规则：
> 1. 先查本表 + 模块 docstring + 测试，再写新代码。
> 2. 新增公共函数 → 在文末「登记区」追加；已有函数不改签名时无需条目。
> 3. 分层与外部运行时边界见 `docs/development.rst`；任务相关逻辑放
>   `packages/jinwu-<mission>`，通用科学能力放共享层。外部运行时按需加载，
>   参考 `jinwu.spectral.fit` 与 `jinwu.integrations.heasoft`。

## 基础包高频入口

| 模块 | 入口 | 用途 |
|---|---|---|
| `jinwu.integrations.nhtot` | `nhtot(ra, dec, equinox=2000, timeout)` | 银河 NH / E(B-V) 查询（EP 的 `resolve_galactic_nh` 包装自它） |
| `jinwu.statistics.significance` | `li_ma_snr(n_on, n_off, alpha, signed)` | Li-Ma (1983) 显著性 |
| `jinwu.integrations.xspec.results` | `generate_xspec_result(model, spectrum)` | XSPEC 拟合结果结构化 |
| | `get_asym_err` / `flux_err_from_log10` | 不对称误差提取/换算 |
| `jinwu.fermi.gbm` | `generate_download_url` | 获取数据地址 |
| `jinwu.utils.compression` | `extract_all_gz_recursive` / `gunzip` | 解压 |
| `jinwu.time` | `TimeEP` / `TimeSwift` / `TimeFermi` / `TimeGECAM` / `TimeHXMT` / `TimeMAXI` / `TimeLIGO` 等 | 任务时间系统（EP 秒、MET、卫星时间转换），禁止手工 MJDREF |
| | `extract_time_interval` / `check_time_overlap` / `get_overlap_duration` / `compare_time_intervals` | 时间区间运算 |
| `jinwu` / `jinwu.io` | `jw.readfits(path, kind=None)` / `read_arf/rmf/rsp/pha/lc/evt` | OGIP FITS 通用读取，`data.kind` 查看类型 |
| | `writefits` / `write_pha/arf/rmf/lc/evt` | OGIP 写入 |
| | `guess_ogip_kind` / `band_from_arf_bins` / `channel_mask_from_ebounds` | 类型判定、能带工具 |
| `jinwu.integrations.xselect` | `extract_products_with_xselect` / `extract_spectrum_with_xselect` / `XSelectSession` | xselect 产品提取 |
| | `select_events` / `filter_time` / `filter_energy` / `filter_region` / `merge_gti` / `trim_events_to_gti` | 事件筛选与 GTI |
| | `extract_spectrum` / `extract_lightcurve` / `extract_image` / `accumulate_spectrum_from_events` | 从事件提取产品 |
| | `write_curve` / `write_image` / `write_pha` | 产品写入 |
| `jinwu.spectral.spectrum_prep` / `jinwu.spectral.prepared` | `prepare_spectra` / `PreparedSpectrum` / `PreparedJointSpectrum` / `PreparedCatalog` | 谱准备与数据对象、链接、联合 |
| `jinwu.spectral.fit` | `fit_prepared` / `fit_xray_models` / `fit` / `run_xspec_chain` | XSPEC 拟合入口。`fit_prepared` 支持单谱与联合谱、逐谱统计量、共享归一化或相对交叉校准，以及显式 `model_energy_grid`；`fit_xray_models` 比较多候选。旧 `fit_spectrum`/`fit_spectrum_from_files` 已于 2026-08 移除 |
| | `PowerLawModel` / `BrokenPowerLawModel` / `SmoothlyBrokenPowerLawModel` / `DoubleBrokenPowerLawModel` / `ExponentialModel` / `GaussianModel` / `ConstantModel` | 模型类 |
| | `ModelRegistry` / `LightcurveFitter` / `resolve_xray_model_specs` / `calculate_model_fit_metrics` | 模型注册、拟合器、指标 |
| | `FitResult` / `XspecChainResult` / `XRayModelSpec` | 结果与规格类型 |
| `jinwu.plotting.plot` | `plot_spectrum` / `plot_lightcurve` / `plot_event_txx` / `plotfit` | X 射线绘图，统一样式 `jinwu.plotting.plotstyle`。`plotfit` 的 `spectrum_labels` 为联合谱与残差图提供逐谱图例。旧 `plot_ogip`/`plot_xspec_origin` 已移除 |
| `jinwu.spectral.galactic` | `resolve_galactic_absorption` / `GalacticAbsorptionResult` | 银河吸收 |
| `jinwu.ogip.datasets` | `netdata` / `LightcurveDataset` / `SpectrumDataset` / `JointDataset` | 数据集契约 |
| `jinwu.instruments.config` | `instrument(name, **kwargs)` / `register_instrument` / `FXT` / `WXT` / `BAT` / `GBM` / `GECAM` / `UVOT` + 各 `Config` | 仪器与配置 |
| `jinwu.photometry` | `magnitude_to_flux` / `Magnitude` / `FilterInfo` / `InstrumentFilterLibrary` | 光学 mag/mJy 转换。⚠️ 2026-08-22 实测有缺陷待重写：默认 Vega（AB 需显式传 system）、强制 filter_info（纯 AB→fν 传 None 报错）、`u.ABmag` 不自动切系统。重写前勿推荐复用，使用前核对实际接口与单位约定 |
| `jinwu.ogip.base` | `EnergyBand` / `RegionArea` / `OgipMeta` / `PhaBase` / `RmfBase` / `ArfBase` / `EventDataBase` / `LightcurveDataBase` | 基类与数据原语 |
| `jinwu.ogip.validation` | `ValidationReport` / `OgipFitsBase` | OGIP 校验 |
| `jinwu.workflows.pipeline` | `register_pipeline` / `pipeline` / `InstrumentPipeline` / `PipelineStatus` | 流水线 |
| `jinwu.timing.timescale` | `txx` / `txx_iterbkg` / `iterative_bayesian_blocks` | 时标（T100/T90/T50）计算：`txx` 事件级贝叶斯块 + A&A 5.4 分位；`txx_iterbkg` 迭代背景自洽分箱贝叶斯块（burstcube 移植，含全流水线重采样误差）。推荐入口 `jinwu.ogip.data.timescale` 分析器（`method='aanda'/'iterbkg'`） |
| `jinwu.timing.binning` | `bin_bblocks` / `autobin` / `BayesianBlocksBinner(use_exposure=True)` / `bayesian_blocks_exposure` | 贝叶斯块分箱（`use_exposure` 启用逐箱曝光加权变点，适合 EP/WXT） |
| `jinwu.localization.host` | `HostGalaxyFinder` | 宿主星系查找/分类 |
| `jinwu.integrations.heasoft` | `HeasoftEnvManager` | HEASoft 环境管理（生产标准路径） |
| `jinwu.timing.rebin_rs` | `rebin_lightcurve_rs` | 光变重分箱 |
| `jinwu.workflows.products` | `FitProductSet` / `ExternalRunArtifacts` / `write_json` / `sha256_file` / `safe_filename_token` | 产物集与统一的 JSON 落盘/哈希/文件名助手 |

## 使用示例（规范写法）

```python
from jinwu.integrations.nhtot import nhtot
from jinwu.statistics.significance import li_ma_snr
from jinwu.time import TimeEP, extract_time_interval
from jinwu.io import readfits
from jinwu.integrations.xselect import extract_spectrum_with_xselect
from jinwu.spectral.spectrum_prep import prepare_spectra
from jinwu.spectral.fit import fit_prepared, fit_xray_models
```

## 登记区（新增/提升公共函数时，在此追加）

格式：`| 函数或类 | 模块 | 一句话用途 | 日期 |`

| 函数或类 | 模块 | 用途 | 日期 |
|---|---|---|---|
| `GBMFlareInterval` / `check_gbm_coverage` / `select_gbm_detectors` | `jinwu.fermi.gbm.pipeline` | 连续 GBM 覆盖、遮挡/SAA/GTI 判定与几何选探测器 | 2026-08-27 |
| `fetch_gbm_continuous_products` / `extract_gbm_spectral_products` | `jinwu.fermi.gbm.pipeline` | 可恢复连续数据下载及 TTE 局部多项式 PHA/BAK 提取 | 2026-08-27 |
| `build_gbm_response_command` / `generate_gbm_response` | `jinwu.fermi.gbm.response` | 官方 GBM 响应生成器的无 shell 安全封装 | 2026-08-27 |
| `profile_source_amplitude` | `jinwu.spectral.likelihood`（保留 `jinwu.spectral.upperlimit` 导入） | 与 response-aware 上限同契约的非负幅度 profile 显著性 | 2026-08-27 |
| `FastNormFit` | `jinwu.spectral.upperlimit` | Poisson 似然比（TS）归一化快速拟合（解析任意阶导数 + Newton/Halley；`upper_limit()` 给泊松精确区上限），移植自 HEASoft burstcube | 2026-08-30 |
| `bayesian_blocks_exposure` | `jinwu.timing.binning` | 曝光加权分箱贝叶斯块（支持 0 计数箱，返回变点箱索引），移植自 HEASoft burstcube | 2026-08-30 |
| `iterative_bayesian_blocks` / `txx_iterbkg` | `jinwu.timing.timescale` | 迭代背景自洽贝叶斯块与 Txx；零背景时显式记录实际曝光分块，保留有符号扣背景；未能夹定峰或未收敛时只输出诊断状态 | 2026-10-17 |
| `txx`（拆分） | `jinwu.timing.timescale` | 时标计算从 `ops.py` 拆入独立模块；`jinwu.timing.timescale.txx` 及 `_txx54_*` 助手保持兼容重导出 | 2026-08-30 |
| `PhaWriter`/`RmfWriter`/`ArfWriter`（关键字对齐） | `jinwu.io` | 写出对齐 HEASoft 6.37 heasp 约定：PHA 补 `TLMIN1/TLMAX1/DETCHANS`；RMF 补 `DETCHANS/NUMGRP/NUMELT` 与实际 `F_CHAN` 列对应的 `TLMINn` + header 透传；ARF 补 `HDUVERS` | 2026-08-30 |
| 读端结构化解析 + 通道校验 | `jinwu.io` / `jinwu.ogip.data` | `PhaData.tlmin/tlmax/det_chans`、`RmfData.tlmin/det_chans`、`ArfData.hduvers` 读入即解析（缺失时回退推断）；`RmfData.validate()` 新增 `INCONSISTENT_CHANNELS` 校验（F_CHAN+N_CHAN vs TLMIN+DETCHANS，同 6.37 heasp） | 2026-08-30 |
| `check_response_compatibility` + validate 对齐 ftverify/heasp | `jinwu.ogip.validation` | 谱↔响应通道兼容性检查；`validate()` 全面对齐 HEASoft 6.37 校验：HDUCLAS1/HDUCLAS2/HDUVERS、PHA 通道三件套自洽、RMF DETCHANS↔EBOUNDS、GTI 自洽（BAD_GTI/UNSORTED_GTI） | 2026-08-30 |
| `SwiftGRB` / `SwiftGRBDataConfig` / `SwiftGRBSegmentationConfig` | `jinwu.instruments.config` | 单 GRB Swift BAT+XRT 的公共产品、分段、拟合和执行预设（插件保持惰性导入） | 2026-08-31 |
| `safe_extract_tar` | `jinwu.swift.grb.pipeline` | UKSSDC 外部产品归档的路径遍历与链接防护解包 | 2026-08-31 |
| `InstrumentPipeline.stage_input_dependencies` | `jinwu.workflows.pipeline` | 声明外部科学输入并纳入阶段缓存哈希，输入变化自动失效相关阶段 | 2026-08-31 |
| `BATSurvey` / `BATSurveyInput` / `BATSurveyPipeline` | `jinwu.swift.bat.survey` | 通用 Swift/BAT survey 单目标观测发现、survey、光变、谱/上限、可选 mosaic 与报告流程 | 2026-08-31 |
| `read_bat_survey_rates` / `select_overlapping_pointings` | `jinwu.swift.bat.survey` | 保留 BAT survey 有符号净率、BKG_VAR 误差语义并按完整指向与 GTI 重叠选择 | 2026-08-31 |
| `parse_area_table` / `calculate_background_scale` | `jinwu.swift.bat.survey` | 解析压缩面积表并用带单位的源/背景面积计算 alpha，缺失信息明确失败 | 2026-08-31 |
| `read_gti_intervals` / `gti_overlap_duration` | `jinwu.swift.bat.survey` | 读取 Swift GTI 的 START/STOP 并按请求窗口计算真实 GTI 重叠曝光（不缩放完整指向谱） | 2026-08-31 |
| `validate_survey_pha` / `profile_survey_upper_limit` | `jinwu.swift.bat.survey` | 校验 survey PHA/响应并以 Gaussian chi 固定光子指数 profile 上限 | 2026-08-31 |
| `ensure_headas_env` | `jinwu.timing.binning` | 为 HEASoft/Perl 任务构造可写、阶段隔离的运行环境变量（含 Conda `heainit.sh` 运行时路径）；`override_runtime_paths=True` 可将继承的旧 HEADAS 路径重绑到选定安装 | 2026-11-25 |
| `EmpiricalTailResult` / `empirical_tail_probability` / `p_to_sigma` / `sigma_to_p` | `jinwu.statistics.model_comparison` | 非规则嵌套模型的经验尾概率、Clopper--Pearson 区间及单/双侧 Gaussian-equivalent sigma 换算 | 2026-09-01 |
| `GaussianNetRateObservation` / `profile_gaussian_upper_bound` | `jinwu.spectral.upperlimit` | 带单位的有符号 Gaussian 净率、完整协方差和 `A>=0` profile 上限；保留 signed MLE 与物理边界状态 | 2026-09-01 |
| `BATSurveySensitivityAdapter` / `estimate_bat_survey_sensitivity` | `jinwu.swift.bat.survey` | 使用 BAT 原生八能道 TOTSNR、空白控制和固定位置注入估计独立 detection sensitivity | 2026-09-01 |
| `integrate_background_interval` / `validate_background_residuals` | `jinwu.fermi.gbm.pipeline` | GBM 背景精确区间积分与连续留出块残差/预测覆盖诊断 | 2026-09-01 |
| `gti_intervals_for_paths` / `single_response` | `jinwu.fermi.gbm.pipeline` | 用真实 TTE GTI 选择 RSP2 加权区间并安全写出单矩阵响应，保留输入文件只读 | 2026-09-01 |
| `BayesFactorResult` / `summarize_bayes_factor` | `jinwu.statistics.model_comparison` | Numerically stable log-evidence and Bayes-factor intervals | 2026-09-02 |
| `model_posterior_probability` / `model_averaged_direction_probabilities` | `jinwu.statistics.model_comparison` | Convert Bayes factors and prior odds to posterior model and directional probabilities | 2026-09-02 |
| `onoff_log_marginal_likelihood` | `jinwu.statistics.model_comparison` | Analytic Poisson ON/OFF background marginal likelihood with a proper Gamma prior | 2026-09-02 |
| `model_averaged_direction_probability_interval` / `onoff_log_profile_likelihood` | `jinwu.statistics.model_comparison` | Propagate evidence/q numerical intervals and provide a normalized ON/OFF profile diagnostic for W-stat cross-checks | 2026-09-02 |
| `recover_raw_off_counts` | `jinwu.statistics.model_comparison` | Recover raw OFF PHA counts from PyXspec source-scaled background rates with fail-closed integer validation | 2026-09-04 |
| `GBMPosHistSelection` / `find_gbm_poshist` / `estimate_gbm_orbit_period` | `jinwu.fermi.gbm.pipeline` | 按目标时刻选择真实或 RapidGBM 风格 30 轨历史 POSHIST，并记录预测来源 | 2026-09-06 |
| `GBMGeometryState` / `fetch_poshist_for_time` / `read_gbm_geometry` | `jinwu.fermi.gbm.poshist` | 按时间取得 POSHIST 并读取单时刻地心位置、地球遮挡、SAA 和 GBM 指向 | 2026-09-06 |
| `SkyMap` / `load_skymap` / `credible_region` / `probability_in_footprint` / `refined_probability` | `jinwu.gw.skymap` | 统一读取 LVK 多分辨率/普通 HEALPix 天图，计算可信区、MOC 覆盖概率和 10--13 阶收敛 | 2026-09-06 |
| `SkyMapData` / `load_skymap` / `sky_map_pixel_vectors` | `jinwu.localization.skymap` | 纯数据 HEALPix 天图读取（本地文件、嵌套 UNIQ、sr^-1 密度），供仪器包使用；jinwu-fermi 的 subthreshold 天图先验由此提供，不再依赖 jinwu-gw | 2026-09-20 |
| `GWPipeline` / `run_gw_pipeline` | `jinwu.gw.pipeline` | 单 GW 警报天区、GBM 与 EP/BAT 图层交叉及静态报告 | 2026-09-06 |
| `GraceDBClient` / `normalize_superevent_id` | `jinwu.gw.gracedb` | 匿名只读检索 GraceDB 超事件、公告版本与文件，支持事件页 URL | 2026-09-06 |
| `spherical_cap_moc` | `jinwu.gw.layers` | 使用 MOCPy 锥体并以自适应 HEALPix 后备构造带来源方法的球冠 MOC | 2026-09-06 |
| `fetch_gbm_products_for_interval` | `jinwu.fermi.gbm.pipeline` | 带单位上下文的跨小时/跨日连续产品下载；已泛化到 jinwu：是 | 2026-09-12 |
| `GBMTargetedSearchInput` / `GBMTargetedSearchConfig` / `GBMTargetedSearchPipeline` / `run_targeted_search` | `jinwu.fermi.gbm.subthreshold` | 外部触发亚临界搜索、位置/天图先验、候选和统计定位产品；已泛化到 jinwu：是 | 2026-09-12 |
| `calibrate_targeted_search` / `calibration_from_searches` / `estimate_candidate_far` | `jinwu.fermi.gbm.subthreshold.calibration` | 同配置离源搜索及有限曝光经验 FAR，零尾返回上限；已泛化到 jinwu：是 | 2026-09-12 |
| `merge_tte_events` / `interval_exposure` / `read_detector_events` / `prepare_search_data` / `MeasuredHistory` | `jinwu.fermi.gbm.subthreshold.data` | 多重事件去重、GTI 活时间、背景和真实姿态；已泛化到 jinwu：是 | 2026-09-12 |
| `make_search_windows` / `spatial_prior_weights` / `evaluate_search_likelihood` / `select_search_candidates` / `run_search_grid` | `jinwu.fermi.gbm.subthreshold.search` | 多尺度窗口、先验加权、GTS 核及候选筛选；已泛化到 jinwu：是 | 2026-09-12 |
| `validate_search_templates` / `make_search_plots` / `write_candidate_localizations` | `jinwu.fermi.gbm.subthreshold.pipeline` / `plots` | 模板来源验证、光变/瀑布图、统计 HEALPix 与响应检查；已泛化到 jinwu：是 | 2026-09-12 |
| `compute_mvt` / `classify_mvt` / `load_validation_curve` / `summarize_resamples` | `jinwu.fermi.gbm.mvt.engine` | 固定上游 Haar MVT 核心、原始返回与中间量、显式上限/失败、经验曲线及条件抽样汇总；已泛化到 jinwu：是 | 2026-09-30 |
| `GBMMVTInput` / `GBMMVTConfig` / `GBMMVTPipeline` / `run_gbm_mvt` | `jinwu.fermi.gbm.mvt` | 独立 GBM TTE MVT 流程、探测器迭代、Poisson 重采样、稳定性与诊断；已泛化到 jinwu：是 | 2026-09-30 |
| `latest_products` / `merge_tte_events` / `interval_exposure` / `read_detector_events` | `jinwu.fermi.gbm.tte` | 从 subthreshold 提取公共 TTE 版本选择、保留多重性的去重、GTI 与计数读取；旧导入保留；已泛化到 jinwu：是 | 2026-09-30 |
| `bin_events` / `prepare_detector` / `peak_snr` / `select_detectors` / `resample_mvt` | `jinwu.fermi.gbm.mvt.data` / `resampling` | 显式时窗/能段 TTE 适配、原版总计数 SNR、累积前缀选探测器与可复现随机流；已泛化到 jinwu：是 | 2026-09-30 |

| `PreparedOnOffMarginalLikelihood` | `jinwu.statistics.model_comparison` | Exact normalized Gamma-Poisson ON/OFF likelihood with cached data terms | 是 |

| `absorption_budget`, `AbsorptionBudget` | `packages/jinwu/src/jinwu/physics/absorption.py` | 单位化中性吸收截面/光深/占比，独立 XSPEC 进程，tbabs/atomic 后端，查询、绘图及导出；闭合失败显式掩码 | 是 |

| `AbsorptionBudget.plot(fraction_scale=...)`, `.show()`, `.from_json()` | `jinwu.physics.absorption` | Accessible opacity plotting, log percentages, Notebook display and archived table reload | 是 |

| `absorption_budget(backend="ztbabs")`, `AbsorptionBudget.plot(energy_scale=...)` | `jinwu.physics.absorption` | 原生 zTBabs/wilm 丰度缩放、线性能量轴与 tau=1 标注 / Native zTBabs/wilm scaling and tau=1 plots | 是 |

| `snr` / `li_ma_snr` | `jinwu.statistics.significance` | 明确单位与背景统计的五种计数显著性；冻结 gv_significance 源码、PP 系统误差与 PG 背景拟合误差；已泛化到 jinwu：是 |

| `_duration_fixed_edges` / `_duration_event_blocks` / `_duration_plateau` / `_duration_koshut` | `jinwu.timing.duration_inputs` / `jinwu.timing.timescale` / `jinwu.timing.duration_quantiles` | 严格定界分箱、已知观测区间事件 BB、累计平台散布、Koshut Eq8–16 与 ON/OFF 方差扩展（内部秒/计数接口） | 是 |
| `_duration_reference_boundary_options` / `_duration_reference_edges` | `packages/jinwu/src/jinwu/timing/timescale.py` | 显式秒参数复用参考WXT移边、孤立事件补边和最终snap规则；不读隐式配置文件，供名义及每次MC定窗使用 | 是 |
| `generate_api_pages` | `docs/_ext/jinwu_docs.py` | 从五包源码 AST 生成规范模块 API、导航与排除清单；供本地和 RTD 构建复用 | 否（文档构建工具） |
| `normalize_docstrings` / `separate_docstring_blocks` | `docs/_ext/jinwu_docs.py` | 构建时统一中英文 NumPy/RST 文档格式、保留代码块并修复块边界；不改分析源码 | 否（Sphinx 文档工具） |
| `_evaluate_expression` | `packages/jinwu/src/jinwu/ftools/ftselect.py` | 按语法树保留优先级并逐元素计算事件筛选表达式 | 是 |
| `_create_flux_chain_at_best_fit` | `packages/jinwu/src/jinwu/spectral/bxa_fit.py` | 计算后验通量后恢复 XSPEC 最佳拟合；可选通量失败与状态恢复失败分开处理 | 是 |
| `_grppha_output_error` | `packages/jinwu/src/jinwu/ftools/grppha_hsp.py` | 共用于两种 HEASoft 后端，检查任务状态、FATAL 信息与分组 PHA 结构 | 是 |
| `_parse_ds9_region_shape` / `parse_ds9_region_line` | `packages/jinwu/src/jinwu/ftools/region.py` | 解析 DS9 区域、保留排除符号及坐标系统；赤道六十进制坐标和显式角秒/角分尺寸 | 是 |
| `_place_lightcurve_fit_labels` | `packages/jinwu/src/jinwu/plotting/plot.py` | `LightcurveFitter.plot_fit` 的智能斜率/折断标签排版；集中像素障碍、碰撞搜索和模型标签职责，使拟合入口直接保留主曲线与残差 | 是 |
| `paper_style` / `paper_figsize` / `save_figure` | `packages/jinwu/src/jinwu/plotting/plotstyle.py` | 论文栏宽、字号与点线按最终尺寸设置，支持 AASTeX 7.0.2 / 7.0.1，默认按内容裁边导出 PNG，显式 bbox_inches=None 保留画布 | 是 |
| `resolve_layout` / `style_context` / `get_style` / `series_style` / `corner_kwargs` | `packages/jinwu/src/jinwu/plotting/plotstyle.py` | 按科学面板结构解析论文或屏幕画布、GridSpec 与保存参数；曲线、能谱和仪器诊断共用，支持四主题与非颜色编码 | 是 |
| `FXTInput` / `FXTPipeline` / `FXTResult` | `packages/jinwu-ep/src/jinwu/ep/fxt/pipeline.py` | FXT L2/L3 逐观测 FXTA/B 联合 PL 拟合、显式短时段重抽、模块计数与条件谱形上限，保留 pile-up 审查状态 | 是 |
| `TAInput` / `TAPipeline` / `TAResult` / `combine_ta_flux_rows` / `save_ta_flux_curve` | `packages/jinwu-ep/src/jinwu/ep/ta.py` | 同源 WXT/FXT 分析、WXT 跨观测共享吸收、统一 EP 时间和观测者系 0.5–4 keV 去吸收通量表与图 | 是 |
| `screen_cosmic_ray_frames` | `packages/jinwu-ep/src/jinwu/ep/wxt/cosmic_rays.py` | CMOSFRAM 唯一匹配、逐帧诊断，以及人工确认后整帧排除并同步 GTI/有效曝光 | 是 |
| `rapid_xmm_upper_limit` / `estimate_upper_limit(observed_method via config)` | `packages/jinwu/src/jinwu/spectral/upperlimit.py` | 固定背景、非负源计数均匀先验的 RapidXMM 后验上限；可选汇总孔径计数并复用响应模板换算流量 | 是 |
| `_cflux_source_components` | `packages/jinwu/src/jinwu/integrations/xspec/prepare.py` | 共用于模型初始化与通量导出，校验吸收在外且cflux包住完整加性源谱，并定位包括自定义模型在内的norm分量 | 是 |
| `_tte_gti_coverage` | `packages/jinwu-fermi/src/jinwu/fermi/gbm/intervals.py` | 复用 GTI 读取并按现有 GDT 事件拼接规则检查实际源/背景窗，返回绝对 MET 秒覆盖与缺口；供下载与窗口门禁共用 | 是 |
| `open_event` / `extract_lightcurve` / `extract_spectra` | `packages/jinwu-gecam/src/jinwu/gecam/backend.py` | GECAMTools 原生事件、带单位选择的光变与谱接口 | 是 |
| `GECAMPipeline` | `packages/jinwu-gecam/src/jinwu/gecam/pipeline.py` | 事件检查、原生光变与谱提取、成品分析、报告和阶段恢复。提供完整响应时运行共享谱拟合 | 是 |
| `SourceAnalysisPipeline` / `SourceAnalysisInput` / `SourceAnalysisConfig` / `SpectralObservation` / `LightcurveProduct` | `packages/jinwu/src/jinwu/workflows/source_analysis.py` | 按显式同源时窗编排逐历元或同历元联合谱拟合、统一 UTC 光变与可选 Gaussian 时域拟合、共同观测者系通量及恢复指纹 | 是 |
| `prepare_ogip_spectrum` | `packages/jinwu/src/jinwu/spectral/spectrum_prep.py` | 从源谱、本底与响应准备 Type-I 拟合输入，可显式排除核实过的通道并保留原因 | 是 |
| `prepare_gecam_spectra` / `gecam_lightcurve_products` | `packages/jinwu-gecam/src/jinwu/gecam/analysis.py` | 将 GECAM 原生 Type-II 谱与光变转换为共享分析输入 | 是 |
| `DockerMount` / `DockerRunner` | `packages/jinwu/src/jinwu/integrations/docker.py` | 显式 Docker context、bind mount、容器环境与安全 argv 的命令预览、同步/异步执行、日志和镜像归档载入 | 是 |
| `WXTDockerRunner` / `FXTDockerRunner` | `packages/jinwu-ep/src/jinwu/ep/docker.py` | 官方 wxtpipeline/fxtchain 容器入口，显式/调用时环境配置、只读 CALDB、独立 PFILES 与 workspace 路径映射 | 是 |
| `module_source_path` | `packages/jinwu/src/jinwu/workflows/pipeline.py` | 从模块对象解析真实源码路径并明确失败，供流水线代码依赖指纹复用 | 是 |
| `needs_sci` / `format_math_label` | `jinwu.reporting` / `jinwu.plotting.plotstyle` | 统一科学计数法判定与带上下误差的 mathtext 标签格式，保留原 plotstyle 导入路径 | 是 |
| `_read_gti_table` | `packages/jinwu/src/jinwu/ogip/validation.py` | 统一 GTI START/STOP 或 TSTART/TSTOP 表解析，保留空扩展继续扫描与返回 None 的调用方差异 | 是 |
| `_prepare_profile_context` | `packages/jinwu/src/jinwu/spectral/likelihood.py` | 为上限与幅度 profile 入口统一 policy、区间、观测名和准备逻辑，保留各自标签与禁用原因 | 是 |
| `_draw_plot_errorbar` | `packages/jinwu/src/jinwu/plotting/plot.py` | 统一 plotfit 数据/残差面板误差棒绘制与样式回退 | 是 |
| `_lc_to_counts` | `packages/jinwu/src/jinwu/ogip/bins.py` | 统一光变 rate→counts、有效曝光和零/NaN 曝光回退策略，供拟合、自动分箱和数据集复用 | 是 |
| `_project_by_overlap` | `packages/jinwu/src/jinwu/timing/binning.py` | 向量化重叠投影，供源/背景拟合与自动分箱按目标箱汇总源箱计数 | 是 |
| `_masked_event_columns` / `_new_event_like` / `_read_column_from_evt` | `packages/jinwu/src/jinwu/ogip/operations.py` | 掩膜提取事件列、保留元数据和对象类型、按需读取 FITS 事件列，供 XSELECT、表达式筛选和区域过滤复用 | 是 |
| `HostGalaxyFinder._save_plotly` | `packages/jinwu/src/jinwu/localization/host.py` | 统一 Plotly HTML/PNG 保存的空图守卫、默认文件名、输出目录和失败提示 | 是 |
| `_load_min_groups` / `_sum_group_columns` / `_group_flags_to_ids` | `packages/jinwu/src/jinwu/ogip/grouping.py` | 统一 loadMin 贪心分组、物理合并首通道/计数求和以及 OGIP/旧组号转换；误差、EBOUNDS 与尾 QUALITY 策略由调用方保留 | 是 |
| `model_fit_options` | `packages/jinwu-ep/src/jinwu/ep/fit_kwargs.py` | 从 EP FitConfig/PlotConfig 生成共享 `fit_xray_models` 关键字，保留 TA 非致命绘图与 FXT 用户覆盖语义 | 是 |
| `EventData._clear_source` / `_current_time_bounds` / `_current_pi_bounds` | `packages/jinwu/src/jinwu/ogip/data.py` | 统一 clear_region/time/energy 的原始事件来源与当前时间/PI 边界推断 | 是 |
| `xselect._clear_source` / `_infer_time_bounds` / `_infer_pi_bounds` | `packages/jinwu/src/jinwu/integrations/xselect.py` | 统一模块级 clear_region/time/energy 的路径解析与可选当前筛选边界保留 | 是 |
| `estimate_exposure_from_eventdata` | `packages/jinwu/src/jinwu/ogip/operations.py` | 从合并 GTI、`OgipMeta` TSTART/TSTOP 或事件跨度估算曝光，可选 `tmin/tmax` 裁剪；供 xselect 与 fextract 共用 | 是 |
| `positive_scalar_or_none` | `packages/jinwu/src/jinwu/timing/binning.py` | 将任意标量/数组规整为正有限中位数，否则返回 `None`；供 alpha 与 txx 计算共用 | 是 |
| `load_skymap_with_table` | `packages/jinwu/src/jinwu/localization/skymap.py` | 解析本地路径或二进制流中的 HEALPix FITS，返回 `SkyMapData` 与原始表副本；GW 层仅保留 URL 获取与 `SkyMap` 包装 | 是 |
| `inverse_gnomonic` | `packages/jinwu/src/jinwu/ftools/teldef_helpers.py` | 将弧度切平面坐标反投影为弧度 RA/Dec；可传入预计算 `sin_dec0/cos_dec0`，供 Teldef 直接路径与 `Det2Sky` 缓存路径共用 | 是 |
| `PipelineInput.resolve_path` | `packages/jinwu/src/jinwu/workflows/pipeline.py` | 将绝对路径原样解析，否则相对输入根目录解析；供 source-analysis 与 GECAM 输入依赖复用 | 是 |
| `_attach_magnitude_error` | `packages/jinwu/src/jinwu/photometry.py` | 将星等误差按一阶相对误差 `flux * ln(10)/2.5 * error` 附到通量 `Quantity.error`，供 fnu/flam/band flux 共用 | 是 |
| `jsonable` | `packages/jinwu/src/jinwu/utils/provenance.py` | 全库统一 JSON 规范化（dataclass/Path/Enum/set/ndarray/NaN→None）；`stringify_unknown=True` 仅用于必须保证任意对象可序列化的 BXA 结果 | 是 |
| `_derived_pha` | `packages/jinwu/src/jinwu/ogip/grouping.py` | 复制物理分组/重采样路径保留的 PHA 元数据（path/exposure/backscal/areascal/header/meta/headers_dump/columns），rate、响应文件与通道键保持默认 | 是 |
| `validate_selection` / `validate_time_bin` | `packages/jinwu-gecam/src/jinwu/gecam/backend.py` | 统一 GECAM 时间范围、时间 bin、能段与 gain 校验，返回规范化 Quantity 数组；供事件光变、谱生成与 pipeline 输入校验复用 | 是 |
| `load_galactic_absorption_cache` | `packages/jinwu/src/jinwu/spectral/galactic.py` | 只读加载并按 schema/service/算法/equinox/坐标校验既有银河吸收缓存，要求总柱密度与 TBabs 值有限为正；供 TA 共享拟合复用 | 是 |
| `save_flux_curve` | `packages/jinwu/src/jinwu/workflows/products.py` | 统一通量曲线数据与科学/quicklook 绘图；`upper_limits`、`single_panel_without_quicklook`、`xlabel`/`ylabel`/`xlog` 为 opt-in，默认保持 WXT 旧双面板与普通点样式 | 是 |
| `build_wxt_spectrum_manifest` | `packages/jinwu-ep/src/jinwu/ep/wxt/pipeline.py` | 构造 WXT 单 bundle 的 DataFile/SpectrumBundle/Manifest，供 WXT pipeline 与 TA 共享拟合复用；DataFile detector 元数据显式控制 | 是 |
| `run_products` / `replot_products` | `packages/jinwu-ep/src/jinwu/ep/daily_products.py` | 审计并拟合 Larry 现成 WXT T100 谱、校准校正光变；从已保存数组和标定无拟合重分箱 | 是 |
| `fit_daily_models` | `packages/jinwu-ep/src/jinwu/ep/daily_fit.py` | 对已准备的 EP 谱比较六个幂律、折断幂律和吸收候选，分别保留参考与采用模型，供现成产品与事件入口复用 | 是 |
| `resolve_daily_fit_options` | `packages/jinwu-ep/src/jinwu/ep/daily_fit.py` | 验证每日光谱候选、通量参考模型与信息准则，供本地观测、事件与 Larry 产品入口复用 | 是 |
| fit_daily_lightcurve | packages/jinwu-ep/src/jinwu/ep/daily_lightcurve.py | 拟合 EP 日常计数率或通量曲线中的分箱时间模型并保存诊断、预测与 PNG | 是 |
| `prepare_observation` | `packages/jinwu-ep/src/jinwu/ep/daily_observation.py` | 按 EP 观测号查找本地 FITS 或 Larry 归档，续接 eptools 任务并核对下载产物身份，供日常分析入口复用 | 是 |
| `observe` | `packages/jinwu-ep/src/jinwu/ep/observation.py` | Notebook 与 CLI 共用的按观测号 EP 分析入口，返回流程状态与产物索引 | 是 |
| `analyze_transient` | `packages/jinwu-ep/src/jinwu/ep/transient_analysis.py` | 委托 `TApipeline` 运行源分析的兼容函数 | 是 |
| `spectral_evolution_row` / `collect_ta_spectral_evolution` / `collect_event_spectral_evolution` | `packages/jinwu-ep/src/jinwu/ep/evolution.py` | 从实际采用的 EP 能谱拟合提取时间分段的通量、光子指数及吸收约束 | 是 |
| `plot_transient_evolution` | `packages/jinwu/src/jinwu/plotting/transient.py` | 在共同观测者时间轴绘制通量、光子指数和吸收柱密度 | 是 |
| `TApipeline` | `packages/jinwu-ep/src/jinwu/ep/ta.py` | Notebook 与 CLI 的源级 WXT/FXT 分析入口，接受 TOML、映射及原有 `TAInput`，旧名 `TAPipeline` 作为别名 | 是 |
| `run_config` | `packages/jinwu-ep/src/jinwu/ep/daily_service.py` | 统一调度 TOML 或映射配置到源级、旧观测、已选产品或显式事件工作流 | 是 |
| `open_archive` / `iter_larry_cases` | `packages/jinwu-ep/src/jinwu/ep/daily_archive.py` | 从 Larry ZIP 或目录读出可用的产品树与目标元数据，供观测定位与拟合复用 | 是 |
| `resolve_path` / `load_toml` / `normalize_cmos` / `same_target_coordinates` | `packages/jinwu-ep/src/jinwu/ep/daily_common.py` | EP 日常配置路径和观测身份共用规则 | 是 |
| `save_transient_evolution` | `packages/jinwu-ep/src/jinwu/ep/evolution.py` | 将 TA、事件与 Larry 的源级谱演化产物汇总到同一 T0 和观测者系通量图表 | 是 |
| `ftgrouppha` | `packages/jinwu/src/jinwu/integrations/heasoft_grouping.py` | 调用 HEASoft 计算最小计数分组，保留 OGIP 原始数据和元数据，供谱准备及文件级接口复用 | 是 |
| `group_pha_python` / `group_min_counts_python` | `packages/jinwu/src/jinwu/ogip/grouping.py` | 纯 Python 设置 PHA 分组标志或物理合并通道，独立于 FITS 写出及 HEASoft | 是 |
| `heasoft_tool_environment` | `packages/jinwu/src/jinwu/integrations/heasoft.py` | 构造具有独立 PFILES、无需交互的外部工具环境，供流程与分组复用 | 是 |
| `fit_binned_lightcurve` / `save_binned_lightcurve_fit` | `packages/jinwu/src/jinwu/timing/temporal_fit.py` | 在时间箱或 GTI 上积分拟合计数率和通量，输出逐箱预测及统一风格 PNG | 是 |
| `RemoteConfig.load` / `resolve_remote_connection` | `packages/jinwu-ep/src/jinwu/ep/remote_config.py` | 读取可在多次 EP 分析间复用的 eptools SSH 配置，解析仪器连接与续接身份 | 是 |
| `load_event_config` | `packages/jinwu-ep/src/jinwu/ep/daily_common.py` | 读取结构一致的 JSON 或 TOML 事件配置，供分析与提交入口复用 | 是 |
| `set_log_axis` | `packages/jinwu/src/jinwu/plotting/plotstyle.py` | 根据时间箱或误差范围设置 log/symlog 轴，保留跨零观测 | 是 |
| `TApipeline.for_target` / `WXTEventInput` | `packages/jinwu-ep/src/jinwu/ep/ta.py` | 用具名参数配置 WXT/FXT 源分析及 WXT 事件分段 | 是 |
| `RemoteConfig.from_hosts` | `packages/jinwu-ep/src/jinwu/ep/remote_config.py` | 用具名参数配置两台仪器的 SSH 连接与远程任务根目录 | 是 |
| `LocalDockerConfig` | `packages/jinwu-ep/src/jinwu/ep/docker.py` | 用具名参数配置并复用本机 WXT/FXT 镜像、CALDB 与运行目录 | 是 |
| `larry_input_files` | `packages/jinwu-ep/src/jinwu/ep/daily_archive.py` | 枚举选定 Larry 源的归档或输入文件，供日常阶段计算指纹 | 是 |
| `xspec_session` | `packages/jinwu/src/jinwu/integrations/xspec/session.py` | 串行保护同一进程内的 PyXspec 拟合、回放或绘图操作 | 是 |
| `NetLightcurve.as_lightcurve` | `packages/jinwu/src/jinwu/workflows/lightcurve.py` | 将源、缩放背景或净计数率投影到具有标准时间、曝光及绘图接口的 `LightcurveData` | 是 |
| `plot_flux_points` | `packages/jinwu/src/jinwu/workflows/products.py` | 按 `FluxPoint` 的时间跨度、不对称误差及显式上限绘制同一标定的通量序列 | 是 |
| `_checked_prepared_parameter_value` / `_set_prepared_parameter_bounds` | `packages/jinwu/src/jinwu/integrations/xspec/prepare.py` | 校验 XSPEC 初值及固定值是否在硬限内，设置显式边界后读回校验，供 MLE 模型初始化和 BXA 先验复用 | 是 |
| `copy_fits` / `edit_fits_header` | `packages/jinwu/src/jinwu/ftools/fits_files.py` | 调用 HEASoft 复制和筛选已有 FITS，或在副本上更新头关键字并验证写出 | 是 |
| `ScanRules` / `register_instrument` | `packages/jinwu/src/jinwu/instruments/config.py` | 同时登记仪器配置、扫描模式、FITS 身份和文件配对规则 | 是 |
| `register_scanner` / `LayoutScanner.select_joint_bundles` / `read_scan_header` | `packages/jinwu/src/jinwu/instruments/base.py` | 注册专用目录实现、选择本次扫描的联合谱成员、复用扫描期间读取的 FITS 头 | 是 |
| `_prepare_xspec_fit` | `packages/jinwu/src/jinwu/integrations/xspec/prepare.py` | MLE 与 BXA 共用的 XSPEC 装谱、选道、模型初始化、冻结和组间链接入口 | 是 |
| `code_dependency_files` | `packages/jinwu/src/jinwu/workflows/dependencies.py` | 将阶段声明的历史模块路径展开为实际执行的源码文件，用于基础流水线与 EP 日常流程的缓存指纹 | 是 |
| `load_bundled_mdb` / `xselect_mdb_environment` | `packages/jinwu/src/jinwu/ftools/xselect_mdb.py` | 共用 XSELECT 任务库定位，供 Python 任务读取默认参数及 WXT/FXT 子进程访问 MDB | 是 |
| `load_bundled_mdb` / `xselect_mdb_environment` | `packages/jinwu/src/jinwu/ftools/xselect_mdb.py` | 读取随包分发的 XSELECT 任务库，向外部提取程序提供调用期间有效的文件路径 | 是 |
| `extract_all_gz_recursive` / `gunzip` | `packages/jinwu/src/jinwu/utils/compression.py` | 递归解压 gzip 文件 | 是 |
| `sha256_file` / `safe_filename_token` / `jsonable` / `write_json` | `packages/jinwu/src/jinwu/utils/provenance.py` | 跨仪器复用的产物哈希、文件名和 JSON 写入 | 是 |
| `BATSurveyPipeline._resolve_backend` | `packages/jinwu-swift/src/jinwu/swift/bat/survey.py` | 统一 BAT survey 下载、巡测、mosaic 等阶段的后端选择与默认实例缓存 | 是 |
| `_load_min_groups` / `_sum_group_columns` / `_group_flags_to_ids` | `packages/jinwu/src/jinwu/ftools/grppha.py` | 统一 loadMin 贪心分组、物理合并首通道/计数求和以及 OGIP/旧组号转换；误差、EBOUNDS 与尾 QUALITY 策略由调用方保留 | 是 |
| `estimate_exposure_from_eventdata` | `packages/jinwu/src/jinwu/ogip/operations.py` | 从合并 GTI、`OgipMeta` TSTART/TSTOP 或事件跨度估算曝光，可选 `tmin/tmax` 裁剪；供 xselect 与 fextract 共用 | 是 |
| `positive_scalar_or_none` | `packages/jinwu/src/jinwu/timing/binning.py` | 将任意标量/数组规整为正有限中位数，否则返回 `None`；供 alpha 与 txx 计算共用 | 是 |
| `_attach_magnitude_error` | `packages/jinwu/src/jinwu/photometry.py` | 将星等误差按一阶相对误差 `flux * ln(10)/2.5 * error` 附到通量 `Quantity.error`，供 fnu/flam/band flux 共用 | 是 |
| `_derived_pha` | `packages/jinwu/src/jinwu/ftools/grppha.py` | 复制物理分组/重采样路径保留的 PHA 元数据（path/exposure/backscal/areascal/header/meta/headers_dump/columns），rate、响应文件与通道键保持默认 | 是 |
| `coerce_float` | `packages/jinwu-swift/src/jinwu/swift/_parsing.py` | 将缺失标记、非法文本与非有限数值规整为 `None`，否则返回有限 float；供 BAT survey 与 GRB pipeline 标量解析共用，BAT 保留前置 `_decode` | 是 |
| `load_galactic_absorption_cache` | `packages/jinwu/src/jinwu/spectral/galactic.py` | 只读加载并按 schema/service/算法/equinox/坐标校验既有银河吸收缓存，要求总柱密度与 TBabs 值有限为正；供 TA 共享拟合复用 | 是 |
| `_checked_prepared_parameter_value` / `_set_prepared_parameter_bounds` | `packages/jinwu/src/jinwu/integrations/xspec/prepare.py` | 校验 XSPEC 初值及固定值是否在硬限内，设置显式边界后读回校验，供 MLE 模型初始化和 BXA 先验复用 | 是 |
| `convert_pickle` | `packages/jinwu/src/jinwu/utils/legacy_pickle.py` | 将可信的旧版 JinWu pickle 转换到规范模块路径，写入新文件 | 是 |
| `_min_counts_grouping` | `packages/jinwu/src/jinwu/ogip/grouping.py` | 为 PHA 分组和重分箱从一次 loadMin 扫描返回 OGIP 分组标志及未达阈值尾组起始索引 | 是 |
| `_min_counts_quality` | `packages/jinwu/src/jinwu/ogip/grouping.py` | 为 PHA 分组和重分箱生成尾组质量标志，可与已有 QUALITY 逐道合并 | 是 |
| `_render_spectrum` / `_render_lightcurve` / `_render_event_txx` | `packages/jinwu/src/jinwu/plotting/libogip.py` | 渲染已加载的 OGIP 输入，供数据对象、时标分析器及公开绘图入口共用 | 是 |
| `_slice_lightcurve` / `_rebin_lightcurve` / `_rebin_events_to_lightcurve` | `packages/jinwu/src/jinwu/ogip/lightcurve.py`、`ogip/rebin.py` | 共享固定网格光变切片、重分箱和事件转计数光变，供 OGIP 数据对象、背景对齐及公开时间分析入口复用 | 是 |
| `_write_pha_fits` | `packages/jinwu/src/jinwu/io/spectrum.py` | 将 PHA 字段序列化为 OGIP FITS，供公开 writer 与对象分组写出共用 | 是 |
| `_decode_evt` | `packages/jinwu/src/jinwu/io/events.py` | 从事件 FITS 提取 OGIP 字段与时间参考，供公开读取器和对象方法共用 | 是 |
| `_decode_lc` / `_guess_ogip_kind` | `packages/jinwu/src/jinwu/io/lightcurve.py`、`io/fits.py` | 共享光变 FITS 字段读取与产品判型，供公开 OGIP 读取器和时标分析复用 | 是 |
| `_extract_pha` | `packages/jinwu/src/jinwu/ogip/xselect.py` | 供 XSELECT Python 与 fextract 兼容入口共用，按时间、区域及通道从事件提取 PHA | 是 |
| `RspData.fold` | `packages/jinwu/src/jinwu/ogip/response.py` | 使用已含有效面积的响应，将区间积分光子通量折叠为逐道计数率 | 是 |
| `read_rsp` / `read_rsp2` / `write_rsp` / `write_rsp2` | `packages/jinwu/src/jinwu/io/api.py` | FITS 读写单响应与按时段排列的有效面积响应 | 是 |
| `event_lightcurve_on_grid` / `resolve_curve_events` | `packages/jinwu/src/jinwu/ogip/rebin.py` | 校验已有光变可重放的事件来源，按明确边界和 GTI 共享事件重计数，供光变重分箱和时标分析使用 | 是 |
| `product_path` | `packages/jinwu/src/jinwu/io/product.py` | 统一选择显式产物路径或按事件、选区、角色、类型与箱宽构建默认保存名 | 是 |
| `resolve_wxt_response` | `packages/jinwu/src/jinwu/instruments/ep.py` | WXT 公共扫描和 pointing 流水线共用的响应引用、产品目录与候选歧义处理 | 是 |
| `find_product_files` | `packages/jinwu-fermi/src/jinwu/fermi/layout.py` | GBM 公共扫描和下载阶段共用的本地 TTE/CSPEC 查找，按探测器及扫描规则选择 | 是 |
| `EventData.rebin` / `bin_event_rows` | `packages/jinwu/src/jinwu/ogip/events.py`、`ogip/selection.py` | 给原始事件行标记时间箱并保留 FITS 时间、GTI 和行载荷 | 是 |
| `EventData.extract_lightcurve` / `XSelectSession.extract_lightcurve` | `packages/jinwu/src/jinwu/ogip/events.py` | 从事件或会话选择提取光变，默认调用 HEASoft XSELECT | 是 |
| `PhaData.group` / `group_pha_file` | `packages/jinwu/src/jinwu/ogip/spectrum.py`、`integrations/heasoft_grouping.py` | 用 HEASoft ftgrouppha 在原有 PHA 通道上设置分组 | 是 |
| `pipeline(config, catalog, target_name=..., ...)` | `packages/jinwu/src/jinwu/workflows/pipeline.py` | 将扫描结果交给 FXT、WXT 或 GBM，按 `target_name` 标记分析目标 | 是 |
| `Catalog.select_source(source_label=...)` | `packages/jinwu/src/jinwu/instruments/base.py` | 用观测产品中的局部源标签选择谱组及共享文件 | 是 |
| `GBMSpectra` | `packages/jinwu/src/jinwu/instruments/config.py` | 扫描 GBM 已有源谱、背景及响应，使用既有 GBM 固定谱形轮廓似然 | 是 |

| `EPPipeline` / `EPProducts` | `jinwu.ep.pipeline` | 按观测号或本地输入准备 WXT/FXT 标准产品，供 TA 复用 | 是 |
| `target_config` / `observation_input` | `jinwu.ep.daily_common` / `jinwu.ep.pipeline` | 共用目标和观测配置、相对路径及仪器输入转换 | 是 |
| `stage_larry_archive` / `load_larry_products` | `jinwu.ep.daily_archive` / `jinwu.ep.daily_products` | 复用 Larry ZIP 解包及 T100 谱、计数光变一致性检查 | 是 |
| `inherit_time_header` / `mjdref_components` | `jinwu.io.fits` | 保留 FITS 分拆参考时刻精度和扩展头覆盖语义 | 是 |
| `HostGalaxyFinder.query_catalog` | `jinwu.localization.host` | 抓取指定天区原始目录表并记录查询结果状态 | 是 |
| `run_sky` | `jinwu.ep.epta.sky` | 保存光学定位 PNG、带归属误差圈的候选表和查询记录 | 是 |

| `OpticalObservation` | `jinwu.photometry` | 保存原报光学测量、逐点出处，换算 AB 与 Fν 并支持值班接续 | 是 |
| `save_flux_density` / `one_kev_flux_density` | `jinwu.ep.epta.flux_density` | 保存逐点光学和 1 keV 通量密度，与已有谱模型和置信口径对应 | 是 |
| `TApipeline.open` / `update` / `history` | `jinwu.ep.epta.pipeline` | 写入新的观测和测光，在 Notebook 继续同一源并保留版本 | 是 |
| `plot_coverage_timeline` | `jinwu.coordination` | 按仪器绘制观测区间，支持触发相对秒数、UTC 日期和共享横轴 | 是 |
| `read_gti` | `jinwu.coordination` | 读取 WXT、BAT、GBM、GRM 等 FITS 产品的 GTI 为绝对时间对，直接供多仪器时间图使用 | 是 |
| `fit_panel_aspect` | `jinwu.plotting.plotstyle` | 按已绘制的坐标框调整论文主图宽高比，保留明确指定的尺寸和行高比例 | 是 |
| `place_legend` | `jinwu.plotting.plotstyle` | 根据图例实测大小选择内置位置或在图外增加空间，支持跨面板共用 | 是 |
| `set_plot_title` / `titles_enabled` | `jinwu.plotting.plotstyle` | 在日常图中设置标题，论文模式默认交给图注说明，供 GDT 等外部绘图入口查询 | 是 |
| `format_parameter` / `format_flux` / `format_photon_index` / `format_column_density` / `format_duration` / `format_fit_statistic` | `jinwu.reporting` | 把标量、带单位的测量和已保存的流量或光子指数格式化为可拼接的纯文本、LaTeX 或 Markdown 片段 | 是 |
| `_overlay_style` / `_small_legend` / `_share_ylabel` | `jinwu.plotting.plotstyle` | 叠加图、联合谱和光变数据集共用的内部绘图工具，区分重复颜色、判断短图例是否适合放入面板、合并相同纵轴标签 | 是 |
| `render_ta_report` / `render_ep_alert` / `format_position` / `format_optical` / `format_luminosity` | `jinwu.reporting` | 拼接北斗警报、定位、光学原报量和 WXT/FXT 值班简报，支持纯文本、Markdown 与 LaTeX | 是 |
| `load_ta_report` | `jinwu.ep.reporting` | 只读载入源级或预制品分析报告，按旧版 JSON 记录的本地产品补齐简报输入 | 是 |
| `format_spectrum` / `render_xspec_summary` / `render_xspec_report` / `render_xray_candidate` / `render_model_comparison` / `render_upper_limit` | `jinwu.reporting` | 按能段、吸收、误差状态和实际统计量输出能谱、模型比较和观测上限 | 是 |
| `render_wxt_report` / `render_observation_summary` / `render_wechat_fit_messages` | `jinwu.reporting.ep` | 分开生成 WXT 采用谱简报、详细观测摘要和逐时段模型消息 | 是 |
| `render_duration_summary` / `render_lightcurve_fit` | `jinwu.reporting.timing` | 汇报时标边界与未解误差、光变拟合参数与统计量 | 是 |
| `query_desi_dr11` / `match_desi_dr11` / `HostGalaxyFinder.query_desi_dr11` | `jinwu.localization.catalogs` / `jinwu.localization.host` | 在线或本地做 DR11 光学交叉匹配，保留形态、质量标记、测光及红移来源 | 是 |
| `dr11_cutout_request` / `dr11_rgb` | `jinwu.localization.catalogs` | 生成 Legacy Viewer 切图参数并读取带天球 WCS 和覆盖掩码的 DR11 grz 彩图 | 是 |
| `_write_gbm_spectrum`（内部） | `jinwu.fermi.gbm.extraction` | 为 `extract_gbm_spectral_products` 统一写出 GDT 2.1 和 2.2 的源谱、背景谱和候选背景谱，保留计数误差和 GTI | 是 |
| `flux_point_from_fit` / `passes_detection_threshold` | `packages/jinwu/src/jinwu/workflows/flux.py` | 从 MLE 或 BXA 最大似然点构造带能段校验的通量测量，按单独的有符号局部显著性判断是否超过阈值 | 是 |
| `WXTPointingInput.external_regions` / `discover_wxt_files` | `packages/jinwu-ep/src/jinwu/ep/wxt/observation.py` | 统一用户区域文件解析及 WXT 指向观测产品选择，供流水线与 EPTA 缓存使用 | 是 |
| `measure_region_exposure` / `prepare_regions` / `exposure_diagnostics` | `jinwu.ep.wxt.exposure` / `jinwu.ep.wxt.regions` | 核对源区与响应、ARM 排除及有效曝光，计算源背景曝光图积分比 | 是 |
| `build_wxt_spectrum_manifest` / `merge_bayesian_blocks_for_spectra` / `native_spectrum` | `packages/jinwu-ep/src/jinwu/ep/wxt/spectra.py` | 组织 WXT 谱产品、按 GTI 合并时段并校验原生谱计数与响应 | 是 |
| `_record_energy_coverage`（内部） | `packages/jinwu/src/jinwu/integrations/xspec/results.py` | 在 MLE 和 BXA 中按 XSPEC 实际使用的谱组能量边界标记 cflux 外推 | 是 |
| `channel_mask_for_band` | `packages/jinwu/src/jinwu/ogip/channels.py` | 校验 RMF/RSP EBOUNDS 并按完整包含或正交叠选择探测器道 | 是 |
| `mask_grouping_input` | `packages/jinwu/src/jinwu/integrations/heasoft_grouping.py` | 合并源谱和背景谱坏道，在临时 PHA 标记带外道并返回连续好道段 | 是 |
| `fit_count_audit` | `packages/jinwu-ep/src/jinwu/ep/wxt/fitting.py` | 核对 WXT 逐段原始与实际拟合 ON/OFF，区分质量标记和能段筛选 | 是 |
| `measure_duration` / `write_lightcurves` / `finalize_intervals` | `jinwu.ep.wxt.timing` / `lightcurves` / `spectra` | 处理 WXT 时标、光变时间轴和 T100、T90 谱与事件的计数一致性 | 是 |
| `stage_source_hashes` / `InstrumentPipeline.implementation_hashes` | `jinwu.workflows.dependencies` / `jinwu.workflows.pipeline` | 分开跟踪共享代码与阶段函数，缺少明确分界时使用全文件指纹 | 是 |
| `gbm_stage_sources` / `require_response_coverage` | `jinwu.fermi.gbm.dependencies` / `jinwu.fermi.gbm.product_times` | 共用 GBM 连续与成品谱的缓存依赖声明、绝对 MET 响应覆盖验证 | 是 |
| `write_spectra` / `write_lightcurves` / `write_report` | `jinwu.fermi.gbm.extraction` / `lightcurves` / `report` | 按职责生成 GBM 探测器谱、光变及带复核标记的汇总 | 是 |
| `energy_channel_mask` | `packages/jinwu/src/jinwu/ogip/channels.py` | 按存储精度比较能道或原生谱组的两端与目标能段 | 是 |
| `InstrumentConfig.spectrum_for_detector` | `packages/jinwu/src/jinwu/instruments/config.py` | 按仪器和探测器确定拟合能段与选道设置 | 是 |
| `tte_channel_range` | `packages/jinwu-fermi/src/jinwu/fermi/gbm/tte.py` | 取得 GBM 光变与谱共用的连续 GDT 道号范围 | 是 |
| `observation_spectrum` | `packages/jinwu-ep/src/jinwu/ep/daily_common.py` | 在各 EP 仪器预设上合并观测配置和分组要求 | 是 |
| `check_larry_spectrum` | `packages/jinwu-ep/src/jinwu/ep/daily_products.py` | 核对 Larry 归档光变定标的固定能段和分组方式 | 是 |
| `minimum_for_target_bins` | `packages/jinwu/src/jinwu/ogip/binning.py` | 在带内连续好道上按目标组数选择整数 ON 计数门槛 | 是 |
| `validate_arf_grid` | `packages/jinwu/src/jinwu/ogip/validation.py` | 核对 ARF 与 RMF 入射网格及有效面积 | 是 |
| `regroup_for_fit` | `packages/jinwu/src/jinwu/spectral/spectrum_prep.py` | MLE 和 BXA 改变拟合能段时，从原始 PHA 选择能道并重新分组 | 是 |
| `event_pi_ranges` | `packages/jinwu-ep/src/jinwu/ep/wxt/spectra.py` | 依据 EBOUNDS 解析和检查 WXT 事件 PI 范围及软硬段分割 | 是 |
| `PreparedOnOffMarginalLikelihood.source_mixture` | `packages/jinwu/src/jinwu/statistics/model_comparison.py` | 在平坦源先验下得到源期望计数的 Gamma 混合后验 | 是 |
| `hardness_ratio` / `hardness_curve` | `packages/jinwu/src/jinwu/timing/hardness.py` | 两个互斥能段的低计数贝叶斯硬度比和等尾可信区间 | 是 |
| `write_hardness` | `packages/jinwu-ep/src/jinwu/ep/wxt/hardness.py` | 核对 WXT 分段计数，输出固定箱、时间块和 T90/T100 硬度 | 是 |
| `read_gti` / `read_gti_with_header` | `packages/jinwu/src/jinwu/io/gti.py` | 读取带绝对历元的 FITS GTI 和继承的时间头，保留 coordination 入口 | 是 |
| `intersect_gti` | `packages/jinwu/src/jinwu/gti.py` | 在同一秒制时间轴求多份 GTI 交集 | 是 |
| `common_gti_coverage` / `SourceAnalysisPipeline.common_exposure` | `jinwu.workflows.joint_gti` / `jinwu.workflows.source_analysis` | 检查共同 GTI、空洞与各成员覆盖比例 | 是 |
| `posterior_predictive_counts` / `bxa_predictive` | `jinwu.spectral.predictive` / `jinwu.integrations.xspec.predictive` | 在各响应折叠后模拟计数和诊断条件预测偏差 | 是 |
| `plot_count_predictions` | `packages/jinwu/src/jinwu/plotting/predictive.py` | 绘制逐组模拟区间、标准化残差和累计 Q–Q 图 | 是 |
| `InstrumentPipeline.plan` | `packages/jinwu/src/jinwu/workflows/pipeline.py` | 按实际缓存校验规则预览阶段动作与原因 | 是 |
| `spectral_lags` / `SpectralLagResult` | `packages/jinwu/src/jinwu/timing/lags.py` | 根据多能段原始 ON/OFF 计数求观测者系互相关时滞，保留峰位模拟与质量诊断 | 是 |
| `event_windows` / `resolve_bands` / `count_windows` | `packages/jinwu/src/jinwu/timing/lag_events.py` | 统一时滞分析的半开时间窗、GTI 核验及完整带内道计数 | 是 |
| `wxt_spectral_lags` | `packages/jinwu-ep/src/jinwu/ep/wxt/lags.py` | 复用 WXT 指向流水线源区和背景区事件测量能段间时滞 | 是 |
| `gbm_spectral_lags` | `packages/jinwu-fermi/src/jinwu/fermi/gbm/lags.py` | 按 GBM 触发 TTE 的各道死时间和控制时间窗测量多能段时滞 | 是 |
| `plot_spectral_lags` / `plot_lag_energy` | `packages/jinwu/src/jinwu/plotting/lags.py` | 绘制净光变、互相关与模拟峰分布以及时滞和能量的关系 | 是 |
| `infer_spectral_lags` / `LagInference` | `packages/jinwu/src/jinwu/timing/lag_inference.py` | 从已测时滞反演互相关峰的置信集合，双侧检验零时滞，保留多峰分段和跨能段对校正 | 是 |
| `mccf` / `MCCFResult` | `packages/jinwu/src/jinwu/timing/lag_mccf.py` | 从原始能段计数测量多尺度相位平均互相关，分开积分宽度和时滞步长，报告自动选窗和各尺度峰位 | 是 |
| `calibrate_lags` / `LagCalibration` | `packages/jinwu/src/jinwu/timing/lag_calibration.py` | 联合模拟原始 ON/OFF 计数，校准宽度选择、非零时滞检验与跨尺度置信集合 | 是 |
| `plot_lag_stability` | `packages/jinwu/src/jinwu/plotting/lags.py` | 绘制峰位随积分窗宽的变化、所选窗宽与各段同时置信集合 | 是 |
| `query_simbad` | `packages/jinwu/src/jinwu/localization/catalogs.py` | 查询 SIMBAD 位置、标识、分类、亮度、视差和文献距离，保留服务与查询记录 | 是 |
| `rank_counterparts` | `packages/jinwu/src/jinwu/localization/counterparts.py` | 按历元核对 SIMBAD、Gaia 和历史 X 射线源，列出误差圈内候选及多重匹配 | 是 |
| `read_atlas` / `query_atlas` | `packages/jinwu/src/jinwu/localization/lightcurves.py` | 读取、提交或接续 ATLAS 差分强制测光，保留带符号流量、误差及质量标记 | 是 |
| `query_ztf` / `query_hiligt` | `packages/jinwu/src/jinwu/localization/lightcurves.py` | 按位置查询 IRSA ZTF 光变和 ESA HILIGT 历史 X 射线观测与上限 | 是 |
| `run_sky` | `packages/jinwu-ep/src/jinwu/ep/epta/sky.py` | 按 WXT/FXT 误差圈生成对应体、宿主和 ROSAT 图，检查底图覆盖并提供 Aladin 交互核查 | 是 |
| `run_lightcurves` | `packages/jinwu-ep/src/jinwu/ep/epta/history.py` | 在指定天球位置对照 ATLAS、ZTF、历史 X 射线与 EP 测量，保存各自能段的 ECSV 和 PNG | 是 |
| `DutyResult.plot_lightcurves` | `packages/jinwu-ep/src/jinwu/ep/epta/timeline.py` | 在值班 Notebook 显示该版本保存的对应体光变图 | 是 |
| `download_cutout` | `packages/jinwu/src/jinwu/localization/images.py` | 获取光学或 RASS 天球 WCS 切图，逐个检查定位圈覆盖并报告各次查询状态 | 是 |
| `atlas_template_changes` | `packages/jinwu/src/jinwu/localization/lightcurves.py` | 标出有效 c/o 波段差分测光跨越的已知 ATLAS 参考图更换时间和公告出处 | 是 |
| `query_catalog` / `catalog_positions` | `packages/jinwu/src/jinwu/localization/catalogs.py` | 直接查询单个星表并校验原表的 ICRS 坐标，供宿主和对应体查询共用 | 是 |
| `gaia_source_id` / `classify_gaia_source` / `classify_ps1_source` | `packages/jinwu/src/jinwu/localization/catalogs.py` | 校验 Gaia 标识符精度并解析 Gaia、PS1 的分类依据 | 是 |
| `SkyImage.read` / `SkyImage.crop` | `packages/jinwu/src/jinwu/localization/images.py` | 读取 FITS、核对定位圈覆盖，裁剪时同步更新 WCS | 是 |
| `check_hiligt` | `packages/jinwu/src/jinwu/localization/lightcurves.py` | 核查在线或本地 HILIGT 返回的状态、位置与查询标签 | 是 |
| `read_xray_rows` | `packages/jinwu-ep/src/jinwu/ep/epta/flux_density.py` | 读取 EP 演化记录，供谱密度和历史光变共用 | 是 |
| `resolve_sky_inputs` / `reuse_sky_inputs` | `packages/jinwu-ep/src/jinwu/ep/epta/sky.py` | 解析天区输入路径并筛选上一版可复用的星表和切图 | 是 |
| `write_ecsv` | `packages/jinwu/src/jinwu/utils/provenance.py` | 原子写出保留单位与元数据的 Astropy ECSV 表 | 是 |
| `_write_gbm_spectrum`（内部） | `jinwu.fermi.gbm.pipeline` | 为 `extract_gbm_spectral_products` 统一写出 GDT 2.1 和 2.2 的源谱、背景谱和候选背景谱，保留计数误差和 GTI | 是 |
| `scalar_time` | `jinwu.time` | 把单个 UTC 字符串、Time 或 GPS 秒整理成标量 UTC 时间 | 是 |
| `celestial_image` | `jinwu.io.fits` | 从 FITS HDUList 取有效的二维或 RGB 图像、天球 WCS 和有效像元 | 是 |
| `Localization` / `SkyFootprint` / `CoverageResult` / `footprint_from_circle` / `footprint_from_polygon` / `spherical_cap_moc` / `instrument_unions` / `exposure_moc` | `jinwu.localization.regions` | 仪器无关点位、圆、多边形、MOC、曝光区域与仪器并集 | 是 |
| `credible_region` / `credible_region_stats` / `probability_in_footprint` / `refined_probability` / `pixel_indices` / `match_positions` | `jinwu.localization.skymap` | 原生 HEALPix 单元、密度排序、可信区积分与批量位置匹配 | 是 |
| `allsky_xy` / `draw_sky_path` / `draw_moc` / `draw_region` / `draw_position` / `draw_density` / `draw_wcs_image` / `draw_wcs_circle` / `tangent_wcs` | `jinwu.plotting.sky` | 在已有天图或 WCS 轴绘制几何、定位和概率 | 是 |
| `plot_sky_coverage` / `plot_cumulative_coverage` | `jinwu.coordination.sky` | 多仪器全天、局部及组合天图与累计覆盖图 | 是 |
| `ExposureField.from_fits` / `coverage_history` / `coverage_at` / `simultaneous_coverage` | `jinwu.coordination.coverage` | 固定指向 GTI、累计覆盖、指定时刻的掩膜与概率并交 | 是 |
| `plan_followup` / `limit_map` / `detection_probability` | `jinwu.coordination.planning` / `jinwu.coordination.sensitivity` | 目录指向、按原生像元的响应上限和恢复概率 | 是 |
| `coincidence_ratio` / `time_slide_test` / `fraction_upper_limit` | `jinwu.statistics.coincidence` | 位置与时间符合、时间平移及零探测样本比例上界 | 是 |
| `pointing_exposure` / `query_pointings` | `jinwu.ep.observation` | 配对 WXT/FXT 原生曝光，并按时刻查询 ESA 公开 EP 观测 | 是 |
| `gbm_footprint` / `gbm_coverage_for_skymap` | `jinwu.fermi.gbm.coverage` | 从实测或回推姿态构建 GBM 几何掩膜，按需积分天图 | 是 |
| `inspect_notice` / `event_history` | `jinwu.gw.events` | 单条 LVK 通知的快速判读及历次不可变公告与定位图比较 | 是 |
| `read_gwtc` / `search_counterparts` / `match_catalog` / `match_target` / `match_positions` | `jinwu.gw.catalog` / `jinwu.gw.counterparts` / `jinwu.gw.skymap` | 从电磁源反查 GWTC、GraceDB 或 GWOSC 并匹配天图 | 是 |
| `GWObservation` / `search_gbm` | `jinwu.gw.observation` / `jinwu.gw.followup` | GWOSC 时段、天线响应和 ASD，转交 GBM 定向搜索 | 是 |
| `rank_galaxies` / `luminosity_bounds` / `injection_study` | `jinwu.gw.constraints` | 星系排名、光度距离传播和三维后验注入抽样 | 是 |
| `event_summary` / `plot_changes` / `plot_matches` / `write_followup` / `circular_draft` | `jinwu.gw.report` | 值班快报、版本与匹配图、跟踪报告与人工复核草稿 | 是 |
| `shade_moc` | `jinwu.plotting.sky` | 在全天图标记覆盖侧或地球遮挡侧 | 是 |
| `plot_gbm_earth` | `jinwu.fermi.gbm.plot` | 按参考时刻绘制 GBM 轨迹、SAA 边界及 POSHIST 采样状态条 | 是 |
| `read_gecam_b_geometry` | `jinwu.gecam.analysis` | 配对 POSATT 的四元数和 J2000 位置，输出 25 个 GRD 轴向和地球遮挡边界 | 是 |
| `refined_probabilities` | `jinwu.localization.skymap` | 同阶细化球面边界、并集和交集，返回最终 MOC 与积分收敛记录 | 是 |
| `gbm_regions_at` / `with_gbm_integrals` | `jinwu.fermi.gbm.coverage` | 共用几何、状态及探测器掩膜，将最终积分绑定到 GBM 结果 | 是 |
| `layer_role` / `integrate_layers` | `jinwu.gw.layers` | 检查时间、来源与定位角色，积分有效仪器视场及其与 GBM 的交集 | 是 |
| `validate_http_url` / `public_get` | `jinwu.utils.http` | 验证公开下载与逐跳重定向，限制尝试次数和超时 | 是 |
| `notice_order` / `ordered_notices` | `jinwu.gw.gracedb` | 按公告发布时间及同文件修订号排序，去除未锁定的重复别名 | 是 |
| `EPAttitude.open` / `at` / `rotation_at` / `EPFrame` | `jinwu.ep.attitude` | 插值 EP 姿态、轨道与可用状态，限制姿态缺口，不外推 | 是 |
| `EPAttitude.earth_elevation` / `earth_visible` | `jinwu.ep.attitude` | 计算单方向或逐时方向相对 EP 几何地平线的角度和可见性 | 是 |
| `wxt_teldefs` / `WXTGeometry.from_caldb` / `from_files` / `WXTDetector.from_teldef` | `jinwu.ep.wxt.fov` | 按时间和 CMOS 号选择及加载有效 TELDEF | 是 |
| `WXTDetector.raw_to_det` / `pixel_to_sky` / `pointing` / `boundary` / `contains` | `jinwu.ep.wxt.fov` | 畸变校正、ICRS 逐片指向、边界及源查询 | 是 |
| `WXTDetector.footprint` / `WXTField.as_moc` / `WXTGeometry.fields` / `footprint` / `pointing` | `jinwu.ep.wxt.fov` | 构造带时间的逐片及去重阵列视场，可按轨道遮挡细化 | 是 |
| `WXTGeometry.find_cmos` / `transit_windows` / `plot` / `plot_wxt_fields` | `jinwu.ep.wxt.fov` | 查询命中芯片与过境采样，按模块绘制逐片 WXT 编号、重叠放大图、遮挡和天图 | 是 |
| `fetch_wxt_auxiliary` / `WXTAuxiliary.layer` | `jinwu.ep.wxt.archive` | 按触发时间查询 EP 候选观测，从本地或 SFTP 取回并验证 ATT、ORB、MKF，生成可复用的 GW 图层 | 是 |
| `svom_pointing` / `SVOMPointing.grm_centers` / `eclairs_footprint` / `masks` / `svom_earth` | `jinwu.coordination.svom` | 查询 SOQT 实际观测段，计算 GRM 三轴和 ECLAIRs 方形视场，用历史 TLE 与 WGS84 估计几何遮挡 | 是 |
| `GW.update` / `load` / `credible_region` / `coverage` / `area` / `summary` / `plot` / `InstrumentView` | `jinwu.gw.api` | 单事件按需查询 GBM、WXT、GRM 与 ECLAIRs，增量归档、只读复现，查询指向、交集面积和后验概率 | 是 |
| `GW.catalog` / `CatalogEvent` / `GW.catalog_skymap` / `GW.reweight` | `jinwu.gw.api`、`jinwu.gw.public_data` | 按 GraceDB 或 GWTC 编号锁定发布数据，选择正式定位图，在固定观测掩膜上重算概率 | 是 |
| `GW.strain` / `StrainData.read` / `asd` / `whiten` / `q_transform` | `jinwu.gw.strain`、`jinwu.gw.api` | GWOSC 多台站应变、质量与注入筛选、离源噪声和时频分析 | 是 |
| `GW.posterior` / `read_posterior` / `GWPosterior.summary` / `corner` | `jinwu.gw.posterior`、`jinwu.gw.api` | 读取指定 PESummary 后验、等尾区间与单模型波形配置 | 是 |
| `matched_filter` / `MatchResult` / `plot_summary` / `plot_snr` | `jinwu.gw.waveform`、`jinwu.gw.strain_plot` | 投影双黑洞样本、网络共同延迟匹配、残差和诊断图 | 是 |
| `gbm_detector_names` | `jinwu.fermi.detectors` | 按仪器顺序解析 NaI、BGO 或探头名，统一绘图标注 | 是 |
| `gbm_saa_boundary` / `plot_gbm_earth(return_track=True)` | `jinwu.fermi.gbm.plot` | 选取 GDT 历史边界，复用原 POSHIST 轨迹和 SAA 标志 | 是 |
| `EPFrame.saa` / `mkf_ground_track` | `jinwu.ep.attitude` | 从匹配的 MKF 行获取 EP 的 SAA 状态与星下点轨迹 | 是 |
| `fetch_wxt_plan` / `read_wxt_plan` | `jinwu.ep.wxt.plan` | 保存官网滚动计划，按 UTC 时刻选择经网格校验的 WXT 计划视场 | 是 |
| `svom_saa` / `svom_ground_track` | `jinwu.coordination.svom` | 复用 SVOM 轨道和 SSTOMP 的 GRM、ECLAIRs 规划边界，逐仪器估计 SAA | 是 |
| `GW.saa` / `GW.earthmap` / `saa_status` / `plot_earthmap` | `jinwu.gw.api`、`jinwu.gw.earth` | 按同一份报告查看各仪器状态、来源、地面轨迹与时间条 | 是 |
| `saaline(path, at=None)` | `jinwu.ep.attitude`，从 `jinwu.ep` 导入 | 读取本地 EP SAA 开放参考线，东经和纬度带单位，仅供绘图 | 是 |
| `energetics` / `EnergeticsResult.summary` | `jinwu.physics.energetics` | XSPEC、BXA 联合样本逐行传播谱形、通量与红移，保留权重和边缘分位数 | 是 |
| `k_correction` / `eiso` / `liso` | `jinwu.physics.energetics` | 能量积分、带外占比、各向同性等效能量与峰值光度 | 是 |
| `restframe_epeak` / `restframe_duration` / `restframe_lightcurve` | `jinwu.physics.energetics` | 静止系谱峰、时长、固定能段光变与光度 | 是 |
| `fluence_ratio` / `photon_to_fnu` | `jinwu.physics.energetics` | 同一时窗内的能量注量比和微分光子谱到频率流量密度的转换 | 是 |
| `source_flux_likelihood` | `jinwu.spectral.likelihood`，从 `jinwu.spectral` 导入 | 复用响应模板、计数和背景配置生成通量似然，ON/OFF 可显式边缘化 | 是 |
| `FluxLikelihood.gaussian` / `from_net_rate` / `from_scan` / `combine` / `upper_bound` | `jinwu.statistics.stacking` | 有符号净率、已保存扫描、同通量叠加与外侧交点 | 是 |
| `FluxRatioEvent` / `stack_flux_ratio` / `RatioStack.upper_bound` | `jinwu.statistics.stacking` | 联合扫描伽马与 X 射线通量比、散布、零辐射比例，保留逐源贡献 | 是 |
| `LinearRelation.fit` / `loglike` / `posterior` / `LineFit.predict` | `jinwu.statistics.relations` | 双变量协方差、删失、BCES、ODR、最大似然与贝叶斯直线回归 | 是 |
| `RelationSource.from_posterior` / `from_likelihood` / `LinearRelation.effective_samples` | `jinwu.statistics.relations` | 单源联合样本去原先验、二维似然积分与有效权重诊断 | 是 |
| `RelationPosterior.summary` / `predict` / `predictive_check` | `jinwu.statistics.relations` | 边缘分位数、预测分布与重复观测检验 | 是 |
| `GRB_RELATIONS` / `GRBRelation.coordinates` / `measurements` / `posterior_source` / `predict` | `jinwu.physics.relations` | 九种 GRB 关系的单位、坐标、误差变换和本征量后验接入 | 是 |
| `partial_correlation` / `efron_petrosian` | `jinwu.statistics.correlation` | 控制红移等协变量的偏相关和已知单侧截断的秩检验 | 是 |
| `FluxLikelihood.write` / `read` | `jinwu.statistics.stacking` | 用 ECSV 保存和恢复逐事件通量、完整似然、剖面标记和观测元数据 | 是 |
| `Bandpass.mean_fnu` / `band_extinction` / `deredden` | `jinwu.physics.optical` | 光子响应加权测光、银河系与宿主消光、星等和流量密度修正 | 是 |
| `beta_ox` | `jinwu.physics.optical` | 光学至 X 射线谱指数、上下界和 Jakobsson、van der Horst 暗暴判据 | 是 |
| `lyman_break_scan` | `jinwu.physics.optical` | 用多波段通量、颜色、透过率及非探测阈值筛选高红移候选 | 是 |
| `pulse_shape` | `jinwu.timing.morphology` | 采样光变半高处上升、衰减、FWHM 与不对称性，标识覆盖不全 | 是 |
| `classify_spectral_evolution` | `jinwu.timing.morphology` | 由谱峰与时间、能量通量、光子通量的秩相关筛查谱演化 | 是 |
| `afterglow_peak` / `smooth_peak_time` / `initial_lorentz_factor` | `jinwu.physics.afterglow` | 余辉转折峰时、局部协方差和薄壳减速假设下的洛伦兹因子及限值方向 | 是 |
| `closure_relations` | `jinwu.physics.afterglow` | 联合比较绝热 ISM、风介质和快慢冷却同步辐射分支 | 是 |
| `background_stability` | `jinwu.timing.background` | 同一源窗下对比不同背景窗口、多项式阶数和 OFF 区域的净计数与误差 | 是 |
| `compare_runs` | `jinwu.workflows.comparison` | 只读比较阶段清单、响应指纹、状态、实际配置或结果 JSON | 是 |
| `parameter_table` / `export_parameter_table` | `jinwu.reporting.tables` | 将拟合和限值写成 AASTeX、带单位和掩码的 ECSV 及定宽 MRT | 是 |
| `prepare_response` / `PreparedResponse.fold` | `jinwu.spectral.folding` | 准备 RMF + ARF 或完整 RSP 的选道、曝光、积分及固定透过率，复用同一响应折叠光子谱 | 是 |
| `ScanSpectrum` / `profile_scan` | `jinwu.spectral.scan_inputs` / `jinwu.spectral.profiles` | 用已准备的谱或计数数组联合扫描 Band、截断幂律、幂律及折断幂律，逐点拟合共享振幅和独立背景 | 是 |
| `ProfileScan.profile` / `limits` / `limits_by` | `jinwu.spectral.profiles` | 投影似然、固定指数切片、条件区间表、多解及搜索边界诊断 | 是 |
| `ProfileScan.to_table` / `write` / `read` | `jinwu.spectral.profiles` | 带单位保存、校验并恢复网格、统计量与输入指纹 | 是 |
| `profile_intervals` | `jinwu.statistics.profiles` | 线性或对数插值求全部阈值区间，保留未闭合端点 | 是 |
| `XspecAbsorption` | `jinwu.integrations.xspec.absorption` | 以明确的柱密度和红移计算每个入射能箱的固定 TBabs 或 TBabs × zTBabs 透过率 | 是 |
| `plot_limits` / `plot_contour` | `jinwu.plotting.profiles` | 在已有或新建坐标轴绘制一维剖面与二维等高线 | 是 |
| `jw.fit_lc` / `jw.pulse` | `jinwu.workflows.lightcurve` | 对数组、读取的光变或净光变做直接拟合或脉冲测量，时间统一为秒 | 是 |
| `FitResult.plot` | `jinwu.timing.fit` | 从现有拟合结果直接画光变与残差，根据非正样本自动选择线性刻度 | 是 |
| `jw.spectrum` | `jinwu.spectral.spectrum_prep` | 显式能段下读取所选 PHA 的同目录关联文件并准备谱副本 | 是 |
| `jw.scan` / `ProfileScan.plot` | `jinwu.spectral.profiles` | 标量固定、数组扫描，自动选择一维或二维剖面图 | 是 |
| `import jinwu as jw` | `jinwu/__init__.py`、`jinwu/api.py` | [日常函数速查](docs/api.rst)，已安装的仪器包按需访问，如 `jw.ep.observe` | 是 |
| `jw.readfits` | `packages/jinwu/src/jinwu/io/api.py` | 通用读取本地事件、光变、能谱、ARF、RMF、RSP 和 RSP2，按需加载，保留 `jinwu.io.readfits` | 是 |
