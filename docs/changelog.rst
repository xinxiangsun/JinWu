Changelog
============

v0.7.1 (2027-01-02)
-------------------

* ``jw.readfits(path, kind=None)`` 成为 :ref:`通用 FITS 读取入口 <readfits-guide>`。
  原有 ``jinwu.io.readfits`` 继续可用，类型识别和数据对象保持不变。
* :doc:`快速入门 <quickstart>` 提供可下载的示例脚本、预期输出和光变拟合图。
  :ref:`日常调用速查 <daily-api>` 按任务列出 48 个核心入口，可直接跳转到参数说明。
* 补充常用函数的交互式帮助，说明源谱与响应的关联、背景比例、时间与能量单位，
  以及如何判断持续时间误差和谱参数上下限是否可用。

v0.7.0 (2027-01-01)
-------------------

* 新增 ``import jinwu as jw``，提供 :ref:`日常调用速查 <daily-api>` 和
  :doc:`快速入门 <quickstart>`。支持从数组拟合光变、从本地 PHA 关联配套文件、
  直接用标量和数组扫描谱形、按名称输入 GRB 测量值。旧入口保持可用。
* 已安装的仪器子包可通过 ``jw.ep``、``jw.fermi`` 等入口按需加载。
  ``jinwu-ep`` 支持 ``eptatools`` 0.5，并保留对 0.4 的支持。
* 核心和 EP、Fermi、GECAM、GW、协调包使用 ``setuptools>=77.0.3`` 及 SPDX 元数据。
  许可证仍为 ``GPL-3.0-or-later``。Python 3.12 及以上的文档构建工具升级至 Sphinx 9。
* ``jw.fit_lc`` 默认用 TRF，旧拟合器仍默认用 LM。拟合结果和扫描结果可直接
  ``.plot()``。``jw.table`` 与 ``jw.export_table`` 可以直接接收光变拟合结果。
* ``jw.net_lc`` 读取逐箱 ``TIMEDEL`` 和有效曝光，统一时间单位后核对源与背景的
  时间参考及分箱。修正变宽时间箱净计数率和误差的计算。
* 对后验样本、先验、似然与上下限标志中的缺失值显式报错，防止掩码下的值参与计算。
* 新增 :doc:`usage/spectral_profiles`。复用 ``PreparedSpectrum`` 或独立的计数数组，
  联合扫描 Band、幂律、截断幂律和折断幂律，保留多段区间和未闭合端点。
* ``prepare_ogip_spectrum`` 支持显式排除完整谱组的道号，保留原始数据和排除原因。
* 分离准备好的能谱、响应折叠、计数似然和上限构造。原有导入路径仍可用。
  常用光学、参数排版和流程入口按需加载依赖。
* 净光变接口集中到 ``jinwu.workflows.lightcurve``。直接调用 ``plot_net_lightcurve``
  默认只保存 PNG。原来依赖同时生成 SVG 的脚本可显式传 ``formats=("png", "svg")``。
* 修复高背景和极端归一化单位下源振幅或上限误判为零的问题。
  对角背景协方差复用逐道解析解，相关背景使用解析梯度并检查边界最优性。
  ``source_flux_likelihood`` 的非边缘化结果改用饱和似然作为零点，
  见 ``metadata["loglike_reference"]``。跨版本比较请使用 ``delta_stat``。
* 修正计数谱灵敏度模拟的 ``trial_count``，计入所有振幅的注入次数。
  最后一次扩大振幅达到目标功效时也会继续二分搜索。
* 新增 :doc:`usage/optical` 和 :doc:`usage/afterglow`，支持光子响应加权的消光、
  暗暴判据与多波段候选筛查、峰时和初始洛伦兹因子估算、ISM 和风介质闭合关系对照。
* 新增 :doc:`usage/transient_diagnostics`，提供脉冲半高宽、谱峰演化和背景选择检查。
* 新增 :doc:`usage/results`，可只读比较流程清单，导出 AASTeX、ECSV 和 MRT 参数表。
* 新增 :doc:`usage/energetics`。从 XSPEC 和 BXA 联合样本计算 GRB 能量、光度、
  静止系谱峰与时长，逐行传播红移和谱形不确定度，并给出目标能段的带外能量占比。
* 新增 :doc:`usage/stacking`，可复用单事件扫描或从计数和响应构建联合似然，
  传播 X 射线通量误差，扫描通量比的散布及零辐射成分占比。
* 新增 :doc:`usage/relations`，支持双变量测量误差、上下限、单源二维似然和带原先验的成对后验，
  提供九种 GRB 关系的坐标约定、偏相关和截断样本检验。

v0.6.0 (2026-12-28)
-------------------

* 修复 GBM 地球遮挡方向。将无距离的地心方向转至 ICRS，补充姿态缺口检查、
  30 轨预测来源和 GDT 独立核对。建议重算旧版依赖地球遮挡的覆盖结果。
* 新增 :doc:`usage/gw_coverage` 的单事件 Python 接口与增量归档，支持公开警报、
  GWTC 天图、官方质量后验及可选的应变和匹配滤波分析。
* WXT 可按时刻读取用户授权的辅助文件和标定，重建 48 片 CMOS 视场。
  协调包支持带时段的视场求交与独立的 SVOM 几何模型。
* :ref:`epta-counterparts` 支持独立查找对应体、检查 SIMBAD 和 Gaia 距离及 ROSAT
  历史源，生成带光学底图和误差圈的 Aladin 页面。可按候选补查 ATLAS、ZTF 与历史
  X 射线光变，保留各自能段和上限。更新天区时可复用已有 EP 测量。
* GW 报告增加四仪器 SAA 状态、联合地球图、可选 GBM 探头标注和独立的 EP 计划视场。
  地球图可用开放点线展示自备的 EP 参考边界，状态仍取同时刻的原始标志。
  支持从官方后验读取双星源参考系质量。GW 投影要求 ``ligo.skymap>=2.5.4``。

v0.5.9 (2026-12-27)
-------------------

* :doc:`usage/spectral_lags` 新增多尺度 MCCF、自动选窗和跨尺度峰位比较。
  ``calibrate_lags`` 从原始 ON/OFF 计数联合模拟，校准搜索后的非零时滞检验与分段置信集合。
  原有 CCF 和 ``infer_spectral_lags`` 仍可单独使用。
* 新增按积分窗宽绘制时滞的工具。多尺度结果保留各窗宽的峰位、选择频率和同时置信集合。
  有限时间窗内减均值可能使峰位向零偏移。根据实测光变估计模板时，校准可能偏保守。

v0.5.8 (2026-12-27)
-------------------

* 新增 :doc:`usage/spectral_lags`。GBM 触发 TTE、WXT 指向和原始 ON/OFF 计数共用
  互相关峰位测量。``infer_spectral_lags`` 独立给出近似置信区间、非零时滞双侧检验、
  多重比较校正和分段结果。实测峰位的泊松重采样分位数仍单独保留。
* EP、GBM 和 GECAM 使用仪器配置中的能道规则，核对 PHA、背景、RMF 及 ARF 的网格。
  WXT、FXT 和 GRM 先排除带外道再分组。WXT 保留 0.5–4.0 keV 内的完整道，
  默认以约 20 组为目标。FXT 目标为 50–100 组，稀疏谱按实际可用道数分组。
* 修正 WXT 恢复缓存与探测判定、BXA 通量能段的一致性，新增硬度曲线、
  共同 GTI 和响应折叠后的计数预测诊断。见 :doc:`usage/ep_wxt_fxt`、
  :doc:`usage/source_analysis` 与 :doc:`usage/bxa_fitting`。
* 拆分 GBM 和 WXT 工作流、时标与上限计算。``pipeline.plan()`` 可预览各阶段
  的执行、复用及失效原因。见 :doc:`usage/pipeline_framework`。
  EP、Fermi、GECAM 与 coordination 插件需要 0.5.8 或更高的 0.5 系列核心包。

v0.5.7 (2026-12-20)
-------------------

* 新增 ``conda install 'jinwu=0.5.7[extras=conda]'``，安装 ``jinwu[all]`` 中除
  Rust 扩展以外的依赖。pip 的 ``[all]`` 仍包含 ``jinwurs``。见 :doc:`installation`。
* ``jinwu-fermi`` 支持 ``astro-gdt 2.1.0`` 和 ``astro-gdt-fermi 2.1.1``，
  可保留 SciPy 1.16.1。适配旧版 GDT 的连续事件 GTI 和背景谱计数误差写出。
* 核心包支持 NumPy 1.23.5 和 Astropy 5.3.4。EP 定位图兼容旧版 WCS 返回的索引列表。
  GW 插件也放宽了 astropy-healpix、MOCPy 和 ligo-gracedb 的版本下限。
* 修复 ``conda-pypi`` 将 ``ligo.skymap`` 记作 ``ligo-skymap`` 导致的安装失败。
  ``jinwu-gw`` 使用共享的 HEALPix 读取器，移除了未使用的 ``ligo.skymap`` 依赖，
  并直接声明绘制 MOC 边界所需的 ``networkx``。天图读取和覆盖概率计算保持不变。

v0.5.6 (2026-12-20)
-------------------

* 光学交叉匹配和宿主候选查询新增 DESI Legacy Imaging Surveys DR11。
  ``HostGalaxyFinder.run(dr11_only=True)`` 可独立于 CDS 获取星表和 grz 底图。
  NOIRLab TAP 不可用时，Legacy Viewer 提供不含红移的 Tractor 记录。见 :doc:`usage/catalogs`。
* EPTA 支持 ``ls-dr11`` 星表和定位图。候选表分列到定位中心与已知光学候选的角距离，
  并记录形态、星等误差和红移来源。见 :doc:`usage/transient_analysis`。

v0.5.5 (2026-12-15)
-------------------

* 论文图支持 AASTeX 7.0.2，自动裁去外边、协调单栏和跨栏主面板比例，并给外置图例预留空间。
  论文模式默认省略标题。显式尺寸、固定画布和标题开关见 :doc:`usage/visualization`。
* ``jinwu.reporting`` 提供纯文本、Markdown 和 LaTeX 测量片段及中文简报。
  TApipeline 为每版保存 ``summary_zh.txt``，支持警报、分段能谱、光学测光及待复核状态。
  历史报告可用 ``jinwu.ep.reporting.load_ta_report`` 读取，见 :ref:`epta-briefing`。
* XSPEC、BXA、候选模型比较、上限和时标摘要共享报告接口。保留流量的实际能段、吸收口径、
  误差状态和统计量，BXA 最大似然点与后验区间分开表示。
* 本次发布也包含下列 v0.5.4 开发版本的多仪器时间轴和共享能量轴改动。

v0.5.4 (2026-12-11)
-------------------

* 新增 ``jinwu-coordination``。可读取 WXT、BAT、GBM 和 GRM FITS 产品的
  GTI，并在同一相对时间或 UTC 日期轴上比较仪器覆盖。未校时的 BAT 时间复用
  JinWu 的 Swift MET 转换。示例见 :doc:`usage/visualization`。
* XSPEC 能谱和残差面板共享对数能量轴，面板相接并使用半透明图例。

v0.5.3 (2026-12-09)
-------------------

* 新增 paper、talk、dark、mono 四个 Matplotlib 主题。颜色可与点形、线型和纹理并用。
* 未指定画布时，按科学面板结构选择论文或屏幕标准尺寸。AASTeX 7.0.1 支持逐图自动高度和导出倍率。
* ``multi_panel`` 支持显式网格。使用方法、支持范围和保存方式见 :doc:`usage/visualization`。

v0.5.1 (2026-12-09)
-------------------

* XSPEC 拟合图的 Matplotlib 后端在计数谱和展开谱面板使用对数纵轴，
  在残差和比值面板使用线性纵轴。

v0.5.0 (2026-12-09)
-------------------

* LF 红移外推、背景先验、模拟光变、模拟能谱和触发预测从公开 JinWu 源码与发行配置移出。
* FITS 读写集中到 ``jinwu.io``，支持原生 RSP 和 RSP2，并保留旧 I/O 导入。
* ``EventData.rebin()`` 为事件行添加 ``TIME_BIN``，事件转计数光变改用
  ``jinwu.timing.rebin_events_to_lightcurve()``。区域光变提取用 ``extract_lightcurve()``。
* ``PhaData.group()`` 使用 HEASoft ``ftgrouppha`` 在原始通道网格上分组。
  对象级 ``PhaData.rebin()`` 和 ``rebin_pha()`` 已移除，迁移见 :doc:`compatibility`。
* FXT、WXT 和 GBM 流水线接受扫描结果。GBM 分别支持连续档案和已有成品谱，
  GRM 的谱准备可直接接收带完整 RSP 的公开扫描结果。

v0.4.0
------

* 基础包按领域导入，LF 使用独立的 ``jinwu-lf``。旧入口对照与离线 pickle 转换见 :doc:`compatibility`。
* 流程缓存追踪实际执行的源码。升级后首次运行会刷新受影响阶段，后续同配置运行可恢复缓存。
* 基础包和仪器插件使用同一 0.4 系列依赖。测试矩阵包含 Python 3.11–3.14。

v0.3.7 (2026-12-03)
-------------------

* 新增 EP ``TApipeline.for_target()`` 和对应 CLI，按目标坐标和观测号处理 WXT 与 FXT，
  支持本地产物、分段抽谱、可选谱模型与通量时间模型，以及通过 eptools 提交和续接任务。
* WXT 与 FXT 的净计数率使用 ``LightcurveData`` 绘制。谱拟合按默认的
  HEASoft ``ftgrouppha`` 分组，纯 Python 分组可单独选用。
* 续跑校验目录产物和清单完整性，并重试未完成的分析。同一进程的谱拟合入口
  共享 PyXspec 会话锁。分箱时间拟合按 GTI 并集计算曝光。

v0.3.3 (2026-11-19)
-------------------

* HEASoft 初始化复用已激活的环境，修复初始化脚本指向 BUILD_DIR 时的安装目录识别，
  并在初始化失败时保留当前 Python 环境。重置同时恢复环境变量与 Python 模块搜索路径。
* FXT 改用绝对导入引用 JinWu 共享模块。

v0.3.2 (2026-11-19)
-------------------

* 新增通用 DockerRunner 和 EP 的 WXT、FXT Docker 处理入口。
  默认输出目录与输入目录同级，也可显式指定。

v0.3.1 (2026-11-15)
-------------------

* 从公开仓库移除本地研究示例、分析产物和内部验证材料，公开文档保留使用说明。
* CI 在构建前检查公开文件边界；调整发布产物收集，处理重复的 abi3 wheel。
* 六个 Python 包与可选 Rust 包锁步更新到 0.3.1，内部依赖保持 ``>=0.3,<0.4``。
  本次为发行包装更新，不改变科学算法或扩大科学验收范围。

v0.3.0 (2026-11-15)
-------------------

* 新增独立 ``jinwu-gecam`` 包，对接可选 GECAMTools，按提取、成品准备、
  能谱和光变拟合分阶段执行并恢复。
* 共享分析接口显式传入 epoch/UTC，支持逐谱统计量与联合谱交叉校准，
  供 GECAM 与其他仪器复用。
* 六个 Python 包与可选 Rust 包锁步更新到 0.3.0；已有内部版本约束更新为
  ``>=0.3,<0.4``。Swift 仍需显式选择，通用 ``all`` extra 不安装 Swift。
* 本次源码版本更新和推送不代表 PyPI 发布；验收范围与剩余限制见 GECAM 验证记录。

v0.2.4 (2026-10-18)
-------------------

* GBM 核查源窗与背景窗的实际 GTI 及 GDT 拼接后覆盖；不足时补下载并复检，
  仍不足保留 ``needs_review``。新增、修改或删除输入均使相关缓存失效。
* 修复 GBM native CSPEC 文件发现和光变分箱兼容性；光变及源/背景谱保留
  同 TIME 的事件行。源曝光使用请求窗口，死时间按全能道及 overflow 事件计算。
* WXT T100/T90 谱在抽取阶段完成 OGIP 关键字和响应准备，再保存缓存哈希；
  下游最终检查只读，恢复运行不再因跨阶段改写 PHA 而重复抽谱。
* 保留此前合入的 EP TA/FXT 工作流和谱拟合修正；本轮新增的真实验收范围
  限于 GBM 准备产物与 WXT 抽谱/恢复，不能扩展为所有工作流的科学验收。
* 明确 GBM 背景残差门禁的正态参考标定偏差与未解决时间趋势；未放宽门禁。
  背景末箱/BAK 曝光近似、XSELECT 退出异常及其他待办见 ``known_issues``。
* 六个发行包元数据同步为 0.2.4；GW 的 ``__version__`` 从安装元数据读取。
  源码推送不代表 PyPI 发布，conda 配方仍需核对最终发布的 sdist。

* ``plot_event_txx`` 直接校验 ``Time`` 时间零点，空数组抛出明确错误；
  非空数组仍取第一项，其他时间输入及绘图行为不变。

* Fermi 包入口直接导入 GBM，内部依赖或实现的导入错误原样抛出，
  不再静默变成空包；``GBMObservation`` 保留现有延迟导入边界。

* WXT 拟合方法始终取仪器配置，包括默认或显式 ``method="mle"``；进程级
  ``set_fit_method("bxa")`` 不再覆盖 WXT。需要 BXA 时设置 ``config.fitting.method="bxa"``。

* WXT 阶段缓存按实际配置组失效；调整报告打印选项复用已有分析，
  拟合、时标和抽取配置仍刷新相关阶段及下游。输入、源码和产物哈希检查保持启用。

* WXT ``reporting.enabled=False`` 跳过报告并返回空报告路径；
  启用报告且 ``language`` 不是 ``zh`` 时明确提示未来实现，不再静默输出中文。

* 原生 ``jinwu.model`` 拟合占位入口立即提示“未来实现”，不再动态继承或加载 BXA；
  保留现有名字和公开模型接口，受支持的 XSPEC/BXA 拟合不变。

* 光变拟合绘图的智能标签排版集中到现有绘图模块，共用两种单折断模型的标签逻辑；
  保持公开绘图接口、候选评分、曲线和残差不变。

* ``plot_lightcurve`` 的 HDUList 输入遵循 ``ykind="counts"/"rate"`` 和显式
  ``flux_array``，与对象共用绘图路径；counts/rate 转换需要 ``TIMEDEL``，
  存在 ``FRACEXP`` 时使用有效曝光比例，缺少曝光时明确报错。

v0.2.3 (2026-10-08)
-------------------

* 包含 0.2.2 的工作区变更；0.2.2 未单独发布到 PyPI。
* 修正 GBM 官方零基检测器编号、TTE 时窗有限值校验及缓存 FITS 完整性检查。
* 谱准备核查显式 PHA 文件引用、ARF 有效面积与 RMF 入射能量网格；
  分组任务失败或无效 GROUPING 不再因输出文件存在而通过。
* 新谱拟合清理旧 XSPEC chains，并正确应用 Galactic NH 冻结及联合谱链接。
* 修正 BAT 时间单位与 mosaic catalog 回退；明确拒绝未知单位、非法背景后验和 STmag。
* 修正 DS9 区域单位/排除规则、RMF 通道映射及事件时间筛选曝光。
* 同步当前手册版本标识与六包安装说明。T90 和红移时间/亮度算法不在本轮修复范围。

v0.2.2 (2026-10-08)
-------------------

* 重建用户文档、导航、API 索引与严格 Read the Docs 构建配置。
* 引入有符号净计数 T90、计数实验 SNR 与 GBM Haar MVT 工作流，记录来源、
  条件性误差及测量/上限/失败状态。
* 修正光变拟合失败状态、非法误差权重、XSPEC profile 的实数 delta 语法，
  并在 BXA flux-chain 后恢复最佳拟合状态。
* 修正 Swift Burst Analyser ECF 列与背景触发时间变量覆盖、源/背景 bin 对齐、
  稀疏 RMF 通道子集映射、事件筛选优先级、TELDEF 正逆变换和模拟背景双计。
* 迁移注意：非法拟合误差和不可对齐的背景网格现在抛出明确异常；调用方须提供
  正确误差、统一时间基准与相合 bin。NPZ 模拟默认从 ON/OFF 提取净源模板。
* 版本号同步到五个 Python 包与可选 Rust 包；源码版本更新不表示已上传 PyPI。

v0.2.1 (2026-09-26)
-------------------

Breaking changes
~~~~~~~~~~~~~~~~

* ``from jinwu.core import timescale`` now resolves to the
  :mod:`jinwu.core.timescale` module.  On master the name referred to the
  timescale analyzer class in ``jinwu.core.data``; the new module silently
  shadowed it.  Use the ``LightcurveData.timescale()`` method or
  ``jinwu.core.data.timescale`` for the class.
* :meth:`jinwu.core.fit.LightcurveFitter.plot_fit
  <jinwu.core.fit.LightcurveFitter.plot_fit>` returns ``(ax1, ax2)`` again.
  The beta tree briefly returned ``(fig, (ax1, ax2))``, which silently bound
  the figure to ``ax1`` in master-style unpacking.
* :func:`jinwu.core.fit.fit_prepared`: the ``plot_dpi`` keyword is renamed
  back to ``plot_density`` (it feeds ``plotfit(density=...)``, a sampling
  density, not a DPI), and ``stat_method`` / ``abundance`` /
  ``cross_section`` carry explicit defaults (``cstat`` / ``wilm`` /
  ``vern``) again.  The function no longer resolves ``None`` against the
  process-wide fit settings, so ``set_fit_settings()`` can no longer change
  its behaviour as a hidden side effect — pass values explicitly or route
  through :func:`jinwu.core.fit_spectral` with ``settings=``.
* XSPEC result conversion data now reports ``'total_counts'`` while keeping
  ``'counts'`` as a compatibility alias.  Recoverable flux, rate, conversion,
  and statistic failures are recorded in the result warnings.
* The vestigial :mod:`jinwu.response` package is removed; GBM response
  generation lives in :mod:`jinwu.fermi.gbm.response`.
  ``jinwu.core.utils.generate_download_url`` moved to
  :mod:`jinwu.fermi.gbm` (a deprecated delegating shim remains in
  ``jinwu.core.utils``).
* ``InstrumentConfig.response_type`` is validated against the OGIP response
  vocabulary ``rsp2 | drm | rsp | rmf`` and every instrument preset declares
  its file type: Swift GRB ``"rmf"`` (was ``"rmf_arf"``), GBM /
  GBMContinuous ``"rsp2"`` (was ``"rsp"``).  ``response_type="rmf"``
  automatically sets ``response_requires_arf=True`` (an RMF must be paired
  with an ARF file, OGIP CAL/GEN/92-002).  The upper-limit contract check
  accepts ``{'rsp','rsp2','drm'}`` for ``response_folding='rsp'``.
* GECAM and Insight-HXMT mission elapsed time zero now corresponds to
  2019-01-01 and 2012-01-01 00:00:00 UTC, respectively; both formats use
  TT internally.  Any saved UTC labels produced from the former epochs
  should be regenerated.  Fermi/GW calendar grouping explicitly converts
  ``Time`` values to UTC before reading ``datetime``.
* Swift/BAT survey time conversion now uses JinWu's registered ``swiftmet``
  format.  ``extract_time_interval(time_format="swift")`` remains accepted as
  a compatibility spelling and resolves to ``swiftmet`` without requiring an
  optional external package to register ``swift`` with Astropy.
* ``jinwu.ftools`` now matches HEASoft 6.37 semantics: ``rebin_pha``
  (ftrbnpha) requires the output channel count to divide the input exactly,
  renumbers output channels from the first input channel and folds the
  QUALITY column; ``group_min_counts`` / ``compute_grouping_by_min_counts``
  (ftgrouppha/grppha) turn incomplete tail channels into single-channel
  groups flagged ``QUALITY=2`` (``grouping::loadMin``) instead of good data;
  ``rebin_rmf`` (ftrbnrmf) divides merged energy rows by the merged row
  count for REDIST-type responses (``rmf::rebinEnergies``).
* 工作区测试目录按用户约定被 gitignore；已跟踪测试不受新增 ignore 规则影响。
  历史条目关于“本次新增跟踪测试”的描述不再适用。发布/CI 门禁能否在洁净检出中
  获取所需测试，应独立核查，不能由本地已有测试推断。

New and improved
~~~~~~~~~~~~~~~~

* Added :mod:`jinwu.core.skymap`, a dependency-light HEALPix probability-map
  reader (:class:`~jinwu.core.skymap.SkyMapData`, ``load_skymap``,
  ``sky_map_pixel_vectors``; requires the new ``jinwu[skymap]`` extra).
  The Fermi/GBM subthreshold search now takes its sky-map prior from this
  shared layer, so ``jinwu-fermi[search-skymap]`` no longer depends on
  ``jinwu-gw`` and the former ``jinwu-fermi <-> jinwu-gw`` dependency cycle
  is removed.  ``jinwu.gw.skymap.load_skymap`` keeps its richer
  URL-fetching/provenance/MOC behaviour for GW workflows.
  Multi-order FITS NUNIQ indices are decoded as signed 64-bit integers,
  matching the FITS ``K`` column and astropy-healpix ufunc contract.
* Added a resumable Swift BAT+XRT GRB pipeline (:mod:`jinwu.swift.grb`,
  registered ``"swift.grb"``) with CLI ``python -m jinwu.swift.grb``:
  catalog resolution with redshift priority, Burst Analyser ingestion with
  BadBin handling, prompt-stage classification, Bayesian blocks, per-segment
  XSPEC fitting and a summary report.
* Added a single-target Swift/BAT survey pipeline (:mod:`jinwu.swift.bat.survey`,
  registered ``"swift.bat.survey"``, CLI ``python -m jinwu.swift.bat.survey``):
  local-first discovery/download, survey lightcurves, optional mosaicking,
  Gaussian-rate spectral upper limits with a separate detection-sensitivity
  calibration.  Network stages are opt-in via ``--query`` / ``--download`` /
  ``--mosaic``.
* Added a resumable Fermi/GBM continuous-data pipeline (:mod:`jinwu.fermi.gbm`,
  registered ``"fermi.gbm"``, CLI ``python -m jinwu.fermi.gbm``): coverage and
  detector selection, TTE spectral extraction with AICc background-order
  selection, dual response backends (official ``SA_GBM_RSP_Gen.pl`` or
  pure-Python ``gbm_drm_gen``) and fixed-shape profile upper limits.
  :class:`jinwu.fermi.gbm.GBMObservation` no longer hardcodes a macOS
  poshist directory; it falls back to the ``GBM_POSHIST_DIR`` environment
  variable or the working directory.
* Added the standalone ``jinwu-gw`` distribution (:mod:`jinwu.gw`, entry point
  ``jinwu-gw plot``) for gravitational-wave localizations: LVK alert reading
  (embedded Base64 FITS, local FITS, FITS URL and public GraceDB superevents
  with alert version/checksum provenance), multi-resolution and flat HEALPix
  sky maps with 50%/90% credible regions, MOC-refined coverage integrals
  (order 10 -> 13, ``|dP| < 1e-3`` convergence recorded), Fermi/GBM geometry from
  real POSHIST or the RapidGBM 30-orbit historical reference
  (:func:`jinwu.fermi.gbm.find_gbm_poshist`,
  :func:`jinwu.fermi.gbm.read_gbm_geometry`), time-tagged EP/BAT MOC, polygon
  and circle layers, and static all-sky/GBM diagnostic PNG+PDF plots with
  JSON/ECSV reports.  The pipeline machinery config contract is narrowed to
  the ``PipelineConfigProtocol`` (``name``/``pipeline``/``execution``) so the
  GW workflow ships its own lightweight configuration.
* Added :mod:`jinwu.core.plotpanel` — multi-object overlay helpers
  (:func:`jinwu.core.multi_panel`, :func:`jinwu.core.overlay`,
  :class:`jinwu.core.PanelSpec`) for lightcurve- and spectrum-like data.
* Added the Gaussian net-rate upper-limit API
  (:class:`jinwu.core.upperlimit.GaussianNetRateObservation`,
  :func:`jinwu.core.upperlimit.profile_gaussian_upper_bound`,
  :class:`jinwu.core.upperlimit.EmpiricalCalibrationAdapter`): signed
  background-subtracted rates with per-channel errors or a full covariance
  are profiled with a non-negative source amplitude, and detection
  sensitivity is always calibrated separately from the observed bound.
* Added optional distribution extras: ``jinwu[bxa]`` (BXA + UltraNest),
  ``jinwu-swift[ukssdc]`` (swifttools), ``jinwu-swift[survey]``
  (BatAnalysis + astroquery) and ``jinwu-fermi[rsp]`` (gbm_drm_gen response
  stack).
* Deprecated :func:`jinwu.ftools.grppha_hsp`; use ``ftgrouppha`` instead.
* ``jinwu.core.io`` now also accepts RMF HDUs named ``SPECRESP MATRIX``.
* ``jinwu.core.ops.ensure_headas_env`` now completes the full HEASoft/Perl
  runtime (``LHEAPERL``, ``PERL5LIB``, ``PGPLOT_*``), which the BAT survey
  backends rely on when launched under ``conda run``.
* Pipeline framework: custom pipelines can hook fingerprinting and stage
  dependencies via ``include_config_in_input_fingerprint()``,
  ``stage_config_dependencies()`` and ``stage_input_dependencies()``;
  ``register_pipeline`` is idempotent under ``python -m`` double imports and
  entry points resolve lazily (e.g. ``swift.bat.survey``).
* Added Bayesian spectral fitting via BXA / UltraNest
  (:mod:`jinwu.core.bxa_fit`) and a process-wide fit-settings API
  (:func:`jinwu.core.set_fit_method`, :func:`jinwu.core.fit_settings`, and the
  unified dispatch entry point :func:`jinwu.core.fit.fit_spectral`).
* Added ``FitConfig.method`` (``mle`` / ``chain`` / ``bxa``) and
  ``InstrumentConfig.bxa`` (:class:`jinwu.core.config.BXAConfig`).  These
  fields enter the pipeline configuration fingerprint, so existing workspace
  manifests are invalidated **once** and re-run on first use after upgrading:
  WXT re-runs the full pipeline, while Swift survey / GBM re-run only their
  fit and report stages (their fingerprints are narrower).  This one-time
  recomputation is expected behaviour, not data corruption.
* Fixed ``txx_iterbkg`` input normalization (AUD-02): event-file paths are
  detected by content (``guess_ogip_kind``) instead of always being read as
  lightcurves; path and object inputs share one code path; results are
  expressed on the absolute mission-time grid (source/background files with
  different ``TIMEZERO`` offsets are now projected consistently — previously
  both were silently re-based to their own first sample); the returned dict
  adds ``alpha`` and ``time_reference``.  The EP event regression is marked
  ``real_data`` and runs in the real-data acceptance gate.
* Fixed WXT stage cache-code fingerprints (AUD-01): ``stage_code_dependencies``
  locates core modules via ``inspect.getsourcefile`` (the old
  ``parents[2] / "core"`` concatenation silently pointed at a non-existent
  directory, so core-code changes never invalidated caches), declares the
  full fit chain (``spectrum_prep`` / ``bxa_fit`` / ``config``) and
  ``timescale`` for the duration stage (``ops`` only re-exports it).  The
  base class now raises on declared-but-missing files instead of silently
  hashing them to a constant; Swift GRB / BAT declarations fail loudly the
  same way.
* Fixed :class:`jinwu.physics.GeneralRelativity` (AUD-03): ``g.v = 1.0`` no
  longer raises ``NameError``; ``beta`` is the analytic ``v/c`` instead of a
  placeholder ``0.0``; ``v >= c`` raises ``ValueError``; the ``show_*``
  helpers no longer require IPython at import time and fall back to
  plain-text output when it is absent.
* Release gating (AUD-04): a new PR/push CI workflow runs the offline test
  suite (core regression + plugin contracts + executable tutorials) on
  Python 3.11–3.13, and the publish workflow now blocks PyPI upload on a
  wheel gate — wheels are installed into a clean venv, entry points are
  discovered, and the offline gate tests run against the installed wheels.
* Quick Start / index examples now match the real API
  (``EnergyBand(emin=..., emin_unit=..., emax=..., emax_unit=...)`` and
  ``channel_mask_from_ebounds`` instead of the non-existent
  ``EnergyBand(..., unit=...)`` / ``ChannelBand.from_energy_band``) and are
  executed as tests against a fixed synthetic OGIP sample (AUD-05).
* Documentation build (AUD-06): the current Sphinx version is read from source
  distribution configuration (no silent ``0.0.27`` fallback), the dead ``src/``
  path hack is removed, and Read the Docs installs the five monorepo
  distributions instead of the non-installable repo root;
  ``sphinx-automodapi>=0.21`` is required for Sphinx 8.2+/9 compatibility.
* ``WXTPointingResult.display()`` keeps the same output contract
  (【标题】 headers first, summary last) with and without IPython.

v0.0.27 (2026-06-03)
--------------------

* Added Sphinx documentation with Read the Docs support
* Documentation now auto-generates API reference from docstrings

v0.0.26 (2026-05)
-----------------

* Added :class:`jinwu.core.upperlimit.UpperLimit` with chain and fit.error dual routes
* Added :mod:`jinwu.core.instruments` — EP FXT/WXT data directory scanning
* Added :meth:`jinwu.core.fit.run_xspec_chain` for MCMC chain fitting
* Telescope definitions in :mod:`jinwu.core.config`

Earlier Releases
----------------

*See the Git history for earlier changes.*
