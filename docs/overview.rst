功能全览与能力边界
==================

这张表是本版本的功能地图。使用指南说明选择方法和准备输入，API 页说明具体签名。
“实验”表示存在接口但不应据此宣称已完成通用科学验证。

.. list-table:: 功能地图
   :header-rows: 1
   :widths: 23 47 30

   * - 功能
     - 当前能力
     - 文档入口
   * - OGIP FITS
     - PHA、ARF、RMF/RSP、光变与事件读写；切片、分箱、响应兼容性检查
     - :doc:`usage/ogip`
   * - 时间与曝光
     - 任务 MET、UTC、区间比较、GTI 合并和逐 bin 曝光
     - :doc:`usage/time_gti`
   * - 光变与时标
     - Astropy 模型拟合、Bayesian Blocks、Txx、有符号累计净计数
     - :doc:`usage/lightcurve`、:doc:`usage/duration`
   * - 瞬变源诊断
     - 半高宽与不对称性、谱峰演化分类、背景选窗与区域对照
     - :doc:`usage/transient_diagnostics`
   * - 光学与余辉
     - 整带消光、暗暴判据、Lyman 断点候选、峰时与初始洛伦兹因子、同步辐射闭合关系
     - :doc:`usage/optical`、:doc:`usage/afterglow`
   * - 计数统计
     - ON/OFF、Poisson 背景、带误差背景的 SNR / Li–Ma
     - :doc:`usage/significance`
   * - 能谱推断
     - OGIP 准备、XSPEC 候选模型、profile error、MCMC、BXA / UltraNest
     - :doc:`usage/spectral`、:doc:`usage/bxa_fitting`
   * - 谱峰与谱形约束
     - 逐探测器折叠响应、联合计数似然、条件区间与边界诊断
     - :doc:`usage/spectral_profiles`
   * - GRB 本征物理量
     - 能段修正、各向同性等效能量和光度、静止系光变、联合后验误差传播
     - :doc:`usage/energetics`
   * - 非探测与上限
     - 计数上限、Gaussian 净计数率 profile；仪器响应折叠与单独灵敏度校准
     - :doc:`usage/upperlimits`
   * - 群体统计
     - 多事件联合似然、GRB 经验关系、删失回归、偏相关和单侧截断检验
     - :doc:`usage/stacking`、:doc:`usage/relations`
   * - 吸收
     - Galactic NH 查询、tbabs/ztbabs 元素不透明度分解与闭合检查
     - :doc:`usage/nhtot`、:doc:`usage/absorption_budget`
   * - 观测流程
     - WXT pointing、Swift GRB、BAT survey、GBM continuous、targeted search、Haar MVT、GW coverage
     - :doc:`pipelines`
   * - GW 接警与跟踪
     - LVK 公告、GBM 30 轨回推与实测复核、目录匹配和条件约束
     - :doc:`usage/gw_coverage`
   * - 多仪器协同
     - 全天覆盖、局部 WCS、GTI 时间轴、固定指向覆盖并集与指向规划
     - :doc:`usage/visualization`
   * - 绘图与产物
     - 多仪器绘图、JSON/NPZ、流程版本比较、AASTeX 和机器可读参数表
     - :doc:`usage/visualization`、:doc:`usage/results`
   * - FITS 工具
     - Python FTOOLS 对应接口、区域、TELDEF 与通道映射；可选 Rust 扩展
     - :doc:`usage/ftools_rust`
   * - 星表与聚类
     - 宿主星系查询、交互展示与机器学习聚类，需要额外依赖
     - :doc:`usage/catalogs`
   * - 模型扩展
     - 源模型基类、背景统计与特殊相对论辅助；通用辐射模型来自 naima
     - :doc:`usage/models_background`

FXT 有扫描器、配置与通用能谱处理入口，目前没有独立 FXT 端到端 pipeline。
WXT pointing 的审批和曝光处理不自动适用于 slew 或所有数据布局。
GW 覆盖积分衡量几何/概率覆盖，不直接给出源检测效率。
MVT 的测量、上限和未分辨状态不能混用；targeted search 的原始统计量需要 FAR 校准。

当前模块清单由构建时的源码 AST 生成，见 :doc:`api/modules`；
兼容路径见 :doc:`compatibility`，会影响使用的限制见 :doc:`known_issues`。
