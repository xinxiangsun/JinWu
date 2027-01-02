版本兼容与迁移
==============

旧脚本可以继续使用
------------------

直接使用 ``import jinwu as jw``。旧写法 ``import jinwu.api as jw``
调用同一批函数。仪器仍从各自的子包提供，原有导入路径和安装选项不变。
下表列出常见的对应关系，完整速查见 :ref:`daily-api`。

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 原调用
     - 日常写法
   * - ``from jinwu.io import readfits`` 后调用 ``readfits(path)``
     - ``jw.readfits(path)``。仍是同一函数，保留 ``kind=`` 和全部返回类型。见 :ref:`readfits-install`。
   * - ``LightcurveFitter((t, y, dy)).fit(name, fitter_method="trf")``
     - ``jw.fit_lc(t, y, dy, model=name)``。复现原有 LM 拟合加 ``method="lm"``。
   * - ``fitter.plot_fit(fit)``
     - ``fit.plot()``。需原有双对数坐标、通量标签和参数框时保留原调用。
   * - ``prepare_ogip_spectrum(...)``
     - ``jw.spectrum(path, band=(lo, hi), outdir=folder)`` 读取同目录配套文件名。原入口默认要求显式给出路径。
   * - ``fit_spectral(spec, model_name=name, outdir=folder)``
     - ``jw.fit_spectrum(spec, model=name, outdir=folder)``
   * - ``profile_scan(spec, grid=axes, fixed=constants)``
     - ``jw.scan(spec, **axes, **constants)``。递增数组作为扫描轴，标量作为常数。
   * - ``initial_lorentz_factor``、``closure_relations``
     - ``jw.gamma0``、``jw.closure``
   * - ``classify_spectral_evolution``、``background_stability``
     - ``jw.spectral_trend``、``jw.check_background``
   * - ``parameter_table``、``export_parameter_table``
     - ``jw.table``、``jw.export_table``

规范导入路径
------------

0.4.0 移除了 ``jinwu.core``。请按下表更新导入，
也可通过 ``jinwu.spectral`` 导入常用谱拟合入口。

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 历史入口
     - 当前定义或常用入口
   * - ``core.time``、``core.gti``、``core.units``
     - :mod:`jinwu.time`、:mod:`jinwu.gti`、:mod:`jinwu.photometry`。事件曝光回退见 :func:`jinwu.ogip.selection.estimate_exposure_from_eventdata`。
   * - ``core.galactic``、``physics.galactic``
     - :mod:`jinwu.spectral.galactic` 提供银河系柱密度查询和缓存。
   * - ``core.io``、``core.data``、``core.datasets``
     - ``jinwu.io``、``jinwu.ogip.data``、``jinwu.ogip.datasets``
   * - ``core.ops``、``core.timescale``
     - ``jinwu.ogip.selection``、``jinwu.ogip.spectrum``、``jinwu.timing.binning``、``jinwu.timing.timescale``
   * - ``core.fit.LightcurveFitter``、``core.temporal_fit``
     - ``jinwu.timing.fit.LightcurveFitter``、``jinwu.timing.temporal_fit``
   * - ``core.fit.fit_spectral``、``core.fit.fit_prepared``、``core.spectrum_prep``、``core.bxa_fit``
     - ``jinwu.spectral`` 提供常用入口。定义分别位于 ``spectral.fit``、
       ``integrations.xspec.fit``、``spectral.spectrum_prep``、``spectral.bxa_fit``。
   * - ``core.fit.XspecChainParameter``、``core.fit.XspecChainResult``
     - :mod:`jinwu.integrations.xspec.results`
   * - ``core.upperlimit``
     - 计数与 Gaussian 净计数率上限见 ``jinwu.statistics.upperlimit``，响应折叠与 XSPEC 路径见 ``jinwu.spectral.upperlimit``。
   * - ``core.config``、``core.instruments``
     - ``jinwu.settings``、``jinwu.instruments.config``、``jinwu.instruments``
   * - ``core.plot``、``core.plotpanel``、``core.plotstyle``
     - ``jinwu.plotting.plot``、``jinwu.plotting.plotpanel``、``jinwu.plotting.plotstyle``
   * - ``core.pipeline``、``core.source_analysis``
     - ``jinwu.workflows.pipeline``、``jinwu.workflows.source_analysis``
   * - ``core.products``
     - 光变与通量产物见 :mod:`jinwu.workflows.products`，拟合会话产物见
       :mod:`jinwu.integrations.xspec.products`，序列化见 :mod:`jinwu.utils.provenance`，
       EP 观测摘要见 :mod:`jinwu.reporting.ep`，暂现源值班简报见 :mod:`jinwu.reporting.ta`。
   * - ``core.heasoft``、``core.xselect``、``core.xspec_session``
     - ``jinwu.integrations.heasoft``、``jinwu.integrations.xselect``、``jinwu.integrations.xspec.session``

.. toctree::
   :maxdepth: 1

   api/compatibility_modules

数据读写与分箱
--------------

``jinwu.io`` 是 FITS 产品读写入口。已有 ``jinwu.ogip.io`` 和
``jinwu.ogip`` 的读写导入仍可用。

``EventData.rebin()`` 现在返回事件表。需要原有的事件转光变行为时，使用
``jinwu.timing.rebin_events_to_lightcurve(event, binsize)``。
``extract_curve()`` 仍可作为 ``extract_lightcurve()`` 的别名使用。

``PhaData.rebin()`` 和 ``jinwu.ogip.operations.rebin_pha()`` 已移除。
谱拟合分组改用 ``PhaData.group()``。如果确实需要改变通道网格，请显式使用
``jinwu.ftools.ftrbnpha``，并检查新谱与响应的匹配。

旧 pickle 归档
---------------

对于保存了 JinWu 公开对象旧类路径的可信单对象 pickle，在装齐对应依赖的环境中运行：

.. code-block:: console

   python -m jinwu.utils.legacy_pickle old.pkl migrated.pkl

输出路径必须是新文件。使用前请核对日期、配置及其他关键字段。
只含普通数值数组及 JSON 元数据的 NPZ 可直接读取。

0.3.11 配置、工具与资源
-----------------------

仪器预设和注册表位于 ``jinwu.instruments.config``，共享配置类和拟合设置位于
``jinwu.settings``。gzip 解压可从 ``jinwu.utils`` 导入 ``gunzip``，
产物哈希和 JSON 写入函数位于 ``jinwu.utils.provenance``。

直接使用 ``importlib.resources.files("jinwu.data")`` 的脚本需更新资源位置。
XSELECT 任务库改用 ``files("jinwu.ftools").joinpath("xselect.mdb")``。
向外部程序传递路径时，在 ``importlib.resources.as_file`` 的上下文内完成调用。
使用 EP 的环境请一并升级，如 ``python -m pip install -U "jinwu[ep]"``。
旧版 EP 会在原目录查找任务库。

仪器入口迁移
------------

本次整理涉及的仪器预设、扫描器和报告实现仍随基础 ``jinwu`` wheel 分发。
在 0.x 系列中，只安装基础包的用户仍可按原入口使用这些能力。

当前源码中，安装 ``jinwu-ep`` 的用户可从 ``jinwu.ep`` 导入 ``WXT``、``FXT``、
``WXTScanner`` 和 ``FXTScanner``，从 ``jinwu.ep.reporting`` 导入
``render_observation_summary`` 和 ``render_wechat_fit_messages``。
这些对象的定义分别位于 :mod:`jinwu.instruments.config`、
:mod:`jinwu.instruments.ep` 和 :mod:`jinwu.reporting.ep`。
旧入口 :mod:`jinwu.instruments.ep_reports` 继续转发这两个函数。
新代码可直接从 :mod:`jinwu.reporting` 导入报告函数。

后续迁移计划是在相应插件稳定发布后，再考虑对基础包的仪器兼容入口发出弃用通知。
最早到下一主版本，才会考虑将安装相应插件作为使用该仪器能力的必备条件。

早期版本的接口变更
------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 历史路径或用法
     - 当前建议
   * - 大写文件名 ``BATObservation`` / ``GBMObservation``
     - 包导出的类或小写定义模块
   * - ``from jinwu.core import timescale`` 作为分析器类
     - 该名称现在是模块；使用 ``lc.timescale(...)`` 或 ``jinwu.ogip.data.timescale``
   * - ``fig, (ax, ax_res) = fitter.plot_fit(...)``
     - 返回 ``ax, ax_res``；figure 为 ``ax.figure``
   * - ``fit_prepared(plot_dpi=...)``
     - ``plot_density`` 表示模型采样密度；图片 DPI 在绘图/保存处设置
   * - ``jinwu.response``
     - GBM 响应在 ``jinwu.fermi.gbm.response``
   * - ``jinwu.ftools.grppha_hsp``
     - 默认文件分组使用 ``jinwu.ftools.ftgrouppha.ftgrouppha``。旧 GRPPHA 命令字符串仍可使用原入口。
   * - ``jinwu.ftools.ftgrouppha.group_min_counts`` 与 ``PhaData.grppha``
     - 新调用分别用 ``group_min_counts_python`` 与 ``PhaData.group_python``，保留原 Python 聚合语义。

``fit_prepared`` 使用显式默认值；统一分发与临时设置上下文见
:doc:`usage/bxa_fitting`。升级时请核对配置指纹及阶段缓存是否需要重跑。
本工作区安装元数据可能落后于源码声明版本，见 :doc:`installation`。
