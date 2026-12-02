按源组织的暂现源分析
====================

从同一份源和观测配置运行 EP/WXT 与 EP/FXT。Python 与 CLI 使用同一入口。
数据目录可以按仪器指定。亦可复用已经保存的 eptools 任务。下例时间以给定
UTC T0 为参考，FXT 只在批准共用谱响应的时窗内自动抽谱。

.. code-block:: toml

   [target]
   name = "EP261122b"
   ra_deg = 17.796
   dec_deg = 1.79
   trigger_time_utc = "2026-11-22T08:59:07.850"
   output = "analysis/EP261122b"

   [observation]
   cloud = false
   wxt_obsids = ["01709322835"]
   fxt_obsids = ["01709322835"]
   wxt_data_root = "data/wxt"
   fxt_data_root = "data/fxt"
   galactic_nh_1e22 = 0.0311

   [transient.fxt]
   response_compatible = true
   segment_seconds = 350.0
   segment_window_s = [300.0, 1350.0]

   [fit]
   models = ["powerlaw_fixed_gal", "powerlaw_free_single"]

   [lightcurve]
   model = "powerlaw"
   observable = "flux"

.. code-block:: python

   from jinwu.ep import TApipeline

   cloud = False
   pipeline = TApipeline("target.toml")
   result = pipeline.run(cloud=cloud)
   result["evolution"]

终端使用 ``jinwu-ep run target.toml``。配置中的相对路径从 TOML 所在目录解析。
Python 调用也接受含同名字段的字典，路径相对当前工作目录。
可在构造时用 ``output=`` 指定另一个输出目录，用 ``run(resume=True)`` 恢复任务。
定点 WXT 需要手动复核区域时，可访问 ``pipeline.wxt_pipelines`` 中相应的分析对象。

已经构造 ``TAInput`` 的调用可以使用 ``TApipeline(TAInput(...)).run()``，返回
``TAResult``。已有的 ``TAPipeline`` 和 ``analyze_transient(...)`` 调用继续可用。

本地观测与远端任务
------------------

* **手动指定本地目录。** 用 ``observation.wxt_data_root`` 和
  ``observation.fxt_data_root`` 分别指向观测产物目录，也可以用 ``observation.data_root``
  指定共同父目录。WXT 也接受 Larry 归档 ZIP，FXT 可直接选二轮 ``l22`` 产物目录。
  观测号按 11 位字符串传入。已经明确选好输入时，也可直接用 ``[[wxt]]`` 或 ``[fxt]``
  指定该仪器的 ``root``，或者用 ``[wxt_events]`` 指定源和背景事件对。
* **用一个开关选择处理位置。** 安装 ``jinwu-ep`` 时会装入
  ``eptatools``（Python 导入名 ``eptools``）。把 ``cloud`` 改为 ``True``，
  即可为缺少产物的观测提交处理。``False`` 使用本地目录和已验证下载，
  全程离线。也可在 ``[observation]`` 设 ``cloud = true`` 或 ``cloud = false``。
  Python 的 ``cloud=`` 和 CLI 的 ``--cloud`` / ``--no-cloud`` 优先于 TOML。
  省略开关时沿用原有的本地查询和已有任务恢复行为。
  WXT 需提供 CMOS 和触发时刻，FXT 按坐标和触发时刻查询，在取回后核对观测号。
  可以混用一台仪器的本地目录和另一台仪器的远端任务。同一仪器的远端任务需覆盖
  本次配置选择的观测。
* **恢复已有任务和取回产物。** 将 eptools UUID 写入 ``[observation.jobs]`` 的
  ``wxt`` 或 ``fxt`` 字段，沿用原参数和输出目录。任务若等待区域或堆积复核，
  ``result["pending"]`` 记录任务和状态。例如，向 WXT 任务提交复核文件可用
  ``jinwu-ep resume wxt JOB_ID --review-file background.reg``，FXT 使用 ``fxt``。
  再用 ``pipeline.run(cloud=True, resume=True)`` 或 ``jinwu-ep run target.toml --cloud --resume``
  继续，完成的产物会自动取回。``wait=False`` 或 ``--no-wait`` 可在查询状态后返回。

仪器处理与源级汇总
------------------

* WXT 定点事件适用原有时标、Bayesian Blocks 和分段抽谱流程。已分好区域的
  WXT 事件可将当前 ``[events]`` 配置改为 ``[wxt_events]`` 与 FXT 一起处理，
  分段边界由 ``[wxt_events.intervals]`` 给出。Larry 已归档光变按 T100 谱定标，
  T100 谱形在图中仅显示一次。
* FXT 对同一时段保留 FXTA/B 各自的响应和本底。``segment_seconds`` 按源区、
  背景区及参与模块的共同有效时段切分，保存 GTI 及实际分段。明确指定的
  ``intervals`` 按观测号优先采用。时间窗相对于目标 T0，无 T0 时为 EP MET。
  分段失败保留诊断。通量上限遵循显式的非探测与假设谱形配置。
* ``evolution/spectral_evolution.json`` 保存观测者系通量、可用的单幂律光子指数
  和吸收参数，并记录各拟合的能段、模型、状态与报告来源。配套 PNG 使用共同 T0。
  吸收区分固定银河柱密度、指定红移的额外柱密度和零红移总等效柱密度。共享柱密度
  只在联立拟合的支持窗中展示一次。折断幂律的两段指数在候选谱报告中查阅。
  EP 的共同展示通量采用观测者系 0.5–4 keV 去吸收定义。
* 独立设定时间模型。默认按光变产品拟合。使用
  ``[transient].joint_flux_fit = true`` 可对互不重叠的分段谱通量启用共同拟合，
  此时 Larry 的条件定标通量仅保留在图和表中。各拟合继续记录误差近似和上限使用规则。

扩展边界
--------

源级入口编排观测、共同时间轴和汇总。具体仪器的归约、时标、统计量及响应规则
由原有 ``InstrumentPipeline`` 插件持有。已归约的多仪器谱可使用
``SourceAnalysisPipeline`` 的 OGIP、同历元时窗、响应、单位与拟合契约。
同历元联合和同一源不同历元的汇总各有自己的选择规则。

实现原型时比较了直接扩展 EP 的 TA、由源级入口编排现有仪器流程、将原始数据
发现加入 ``SourceAnalysisPipeline``。当前选择源级编排，便于保留 WXT 跨箱共享吸收
和 FXT 同窗模块联合，也便于以后用另一个真实仪器来检验配置边界。
已有插件的仪器与数据格式可由配置选择。新的数据格式或校准规则需要先提供相应的
仪器实现或转换成已有输入契约。

``EFXT_WXT_data_processing``（``dd5a3f5``）分开运行事件归约和源分析，分别设置
光变 S/N 分箱和抽谱计数阈值，输出全暴、峰值及分段 PHA。JinWu 在定点事件路径中
由 WXT 插件管理时标和抽谱，也可以对 Larry 已归档光变和 T100 谱定标。
``EFXT_FXT_data_processing``（``419b7a2``）分开处理初始归约、区域、堆积复核、
亮源环区和响应重算。已有二轮 ``l22`` 产物可通过 ``observation.fxt_data_root``
使用，按同一观测的 FXTA/B 产品分别保留背景和响应。需要分段重抽谱时，在配置中
注明堆积复核情况和响应能否在指定时窗内共用。

可选光学测光沿用 ``LightcurveProduct`` 的带单位 ECSV 路径接入同一时间轴。
滤镜、测光系统、消光和单位单独保留。各波段的物理量和能带不同，是否联合做
物理拟合由对应波段的模型决定。

`eptools <https://pypi.org/project/eptatools/>`__ 提供已支持的远端提交、暂停与下载，
由 EP 产品获取层调用。

EPTools（Copyright (c) 2024 LAujust，MIT）提供方法和流程参考。源级入口参考 EPTA，
单观测对照参考其 XSELECT 和 PyXspec 工作流。WXT 单帧筛查参考 EPTools 的
``utils.check_cosmic_ray`` 方法。JinWu EP 的分发包含署名和完整 MIT 许可文本。
`EPTools 源码 <https://github.com/LAujust/EPTools/tree/1a2b6c0fa29da6f843767428c98214a950e4fcfb>`__ ·
`上游 MIT 许可 <https://github.com/LAujust/EPTools/blob/1a2b6c0fa29da6f843767428c98214a950e4fcfb/LICENSE>`__。
