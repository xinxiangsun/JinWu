可恢复 pipeline 与配置
======================

共同机制
------------

``PipelineInput`` 标识目标、输入与输出目录；``InstrumentPipeline``
按 ``PipelineStage`` 的依赖运行，写入阶段 manifest，记录状态与产物。
``run(until=..., resume=...)`` 控制截止阶段和缓存复用；
``run_stage`` 运行指定阶段及其依赖。

.. code-block:: python

   from jinwu.instruments.config import instrument
   from jinwu.workflows.pipeline import pipeline
   # inp 必须是与配置匹配的仪器 Input 对象
   job = pipeline(instrument('WXT'), inp)
   print(job.plan(until='exposure_arm_qc', resume=True))
   result = job.run(until='exposure_arm_qc', resume=True)

继承 ``InstrumentPipeline`` 的流水线可用 ``plan()`` 返回 Astropy 表格，
列出 ``stage``、``action`` 和 ``reason``。预览读取输入、清单和产物，
不执行阶段、不写清单。已通过校验的阶段为 ``REUSE``，已知需要重跑
的为 ``RERUN``。若上游尚未完成，标为 ``PENDING``，实际运行后再按
上游产物指纹判断。新清单保存各配置段的摘要值用于解释变化。

检查实际结果与阶段状态，包括 ``needs_review``、失败和完成。
改变输入文件、配置、代码依赖或已缓存输出会影响指纹。
阶段名称和依赖顺序在创建工作区前校验。损坏或格式未知的阶段清单会使该阶段重跑。
输出目录会记录阶段完成时所含的文件。续跑验证这些文件，后续阶段添加其他文件不会使
已完成阶段失效。早期仅记录目录路径的清单会重跑一次。
删除 stage JSON 来强制复用无效产物会破坏可追溯性，应使用 ``resume=False``
或独立输出目录，并保留旧运行证据。

配置选择
------------

``jinwu.instruments.config`` 中 ``instrument`` 返回预设；WXT、FXT、Swift 与 GBM
按不同仪器能段、响应和执行要求配置。预设不是所有观测的校准保证。
``FitConfig``、``BXAConfig``、``ExecutionConfig`` 等 dataclass 的具体字段见 API。
显式记录采用的模型、NH、红移、统计量、profile 阈值和执行开关。

仪器扫描
------------

FXT 和 WXT 可直接使用 ``scan()`` 返回的 ``Catalog``。同一份配置用于扫描和分析。

.. code-block:: python

   from dataclasses import replace
   from jinwu.instruments import instrument, scan
   from jinwu.workflows.pipeline import pipeline

   cfg = instrument("WXT")
   cfg.spectrum = replace(cfg.spectrum, group_target_bins=None, group_min_counts=5)

   catalog = scan(data_dir, config=cfg)
   result = pipeline(
       cfg, catalog,
       target_name="EP260119a", ra_deg=ra, dec_deg=dec,
       output_root=output_dir,
   ).run()

``target_name`` 是科学目标的名称，如 ``EP260119a``。坐标用 ``ra_deg`` 和
``dec_deg`` 提供，单位为度。``source_label`` 是观测产品中的局部源标签，如 WXT 的
``s1``。可以用 ``catalog.select_source(source_label="s1")`` 预选已配对的谱源，
或在 WXT 运行时直接指定 ``source_label="s1"``。同一标签可以出现在不同观测中。
``obsid`` 对应观测号，``detector`` 对应探测器。FXT 的 ``obsids`` 和配置中的
``modules`` 用于选观测及 A/B 模块。兼容参数 ``target_id`` 和 ``source_id`` 仍可用于旧调用。

只查看档案时，可用 ``scan(root)`` 从代表性科学产品的 FITS 头识别模式，或用
``scan(root, mode="wxt")`` 选择已注册规则。旧的 ``instrument="wxt"`` 参数
同样可用。目录集合按子目录识别。头字段不足时，WXT、FXT 使用已登记的旧目录布局；
FITS 身份冲突会报告涉及的文件。结果的 ``scan_mode`` 和 ``scan_identification``
记录采用的模式和识别依据。

普通布局在 ``InstrumentConfig`` 子类上声明 ``default_scan_rules = ScanRules(...)``，
并调用 ``register_instrument``。规则可声明 FITS 身份、具有命名分组的文件名正则，
以及用来补齐观测号和探测器的头关键字。单次运行可在配置实例上覆盖 ``scan_rules``。
专用发现算法通过已有 ``scanner`` 字段选择。GBM 插件的 ``GBMContinuous`` 读取
TTE、CSPEC 和 POSHIST，``GBMSpectra`` 读取已有源谱、背景和响应。
两种配置均可将扫描结果直接交给 ``pipeline()``。见 :doc:`fermi_gbm`。

``prepare_spectra(..., config=cfg)`` 使用配置中的分组和拟合能段，调用时明确给出的值
优先。谱组可以包含 RMF 加 ARF，也可以包含完整 RSP。使用分时 RSP2 时，先由仪器流程
按分析时段选出单窗口响应。

对于同目录保存的 SVOM/GRM ``sg01`` 至 ``sg03`` 源谱、背景谱和完整响应，
可用内置 ``instrument("GRM")``。通用规则从 FITS 头识别仪器并配对相应的
``.pha``、``.bak`` 和 ``.rsp``。默认最小分组计数为 5，拟合能段为 30–5000 keV。

.. code-block:: python

   from jinwu.spectral.spectrum_prep import prepare_spectra

   cfg = instrument("GRM")
   prepared = prepare_spectra(scan(grm_directory), config=cfg)

扩展接口
------------

自定义 pipeline 使用 ``register_pipeline`` 注册，并实现输入校验、stage 执行和结果构建。
接受扫描结果的流水线通过类方法 ``from_catalog(catalog, *, config, **kwargs)``
绑定文件与本次运行参数。
可覆盖配置/输入/代码依赖指纹接口缩小重跑范围。
保留临时 PFILES 的隔离与环境清理，不能污染并行任务。
API：:mod:`jinwu.workflows.pipeline`、:mod:`jinwu.instruments.config`、:mod:`jinwu.settings`。

XSPEC 会话
----------

JinWu 的谱拟合、链采样、XSPEC 上限和拟合绘图共用同一进程内的可重入会话锁。
外部代码直接调用 PyXspec 进行多步操作时，可把整个序列放入
``with xspec_session():``，从 ``jinwu.integrations.xspec.session`` 导入。
需要独立 XSPEC 会话时使用不同进程，并为每个流程指定独立工作区。
