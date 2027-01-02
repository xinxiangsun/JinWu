Einstein Probe：WXT 与 FXT
==========================

选择处理入口
------------

WXT normal-pointing 提供从官方事件、响应和曝光产品到报告的可恢复流程。
FXT 提供目录扫描和 L2/L3 后随分析流程，使用已配对的谱和响应完成逐观测分析。
WXT slew 的运动曝光与响应需要专门验证，不能直接套用 pointing 假设。

.. _ep-local-observe:

用观测号分析本地产品
--------------------

如果已经有 WXT 或 FXT 的标准产品，可以用 ``jw.ep.observe`` 组织单仪器分析。
先安装 ``python -m pip install "jinwu[ep]"``。涉及能谱拟合时，
同一个 Python 环境还要能导入 ``xspec``，见 :doc:`../installation`。
只有光变或一份 PHA 时，也可直接使用核心包的 :ref:`光变 <quick-files>` 或
:ref:`谱分析 <quick-spectrum>` 入口。

下面使用示意观测号和 ICRS 十进制度坐标。替换为实际观测号、源位置和产品根目录，
选择独立的输出目录。``cloud=False`` 只从本地查找产品及已验证的下载，不提交云端任务。
能谱拟合可能另行查询银河系吸收柱密度。已有核实值时用 ``galactic_nh_1e22`` 指定，
单位为 10²² cm⁻²。

.. code-block:: python

   import jinwu as jw

   report = jw.ep.observe(
       "00000000001", instrument="wxt",
       ra_deg=120.0, dec_deg=20.0,
       data_root="data/wxt", output="analysis/wxt",
       cloud=False,
   )
   print(report["status"], report["report"])
   print(report["pending"])
   print(report["products"].keys())

观测号用 11 位字符串保留前导零。WXT 有多块 CMOS 时可用 ``cmos=`` 指定，
多个观测按观测号顺序各给一项。处理 FXT 时改为 ``instrument="fxt"``，
更换观测号、输入和输出路径，省略 ``cmos``。流程按观测号查找 A/B 模块。
已有的 ``from jinwu.ep import observe`` 与 ``jw.ep.observe`` 是同一函数。

.. list-table:: 按返回状态继续
   :header-rows: 1
   :widths: 30 70

   * - ``report["status"]``
     - 下一步
   * - ``waiting_for_input``
     - 查看 ``pending`` 中的观测号和原因。若为 ``missing_local_products``，先核对数据根目录和缺少的产品。
   * - ``partial``
     - 对照 ``report`` 指向的 ``observation_result.json``，检查已生成的产品和未完成的步骤。
   * - ``completed``
     - 在 ``products`` 中查找产物。若请求了时间拟合，另查 ``temporal_fits`` 中各项的状态，尤其是 ``requires_review``。

补齐产品后，保持原分析配置和输出目录并传 ``resume=True``。
需要联合 WXT、FXT，或处理已分区的事件时，见 :doc:`transient_analysis`。

.. _wxt-instantaneous:

由姿态重建 WXT 瞬时视场
----------------------------

从观测目录的 ``auxil/`` 读取星敏感器姿态，配合 WXT CALDB 即可计算指向。
全阵列无需下载 48 份事件文件。独立命令依赖 ``jinwu-ep[sky]``。
以下使用示范参数，请替换为自己的文件、时间和坐标。输出目录必须是新目录。

.. code-block:: bash

   jinwu-ep wxt-pointing --attitude auxil/ep00000000001.att \
     --orbit auxil/ep00000000001.orb --mkf auxil/ep00000000001.mkf \
     --caldb /path/to/wxtcaldb --ep-seconds 150000000.0 \
     --source 120.0 20.0 --track --output pointing/

也可用 ``--time 2024-10-02T02:40:00Z`` 传入 UTC。默认读取全部 48 块，
可重复 ``--cmos 3 --cmos 4`` 限定子集。``pointings.ecsv`` 给出每块 CMOS 的 DET 中心、
校正后的 RAW 中心和面积，``wxt.moc.fits`` 保存去重后的并集，``wxt_pointing.png``
显示每片独立编号和地球边缘。每连续四个 CMOS 编号为一个模块，子集沿用全阵列配色。
两片的中心互落在对方标定边界内时，编号以引线错开。总览之外另绘重叠区放大图，
虚线框标出放大范围。若只选择重叠芯片则直接放大主图。
参见 `EP 技术手册图 3-1 <https://ep.bao.ac.cn/ep/cms/files/Cycle1/EP%20Technical%20Handbook.pdf>`_。
``pointing.json`` 记录时间、四元数、原始状态、文件摘要和源命中情况。
地球遮挡由可选的 ``.orb`` 计算。没有轨道时，``visible_cmos`` 留空，只报告名义视场。

.. code-block:: python

   from astropy.coordinates import SkyCoord
   from jinwu.ep import EPAttitude
   from jinwu.ep.wxt import WXTGeometry
   from jinwu.time import Time

   att = EPAttitude.open("auxil/ep00000000001.att", orbit="auxil/ep00000000001.orb",
                         mkf="auxil/ep00000000001.mkf")
   t = Time(150000000.0, format="ep")
   frame = att.at(t)
   wxt = WXTGeometry.from_caldb("/path/to/wxtcaldb", time=t)
   source = SkyCoord(120.0, 20.0, unit="deg")
   axis = wxt[3].pointing(frame)
   corners = wxt[3].boundary(frame)
   chip = wxt[3].footprint(frame, order=12)
   field = wxt.footprint(frame, order=12, visible_only=True)
   hits = wxt.find_cmos(frame, source, visible_only=True)
   crossings = wxt.transit_windows(att, source, visible_only=True)
   fig, ax = wxt.plot(frame, source=source)

``field.moc`` 可以与同时刻的 GBM 可见区求交。安装协调包后可以直接将
``field`` 和 ``gbm_footprint(...)`` 传给 ``jinwu.coordination.coverage_at``。
``find_cmos`` 查询连续像面边界，保留重叠芯片；空元组表示没有命中。
``transit_windows`` 给出每段首末命中采样的时间，遇到姿态缺口即分段。
短于采样间隔的过境可能漏掉。几何命中无法证明某片已开机或具有有效曝光。

**时间与标定约定**

* 姿态按 XYZW 四元数做球面线性插值，轨道按各自的时间轴插值。超出范围或样本间隔
  超过 ``max_gap`` （默认 2 秒）时禁止外推。``.mkf`` 仅提供最近采样的可用状态。
  对 ``WXT2FITS V1.1`` 所写 ``TIMEZERO=-1`` 的 ATTITUDE 和 ORBIT 表，按 WXTDAS
  和 HEASoft 实测约定使用 TIME 列原值。其他产品使用 FITS 时间偏移，采用值写入来源记录。
* 指定 ``time`` 时按 CALDB 的生效时间、ONLINE 和质量 0 选择各片 TELDEF，省略时间时选最新有效版本。
  从 RAW 半像素外边界沿 NONLINEAR 网格取样，按 HEASoft 的双线性畸变、DET 偏移、焦距和 ALIGNM
  转到星敏感器坐标，再转到 ICRS。``pixel_to_sky`` 使用从 1 开始的 RAW 或 DET 像素，
  与 ``aberration=no`` 的处理结果比较。逐片指向取 DET 中心，阵列 ``pointing`` 取所选
  DET 轴的单位向量均值，不能用来推定 FXT 光轴。
* 地球采用 J2000 惯性系位置和半径 6378.137 km 的球体，与 HEASoft prefilter 约定一致。
  ``earth_elevation`` 返回相对几何地平线的角距。没有额外施加大气、坏像素或曝光筛选。

``from jinwu.ep import saaline`` 后调用 ``saaline("edge.csv")``，读取用户提供的开放参考线。
文件无表头，每行依次为东经、纬度，单位度。传入 ``at=`` 可按展示时刻排除
`EP 发射前 <https://www.esa.int/ESA_Multimedia/Images/2024/01/Einstein_Probe_lifts_off_on_a_mission_to_monitor_the_X-ray_sky>`_
的地图（返回 ``None``）。发行包不含 EP 遥测或边界表。
用 ``EPFrame.saa`` 读取实际过区标志，有效曝光另查 GTI。

参考 `EP Technical Handbook <https://ep.bao.ac.cn/ep/cms/files/Cycle1/EP%20Technical%20Handbook.pdf#page=24>`_
和 `HEASoft coordinator <https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/coordinator.html>`_。
与 WXTDAS 的一致性只检验坐标转换，绝对定位精度需要独立天体参考。

.. _wxt-pointing-input:

WXT 输入与最小运行
------------------

先安装 ``jinwu-ep`` 并激活可运行 XSELECT / PyXspec 的环境。
把下面的路径、观测号和坐标替换为同一次真实观测的信息：

.. code-block:: python

   from jinwu.instruments import instrument, scan
   from jinwu.workflows.pipeline import pipeline

   cfg = instrument("WXT")
   catalog = scan("/data/wxt_observation", config=cfg)
   job = pipeline(
       cfg, catalog,
       target_name="my_transient", output_root="/analysis/my_transient_wxt",
       ra_deg=159.386, dec_deg=56.171,
       obsid="your_obsid", source_label="s1", auto_approve_regions=False,
   )
   result = job.run(until='exposure_arm_qc', resume=False)
   print(result.status, result.workspace)

扫描目录应包含可匹配的 cleaned event、RMF、ARF 与曝光图。目录中有多个候选时，
用 ``obsid``、``detector`` 或 ``source_label`` 选择对应产品。
``target_name`` 用于标记科学目标，``source_label="s1"`` 对应产品文件里的源标签。
可提供 ``source_region``、``background_region``、``trigger_time_utc`` 和 ``redshift``。
示例坐标是格式演示，不能与任意文件组合进行科学分析。

区域与曝光检查
--------------

默认在 ``exposure_arm_qc`` 保留人工检查点。检查源/背景位置、ARM、视野边缘、
曝光覆盖率、背景缩放 alpha 及其来源。确认实际产物后再运行：

.. code-block:: python

   job.approve_regions(note='source, background and exposure reviewed')
   result = job.run(resume=True)
   print(result.summary_text())
   result.display()

``auto_approve_regions=True`` 会跳过人工区域批准，使用者仍承担区域和曝光校验。
不应通过自动批准隐藏缺失曝光、错误源区或异常背景。

恢复运行时，``regions`` 会校验用户指定的源区、背景区原文件内容。即使路径不变，
修改区域后也会重新生成区域副本和掩模。原批准只对当时的区域清单有效。
重新检查曝光和 ARF 匹配后再批准。源区与响应不匹配时，自动批准也会停在复核阶段。

``result.summary_text()`` 和 ``report/summary_zh.txt`` 给出一份中文简报。
按 T100、T90、整次观测的顺序取首个有采用模型的积分谱。T0 为外部触发时，
简报只在有实际起点的情况下报告 T100 开始时间。``report/summary_detail_zh.txt``
保留时标、计数、拟合统计和候选比较，``report/wechat/`` 保留逐时段逐模型的文字。
源级 WXT、FXT 与光学合并简报见 :ref:`epta-briefing`。

阶段与产物
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 阶段组
     - 主要内容
   * - discover / galactic_absorption / pipeline_spectrum
     - 匹配文件、Galactic NH 来源、官方能谱基线
   * - regions / provisional_events / exposure_arm_qc / final_events
     - 区域、临时事件、曝光与 ARM 诊断、最终源/背景事件
   * - duration / lightcurves
     - 时标、净光变、背景缩放、时间参考
   * - t100_spectra / t90_spectra / ogip_finalize
     - 抽谱阶段补齐背景缩放、响应和背景引用；ogip_finalize 只读校验计数与 OGIP 完整性
   * - bayesian_block_spectra / fit
     - 合并后的分段谱、候选模型、误差与选择理由
   * - fluxcurve / report
     - 通量曲线、图、JSON、摘要与产物索引

在 result 的 ``workspace`` 下检查每个 stage manifest 与诊断产品。
fit 参数 ``error_status``、背景/曝光来源、flux 来源与未完成阶段都应保留。
结果文件存在不能替代响应、时间和区域验收。

``t100_spectra`` / ``t90_spectra`` 完成时，PHA 的 ``BACKSCAL``、``BACKFILE``、
``RESPFILE``、``ANCRFILE`` 已设置，响应已复制到同目录，再记录缓存哈希。
后续校验不会回写这些文件；未改动的产物可直接恢复运行。修改 PHA 或响应内容
仍会使对应缓存失效。升级前由旧实现生成的缓存会因代码变化重建一次。

WXT 通量能段与探测标记
-----------------------

MLE 和 BXA 都用 ``config.flux_curve.energy_range_keV`` 固定观测者系
``cflux.Emin/Emax``，默认 0.5–4 keV。更改积分能段会重做拟合和通量产品，
保留可复用的提取结果。拟合选道仍由 ``config.spectrum.fit_energy_range_keV``
控制。保存的拟合能段与请求的通量能段可以不同，保存的 cflux 积分范围必须与通量表一致。

.. code-block:: python

   from dataclasses import replace
   from jinwu.instruments.config import WXT

   cfg = WXT()
   cfg.fitting = replace(cfg.fitting, method="bxa", candidate_keys=("powerlaw_nh0",))
   cfg.flux_curve = replace(cfg.flux_curve, energy_range_keV=(0.8, 3.0))

BXA 曲线使用采样结果中的最大似然点。后验区间需从样本另行统计。
只有一个合格分段时可直接运行 BXA。多个分段共享吸收的联合拟合目前使用 MLE。
改变能段时可用 ``pipeline.run(resume=True)`` 复用上游产品。保留
``config.bxa.resume=False`` 的默认设置，让失效的拟合从头采样。
``config.bxa.resume=True`` 只用于继续同一似然和先验下的中断采样。

WXT 分组和计数核对
~~~~~~~~~~~~~~~~~~~~~~

WXT 默认采用 ``cfg.spectrum.group_channel_range="fit"``。程序在 RMF 的
``EBOUNDS`` 中只选择完整落入拟合能段的原生道。在临时 PHA 上清除旧分组，
保留源谱和背景谱的坏道，将带外好道标为 ``QUALITY=5``，再对每段连续好道
分别向 ``ftgrouppha`` 传入 ``minchannel`` 和 ``maxchannel``。
原始 PHA 保持不变。动态模式的 ``group_target_bins=(20, 20)``
让每份 WXT 谱尽量接近 20 组。连续好道的尾部并回本段末组。

例如，当 PI 50 对应 0.50–0.51 keV，PI 399 对应 3.99–4.00 keV，
而 PI 400 对应 4.00–4.01 keV 时，0.5–4 keV 的拟合从 PI 50 开始，
到 PI 399 结束。若边界原生道本身为坏道，第一组从后面的好道开始。
切换响应时重新读取道边界。保留 ``E_MAX == 4.0``，剔除
``E_MAX > 4.0``。若事件表只提供 PI，无法从跨界道中挑出
能量恰好等于 4.000 keV 的单独事件。上述限制描述测量道的边界。

.. code-block:: python

   from dataclasses import replace
   from jinwu.instruments.config import WXT

   cfg = WXT()
   # 改拟合能段时，分组边界随当前 RMF 自动更新
   cfg.spectrum = replace(cfg.spectrum, fit_energy_range_keV=(0.6, 3.0))

这里的 ``channel_rule="contained"`` 由 WXT 预设给出。
若有意保留与能段部分重叠的边界道，设置 ``channel_rule="overlap"``。
定点事件、光变和时标使用 ``cfg.extraction.bands`` 与
``cfg.extraction.channel_rule``。PI 范围由响应解析，显式配置时必须
与响应一致。默认全段 PI 50–399，软段 50–139，硬段 140–399。
相邻子段必须无重叠且不漏道。通量积分范围独立配置。
详见 :ref:`spectral-channel-selection`。

手工限制可指定 ``group_channel_range=(50, 399)``，包含两端。复现旧版全道
分组时，显式设置 ``cfg.spectrum = replace(cfg.spectrum, group_channel_range=None)``。
此时边缘组可能跨越拟合边界，XSPEC 按能量排除整组。

分组后 XSPEC 首先执行 ``ignore bad``。若预选道已经在拟合能段内，
保留端点组。更改拟合能段时，从未分组的源谱重新分组。
``fit/fit_summary.json`` 和 ``report/summary_detail_zh.txt`` 按时段列出
``fit_counts`` 中的带内原始 ON/OFF、拟合实际使用的 ON/OFF、组数，以及
按质量标记和后续能段筛选排除的计数。OFF 是背景区的原始计数，未乘背景比例。
``noticed_energy_ranges`` 给出实际拟合组的外边界。MLE 与 BXA 用
``cflux_extrapolated_spectra`` 标记超出这些边界的通量积分。
在固定门槛模式下，即使所有 ON 都进入了拟合，高能空尾仍可能含有未使用的 OFF。

多能段时滞
~~~~~~~~~~

运行至 ``duration`` 后，可把结果交给 ``wxt_spectral_lags``。
它复用已选区的源和背景事件、响应道界及曝光图比例，默认取软段和硬段。
时窗、能段、分箱与质量检查的约定见 :doc:`spectral_lags`。

低计数硬度比
~~~~~~~~~~~~

有事件和软硬能段时，``hardness`` 阶段分别核对每个时间箱的
ON、OFF 是否满足软段加硬段等于全段。输出 ``hardness/fixed.ecsv``、
``hardness/blocks.ecsv`` 和可选的 ``hardness.png``。表中时间相对 T0，
相邻时间块共用的边界事件归入后一块，最后一块含终点。阶段结果的
``intervals`` 另外使用 T90、T100 各自包含终点的 PHA。

.. code-block:: python

   from jinwu.timing import hardness_ratio

   median, low, high = hardness_ratio(
       soft_on=19, soft_off=8, hard_on=3, hard_off=7, alpha=0.10806,
   )

令 H、S 为相同曝光时间下的硬、软段源期望计数，硬度比为
``(H-S)/(H+S)``。输入两组独立 Poisson ON/OFF 和 OFF 到 ON 的比例。
源均值采用非负平坦先验，OFF 均值采用 Gamma 先验，形状 0.5、率 1e−6。
解析积分背景并求中位数和等尾 68% 可信区间。无曝光或没有 ON 事件的时间箱
保留状态，不画估计值。结果依赖所选时间箱、能段、先验和仪器响应。
方法背景见 `Park et al. 2006 <https://doi.org/10.1086/507406>`_。

探测与通量
~~~~~~~~~~~~~~

源谱和背景谱使用相同的 ``full`` PI 选择。原生整段谱由两份 PHA 的
``EXPOSURE`` 与 ``BACKSCAL`` 给出背景比例，重提取谱用曝光图积分比。
在通量 CSV/ECSV 中，``count_energy_min_keV`` 和 ``count_energy_max_keV``
对应计数能段，``energy_min_keV`` 和 ``energy_max_keV`` 对应通量积分能段。

* 谱拟合点的 ``significance`` 为有符号的局部 Li & Ma 显著性
  （`Li & Ma 1983，式 17 <https://doi.org/10.1086/161295>`_）。
  仅当它大于 ``config.flux_curve.detection_sigma`` （默认 3）时标记
  ``is_detection=True``。这是未校正搜索试验次数的局部筛选，独立于分段能否拟合。
* 缺少可用计数时，显著性在 JSON 中为 ``null``，在表中为 ``NaN``。
  未评估或未超过阈值的通量估计保留为普通测量并用空心符号表示，
  ``is_detection`` 和 ``is_upper_limit`` 均为假。上限需要单独计算。
* ``fixed_shape_quicklook`` 采用固定谱形。其 ``rate_over_error`` 仅是快速诊断，
  不应当作 ON/OFF 检验。

WXT 报告选项
------------

``config.reporting.enabled=False`` 跳过报告生成和摘要打印，分析结果仍然可用；
返回的 ``result.report`` 与 ``result.summary`` 为 ``None``。已有报告文件保留，
但不会作为本次结果返回。仅关闭控制台打印时，使用 ``print_summary=False``。

启用报告时，目前仅支持 ``language="zh"``。其他语言为未来实现；
例如 ``language="en"`` 会在运行入口抛出 ``NotImplementedError``，
不会继续生成与配置不符的中文报告。关闭报告时不检查语言。

.. _fxt-spectral-input:

FXT 扫描与能谱
--------------

.. code-block:: python

   from jinwu.instruments import scan
   from jinwu.spectral.spectrum_prep import prepare_spectra
   catalog = scan('/data/fxt_observation', instrument='FXT')
   prepared_catalog = prepare_spectra(catalog, outdir='analysis/fxt/prepared')

基础包单独安装即可使用上述入口。WXT 和 FXT 的扫描器在
``jinwu.instruments.ep`` 中继承 ``LayoutScanner``，安装 EP 流水线后也可从
``jinwu.ep`` 导入这两个类。FXT 按观测号配对 ready 的 FXTA、FXTB，成员顺序固定为
A、B。同一观测和模块有多个 ready 候选时沿用清单顺序中的最后一个。
``prepare_spectra()`` 使用扫描选定的成员，两者均准备成功才输出对应联合谱。
单模块仍保留在 ``prepared_catalog.spectra`` 中。

检查每个 module 的源/背景 PHA、RMF 和 ARF 是否匹配，再按 :doc:`spectral` 拟合。
FXT 时间仍使用 EP 格式，通道能量优先从 RMF 读取。
``FXT().energy_range_keV`` 是 0.3–10 keV 仪器名义能段，
``FXT().spectrum.fit_energy_range_keV`` 也默认采用 0.3–10 keV。
如需采用 0.5–10 keV 的拟合范围，请显式设置该能段。

.. code-block:: python

   from dataclasses import replace
   from jinwu.instruments import instrument, scan
   from jinwu.workflows.pipeline import pipeline

   cfg = instrument("FXT")
   cfg.spectrum = replace(cfg.spectrum, fit_energy_range_keV=(0.5, 10.0))
   catalog = scan("/data/fxt_observation", config=cfg)
   job = pipeline(cfg, catalog, target_name="my_transient",
                  ra_deg=158.08, dec_deg=65.50)

FXT 默认按各模块 RMF 选择完整落入拟合能段的道，每份 PHA 独立选择计数门槛，
目标为 50–100 组。每次双模块观测的 ``joint_gti`` 列出有效时间交集与覆盖率，
保留各模块自己的曝光、响应和本底。缺失 GTI 时标记为未核实。
若 0.3 keV 落在一个道内，分组从下一个完整道开始。ON/OFF 计数和通量上限
使用原生带内好道，保留分组时因未达到最小计数阈值而舍弃的尾部。
改动分组设置后需重新准备标准产品。旧报告未记录选道设置时按全道分组处理。
复现旧分组时，请在扫描前设置
``cfg.spectrum = replace(cfg.spectrum, group_channel_range=None)``。

若传入 ``fit_energy_range``，该次运行使用显式参数。若谱配置的拟合能段为 ``None``，
使用仪器名义能段。有效能段传给谱准备、计数、XSPEC 和通量上限。
通量的积分能段由 ``config.flux_curve.energy_range_keV`` 或 ``flux_band_keV`` 指定。

API：:mod:`jinwu.ep.fxt.pipeline`、:mod:`jinwu.instruments.base`。

Docker 中运行官方 Level-1 处理
------------------------------

``DockerRunner`` 通过本机 Docker CLI 执行参数列表，不依赖 Docker Python SDK。
``WXTDockerRunner`` / ``FXTDockerRunner`` 只负责官方软件初始化、挂载与命令执行，
不替代上面的科学分析流程，也不选择 GTI、观测模式、源区或筛选表达式。
要求 Docker 可用、镜像已载入、CALDB 完整，且工作目录已被 Docker Desktop 共享。

.. code-block:: python

   from pathlib import Path
   from shlex import join
   from jinwu.ep import FXTDockerRunner, WXTDockerRunner

   # workspace 取输入目录与默认输出目录的共同母目录。
   root = Path('/data/ep_work').resolve()
   fxt = FXTDockerRunner(
       image='fxtsoft:v2.0', caldb='/data/FXT_CALDB', workspace=root,
       context='desktop-linux',  # Linux Engine 等环境可省略，使用 Docker 当前 context
   )
   command = fxt.chain_command(
       root / '00000000002',  # 默认输出 root / '00000000002_fxtchain'
       exitstage=2, module='a', expr='DEFAULT',
       srcffregion=Path('regions/source.reg'),
       bkgffregion=Path('regions/background.reg'),
   )
   print(join(fxt.build_command(command)))  # 仅预览，不启动容器
   result = fxt.run(command, log_path=root / 'fxtchain.log')
   # 等价快捷入口；params 中透传官方任务参数
   # result = fxt.run_chain(indir, params={'exitstage': 2}, log_path=log)

   wxt = WXTDockerRunner(
       image='wxtdas:R1', caldb='/data/WXT_CALDB', workspace=root,
       context='desktop-linux',
   )
   # steminputs 与观测号匹配；其他参数依照相应镜像中的官方任务帮助设置。
   result = wxt.run_pipeline(
       root / '00000000001',  # 默认输出 root / '00000000001_wxtpipeline'
       params={'steminputs': 'ep00000000001', 'stemcmosid': '3', 'clobber': True},
       log_path=root / 'wxtpipeline.log',
   )

``outdir`` 可省略，默认在输入目录同一母目录下创建 ``<input.name>_fxtchain`` 或
``<input.name>_wxtpipeline``。例如 ``fxt.run_chain(root / '00000000002')`` 的输出为
``root / '00000000002_fxtchain'``。需要其他位置时显式传入第二个参数或
``outdir=root / 'custom_output'``。输入路径先解析相对路径与符号链接，再计算默认输出。

输入目录必须存在；输入输出必须位于 workspace 内且不能互相包含。
若输入就是 workspace 本身，默认兄弟目录将位于挂载范围外，此时应使用包含二者的
更大 workspace，才能同时挂载输入与独立输出目录。``workspace`` 整体以读写方式挂载到 ``/work``，CALDB 只读挂载到
``/caldb``。请将 CALDB 放在 workspace 之外，避免其文件还可通过可写的 ``/work`` 访问。建议在独立工作目录中使用原始数据的副本。输入输出路径自动映射；
其他任务参数中，``Path`` 对象映射为容器路径，相对 ``Path`` 以 workspace 为基准，
字符串保持原值。因此 ``'CALDB'``、筛选表达式和 ``'NONE'`` 等哨兵可直接传字符串，
源区、背景区及其他宿主机文件应传 ``Path``。FXT 的 ``srcffregion``、
``srcpwregion``、``srctmregion`` 等仍为不同的官方参数，不自动混用。
参数列表安全传入 ``exec "$@"``；表达式不需要额外 shell 引号。
官方任务启动前会创建并切换到对应输出目录，使 XSPEC 等任务能找到相对响应文件，
并让不同输出目录的 XSELECT 固定临时文件彼此隔离；字符串中的相对文件路径
以输出目录为基准。一般的 ``run([其他命令, ...])`` 或不含 ``outdir`` 的帮助/版本命令
仍在容器私有 ``/tmp`` 执行。宿主机文件路径应使用 ``Path``，其相对路径仍以
workspace 为基准。并行任务应选择不同输出目录。

WXT 入口显式默认 ``clobber=False``，覆盖官方默认值。
实际任务需要覆盖时在 ``params`` 或 ``pipeline_command`` 中显式设置 ``clobber=True``。WXTDAS 某些观测的多模式处理中会重复生成共享中间文件，
即使输出目录最初为空也可能需要此选项；应先选择独立输出目录。
FXT 的 ``fxtchain`` 不支持 ``clobber`` 参数，默认拒绝非空输出目录；
确需复用时在 ``chain_command`` 或 ``run_chain`` 中传 ``allow_existing=True``，
此时覆盖行为由官方任务决定。程序退出零仍需检查任务日志和必要产品，
部分官方任务的内部错误不一定传播为非零退出码。

环境变量与镜像归档
~~~~~~~~~~~~~~~~~~

``from_env(workspace, ...)`` 在调用时读取当前进程中的 ``WXTCALDB`` / ``WXTDASIMG``
或 ``FXTCALDB`` / ``FXTDASIMG``；可通过 ``environ={...}`` 提供显式映射，
``image=`` / ``caldb=`` 优先于环境变量。模块导入不读取这些变量，也不会执行
``~/.bashrc``。请在启动 Python 前导出变量，或直接传参。

``DASIMG`` 若为镜像归档路径，先显式载入，再选择其返回的镜像引用：

.. code-block:: python

   import os
   from jinwu.integrations.docker import DockerRunner

   images = DockerRunner.load_image(os.environ['WXTDASIMG'], context='desktop-linux')
   print(images)  # 归档可以包含多个镜像；明确选择所需的 tag 或 ID
   wxt = WXTDockerRunner.from_env(
       root, image='wxtdas:R1', context='desktop-linux',
   )

载入镜像会改变所选 Docker daemon 的镜像存储；构造 runner、``from_env`` 和命令
预览均不会隐式载入、下载或启动镜像。已载入的镜像直接传 tag/ID 即可。

初始化会 source 镜像的 ``$HEADAS/headas-init.sh``，然后设置容器内 ``CALDB``、
``CALDBCONFIG``、``CALDBALIAS``，为每次运行新建容器内独立的 ``PFILES`` 用户目录，
并关闭交互提示。WXT 默认 CALDBCONFIG 为 ``/caldb/software/tools/caldb.config``，
FXT 为 ``/caldb/caldb.config``；可通过 ``env={'JINWU_CALDB_CONFIG': ...}`` 修改。
两者 CALDBALIAS 均为 ``/caldb/software/tools/alias_config.fits``。
其他需要的容器变量可通过 ``env=`` 传入；上述初始化变量最终由初始化脚本设置。

日志、错误与通用 Docker 命令
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from jinwu.integrations.docker import DockerMount, DockerRunner

   docker = DockerRunner(
       'ubuntu:24.04', mounts=[DockerMount(root, '/work')], workdir='/work',
       context='desktop-linux', env={'LANG': 'C.UTF-8'},
   )
   result = docker.run(['printf', '%s\n', 'an argument with spaces'])
   print(result.stdout)
   process = fxt.start(command, log_path=root / 'fxtchain.log')
   returncode = process.wait()  # start 不自动检查退出状态

``run`` 默认捕获 stdout/stderr，并在非零退出时抛 ``subprocess.CalledProcessError``；
``log_path`` 改为将合并输出写入该文件，覆盖旧日志。``capture_output=False`` 将输出
直接显示在终端。``start`` 返回 ``Popen``，日志追加写入，调用者负责等待与检查退出码。
日志目录必须事先存在。``timeout`` 或终止 ``Popen`` 只保证结束 Docker CLI，不能保证
容器停止；需要时通过 Docker 查看并停止仍在运行的容器。

通用 runner 支持 ``container='name'`` 配合 ``existing=True`` 执行 ``docker exec``；
此时使用既有容器的挂载，不会套用 runner 的镜像、挂载或 entrypoint。EP runner
要求每次使用新容器，以保证初始化与参数隔离，不支持 ``existing=True``。

官方参数与任务定义以所用镜像的 ``$HEADAS/help/wxtpipeline.html`` 和
``$HEADAS/help/fxtchain.html`` 为准。

按警报时刻查找公开归档
----------------------

``jinwu-ep[archive]`` 按需使用
`Astroquery 的 Einstein Probe Space Archive 接口 <https://docs.astropy.org/projects/astroquery/en/stable/esa/emds/einsteinprobe/einsteinprobe.html>`_。
公开查询无需 SSH 或 EP 数据中心账号。归档的可用性见
`ESA 科学数据中心 <https://www.cosmos.esa.int/web/esdc>`_。

.. code-block:: python

   from jinwu.ep import query_pointings
   from astroquery.esa.emds.einsteinprobe import EinsteinProbe

   at = "2024-09-24T10:32:20Z"
   rows = query_pointings(at)
   print(rows["obs_id", "instrument_name", "s_ra", "s_dec", "t_min", "t_max"])
   if len(rows):
       products = EinsteinProbe.get_products(observation_id=str(rows["obs_id"][0]))
       print(products)

若已有 WXT 一级归档的读取权限，可直接按时刻查找并取回三份辅助文件。
归档目录结构为 ``<root>/<ObsID>/auxil/ep<ObsID>.{att,orb,mkf}``。
``archive`` 接受挂载路径或 SSH 别名加绝对路径。使用已有 SSH 配置和已知主机密钥。
整个过程不申请数据、不提交处理作业。

.. code-block:: bash

   jinwu-ep wxt-aux --time 2025-08-30T10:24:18.852Z \
     --archive archive.example:/path/to/obs --cache ./ep-cache

.. code-block:: python

   from jinwu.ep import EPAttitude, fetch_wxt_auxiliary

   t = "2025-08-30T10:24:18.852Z"
   aux = fetch_wxt_auxiliary(t, "ep-cache", archive="archive.example:/path/to/obs")
   print(aux.obs_id, aux.manifest)
   frame = EPAttitude.open(aux.attitude, orbit=aux.orbit, mkf=aux.mkf).at(t)
   layer = aux.layer("/path/to/wxtcaldb")

该接口复用 ``query_pointings``。本地时段表可通过 ``index=`` 传入 CSV 或 Astropy Table，
其 ``obs_id`` 列保留前导零，``t_min``、``t_max`` 为 UTC MJD。已知观测号时可直接传 ``obs_id=``。
这两个入口均不访问 ESA。``offline=True`` 只使用已完整校验的缓存，无法唯一确定时抛出
``WXTDataUnavailable``。传入 ``archive`` 会限定缓存来源。缓存按文件内容分目录保存，
首次获取后保留历史文件。若已知上游重处理同一 ObsID，可用新缓存目录取回新版本。

查询使用 UTC MJD 的半开时间区间。先核对产品的观测号、仪器、可用性和边界信息。
指向中心不能直接代表有效视场。尚未公开、查询空表、服务不可用都不能推出 T₀ 没有观测。
本地已有清洗事件时可用 ``pointing_exposure(events)`` 查找配套曝光，
按 :doc:`visualization` 复核 GTI 和 WCS。该接口不会提交远程处理或数据申请。
