GW 值班、瞬时覆盖与后随
========================

Python 单事件接口
------------------

按需安装同一构建的 ``jinwu-gw[ep,svom]``。从源码安装时请配套安装同版本的本地包。
首次调用只做一次查询和计算。没有配置 EP 时，仍可查看其他仪器。示例中的目录需替换为本机的授权归档和 CALDB。

.. code-block:: python

   from jinwu.gw import GW

   gw = GW("S240930aa", output="results", ep_caldb="/path/to/wxtcaldb",
           ep_archive="/path/to/obs")
   result = gw.update(["GBM", "WXT", "GRM", "ECLAIRs"])
   print(gw.summary())
   print(gw.coverage("WXT", "GBM"), gw.coverage(), gw.area())
   print(gw.grm.pointings, gw.eclairs.status)
   print(gw.plot())

也可传 ``GW(notice="alert.json")`` 或 ``GW(skymap="sky.fits", time=utc)``。
``gw.update()`` 默认查询四个仪器，同一对象再次更新时沿用上次指定的仪器。
``gw.update([])`` 只看引力波天图。每次默认取 T₀，可用 ``at=`` 指定 UTC 时间或 GPS 秒。
``gw.skymap`` 是原始分辨率的天图，``gw.credible_region(0.9)`` 给出相应的 MOC。
``gw.plot()`` 返回该次运行的全天图路径，默认 PNG。发生撤回时图件和天图均为 ``None``。

**绘图与更新约定**

.. code-block:: python

   # 在 T₀ 查询一次，优先使用实际姿态。at= 可改为指定 UTC 或 GPS 秒。
   sky = gw.plot(ep="auto", gbm_detectors=True)
   print(gw.saa)
   print(gw.wxt.in_saa, gw.grm.saa_basis)
   fig, ax = gw.earthmap()

   # 只改显示，直接使用已加载的结果
   gw.plot(gbm_detectors=["n1", "na", "b0"], output="axes.png")

``plot(ep=...)`` 或 ``plot(at=...)`` 会调用 ``update()``。仅传显示选项时使用
已加载的归档，默认写在事件的 ``plots/<run_id>/`` 下，不改动原件。
``gbm_detectors`` 接受 ``False``（默认）、``True``、``"NaI"``、``"BGO"``
或探头名称。命令行用 ``--gbm-detectors`` 或 ``--gbm-detectors n1,na,b0``。
三角形和方形分别标出 NaI、BGO 的轴向。专用诊断图始终画出所有可用探头。
太阳、月亮用展示时刻的方向，符号不表示视直径或实际月相。
所有标注均不影响概率积分。没有状态记录时用 ``None``，不能当成 SAA 区外。

``gw.gbm``、``gw.wxt``、``gw.grm``、``gw.eclairs`` 统一提供 ``status``、``pointings``、
``footprint`` 和 ``probability``。指向为 ICRS 的 ``SkyCoord`` 字典。
``gw.coverage(*names)`` 给出交集包含的 GW 全天后验概率，``gw.area(*names)`` 返回平方度量。
不传名称取所有所选仪器的交集。四仪器共 15 个非空组合，计算前对同仪器视场去重。
缺少资料的组合为 ``None``。概率为零的组合仍可能对应正面积。
``result.probabilities`` 与 ``result.area_deg2`` 的键按 GBM、WXT、GRM、ECLAIRs 的顺序用
``_and_`` 连接。JSON 和 ECSV 分别用空值和掩码表示未知。

- GBM 以实测或预测的 POSHIST 状态与探头方向筛选，WXT 的姿态、轨道和标定由 EP 插件负责。
  两者在共同阶数细化后固定，联合模型的实际阶数见 ``provenance["svom"]["fixed_moc_orders"]``。
- SVOM 的 ``modeled`` 使用下文所述观测段、标称指向和地球遮挡，独立积分，未计入实测曝光并集。
  只知道执行段时仍显示探头方向，遮挡后的交集保持未知。只有轨道时仅提供 ``SVOM_unblocked``。
  可用 ``svom_alignment="sstomp"`` 切换安装矩阵。轨道和角度近似的误差独立于数值积分容差。
  模型计算到 ``GWConfig.max_moc_order``，保留逐阶结果。用 ``result.moc_refinement`` 核实收敛。
- 离线模式传 ``offline=True``、本地公告或已缓存的指定公告版本、``gbm_cache``、``ep_cache`` 与
  ``ep_caldb``。可给 ``svom_afst``、``svom_tle`` 传原始 JSON 路径或字典。
  选中的执行段与轨道在 ``inputs/svom-afst.json`` 和 ``inputs/svom-tle.json`` 中，可直接回放。
  ``svom_iers`` 可指定本地 IERS-A 表。请保留原始标定和姿态缓存。

公开应变、官方后验与波形回放
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

安装可选依赖 ``jinwu-gw[strain]``。下例使用
`GWOSC <https://gwosc.org/api/>`_ 的 O1 或 O4b 4096 Hz 公开应变和
`GWTC-2.1 <https://doi.org/10.5281/zenodo.6513631>`_ 或
`GWTC-5.0 <https://doi.org/10.5281/zenodo.20348005>`_ 的官方 PESummary 文件。
下载按调用触发，单台完整应变文件和单事件后验文件可达数百 MB。
接收新警报与画覆盖图无须等待应变发布。

.. code-block:: python

   import astropy.units as u
   from jinwu.gw import GW, StrainData, read_posterior

   gw = GW("S240930aa", output="results")   # 也可用 GW150914 或 GW240930_035959-v1
   data = gw.strain(window=[-128, 128] * u.s)
   pe = gw.posterior()
   print(pe.labels, pe.label, pe.max_likelihood_index)
   print(gw.posterior(label="preferred").summary())
   fit = data.matched_filter(pe)
   print(fit.summary())
   q = data.q_transform()
   fit.plot_summary(q).savefig("overview.png", dpi=220)
   data.plot().savefig("strain.png", dpi=220)
   data.plot_asd().savefig("noise.png", dpi=220)
   data.plot_qtransform().savefig("q.png", dpi=220)
   fit.plot().savefig("waveform.png", dpi=220)
   fit.plot_snr().savefig("matched.png", dpi=220)
   pe.corner().savefig("posterior.png", dpi=220)

读取并合前两个天体的质量只需星表后验，可以跳过应变下载和匹配滤波。
下例从同一行样本读取源参考系质量（太阳质量）和质量比
``mass_ratio = mass_2_source / mass_1_source``，其中第一个天体质量更大或相等。

.. code-block:: python

   pe = gw.posterior(label="preferred")
   fields = ("chirp_mass_source", "mass_1_source", "mass_2_source", "mass_ratio")
   print(pe.summary(fields, level=0.90))
   print((pe.samples["mass_ratio"] < 0.5).mean())
   pe.corner(fields, levels=(0.5, 0.9)).savefig("masses.png", dpi=220)

``chirp_mass`` 是探测器参考系的啁啾质量，等于 ``(1 + redshift) * chirp_mass_source``。
红移沿用星表的距离和宇宙学假设。派生量应对每行样本分别计算，再取分位数，以保留参数间的相关性。

``GW("S...")`` 的 ``update()`` 延续 GraceDB 警报路径。仅请求正式数据时才用触发时刻
筛选 GWTC 候选，再检查 ``grace_id``。带 S 编号的星表记录按 GraceDB 精确 GPS 对齐。
公开数据首次解析后按版本保存在 ``output/gwtc``，重复读取校验缓存。可用
``offline=True`` 或直接传本地文件，离线缺失会报错。需要锁定其他版本时给出
完整星表版本名。天图解包保留发布的 FITS，多个波形模型分别选取，不平均模型结果。

.. code-block:: python

   # 同一组姿态和时刻，只对新天图积分，不修改当前警报指针
   gw.load()
   print(gw.reweight(gw.catalog_skymap())["WXT"])
   print(gw.reweight(gw.catalog_skymap(label="C00:SEOBNRv5PHM"))["WXT"])

   # 也可直接打开本地数据。GPS 秒或 UTC 作为零点，按台提供一份或多份文件
   data = StrainData.read(1411704017.963257, {"H1": "H1.hdf5", "L1": "L1.hdf5"})
   pe = read_posterior("release.hdf5", label="C00:IMRPhenomXPHM-SpinTaylor")
   check = data.matched_filter(pe, gates={"L1": [1, 1.8] * u.s})

- ``StrainData.series`` 是按探测器索引的 GWpy 序列。对时间窗内触及的各秒要求
  DATA、CBC_CAT1/2/3、NO_CBC_HW_INJ。按本次发布的位名解码。用户可显式传
  ``flags=``，缺口、非有限样本和不一致的时间网格始终报错。
- ``data.asd()`` 用读入窗口起点至触发前 16 秒的应变、中位数 Welch、4 秒 Hann 窗和
  50% 重叠。``data.whiten()`` 返回 GWpy 白化序列，默认高通 15 Hz。
  Q 图按台在触发附近选 Q 平面，能量由各频带的中位数归一化。
- ``pe.samples`` 是等权结构化数组，``summary()`` 报告边缘中位数和 90% 等尾区间。
  ``label="preferred"`` 跟随 GWOSC 的首选结果，GW150914 为 C01:Mixed。
  波形回放用单模型的整行样本，默认取文件中对数似然最高的一行，可用 ``sample_index=`` 指定。
  只支持上述两个版本的 IMRPhenomXPHM 双黑洞回放，包括 SpinTaylor 标志。
  其他模型样本可读取和统计。质量用探测器参考系太阳质量，带 ``_source`` 的为源参考系。
  距离用 Mpc，角度用弧度，时间用 GPS 秒。
- 匹配滤波用以触发为中心的 16 秒数据和双侧各 0.5 秒的 Tukey 渐变，默认频段 20–896 Hz。
  Bilby 和 LALSuite 按同一组参数投影两种偏振，保留几何时延。各台复匹配滤波输出为
  ``fit.snr``，以模板范数为权重相干求和并除以权重的二范数，绝对值为 ``fit.network``。
  ``fit.quadrature`` 是同一时移处各台模长的平方和开根号。只在后验样本地心时刻
  前后 10 ms 内找共同峰值。没有估计独立发现显著性或重新采样参数。
- 波形图将数据和原始投影模板用同一 ASD 白化、30–350 Hz 零相位带通显示，残差不做额外振幅或
  相位拟合。Q 图、波形图横轴相对触发，SNR 横轴相对所选样本的地心时刻。
  ``gates`` 以触发为零点，窗内权重为零，两侧各 0.25 秒余弦过渡，只用于敏感性对照。
  GW240930_035959 的 L1 瞬态噪声处理详见
  `LVK 2026 表 10 <https://arxiv.org/pdf/2605.27225#page=38>`_。门控与该文的 BayesWave
  噪声建模有区别。公开连续应变版本与参数估计数据可能具有不同的标定和清理流程。

增量更新与复查
^^^^^^^^^^^^^^^^

数据到齐时再次调用 ``gw.update()``。它会重新检查所选来源，校验已有报告。
WXT 后补时可复用 GBM 阶段，并按共同精度重算交集。只有 SVOM 输入改变时可沿用已验证的
GBM 与 WXT 掩膜。旧版乱序到达时保留新结果，显式指定 ``notice_version`` 允许回放。
同一公告、天图和时刻下，数据暂时缺失或实测退回预测时，当前指针保留更完整的结果。
新公告版本即使尚缺姿态也按新天图重新计算。

.. code-block:: python

   # 只读已有报告。不会联网或修改历史，也可传入历史 run_id。
   saved = GW("S240930aa", output="results")
   latest = saved.load()
   print(latest.run_id, saved.coverage("GBM", "WXT"))

   refreshed = gw.update()
   if refreshed.changed:
       if refreshed.event.status == "retracted":
           print("已撤回")
       else:
           print(gw.plot())

``changed`` 表示当前产品或撤回标记变化，``reused`` 表示整份归档复用，
``skipped_older`` 表示已忽略迟到的旧公告。部分复用记录在 ``provenance`` 的
``gbm_reused_from`` 和 ``geometry_reused_from``。
对象显示本次结果，若 ``run_id`` 与 ``current_run_id`` 不同可用 ``load()`` 取回当前产品。
``load()`` 校验归档，在旧版无面积字段时从已存 MOC 还原。单次调用不启用监听或发送通知。
旧的 ``GWPipelineInput``、``GWPipeline`` 和 ``run_gw_pipeline`` 仍沿用原调用方式。
``notice_order`` 返回时间、阶段顺序、版本号三项，内部仅在同名文件间比较版本号。

先判读收到的 GCN Notice
------------------------

IR1 接警时先保存原始 JSON，使用 ``event.time`` 作为 T₀。``time_created`` 是公告发布时间。
数据下传期间先看几何覆盖，无需等待 TTE、WXT 或 GECAM 事件文件。

.. code-block:: console

   jinwu-gw brief --notice alert.json --gbm-mode predicted --gbm-cache ./gbm
   jinwu-gw brief --notice alert.json --gbm-mode observed --gbm-cache ./gbm
   jinwu-gw brief --event S251112cm --gbm-mode auto --gbm-cache ./gbm

第一条仅取历史姿态，跳过当天 POSHIST。第二条在当天姿态到齐后复核。
第三条从公开 GraceDB 读最新版，优先实测，缺失时尝试 30 轨回推。
已有本地 JSON、内嵌天图和历史缓存时，加 ``--offline`` 可离线使用 ``brief``。
只读本地公告可用 ``--gbm-mode none --offline``。
若有其他仪器的指向，给 ``brief`` 加 ``--layers layers.json``。
只对有来源且标明 T₀ 或覆盖 T₀ 的有效区间的视场按仪器求并。
误差圈、计划、预测和整段曝光图不作为实测瞬时视场。文件格式见下文。
命令把 Markdown 快报写到标准输出，可用 ``> shift.md`` 保存到新文件。

1. **核对身份和时序。** 记录事件号、公告版本、T₀ 和天图摘要。MS、TS 或 MDC 为演练。
   收到 RETRACTION 就停止该候选跟进并保留历史。``brief`` 对演练和撤回均跳过 GBM 查询。
   本地 JSON 只代表收到的那一版，交接前在 GraceDB 复查是否有更新。
2. **先看瞬时覆盖。** GBM 先看地球未遮挡的全天概率，再看状态与探测器角度筛选。
   ``unknown`` 表示缺证据。WXT、GECAM 等需要同一时刻有来源的姿态或视场。
   只有源坐标、定位误差或名义视场大小时，保留覆盖未知。
   GECAM-B 已有 POSATT 时可按 :doc:`gecam` 读出 GRD 轴向和地球遮挡。
3. **筛查独立触发。** 读 ``significant``、FAR（Hz）、探测器、分类、源性质与
   ``external_coinc``。EARLYWARNING、PRELIMINARY 属于自动通知，低显著性事件可能没有后续人工审核。
   未给出的分类或 HasRemnant 保留未知。与同一外部触发比对时使用独立 GW 天图，避免重复加权。
   无对应公告不能证明无信号。WXT 触发可来自累积图像，公告时间差不能直接解释为物理发射时延。
4. **更新与交接。** INITIAL 或 UPDATE 到达后核对 T₀、天图版本和分类，重算覆盖。
   记录待补的实测姿态、事件数据和质量标记。数据到齐后才做同窗搜索、背景检验和上限。
   值班快报不自动提交观测、发送通报或宣称关联。

参考 `IGWN 公告字段 <https://rtd.igwn.org/projects/userguide/en/latest/content.html>`_、
`复核流程 <https://rtd.igwn.org/projects/userguide/en/latest/analysis/index.html>`_、
`演练 JSON <https://rtd.igwn.org/projects/userguide/en/latest/tutorial/receiving/gcn.html>`_
和 `WXT 通知样例 <https://gcn.nasa.gov/docs/schema/v7.3.0/gcn/notices/einstein_probe/wxt/alert.schema.json>`_。

GBM 回推的适用范围
-------------------

``jinwu.fermi.gbm.find_gbm_poshist`` 取前两个 UTC 日的 POSHIST，根据平均地心距离
估计圆轨道周期，寻找 T₀ 减去 30 个周期的参考姿态。只找到一天时标为降级，
参考时刻落在文件范围外或姿态缺失时报告未知。历史 SAA、good 和探测器朝向只适用于参考时刻。
预测概率不能作为当时有有效曝光的证据。参见
`Wang et al. 2025, RapidGBM <https://arxiv.org/abs/2506.20532>`_。

角度筛选默认为 NaI 60 度、BGO 90 度，取探测器并集后扣除地球遮挡。
地心由 POSHIST 位置向量反向得到，先在 GCRS 中保留单位方向，再转到 ICRS。
0.6.0修正了旧版转换有限距离位置时引入的原点平移。建议重算旧的 GBM 遮挡轮廓、
基于它的覆盖积分和交集。报告保留 GDT 的像元中心积分，供检查边界离散和坐标变换差异。
参考 `GDT 视线判定 <https://astro-gdt.readthedocs.io/en/latest/_modules/gdt/core/coords/spacecraft/frame.html>`_
和 `Astropy 坐标分离角示例 <https://docs.astropy.org/en/stable/coordinates/common_errors.html>`_。

.. code-block:: python

   from jinwu.gw import inspect_notice, event_summary, gbm_coverage_for_skymap

   event, sky = inspect_notice(notice="alert.json")
   gbm = None
   if sky is not None and not event.is_test:
       gbm = gbm_coverage_for_skymap(sky, event.event_time, "./gbm", mode="predicted")
   print(event_summary(event, gbm=gbm))

``inspect_notice`` 在缺图或撤回时返回 ``(event, None)``。
默认只解析内嵌或本地天图，``download=True`` 允许读取 ``urls.skymap``。
有外部符合时，不会将 ``combined_skymap`` 作为独立 GW 定位。

保存覆盖报告
------------

.. code-block:: console

   jinwu-gw plot --notice alert.json --gbm-cache ./gbm --gbm-mode predicted --output results/
   jinwu-gw plot --event S251014cn --gbm-cache ./gbm --output results/
   jinwu-gw plot --event S251014cn --layers layers.json --gbm-cache ./gbm --resume --output results/
   jinwu-gw plot --event https://gracedb.ligo.org/superevents/S251014cn/view/ \
       --notice-version S251014cn-update.json,0 --gbm-cache ./gbm --output results/
   jinwu-gw plot --skymap bayestar.multiorder.fits --time 2024-04-22T00:00:00Z --output results/

``jinwu-gw`` 仍安装 Fermi。``plot`` 默认用 ``auto``，按 ``--gbm-cache``、
``$GBM_POSHIST_DIR``、``~/.cache/jinwu-gw/gbm`` 顺序寻找缓存。
``--at`` 覆盖展示时刻，太阳、月亮与图层有效性都按这个时刻计算。姿态插值只在有效采样内进行，
``--max-interpolation-gap`` 默认 5 秒，约束两侧样本的总间隔。``--no-download`` 只关闭 GBM 下载。
``--offline`` 限定本地输入，或同一结果根目录下已经缓存并通过摘要校验的
``--event`` 与 ``--notice-version 文件名,版本`` 组合。离线结果不声明为最新公告。
``--resume`` 复用阶段前仍核对输入与代码，联网时重新检查公告列表和目标日 POSHIST。
网络请求仅接受公网 HTTP(S)，每一跳重定向都重新验证地址，最多五跳。
只有使用可信本机代理且域名解析到 198.18.0.0/15 时才应设置 ``JINWU_GW_ALLOW_PROXY_DNS=1``。

``GraceDBClient`` 基于官方匿名只读接口，``search`` 自动分页，默认上限 100 条。
公告选择按 ``time_created`` 排序，只有同名文件才比较版本序号。用公告携带的独立 GW 天图，
通过字节摘要匹配公开 FITS 文件名。没有支持的 JSON 时，可显式指定 ``--skymap`` 和 ``--time``。
撤回允许 ``event: null``，无可靠事件时间时保留空值。详见
`GraceDB REST API <https://gracedb.ligo.org/documentation/rest.html>`_。

.. code-block:: python

   from jinwu.gw import GraceDBClient

   client = GraceDBClient()
   summary = client.metadata("S251014cn")
   matches = client.search("S251014cn", max_results=10)
   files = client.files("S251014cn")
   revisions = client.notices("S251014cn", versions_only=True)
   latest = client.select_notice("S251014cn")
   raw = client.file_bytes("S251014cn", "S251014cn-update.json,0")

各次结果保存在 ``results/<event-id>/runs/<run-id>/``。有效公告更新 ``current.json``，
撤回时移除该指针并写 ``RETRACTED.json``。已知发布时间的旧版回放不会取代较新的公告。
同一版公告先回推、后取得实测姿态时，两次结果分别归档。
更新同名图层清单或其引用的 MOC 文件也会产生新的归档，交接时以归档内的报告为准。
``coverage.json`` 和 ``coverage.ecsv`` 记录来源、50% 与 90% 可信区、仪器并集、GBM 交集和积分收敛性。
``inputs/`` 保存公告、原始概率图、图层清单和来源摘要，``masks/`` 保存最终 MOC。
``checksums.json`` 保护已完成的归档。迁移旧布局时只复制仍存在的文件到 ``legacy/``，
早先已被覆盖的内容无法恢复。单事件流程中 ``spectral_analysis`` 与 ``event_processing`` 均为
``not_run``。``sky_map`` 和 ``gbm_diagnostic`` 各输出 PNG 和 PDF，地理诊断图单独输出 PNG。

天图支持 RING、NESTED 与 `多分辨率 UNIQ <https://rtd.igwn.org/projects/userguide/en/latest/tutorial/multiorder_skymaps.html>`_。
概率密度单位为每球面度。按密度降序、UNIQ 升序排列，累加密度乘以像元立体角，
包含首次达到阈值的整个像元。面积和实际包含概率均来自保存的同一 MOC。
完整天图用 ``ligo.skymap`` 的 ``imshow_hpx`` 重投影，位置匹配用 ``crossmatch``。
后者的 ``contour_areas`` 在阈值处插值，和这里按整像元报告的面积可能略有不同。
``GBM_geometric`` 是未被地球遮挡的概率，``GBM_state`` 再筛选非 SAA 且 good 的样本，
``GBM`` 进一步要求落在至少一个探测器的角度范围内。同一仪器多视场先并集，
``EP`` 合并 WXT、FXT 和直接给出的 EP 边界，``GBM_and_EP`` 对 EP 与 GBM 的交集积分。
状态不合格时后两项 GBM 筛选结果为零。缺证据时 JSON 为 ``null``，ECSV 对应值留空。
所有解析边界、并集和交集从 HEALPix order 10 逐阶重建，至相邻概率绝对变化小于 0.001，
或达到 order 13。后者可能仍未收敛。原生 MOC 保留其精度并标为 ``native``。
该容差只约束数值积分变化，不能衡量姿态回推误差。

从 EP 辅助文件计算 WXT 指向
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**自动查询与下载**

安装 ``jinwu-gw[ep]``。使用有读取权限的一级归档，给出包含观测号子目录的根目录和本机 WXT CALDB。
下例的 ``archive.example`` 为用户配置的 SSH 别名。挂载盘直接传路径。

.. code-block:: bash

   export JINWU_EP_ARCHIVE=archive.example:/path/to/obs
   export JINWU_EP_CALDB=/path/to/wxtcaldb
   jinwu-gw plot --event S250830bp --ep-auto --output results/
   jinwu-gw plot --notice alert.json --ep-auto --at 2025-08-30T10:24:18.852Z --output results/

也可直接给 ``--ep-caldb /path/to/wxtcaldb --ep-archive /path/to/obs``。程序先按展示时刻查询
ESA EMDS 的公开观测，按 11 位 ObsID 去重，再从本地目录或 SFTP 只读获取 ATT、ORB、MKF。
公开检索可能只给出 FXT 产品行。只有一级辅助文件的 OBS_ID、实际时间和插值条件通过检查，
才使用 WXT 的独立标定。服务器别名和路径仅由本机配置提供。
``--ep-cache`` 默认位于输出目录的 ``ep-cache/``。可叠加其他仪器的 ``--layers``，
同一次运行不要重复提供手工 WXT 姿态。

ESA 无法保证实时收录。用 ``--ep-index observations.csv`` 指定本地观测表，
或用 ``--ep-obs-id <OBS_ID>`` 锁定一个候选，均可跳过 ESA。
观测表列为 ``obs_id,t_min,t_max``，时间用 UTC MJD，判据为左闭右开。
候选全部越界、无法读取、重叠且无法唯一确定等情况会在报告中标为未知。
``--offline`` 禁止访问 ESA 和 SFTP，仅使用校验通过的缓存。离线回放 GraceDB
时另指定已缓存的 ``--notice-version S250830bp-update.json,0``。
``--no-download`` 仅控制 GBM。撤回警报不查询 EP。

记录见 ``coverage.json`` 的 ``provenance.ep`` 与 ``coverage.ecsv`` 元数据。
入选时 ``inputs/ep-layers.json`` 可作为下一次运行的手工图层，``inputs/ep-aux.json``
保存辅助文件的校验值。三份文件只建立实测几何。逐片 GTI 需单独核对。

**实际姿态和未来计划**

默认 ``ep="observed"``。只给 ``ep_cache`` 可复用已校验的本地辅助文件。
提供 ``ep_archive`` 后可以按观测号或观测表获取对应文件。没有 ``ep_caldb`` 时，
仍可查 MKF 状态与星下点，状态为 ``telemetry_only``，不生成 CMOS 几何。

``ep="auto"`` 优先使用实测几何。缺少几何时，按展示时刻选择
`EP 未来 24 小时计划 <https://ep.bao.ac.cn/ep/observation_plan/download_latest_wxt_fov>`_
中唯一涵盖该时刻的区间。用 ``ep="planned"`` 仅查计划。在线按需刷新，
距当前超过一天的历史或未来时刻需提供已保存的文件。固定版本用
``GW(..., ep_plan=path)`` 或 ``--ep-plan PATH``，适用于离线回放。
命令行可以组合 ``--ep auto`` 与 ``--ep-auto`` 来载入本地配置。

.. code-block:: python

   from jinwu.ep import fetch_wxt_plan, read_wxt_plan

   path = fetch_wxt_plan("ep-cache/plans")
   fields = read_wxt_plan(path)     # 也可指定 at= 查询单个时刻
   print(fields[0].valid_from, fields[0].valid_to)

读取时验证每一对赤经、赤纬都是给定 HEALPix 网格的中心（默认 NSIDE 64）。
区间左闭右开。没有匹配、多个时段同时匹配或网络中断时，结果为未知。
计划的概率和来源单独记入 ``result.provenance["ep_plan"]``，只画虚线。
它不提供四元数、CMOS 边界、SAA 或 GTI，不进入实测概率或联合覆盖。

**使用手头的姿态文件**

用 ``--layers layers.json`` 让 ``plot`` 或 ``brief`` 在目标时刻读取实测姿态。
默认使用 T₀，``plot --at`` 可指定另一个 UTC。路径相对图层文件解析。

.. code-block:: json

   [{"kind": "wxt_attitude", "attitude": "auxil/ep00000000001.att",
     "orbit": "auxil/ep00000000001.orb", "mkf": "auxil/ep00000000001.mkf",
     "caldb": "wxtcaldb", "max_gap_s": 2}]

默认使用全部 48 块，可用 ``"cmos": [3, 14, 37]`` 选择子集。轨道和滤波文件可选。
有轨道时逐阶扣除 EP 的地球遮挡，缺少轨道时标记为未扣除遮挡。姿态或已提供的轨道越界、
插值跨度过大时，跳过该记录并报告原因。没有其他有效视场时 EP 概率留空。
已知缺失的标定或不匹配的观测号会报错，以免悄悄缩小阵列。

``plot`` 记录辅助文件、CALDB 索引和逐片 TELDEF 的摘要。``coverage.ecsv`` 列出每片
ICRS 指向和概率。全天图以薄层填色显示 WXT 去重后的可见视场，细线逐片描绘完整标定边界。
物理边界也保留在受地球遮挡的部分，填色才表示当前覆盖。太阳与月亮图标表示目标时刻的方向，
大小和月牙形状仅用于辨认。菱形标记 GRD 轴向，十字标记 SVOM 主轴。
``wxt_pointing.png`` 按模块分色，独立标注各片，并在右侧放大中心相互落入对方视场的芯片。
两图共用同一概率密度色标。若全天图有唯一的最高概率密度像元，星标表示该像元中心。
重叠 CMOS 只在并集中计一次，不能相加各片概率来求 ``WXT`` 或 ``GBM_and_WXT``。
状态标志单独保留，逐片实际曝光仍为未知。详见 :ref:`wxt-instantaneous`。

SVOM 的观测段、GRM 指向与 ECLAIRs 视场
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

安装 ``jinwu-coordination[sky,svom]`` 后，可单独查看 SVOM 在 T₀ 的几何覆盖。
下面的例子假设本地 LVK JSON 内嵌概率图，网络仅用于查询 SVOM。仅需探头朝向时，
调用 ``svom_pointing(t)`` 和 ``grm_centers()`` 即可。

.. code-block:: python

   from jinwu.coordination.svom import svom_pointing, svom_earth
   from jinwu.gw import read_notice, skymap_from_notice, load_skymap
   from jinwu.localization import refined_probabilities

   event, raw = read_notice("alert.json")
   if event.status == "retracted":
       raise SystemExit("警报已撤回")
   t = event.event_time
   p = svom_pointing(t)
   if p is None:
       raise SystemExit("AFST 尚无对应时段，SVOM 指向未知")
   print(p.obs_id, p.boresight, p.roll, p.grm_centers())
   print(p.eclairs_footprint().vertices)
   earth = svom_earth(t)
   if earth is None:
       raise SystemExit("缺少相近轨道，只报告指向和未裁切的视场")
   path, _ = skymap_from_notice(event, raw, "svom-inputs", download=False)
   sky = load_skymap(path)
   masks, stats = refined_probabilities(sky, lambda order: p.masks(earth, order=order))
   for key in ("ECLAIRs_fov", "ECLAIRs", "fully_coded", "GRM"):
       print(key, stats[key].to_dict())

`SOQT <https://soqt.smoc.ac.cn/>`_ 的 AFST 提供观测段的 J2000 指向和 Roll。
按 UTC 左闭右开区间匹配，跨日记录也按执行时间筛选。服务可能滞后。
不在记录内时返回 ``None``，不以计划表或邻近姿态补齐。重叠段、无效数据和网络失败会报错。
AFST 无法刻画段内机动，也不包含仪器 GTI。可传入保存的 SOQT 日响应 ``afst=`` 和
`SatChecker <https://satchecker.readthedocs.io/en/latest/tools_data_access.html>`_
的 ``get-tle-data`` 响应 ``tle=`` 离线重算，两者均为解码后的 JSON 字典。

- GRD01、02、03 对应 A、B、C。默认使用
  `标称轴 <https://doi.org/10.1088/1674-4527/ae75bc>`_，相对主轴偏转 30°，北向东量取的
  位置角为 −Roll 减去 0°、240°、120°。需要比较
  `CNES SSTOMP v1.1 安装矩阵 <https://sstomp.cnes.fr/sstomp/files/SVOM_Mission_Parameters.txt>`_
  时给 ``grm_centers`` 和 ``masks`` 同时设置 ``alignment="sstomp"``。
  每个 GRD 默认取 60° 半径作角度筛选，``GRM`` 是扣除地球后的并集。这是规划约定，无能量响应权重。
- `ECLAIRs 仪器论文表 1 <https://doi.org/10.1088/1674-4527/ae75c4>`_ 给出总视场
  89° × 89° 和全编码区 23° × 23°。在仪器切平面构造方形，投影为球面四边形。
  ``ECLAIRs_fov`` 和 ``fully_coded_fov`` 是未裁切的孔径。
  ``ECLAIRs`` 和 ``fully_coded`` 只保留地球未遮挡的部分。
- 轨道用 SVOM（NORAD 60089）前后 24 小时内最近历元的 TLE 经 SGP4 传播，
  适合事后回放。地球边缘取 WGS84 椭球切线，默认不加大气高度。用本地 Astropy 地球定向表，
  近期时刻应确认 IERS 数据有效，必要时用 ``iers.earth_orientation_table.set`` 指定更新的表。
  缺轨道时 ``p.masks()``
  只提供未裁切的 ECLAIRs 边界。SAA、开关机、背景、有效面积和编码比例均未筛选；
  几何概率不可解释成探测概率。用于 ``--layers`` 叠图时将估算区域标为 ``kind="display_only"``，
  无边界探头轴标为 ``kind="pointing"``，并附上 ``time`` 和 ``source``。它们不参加实测视场并集。

其他视场与定位
^^^^^^^^^^^^^^^^^

可选 ``layers.json`` 允许 MOC FITS 路径、球面多边形或圆。以下数值仅演示格式。
无来源的图层仅展示，定位误差圈不进入仪器并集。请用实际时间和来源替换示例。

.. code-block:: json

   {"layers": [
     {"name": "Pointing A", "instrument": "WXT", "kind": "circle",
      "ra_deg": 120.0, "dec_deg": 30.0, "radius_deg": 5.0,
      "time": "2024-04-22T00:00:00Z", "source": "example"},
     {"name": "Candidate", "kind": "localization", "ra_deg": 122.0,
      "dec_deg": 30.1, "error_radius_deg": 0.05, "confidence": 0.9, "source": "example"}
   ]}

``moc`` 可指向 FITS 文件，``vertices`` 为 ICRS 赤经、赤纬度数对。用 ``time`` 标记单时刻，
或用 ``valid_from``、``valid_to`` 给出左闭右开区间。无时间或来源的视场仅展示。
指向中心用 ``kind="pointing"``，独立 GBM 定位天图用 ``skymap``，两者均不补造视场。
已核对为固定指向的 EP 观测可使用下例，路径相对于图层清单。

.. code-block:: json

   [{"name": "FXT-A", "instrument": "FXT", "source": "ESA EMDS 11900008267",
     "events": "fxt_a_11900008267_ff_01_po_cl_3ac.fits",
     "exposure": "fxt_a_11900008267_ff_01_po_3ac.expo", "fixed_pointing": true}]

流程以有正曝光的像素估算固定视场，且只在对应清洗事件 GTI 内使用该视场。该假设不适用于扫掠。
``jinwu.ep.query_pointings(at)`` 用 UTC 查询 ESA 公开档案，检索结果仅用于发现观测。
未检索到产品时，仪器覆盖仍为未知。

多台仪器的全天图、局部 WCS 图、GTI 时间轴和 EP 曝光文件示例见 :doc:`visualization`。

地球遮挡和 SAA 复核
--------------------

``gw.saa`` 返回各仪器的 ``in_saa``、``basis``、``source``、参考时刻和星下点经纬度。
区内、区外、未知分别为 ``True``、``False``、``None``。同一结果也可从
``gw.gbm.in_saa``、``gw.wxt.in_saa``、``gw.grm.in_saa``、``gw.eclairs.in_saa``，
JSON 的 ``provenance.saa`` 和 ECSV 的 ``in_saa``、``saa_basis`` 读取。

- GBM 取最近的 POSHIST 标志。30 轨预测使用历史参考时刻，单列时间。
- WXT 使用 EP 滤波文件中由轨道计算的 ``SAA``。保留独立的 ``ACS_SAA`` 原值。
  见 `EP 技术手册第 2.3 节 <https://ep.bao.ac.cn/ep/cms/files/Cycle1/EP%20Technical%20Handbook.pdf#page=16>`_。
- GRM 和 ECLAIRs 共用 SVOM 的 TLE 与 SGP4 星下点，分别按
  `CNES SSTOMP v1.1 <https://sstomp.cnes.fr/sstomp/files/SVOM_Mission_Parameters.txt>`_
  的 ``GRM_SAA_POINTS`` 和 ``ECLAIRS_SAA_POINTS`` 判断。落在边界上保留未知。
  这是静态规划模型，不能代替当日机上状态、ECLAIRs 深区或扩展区时段表。
  有轨道而缺指向时，仍能估计 SAA。WXT 与 SVOM 的状态用于诊断，不改变几何积分。

有可用轨迹或参考时刻时自动写出 ``earthmap.png``。各行时间条覆盖参考时刻前后
各 1000 秒，红色代表区内，灰色代表区外，缺样留白。读取当前文件，跨日不外推。
``ground_tracks.npz`` 按仪器保存时间偏移（秒）、东经和纬度（度）、SAA（1、0、NaN）。
``gw.earthmap()`` 从报告离线重画。EP 实线表示地面轨迹。可用
``gw.earthmap(edge="edge.csv")`` 仅在当前图上加点线，不更改归档。文件无表头，
每行两列为东经、纬度（度），按行连接，不闭合。需要保存参考线时，
在 ``GW(..., edge="edge.csv")`` 或命令行 ``plot --edge edge.csv`` 中指定。
文件内容发生变化时建立新版本。随运行保存的折线顶点可在 ``gw.saa["WXT"]["edge"]`` 查看。
没有输入时省略点线，缺少同时刻 MKF 时状态仍是 ``None``。
参考线不用于判断过区、筛选曝光或积分。含芯片几何的报告读回需安装 EP 包。
本地输出可能含指向、观测编号、输入路径和自备参考线等，请按数据权限保管。

有姿态时，``plot`` 在天图上标出地球遮挡侧，并额外保存 ``gbm_earth.png``。
天图显示相对卫星的地球方向，地理图显示轨迹、参考时刻对应的 SAA 边界和实际 POSHIST 状态样本。
``predicted_30_orbit`` 的横轴零点是历史参考时刻。``observed`` 的横轴零点是目标时刻。
时间条留白代表缺少样本。着色依据状态标志，不能用卫星投影点是否位于边界内来替代。
在 ``astro-gdt-fermi 2.2.2`` 中，``good`` 直接取 ``saa`` 的逻辑反值。
两者只提供一项检查。做瞬时搜索前还要核实 TTE 到达情况、有效时间区间和背景。
若记录了 ``next_saa_transition``，其两个秒数是状态翻转前后相邻样本相对横轴零点的偏移。
本地缺少 Natural Earth 海岸线时，仍可离线显示经纬网、SAA 和星下点轨迹。
参考 `GDT 的历次 SAA 边界 <https://astro-gdt.readthedocs.io/projects/astro-gdt-fermi/en/latest/missions/fermi/gbm/saa.html>`_
和 `POSHIST 状态实现 <https://astro-gdt.readthedocs.io/projects/astro-gdt-fermi/en/latest/_modules/gdt/missions/fermi/gbm/poshist.html>`_。

用 `S251112cm INITIAL <https://gracedb.ligo.org/api/v2/superevents/S251112cm/files/S251112cm-initial.json,0>`_
内嵌天图和 T₀（2025-11-12 15:18:45.362 UTC）复核当日 POSHIST，未遮挡概率为
68.53%（自适应 MOC 积分），GDT 像元中心法为 68.56%。后者取一位小数与
`Fermi GCN 42655 <https://gcn.nasa.gov/circulars/42655>`_ 一致。
两种计算在地球边缘有不同的像元离散误差。实测约 107 秒后进入 SAA，不能从 T₀ 的覆盖率推断后续搜索时间窗。

.. code-block:: python

   import astropy.units as u
   from jinwu.fermi.gbm import plot_gbm_earth

   if gbm is not None and gbm.status in {"observed", "predicted_30_orbit"}:
       fig, ax = plot_gbm_earth(gbm, window=[-1000, 1000]*u.s)
       fig.savefig("gbm_earth.png", dpi=250)

同一套地理图也供单源 ``GBMObservation.earthmap()`` 使用。对有定位天图的 GW 候选，
直接传 GBM 覆盖结果即可，无需假设单个源位置或启动响应生成。



单事件验收回放
----------------

在已安装本工作树各包和 pytest 的环境，从仓库根目录运行。请为每次验收指定独立目录。

.. code-block:: bash

   export JINWU_GW_REPLAY="$PWD/artifacts/gw-replay"
   python -m pytest -q -p no:cacheprovider test/test_gw_real_data.py

联网检查下载 `S251014cn <https://gracedb.ligo.org/superevents/S251014cn/view/>`_
四份公告，核对 UPDATE 的 ``Bilby.multiorder.fits,0`` 与事件、公告和 FITS 三个入口，
将逐版结果与 LIGO 插值面积写入 ``notice-comparison.json``。隔离缓存先只放 10 月 12、13 日
POSHIST，再加入 14 日实测，``orbit-*/prediction-comparison.json`` 保存地心、探测器、
SAA 和概率差异。``simulated/`` 使用明确标记的模拟视场，仅验证非零交叉与视场去重。
``ep/`` 使用 ESA 的 11900008267、06800000123 观测核对 S240924aq 和 S240925n，
``control/`` 用 S251112cm 检验独立事件。所有下载在验收目录内，真实缓存不随发行包安装。

已备齐公开输入后，使用同一目录并加 ``-m 'not network'`` 可复查离线部分。
这些检查只验证相应样本的几何和数值，不能证明电磁对应关系。

暂现源反查与公告追踪
----------------------

安装可选依赖用 ``pip install 'jinwu-gw[followup]'``。从源码工作树安装时，同时指定本地
``packages/jinwu``、``packages/jinwu-fermi``、``packages/jinwu-coordination``
和 ``'packages/jinwu-gw[followup]'``。以下新入口使用独立输出目录，绘图只写 PNG。

批量查询使用
`LVK GWTC-5.0 Candidate Data Release <https://zenodo.org/records/20348004>`_
的 SearchSummaryTable.hdf5。只查时间符合无需下载大归档。解压 Archived_SearchResults 后，
把 ``search_results/`` 的父目录传给 ``--maps``。CSV 用 ``name`` 或第一列标识源，
``ra,dec`` 为 ICRS 度，``T0_GCN`` 为 UTC。可用 ``--time-column T0`` 切换零点。

.. code-block:: console

   jinwu-gw match targets.csv --catalog SearchSummaryTable.hdf5 --window -1000 300 --maps archive --output pairs
   jinwu-gw history S251112cm --output revisions

``matches.ecsv`` 保留候选管线、FAR（Hz）、原始分类字段、时间差和天图状态。
闭区间时间差定义为 GW 减电磁触发时间，单位秒。无匹配的源列入元数据 ``unmatched``。
以上时窗仅为示例。候选表包括低显著性事件，各版本公告与正式目录的选择条件不同。
``history`` 保存各版 JSON 摘要、天图、最新 Markdown 摘要和变化图。撤回记录没有天图。带版本号的原始 JSON 按 SHA-256 缓存，历史拉取中断后可在未生成报告的原目录续取。

.. code-block:: python

   import astropy.units as u
   from astropy.coordinates import SkyCoord
   from jinwu.gw import (read_gwtc, search_counterparts, match_catalog, match_target,
                         event_history, plot_changes, event_summary, match_positions, plot_matches)

   catalog = read_gwtc("SearchSummaryTable.hdf5")
   pairs = match_catalog("targets.csv", catalog=catalog, window=(-1000*u.s, "T100"))
   # T100 为逐源 UTC 结束时刻。固定偏移量改用 [-1000, 300]*u.s。
   # 示意源，请替换为实际目标。
   target = dict(name="Example", trigger_time_utc="2025-01-11T01:20:00",
                 ra_deg=97.0, dec_deg=57.0)
   hits = match_target(target, catalog=catalog, window=[-1000, 300]*u.s, maps="archive")
   plot_matches(hits, "candidate_maps")
   pos = SkyCoord(357.199, -28.4442, unit="deg")
   history = event_history("S251112cm", cache="notices", position=pos)
   event = history[-1]
   print(event_summary(event))
   plot_changes(history).savefig("changes.png")

``match_target`` 接受 EPTA 的 target 字典。单源 ``search_counterparts(time=..., ra=...,
dec=..., window=...)`` 默认查公开 GraceDB，追加 ``cache="notices"`` 才解析公告天图。
``catalog="gwosc"`` 查正式 GWTC 汇总表，``maps={事件版本名: 本地路径}`` 可手动配图。
``match_positions(event.skymap_source, coords)`` 支持整批 SkyCoord。
``searched_prob`` 是按概率密度排序直到目标像元的累积概率，越小越靠近高密度区。
它不代表物理关联概率。点位近似忽略电磁定位误差，粗定位需积分完整误差模型。
三维图可传光度距离，或单源查询显式给出 ``redshift`` 和 ``cosmology``。不把未知红移当作零。

有效时段、曝光和联合搜索
--------------------------

.. code-block:: python

   from jinwu.gw import (GWObservation, load_skymap, write_followup,
                         search_gbm, circular_draft)
   from jinwu.coordination import ExposureField, plot_coverage_timeline

   if event.status != "active" or not event.skymap_source:
       raise ValueError("请检查公告状态和定位文件")
   obs = GWObservation(event.event_time)
   print(obs.antenna(pos))
   field = ExposureField.from_fits("WXT", "wxt.exp", "wxtpo_cl.evt", threshold=30*u.s)
   windows = obs.check()
   fig, ax = plot_coverage_timeline({**windows, "WXT": field.intervals}, t0=event.event_time)
   sky = load_skymap(event.skymap_source)
   report = write_followup(sky, [field], time=event.event_time, output="pointings")
   print(circular_draft(event, report))

   result = search_gbm(event, root="gbm", template_root="templates/GBM",
                       output_root="gbm_search", interval=[-30, 30]*u.s)
   print(result.science_status)

GWOSC 用于已公开应变的事后分析，首轮接警无需等待这些数据。默认查公开 DATA 区间。按数据发布的可用标志传 ``flags=`` 查询质量或注入区间。
无公开段不能推断停机。天线因子依赖方向和偏振角，``obs.asd("H1", [-16,16]*u.s)``
计算公开连续应变的 Welch 振幅谱密度。也可传入本地 GWOSC HDF5 文件的 ``path=``。两者都不能独自给出排除距离。

每个固定指向传入同一观测和探测器的秒单位 WCS 曝光图（WXT .exp/.expcorr 或 FXT .expo）
和对应清洗事件文件。不同曝光产品的校正定义须分别核实。阈值逐图生效，不跨指向相加。
缺省按 11 阶 HEALPix 中心取样，边界和小面积视场应增加阶数复查。
``coverage_history`` 按完成时刻合并视场，输出表和并集 MOC，概率以完整天图归一化。
``remaining90.fits`` 是 90% 可信区减去已覆盖区域。``simultaneous_coverage``
仅在假设曝光掩膜在整个有效时段固定时使用，按半开 GTI 筛选，可传同一时刻的
实测几何结果 ``snapshots=[gbm]``。30 轨回推不能传入实测交集。只返回活跃仪器的并、交集。无活跃仪器返回空字典。
转动观测需要分时姿态。英文草稿仅供人工复核。

GBM 配置、官方响应、离源校准和质量标记见 :doc:`gbm_subthreshold`。
``skymap=False`` 可关闭外部先验。不得把先验加权候选再次按同一天图作为独立证据加权。

星系、上限与群体统计
----------------------

.. code-block:: python

   from jinwu.gw import rank_galaxies, luminosity_bounds, injection_study
   from jinwu.coordination import plan_followup, limit_map, detection_probability
   from jinwu.statistics import coincidence_ratio, time_slide_test, fraction_upper_limit


* ``rank_galaxies(path, coords, distance_error=...)`` 对用户提供的带光度距离的星系坐标，
  以欧氏体积后验密度和可选权重排序。距离误差按正距离截断高斯积分。
  ``plan_followup(ranked, radius=0.5*u.deg, n_pointings=30)`` 贪心选取未覆盖目录权重最大的
  圆形视场。权重以输入目录为条件，未修正星表完备性、实际视场形状和可调度性。
* ``limit_map(sky, observations, model=..., instrument_config=..., interval=..., energy_band=...)``
  将原生 UNIQ 对应的逐方向观测传给 :doc:`upperlimits`，时段为仪器秒，能段为观测者系 keV。
  只对提供的像元计算，必须逐方向准备背景、响应及曝光。``luminosity_bounds(path, limits)``
  按条件距离分位数换算各向同性光度上界，未做静止系固定能段修正。距离分位数不改变原上限的统计定义。
* ``injection_study(path, recover, trials=10000, seed=7)`` 按三维天图抽样。回调
  ``recover(coords, rng)`` 执行给定辐射模型的注入和搜索，返回逐样本布尔数组。
  默认拒绝概率非零但距离缺失的天图，显式选择 ``condition_on_distance=True``
  时记录排除质量。``detection_probability(sky, recovered)`` 对已有逐像元恢复序列积分，
  省略像元必须已知效率为零。
* ``coincidence_ratio`` 给出点源近似下的空间密度比乘延迟密度比。默认各向同性天区先验，
  三维时须提供同单位体积先验。``time_slide_test(search, offsets)`` 要求每次平移完整重跑
  全样本、所有模板和时间窗，比较最大统计量并包含原始试验。独立性、有效曝光匹配和背景代表性须另外验证。
  ``fraction_upper_limit(efficiencies)`` 仅适用于独立、零探测、无误报、效率已知的样本，
  使用比例均匀先验，默认返回 90% 后验分位数。

参考 `Singer et al. 2016 <https://arxiv.org/abs/1603.07333>`_、
`Ashton et al. 2018 <https://arxiv.org/abs/1712.05392>`_ 和
`Chopra et al. 2026 <https://arxiv.org/abs/2607.16420>`_。
