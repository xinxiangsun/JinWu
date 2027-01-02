API 参考
========

.. py:module:: jinwu

.. _daily-api:

日常调用速查
------------

先执行 ``import jinwu as jw``。点击调用查看详细说明。
下方的变量代表你的输入，``**options`` 代表要按方法提供的关键字参数。
在 Notebook 中用 ``help(jw.fit_lc)`` 查看用法。可运行示例见 :doc:`quickstart`。

.. contents:: 按任务跳转
   :local:
   :depth: 1

.. _api-lightcurve:

测脉宽、拟合光变
~~~~~~~~~~~~~~~~

:obj:`jw.pulse(time, rate) <jinwu.workflows.lightcurve.pulse>`
   从已扣背景的单脉冲测量 ``peak_time`` 和 ``fwhm``。时间以秒为单位。
   若半高交点缺失，查看 ``status``。 :ref:`脉宽示例 <quick-pulse>`

:obj:`jw.fit_lc(time, rate, error=dy, model="gaussian") <jinwu.workflows.lightcurve.fit_lc>`
   对采样点拟合。也可以写 ``fit = jw.fit_lc(curve, model="gaussian")``。
   ``fit.summary()`` 看参数，``fit.plot()`` 画光变与残差。 :ref:`拟合示例 <quick-fit>`

:obj:`jw.net_lc(src, bkg, alpha=scale) <jinwu.workflows.lightcurve.build_net_lightcurve>`
   读入对齐的两个光变文件，按计数率比例扣背景。结果的 ``net_rate`` 和 ``net_error``
   均为 count/s，可将整个结果传给 ``jw.fit_lc``。 :ref:`文件示例 <quick-files>`

:obj:`jw.fit_binned_lc(bins, model=model, gtis=gtis) <jinwu.timing.temporal_fit.fit_binned_lightcurve>`
   模型按有效曝光积分。每行依次为起止秒数、观测值、下误差幅度、上误差幅度和曝光秒数。
   查看 ``summary``、``predictions``。 :doc:`usage/afterglow`

.. _api-reading:

读取本地产品和时间
~~~~~~~~~~~~~~~~~~

:obj:`jw.readfits(path) <jinwu.io.readfits>`
   **通用读取入口。** 按文件名和 FITS 结构识别产品，通过 ``data.kind`` 确认类型。
   也可显式指定 ``kind="evt"`` 等类型。 :ref:`七种产品和返回对象 <readfits-guide>`

:obj:`jw.read_lc("source.lc") <jinwu.io.read_lc>`
   查看 ``timezero``、``time``、``value`` 和 ``error``。先确认输入列是计数还是计数率。

:obj:`jw.read_evt("source.evt") <jinwu.io.read_evt>`
   读取事件表及观测信息。保留筛选条件和有效时间区间，供分箱和时标测量使用。

:obj:`jw.read_pha("source.pha") <jinwu.io.read_pha>`
   读取计数谱或计数率谱。检查 ``channels``、``exposure`` 以及用于区域缩放的元数据。

:obj:`jw.read_rmf("source.rmf", read_matrix=False) <jinwu.io.read_rmf>`
   只查看 EBOUNDS 中的通道编号和能量边界。需要矩阵时，省略 ``read_matrix=False``。

:obj:`jw.read_arf("source.arf") <jinwu.io.read_arf>`
   读取随入射光子能量变化的有效面积。和 RMF 配对前核对入射能量网格。

:obj:`jw.read_rsp("source.rsp") <jinwu.io.read_rsp>`
   读取已含有效面积的单份响应。多时段 RSP2 见 :doc:`usage/ogip`。

:doc:`jw.Time(met, format="ep") <usage/time_gti>`
   EP 任务秒转时间对象，用 ``.utc.isot`` 查看 UTC。相对触发时刻的秒数须先确认时间原点。

.. _api-timing:

时标、显著性和谱演化
~~~~~~~~~~~~~~~~~~~~

:obj:`jw.txx(src_evt, background=bkg_evt, alpha=scale) <jinwu.timing.timescale.txx>`
   使用时间参考和连续有效区间一致的源、背景事件。先看 ``t90``、``t90_error_status``
   和选窗诊断。 :doc:`usage/duration`

:obj:`jw.snr(n_on, n_off, method="pp", alpha=scale) <jinwu.statistics.significance.snr>`
   独立 Poisson 源区总数与背景区计数。背景已知用 ``"known"``，背景带高斯误差用 ``"pg"``。
   :doc:`usage/significance`

:obj:`jw.lags(counts, time_edges=edges, **options) <jinwu.timing.lags.spectral_lags>`
   多能段原始计数需要共同的时间边界、能段、曝光、背景和最大时滞。
   核对参考能段和延迟正负号。 :doc:`usage/spectral_lags`

:obj:`jw.check_background(edges, counts, **options) <jinwu.timing.background.background_stability>`
   固定源区间，改变背景窗、阶数或区域，比较背景和净计数。各箱要有有效曝光。

:obj:`jw.spectral_trend(time, epeak, intensity) <jinwu.timing.morphology.classify_spectral_evolution>`
   同一批时间箱给出谱峰和能量通量。看 ``label`` 和秩相关系数，
   区分单次测量与成对抽样的分类结果。 :doc:`usage/transient_diagnostics`

.. _api-spectrum:

能谱准备、扫描与拟合
~~~~~~~~~~~~~~~~~~~~

:obj:`jw.spectrum(pha, band=(0.5, 4), outdir="prep") <jinwu.spectral.spectrum_prep.spectrum>`
   按观测者系能段（keV）准备一份本地 PHA。核对 ``ready``、``diagnostics``
   和响应路径，再把这份 ``spec`` 用于下面的计算。 :ref:`准备示例 <quick-spectrum>`

:obj:`jw.scan(spec, alpha=-1, beta=-2.3, epeak=grid) <jinwu.spectral.profiles.scan>`
   标量固定，递增数组扫描。查看 ``best_fit``、``boundary`` 和 ``limits(...)``。
   可传多份同一时段的独立计数谱。 :doc:`usage/spectral_profiles`

:obj:`jw.ProfileScan.read("scan.ecsv") <jinwu.spectral.profiles.ProfileScan.read>`
   用 ``scan.write("scan.ecsv")`` 保存后，从表中恢复统计量网格，重新取切片或绘图。

:obj:`jw.fit_spectrum(spec, model=model, method="mle", outdir="fit") <jinwu.spectral.fit.fit_spectral>`
   在 PyXspec 环境中拟合。``"mle"`` 和 ``"chain"`` 返回字典，``"bxa"`` 返回
   ``BXAFitResult``。 :doc:`usage/spectral` · :doc:`usage/bxa_fitting`

:obj:`jw.instrument("WXT") <jinwu.instruments.config.instrument>`
   取得仪器配置，检查默认能段和上限统计策略。配置本身不会处理观测数据。

:obj:`jw.upper_limit(observations, **options) <jinwu.spectral.upperlimit.estimate_upper_limit>`
   指定模型 ``model``、仪器配置 ``instrument_config`` 和时间窗 ``interval``。
   区分观测上限与模拟探测灵敏度。
   :doc:`usage/upperlimits`

.. _api-energetics:

GRB 能量、光度和静止系
~~~~~~~~~~~~~~~~~~~~~~~

:obj:`jw.energetics(redshift=z, observer_band=band, **measurements) <jinwu.physics.energetics.energetics>`
   给定能量注量、平均通量或峰值通量及对应谱形。``samples`` 保留每行计算结果，
   ``summary()`` 汇总后验分位数。 :ref:`单值示例 <quick-energy>` · :doc:`usage/energetics`

:obj:`jw.rest_epeak(epeak, redshift=z) <jinwu.physics.energetics.restframe_epeak>`
   将观测者系谱峰（keV）换算到静止系，返回带单位的能量。

:obj:`jw.rest_duration(duration, redshift=z) <jinwu.physics.energetics.restframe_duration>`
   将观测时长（s）换算为静止系时长，测量能段保持原样。

:obj:`jw.kcorr(z, observer_band, rest_band, **shape) <jinwu.physics.energetics.k_correction>`
   给定观测能段、目标静止系能段和谱形求能量修正系数。能段裸数单位为 keV。

:obj:`jw.eiso(fluence, z, k=k) <jinwu.physics.energetics.eiso>`
   从能量注量（erg/cm²）计算各向同性等效能量（erg）。省略 ``k`` 时按 1 计算。

:obj:`jw.liso(peak_flux, z, k=k) <jinwu.physics.energetics.liso>`
   从峰值能量通量（erg/cm²/s）计算峰值光度（erg/s）。修正系数须对应峰值谱。

:obj:`jw.rest_lc(time, flux, z, observer_band, rest_band, **shape) <jinwu.physics.energetics.restframe_lightcurve>`
   用固定或逐箱谱形将观测光变换到指定静止系能段，返回带单位的表。

:obj:`jw.fluence_ratio(xray, gamma_ray) <jinwu.physics.energetics.fluence_ratio>`
   求同一时段的 X 射线与伽马射线能量注量比，也可给两个能段和同一谱形。

:obj:`jw.photon_to_fnu(energy, photon_flux_density) <jinwu.physics.energetics.photon_to_fnu>`
   把某能量处的微分光子通量密度换成 μJy。输入必须对应一个能量点。

.. _api-optical:

光学、暗暴和余辉
~~~~~~~~~~~~~~~~

:obj:`jw.Bandpass(wavelength, throughput) <jinwu.physics.optical.Bandpass>`
   用带单位的波长和透过率构造滤镜。见 :doc:`usage/optical`。

:obj:`jw.extinction(band, mw_ebv=ebv) <jinwu.physics.optical.band_extinction>`
   计算消光量（mag）。另加宿主消光时传 ``host_av`` 和 ``redshift``。

:obj:`jw.deredden(value, extinction) <jinwu.physics.optical.deredden>`
   修正带单位的星等、流量密度或上限。流量密度误差也要乘同样的因子。

:obj:`jw.beta_ox(optical_fnu, xray_fnu, optical=band) <jinwu.physics.optical.beta_ox>`
   比较同一时刻的消光修正光学流量密度和去吸收 X 射线流量密度。
   光学上限用 ``optical_upper=True`` 标出。

:obj:`jw.lyman_break(bands, fnu, error, redshift) <jinwu.physics.optical.lyman_break_scan>`
   输入多波段数据、误差和红移网格。``upper_limit`` 标记未探测，
   返回表的 ``meta`` 记录候选状态和边界。

:obj:`jw.afterglow_peak(bins) <jinwu.physics.afterglow.afterglow_peak>`
   输入六列分箱光变或已有的分箱拟合结果。查看 ``status``、``time`` 和 ``error``。
   :doc:`usage/afterglow`

:obj:`jw.gamma0(peak_time, kinetic_energy, z, density=n) <jinwu.physics.afterglow.initial_lorentz_factor>`
   在薄壳减速假设下由峰时和各向同性等效动能估计初始洛伦兹因子。风环境改传 ``wind_a``。

:obj:`jw.closure(alpha, beta, alpha_error=da, beta_error=db) <jinwu.physics.afterglow.closure_relations>`
   输入衰减指数、谱指数和误差，比较不同介质及冷却区间的闭合关系。

.. _api-samples:

经验关系和多事件叠加
~~~~~~~~~~~~~~~~~~~~

:doc:`jw.relations["amati"] <usage/relations>`
   取得物理量与坐标约定。用 ``list(jw.relations)`` 列出预设。 :doc:`usage/relations`

:obj:`jw.FluxLikelihood(flux, loglike) <jinwu.statistics.stacking.FluxLikelihood>`
   保存同一能段和时间窗的通量网格与对数似然。带符号的高斯测量也可用 ``.gaussian(...)``。

:obj:`jw.FluxRatioEvent(name, gamma, x_flux) <jinwu.statistics.stacking.FluxRatioEvent>`
   将一次事件的伽马射线通量似然和对应的 X 射线通量测量或样本配对。

:obj:`jw.stack_ratio(events, ratio) <jinwu.statistics.stacking.stack_flux_ratio>`
   联合扫描通量比，查看 ``best_fit``、``delta_stat`` 和 ``upper_bound(...)``。
   :doc:`usage/stacking`

.. _api-output:

表格、图片和结果比较
~~~~~~~~~~~~~~~~~~~~

:obj:`jw.table(fit, units=units) <jinwu.reporting.tables.parameter_table>`
   光变拟合、XSPEC 拟合字典或显式测量转参数表。``kind`` 标明点估计或界限，
   ``status`` 记录固定、关联或误差状态。 :ref:`导表示例 <quick-export>`

:obj:`jw.export_table(table, "results/parameters") <jinwu.reporting.tables.export_parameter_table>`
   返回 AASTeX、ECSV 和 MRT 路径。传 ``formats="ecsv"`` 可只写 ECSV。

:obj:`jw.save_figure(ax.figure, "results/pulse") <jinwu.plotting.plotstyle.save_figure>`
   默认保存 PNG，返回 ``{"png": 路径}``。同名图片会覆盖。 :doc:`usage/visualization`

:obj:`jw.compare_runs(before, after) <jinwu.workflows.comparison.compare_runs>`
   只读两份流程清单，比较参数、响应、产物和结果。见 :doc:`usage/results`。

仪器包与原有导入
----------------

安装相应插件后，用 :func:`jw.ep.observe <jinwu.ep.observation.observe>`
处理单仪器观测，或从 ``jw.fermi.gbm``、``jw.gecam``、``jw.coordination``、
``jw.gw`` 进入对应功能。见 :doc:`pipelines` 和 :doc:`installation`。
``jw.scan`` 用于谱形扫描，按仪器发现产品使用 ``jinwu.instruments.scan``。

.. toctree::
   :maxdepth: 1

   api/modules
   compatibility

常用对象在哪里
--------------

.. list-table::
   :header-rows: 1

   * - 对象/方法
     - 定义模块
   * - readfits、read_pha、read_lc、read_evt
     - :mod:`jinwu.io`
   * - Time、TimeDelta
     - :mod:`jinwu.time`
   * - LightcurveData、PhaData、EventData
     - :mod:`jinwu.ogip.lightcurve`、:mod:`jinwu.ogip.spectrum`、:mod:`jinwu.ogip.events`
   * - netdata、数据集合
     - :mod:`jinwu.ogip.datasets`
   * - txx、txx_iterbkg
     - :mod:`jinwu.timing.timescale`
   * - spectral_lags、SpectralLagResult
     - :mod:`jinwu.timing.lags`，见 :doc:`usage/spectral_lags`
   * - infer_spectral_lags、LagInference
     - :mod:`jinwu.timing.lag_inference`，见 :doc:`usage/spectral_lags`
   * - mccf、MCCFResult
     - :mod:`jinwu.timing.lag_mccf`，见 :doc:`usage/spectral_lags`
   * - calibrate_lags、LagCalibration
     - :mod:`jinwu.timing.lag_calibration`，见 :doc:`usage/spectral_lags`
   * - plot_lag_stability、plot_lag_energy
     - :mod:`jinwu.plotting.lags`
   * - snr
     - :mod:`jinwu.statistics.significance`
   * - LightcurveFitter、fit_binned_lightcurve
     - :mod:`jinwu.timing.fit`、:mod:`jinwu.timing.temporal_fit`
   * - pulse_shape、classify_spectral_evolution、background_stability
     - :mod:`jinwu.timing.morphology`、:mod:`jinwu.timing.background`，见 :doc:`usage/transient_diagnostics`
   * - Bandpass、band_extinction、deredden、beta_ox、lyman_break_scan
     - :mod:`jinwu.physics.optical`，见 :doc:`usage/optical`
   * - afterglow_peak、smooth_peak_time、initial_lorentz_factor、closure_relations
     - :mod:`jinwu.physics.afterglow`，见 :doc:`usage/afterglow`
   * - compare_runs、parameter_table、export_parameter_table
     - :mod:`jinwu.workflows.comparison`、:mod:`jinwu.reporting.tables`，见 :doc:`usage/results`
   * - prepare_spectra、fit_spectral、fit_prepared
     - :mod:`jinwu.spectral.spectrum_prep`、:mod:`jinwu.spectral.fit`、:mod:`jinwu.integrations.xspec.fit`
   * - PreparedSpectrum、UpperLimitObservation、ScanSpectrum
     - :mod:`jinwu.spectral.prepared`、:mod:`jinwu.spectral.scan_inputs`
   * - prepare_response、XspecAbsorption
     - :mod:`jinwu.spectral.folding`、:mod:`jinwu.integrations.xspec.absorption`
   * - profile_scan、ProfileScan、profile_intervals
     - :mod:`jinwu.spectral.profiles`、:mod:`jinwu.statistics.profiles`，见 :doc:`usage/spectral_profiles`
   * - BXA 先验和结果
     - :mod:`jinwu.spectral.bxa_fit`
   * - energetics、k_correction、eiso、liso、restframe_lightcurve
     - :mod:`jinwu.physics.energetics`，见 :doc:`usage/energetics`
   * - source_flux_likelihood、FluxLikelihood、FluxRatioEvent、stack_flux_ratio
     - :mod:`jinwu.spectral.likelihood`、:mod:`jinwu.statistics.stacking`，见 :doc:`usage/stacking`
   * - GRB_RELATIONS、LinearRelation、RelationSource、partial_correlation、efron_petrosian
     - :mod:`jinwu.physics.relations`、:mod:`jinwu.statistics.relations`、:mod:`jinwu.statistics.correlation`，见 :doc:`usage/relations`
   * - 仪器预设、拟合配置
     - :mod:`jinwu.instruments.config`、:mod:`jinwu.settings`
   * - 计数与 Gaussian 净计数率上限、响应折叠上限
     - :mod:`jinwu.statistics.upperlimit`、:mod:`jinwu.spectral.upperlimit`
   * - 天区、观测覆盖和定位图
     - :mod:`jinwu.localization.regions`、:mod:`jinwu.localization.skymap`、:mod:`jinwu.coordination.sky`、:mod:`jinwu.coordination.coverage`
   * - EP 姿态、地球遮挡和 WXT 逐片指向
     - :mod:`jinwu.ep.attitude`、:mod:`jinwu.ep.wxt.archive`、:mod:`jinwu.ep.wxt.fov`
   * - GraceDB、单事件归档与 GBM 几何
     - :mod:`jinwu.gw.gracedb`、:mod:`jinwu.gw.pipeline`、:mod:`jinwu.fermi.gbm.poshist`、:mod:`jinwu.fermi.gbm.coverage`
   * - GW 接警与条件约束
     - :mod:`jinwu.gw.events`、:mod:`jinwu.gw.report`、:mod:`jinwu.gw.constraints`、:mod:`jinwu.statistics.coincidence`
   * - 流程、绘图、产物
     - :mod:`jinwu.workflows.pipeline`、:mod:`jinwu.plotting.plot`、:mod:`jinwu.workflows.products`
   * - NetLightcurve、build_net_lightcurve、FluxPoint、build_quicklook_flux_curve
     - :mod:`jinwu.workflows.lightcurve`、:mod:`jinwu.workflows.flux`
   * - 论文排版、图例与参数输出
     - :mod:`jinwu.plotting.plotstyle`、:mod:`jinwu.plotting.plotpanel`、:mod:`jinwu.reporting`
   * - TApipeline 简报与 XSPEC 结果报告
     - :mod:`jinwu.reporting.ta`、:mod:`jinwu.reporting.spectral`、:mod:`jinwu.reporting.xspec`
   * - run_sky、run_lightcurves
     - :mod:`jinwu.ep.epta.sky`、:mod:`jinwu.ep.epta.history`，见 :ref:`epta-counterparts`
   * - query_simbad、rank_counterparts、巡天测光
     - :mod:`jinwu.localization.catalogs`、:mod:`jinwu.localization.counterparts`、:mod:`jinwu.localization.lightcurves`
   * - absorption_budget
     - :mod:`jinwu.physics.absorption`
