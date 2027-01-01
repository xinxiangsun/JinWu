API 参考
============

API 按定义模块生成。仪器包共享 ``jinwu`` 命名空间，历史入口见 :doc:`compatibility`。

.. toctree::
   :maxdepth: 2

   api/modules
   compatibility

.. _daily-api:

日常调用速查
------------

.. py:module:: jinwu

先执行 ``import jinwu as jw``。表内省略 ``jw.`` 前缀，例如输入
``jw.pulse(time, rate)`` 测量脉冲，``help(jw.pulse)`` 查看参数。
从 :doc:`quickstart` 可以直接运行示例。各函数按需加载，``jinwu.api`` 和原模块路径仍可用。
仪器入口沿用子包名，例如安装 EP 插件后使用 ``jw.ep.observe``。

.. list-table::
   :header-rows: 1
   :widths: 28 50 22

   * - 想做什么
     - 常用名称
     - 说明
   * - 读事件、光变和谱
     - ``read_evt``、``read_lc``、``read_pha``、``read_rmf``、``read_arf``、``read_rsp``
     - :doc:`usage/ogip`
   * - 时间与时标
     - ``Time``、``txx``、``lags``
     - :doc:`usage/time_gti`、:doc:`usage/duration`、:doc:`usage/spectral_lags`
   * - 光变背景扣除、拟合
     - ``net_lc`` 读对齐文件，``fit_lc`` 拟合样本点，``fit_binned_lc`` 按活曝光积分
     - :doc:`usage/lightcurve`
   * - 量脉冲、判断谱演化、比较背景
     - ``pulse``、``spectral_trend``、``check_background``
     - :doc:`usage/transient_diagnostics`
   * - 准备 PHA 和拟合
     - ``spectrum``、``fit_spectrum``
     - :doc:`usage/spectral`
   * - 扫描谱形和读取结果
     - ``scan``、``ProfileScan.read``
     - :doc:`usage/spectral_profiles`
   * - 计数显著性、观测上限
     - ``snr``、``instrument``、``upper_limit``
     - :doc:`usage/significance`、:doc:`usage/upperlimits`
   * - 计算 GRB 能量和光度
     - ``energetics``、``kcorr``、``eiso``、``liso``、``fluence_ratio``
     - :doc:`usage/energetics`
   * - 转换静止系与通量密度
     - ``rest_epeak``、``rest_duration``、``rest_lc``、``photon_to_fnu``
     - :doc:`usage/energetics`
   * - 消光、暗暴和高红移候选
     - ``Bandpass``、``extinction``、``deredden``、``beta_ox``、``lyman_break``
     - :doc:`usage/optical`
   * - 余辉起始与闭合关系
     - ``afterglow_peak``、``gamma0``、``closure``
     - :doc:`usage/afterglow`
   * - 样本回归和多事件叠加
     - ``relations["amati"]``、``FluxLikelihood``、``FluxRatioEvent``、``stack_ratio``
     - :doc:`usage/relations`、:doc:`usage/stacking`
   * - 比较结果、导出表格与图片
     - ``compare_runs``、``table``、``export_table``、``save_figure``
     - :doc:`usage/results`、:doc:`usage/visualization`

``jw.scan`` 是能谱参数扫描。按仪器发现文件仍用 ``jinwu.instruments.scan``。
仪器处理从 :doc:`pipelines` 进入。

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
