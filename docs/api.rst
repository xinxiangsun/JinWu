API 参考
============

API 按定义模块生成。仪器包共享 ``jinwu`` 命名空间，历史入口见 :doc:`compatibility`。

.. toctree::
   :maxdepth: 2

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
   * - prepare_spectra、fit_spectral、fit_prepared
     - :mod:`jinwu.spectral.spectrum_prep`、:mod:`jinwu.spectral.fit`、:mod:`jinwu.integrations.xspec.fit`
   * - BXA 先验和结果
     - :mod:`jinwu.spectral.bxa_fit`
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
