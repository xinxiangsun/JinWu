多事件联合似然与弱信号叠加
==========================

若要约束多个独立事件共有的能量通量，使用 ``FluxLikelihood.combine``。
若各事件的亮度差异很大，且有独立的 X 射线测量，可以用 ``stack_flux_ratio``
估计共同的 :math:`R=F_\gamma/F_X`。两个入口都需要每个事件的完整似然曲线。
仅有一个上限值不足以推回该曲线。

从带误差的净通量开始
--------------------

以下为模拟示例。观测者系 X 射线采用 0.5–4 keV，伽马射线采用 15–150 keV，
同一事件内的两个通量代表同一时间窗。裸数单位为 :math:`\mathrm{erg\,cm^{-2}\,s^{-1}}`。
``gaussian`` 需要实际测量值和标准差，保留负的净通量估计。网格上的模型通量非负。

.. code-block:: python

   import numpy as np
   import jinwu as jw

   flux = np.r_[0., np.geomspace(1e-13, 1e-5, 2400)]
   g1 = jw.FluxLikelihood.gaussian(flux, -1.2e-10, 4.0e-10)
   g2 = jw.FluxLikelihood.gaussian(flux,  5.5e-10, 3.0e-10)
   common = jw.FluxLikelihood.combine(g1, g2)
   print(common.upper_bound(delta_stat=9))

   events = [
       jw.FluxRatioEvent("A", g1, 2.e-10, x_sigma_dex=0.12),
       jw.FluxRatioEvent("B", g2, [2.e-10, 3.e-10, 5.e-10], weights=[1, 3, 1]),
   ]
   stack = jw.stack_ratio(
       events, np.linspace(0, 15, 151),
       scatter_dex=[0, 0.15, 0.3], dark_fraction=[0, 0.2],
   )
   print(stack.best_fit, stack.ts, stack.upper_bound(delta_stat=9))
   print(stack.per_event["A"].shape, stack.delta_stat.shape)

``common`` 假定两个事件的真实伽马通量相同。``stack`` 则假定发射成分有共同的
通量比中位数。若同一事件由多个独立探测器观测，先将各响应归一到相同物理通量，
合并该事件的曲线后只建一个 ``FluxRatioEvent``，以共享该事件的 X 射线通量与本征散布。
有共同背景或标定误差时需要先建联合模型，不能把相关观测作为独立项相乘。

本例的 ``stack.upper_bound(9)`` 返回 ``None``。允许 20% 的零辐射成分后，即使
发射成分的通量比很大，两个事件都来自零辐射成分的概率仍有 4%。
此时需要检查大通量端的似然平台，不能把网格终点报告为上限。

模型与结果
----------

以 :math:`s` 表示事件间的本征散布（dex），以 :math:`f` 表示伽马通量严格为零的成分比例。
发射成分取 :math:`F_{\gamma,i}=R F_{X,i}10^{\epsilon_i}`，其中
:math:`\epsilon_i\sim\mathcal{N}(0,s^2)`。对每个事件先积分，再相加对数似然。

.. math::

   \ell(R,s,f)=\sum_i\ln\left[f\,L_i(0)
       +(1-f)\,\mathbb{E}_{F_{X,i},\epsilon_i}
       \left[L_i(R F_{X,i}10^{\epsilon_i})\right]\right].

* 默认 ``scatter_dex=0, dark_fraction=0``。传入固定 X 射线通量时，退化到
  :math:`\sum_i\ln L_i(R F_{X,i})`。同时给定 ``x_sigma_dex`` 表示独立的对数正态测量分布，
  输入通量为中位数。也可以直接给 X 射线后验样本与线性概率权重。积分条件于该测量的原先验，
  要确保其中没有重复使用伽马数据。
* ``stack.loglike`` 和 ``stack.per_event[name]`` 的轴依次为本征散布、零辐射比例和通量比。
  ``stack.events`` 保留输入曲线。按时长、硬度或红移分组时，对各组独立调用同一入口，
  记录成员、曝光、筛选条件和比较次数。零辐射比例与观测的未探测比例有不同含义。
* ``best_fit`` 给出网格最大值。最佳解在零通量时，散布和比例不可辨识。
  ``delta_stat`` 给出对另外两轴取最大值后的 :math:`2(\ell_\mathrm{max}-\ell_R)`。
  ``upper_bound`` 返回最外侧交点，网格未闭合时返回 ``None``。给定的阈值本身不保证覆盖率。
* ``ts`` 对比零辐射与最佳网格点。零点存在参数边界，且搜索散布、比例或子样本会改变零假设分布。
  需要显著性时，按相同背景、曝光、选择条件和完整扫描模拟零假设，可用
  :func:`jinwu.statistics.model_comparison.empirical_tail_probability` 评估尾概率。
  用未探测标签筛选样本会改变其分布，不能直接外推到所有事件。

通量网格从零开始。程序在相邻节点间对似然本身线性插值，并对每段计算对数正态概率和一阶矩。
正散布时上端至少要覆盖最大试算中位数以上六个对数标准差。远端仍须检查似然是否衰减。
合并不同网格时只用共同覆盖区间。加密通量及参数网格、扩大上界，确认峰位和交点稳定。

接入单源谱与历史曲线
--------------------

可将 :doc:`upperlimits` 中的 ``estimate_upper_limit`` 返回对象，或同时含有
``upper_limit.json`` 和 ``likelihood_scan.csv`` 的目录传给 ``FluxLikelihood.from_scan``。
读取器使用 :math:`\ln L=-\Delta\mathrm{stat}/2+\mathrm{const}`。
若旧产品缺少振幅到通量的比例，显式给出 ``flux_per_amplitude``。
原扫描不够宽时需用原始计数与响应重新计算。

.. code-block:: python

   import numpy as np
   import jinwu as jw
   from jinwu.spectral import CountTemplateModel, UpperLimitObservation, source_flux_likelihood

   obs = UpperLimitObservation(
       "WXT", source_counts=np.array([2, 0]), background_counts=np.array([8, 4]),
       alpha=0.1, unit_source_counts=np.array([3.5, 1.5]),
   )
   curve = source_flux_likelihood(
       obs, np.linspace(0, 1e-9, 301),
       model=CountTemplateModel("fixed_PL", flux_per_amplitude=1e-10),
       interval=(0, 100), instrument_config=jw.instrument("WXT"),
       background_prior=(0.5, 1e-6),
   )

用 ``curve.write("event.ecsv")`` 保存逐点通量、自然对数似然、单位、背景处理方式和
``metadata``，用 ``FluxLikelihood.read("event.ecsv")`` 恢复。默认不覆盖已有文件。
每个事件的 X 射线样本、权重及其单源先验需另存，便于重新分组或改变散布模型。

这里的 ``unit_source_counts`` 已包含单位振幅下的响应、曝光及选道。实际工作可传入响应预测器。
ON/OFF 使用原始计数。示例对每道 OFF 背景均值使用 Gamma 先验（形状、率），
按 :class:`jinwu.statistics.model_comparison.PreparedOnOffMarginalLikelihood` 边缘化。
改变分组也会改变这种逐道先验，需要核查其影响。不传 ``background_prior`` 时，
未知背景按仪器配置取剖面。对背景剖面再积分只是一种近似，需显式启用 ``allow_profile=True``。
已扣背景的有符号高斯净率及其协方差使用 ``FluxLikelihood.from_net_rate``，
配合 ``GaussianNetRateObservation`` 和单位模板的 ``flux_per_amplitude``。

独立数据联合似然见 `Anderson 等（2015） <https://arxiv.org/abs/1502.03081>`_。
涉及探测选择时参见 `Mandel、Farr 与 Gair（2019） <https://arxiv.org/abs/1809.02063>`_。
