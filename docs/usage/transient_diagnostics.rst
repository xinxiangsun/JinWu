脉冲形态、谱演化与背景检查
==========================

以下示例使用模拟数据。多峰事件应先按科学目标选取时段和成分，记录能段、时间零点、
有效曝光和背景选择。处理 :doc:`光变拟合 <lightcurve>` 的结果时，保留原始分箱和质量标志。

脉冲形态
--------

``pulse_shape`` 用时间箱中心和净计数率、通量或模型曲线测量半高宽。
若传入总强度，需用 ``baseline`` 给出同单位的常数或逐点背景。
曝光不同的时间箱不可直接用原始计数代替计数率。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   time = [0, 1, 2, 3, 5, 7] * u.s
   rate = [2, 4, 6, 5, 4, 3] * u.ct/u.s
   pulse = jw.pulse(time, rate, baseline=2*u.ct/u.s, max_gap=2*u.s)
   print(pulse.peak_time, pulse.rise_time, pulse.decay_time, pulse.fwhm, pulse.asymmetry)

在背景以上的峰高一半处，从峰向两侧搜索最近的交点并做线性插值。
令 :math:`t_r` 为左半高点至峰的时间、:math:`t_d` 为峰至右半高点的时间。
这里采用 :math:`\mathrm{FWHM}=t_r+t_d` 和 :math:`(t_d-t_r)/(t_d+t_r)`。
衰减较慢时不对称性为正。半高宽定义与 :math:`1/e` 宽度应分开使用。
相关脉冲宽度约定见 `Lu、Qin 与 Yi（2005） <https://arxiv.org/abs/astro-ph/0508599>`_。

平顶取首尾峰值的时间中点。分开的等高峰需指定 ``peak_index`` 或先切片。
超过 ``max_gap`` 的间隙不会被插值。若只看到峰的一侧，缺失的一侧、总宽度和不对称性为
``None``。函数不做平滑，也不将分箱精度当成统计误差。相互重叠的脉冲宜在各分量的
模型曲线上分别计算，并对联合样本逐行传播误差。

谱峰随时间和强度的演化
----------------------

输入至少六个带 :math:`E_\mathrm{p}` 探测的匹配时间箱。以下用能量通量和光子通量
同时判断。若只有一条强度曲线，也可省略 ``photon_flux``。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   t = np.arange(8) * u.s
   ep = [55, 107, 198, 400, 300, 190, 120, 70] * u.keV
   flux = np.array([1, 2, 5, 8, 6, 4, 3, 1]) * 1e-6 * u.erg / (u.cm**2*u.s)
   photons = [2, 3, 4, 7, 5, 4, 3, 2] * u.ph / (u.cm**2*u.s)
   trend = jw.spectral_trend(t, ep, flux, photon_flux=photons)
   print(trend.label, trend.rho_time, trend.rho_intensity, trend.rho_photon)

双通量判据采用 `Yu 等（2016） <https://arxiv.org/abs/1601.05206>`_ 第 5.4 节的逻辑。
对谱峰与时间、两种通量计算 Spearman 系数。相关绝对值需大于 0.5，
且 Fisher 变换的双侧近似区间需排除零。``confidence`` 默认 0.95，
``threshold`` 给出相应的秩相关阈值。

* 时间负相关成立，通量正相关不成立时为 ``hard_to_soft``。
* 至少一种通量正相关成立，时间负相关不成立时为 ``intensity_tracking``。
* 两类条件冲突、证据不足、某一变量为常数或只有 3–5 箱时为 ``ambiguous``。

单强度模式 ``single_intensity`` 只检验传入的那条曲线。计数率受能段与响应影响，
可能给出与宽能段能量通量不同的标签。谱模型、分箱和混合脉冲也会影响判断，
见 `Lu 等（2012） <https://arxiv.org/abs/1204.0714>`_。不要用谱峰上限代替探测值。
自动标签不保证与人工判读一致。

可传入形状为 ``(draw, bin)`` 的等权联合样本，同一行的谱峰和通量必须配对。
单个一维向量会在各次抽样间共享。输出系数取逐次结果的中位数。
``fractions`` 给出标签比例，至少达到 ``min_fraction`` 才报告该类，默认阈值为 0.8。
此比例描述给定抽样下的稳定性。小样本、并列值和时间相关性会影响 Fisher 近似。

背景稳健性
----------

在固定的源区、能段和源时窗上改变背景估计。``windows`` 是同一计数序列的
离源时段，``regions`` 是不同空间区域的同期原始 OFF 计数和缩放系数。
可以只给其中一种。两种方法作为独立方案列出，避免重复减背景。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   checks = jw.check_background(
       np.arange(11)*u.s, [8, 9, 6, 8, 24, 18, 7, 9, 10, 7],
       exposure=np.ones(10)*u.s, source_interval=(4, 6),
       windows={"wide": [(0, 4), (6, 10)], "inner": [(2, 4), (6, 8)]},
       orders=(0, 1, 2),
       regions={"ring": ([42, 43, 40, 37, 39, 45, 33, 41, 46, 41], .2)},
       reference="wide:p1",
   )
   print(checks["case", "status", "background", "net", "net_change"])
   print(checks.meta["settings"])

源时窗必须与计数箱边界对齐，时间、曝光裸数为秒。离源窗口只取完整落入且有曝光的箱。
时间拟合复用 ``txx_iterbkg`` 的曝光加权多项式率，拟合点为箱中心。
不够指定阶数时标记 ``insufficient_bins``，负预测标记 ``negative_model``。
``bracketed`` 表示是否有前后两侧背景数据。时间箱太宽或箱内响应变化大时应重分箱。
有关背景时段和阶数选择可参考 `Fermi 分析指南 <https://fermi.gsfc.nasa.gov/ssc/data/analysis/scitools/gtburst.html>`_。

空间 OFF 的 :math:`\alpha` 将背景换算到 ON 区，须包含相对有效面积与曝光，
可为标量或逐箱数组。``net`` 保留负净计数。``background_error`` 和 ``net_error``
是代入观测计数的 Poisson 标准差近似，时间预测包含拟合系数协方差。
零 OFF 计数不会被当成已知零误差。低计数检验请回到 :doc:`significance` 或
:doc:`upperlimits`。``net_change`` 为相对参考方案的净计数差。不同方案共享数据，
不能直接合并误差或将差值当成独立显著性。
