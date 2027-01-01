GRB 经验关系与删失回归
======================

用 :class:`jinwu.statistics.relations.LinearRelation` 在选定坐标内拟合
:math:`y=a+b x+\epsilon`，其中 :math:`\epsilon\sim\mathcal N(0,s^2)`。
``GRB_RELATIONS`` 提供常用物理量、单位和对数坐标，斜率与截距由数据决定。

从 Amati 关系开始
-----------------

下例使用模拟数据。裸数使用表中的物理单位。误差为标准差，``xy_cov`` 是每个事件内
两个物理量的测量协方差，缺省为零。``measurements`` 用一阶展开将误差和协方差转入对数空间。
对不对称、大相对误差或相关性很强的测量，优先使用成对后验或联合似然。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   amati = jw.relations["amati"]
   energy = 1e52 * np.array([0.15, 0.5, 1.2, 2., 5., 12.]) * u.erg
   peak = [45, 100, 85, 210, 190, 540] * u.keV
   line = amati.measurements(energy, peak, x_error=.1*energy, y_error=.1*peak)
   fit = line.fit()
   print(fit, amati.predict(fit, 1e52*u.erg))
   print(line.fit("bces_yx"), line.fit("odr"))
   post = line.posterior(np.linspace(-.6, .6, 31),
                         np.linspace(-.4, 1.4, 41), np.linspace(.01, .7, 31))
   print(post.summary(), post.summary().meta)
   print(post.predictive_check(seed=7)["tail_fraction"])

这些预设一律取 :math:`x=\log_{10}(X/X_0)` 和 :math:`y=\log_{10}(Y/Y_0)`。
红移列传入原始 :math:`z`，内部取 :math:`X=1+z`。表列顺序决定回归方向。

.. list-table::
   :header-rows: 1

   * - 预设
     - 横坐标及参考值
     - 纵坐标及参考值
   * - ``amati``
     - ``eiso``，:math:`10^{52}` erg
     - ``epeak_rest``，100 keV
   * - ``yonetoku``
     - ``liso``，:math:`10^{52}` erg/s
     - ``epeak_rest``，100 keV
   * - ``dainotti``
     - ``plateau_end_rest``，1000 s
     - ``plateau_luminosity``，:math:`10^{47}` erg/s
   * - ``lag_luminosity``
     - ``lag_rest``，0.1 s
     - ``liso``，:math:`10^{52}` erg/s
   * - ``variability_luminosity``
     - ``variability``，1
     - ``liso``，:math:`10^{52}` erg/s
   * - ``epeak_fluence``
     - 观测者系 ``fluence``，:math:`10^{-6}` erg/cm²
     - 观测者系 ``epeak``，100 keV
   * - ``width_energy``
     - ``energy``，100 keV
     - ``width``，1 s
   * - ``nhx_redshift``
     - ``redshift``，以 1 为参考
     - ``nhx``，:math:`10^{22}` cm⁻²
   * - ``nhx_nhi``
     - ``nhi``，:math:`10^{21}` cm⁻²
     - ``nhx``，:math:`10^{22}` cm⁻²

请统一能段、参考系、时间分辨率及吸收假设。在 :doc:`energetics` 中分别使用时间积分谱和峰值谱。
``lag_rest`` 要求正时滞，不能对负时滞取绝对值后混入。带符号的变量可以直接用
``LinearRelation`` 在选定的线性坐标上建模。预设不自动换带、筛选成员或订正选择效应。
有关谱峰、能量与光度的定义见
`Tsvetkova 等（2017） <https://arxiv.org/abs/1710.08746>`_。
平台末端参见 `Dainotti 等（2013） <https://scixplorer.org/abs/2013ApJ...774..157D/abstract>`_，
时滞参见 `Norris 等（2000） <https://arxiv.org/abs/astro-ph/9903233>`_。

选择估计方法
------------

* ``fit()`` 给出最大似然点。``scatter`` 是沿 y 方向的本征标准差，对上述关系单位为 dex。
  ``scatter_at_bound`` 表示触及散布下界，不能据此声称测到了非零散布。
* ``posterior(a, b, s)`` 在三个递增网格上做梯形积分，默认先验在给定区间内对
  :math:`a,b,s` 均匀。可传 ``log_prior=lambda a, b, s: ...`` 指定自然对数先验密度。
  ``summary()`` 给出边缘分位数，``meta`` 记录每轴两端的概率质量。
  加密网格并扩大范围检查收敛。``predict(x, seed=...)`` 在指定真实 x 处抽取潜在 y，
  默认包含本征散布。``intrinsic=False`` 只传播回归参数的不确定度。
* ``bces_yx``、``bces_xy``、``bces_bisector`` 和 ``bces_orthogonal`` 用校正测量误差后的
  二阶矩，均以 y 对 x 的形式报告斜率。``odr`` 最小化测量协方差定义的正交距离平方和。
  这些方法只返回点估计，只能用于探测值。ODR 不额外拟合本征散布。

当真实 x 取局部平坦分布时，条件均值为 :math:`a+b x_\mathrm{obs}`，方差为
:math:`s^2+\sigma_y^2+b^2\sigma_x^2-2b\,\mathrm{cov}_{xy}`。
这是假设，测量误差较大时会影响斜率。传入 ``x_population=(mu, sd)`` 可固定真实 x 的高斯分布，
此时对潜在 x 积分，并使用观测值的联合分布。``mu, sd`` 均须在回归坐标中给出。
参见 `Akritas 与 Bershady（1996） <https://arxiv.org/abs/astro-ph/9605002>`_ 和
`Kelly（2007） <https://arxiv.org/abs/0705.2774>`_。

已有源的上限和下限
------------------

每行的 ``censor`` 或 ``x_censor`` 取 ``detected``、``upper`` 或 ``lower``。
这里的限值必须对应已知的测量删失阈值。上限贡献累积概率，下限贡献生存概率。
观测上限若只是拟合置信区间端点，建议用原始似然。x 方向有删失时需指定 ``x_population``，
同一行两轴都受限时使用二维似然。

.. code-block:: python

   from jinwu.statistics import LinearRelation

   data = LinearRelation(
       [-1., -.5, 0., .5, 1.], [-.3, -.1, .1, .15, .4],
       x_error=.04, y_error=.1, xy_cov=.001,
       censor=["upper", "detected", "detected", "detected", "lower"],
   )
   print(data.fit())
   p = data.posterior(np.linspace(-.5, .5, 25), np.linspace(-.5, 1.5, 41),
                      np.linspace(.01, .5, 21))
   check = p.predictive_check(detection_floor=-.3, saturation=.4, seed=42)

预测检验需要每行的实际检测下界和饱和上界，探测行也要提供。程序给定测得的 x，
模拟含测量误差的 y，重复同一删失规则，把 :math:`-2\ln L` 与原始数据比较。
``tail_fraction`` 是模拟差异量不小于观测差异量的比例。对 x 删失或自定义单源似然，
需要另行提供完整观测生成过程。

复用单源联合后验或似然
----------------------

每个源只贡献一次积分。给定群体参数 :math:`\theta=(a,b,s)`，对按单源先验
:math:`\pi_i(x,y)` 得到的成对后验样本，采用

.. math::

   L_i(\theta) \propto \sum_j w_{ij}
      \frac{p(x_{ij})\,p(y_{ij}\mid x_{ij},\theta)}{\pi_i(x_{ij},y_{ij})}.

``log_prior`` 必填，表示相对于回归坐标 :math:`dx\,dy` 的自然对数密度。
先验原来若定义在其他参数中，需要转换并计入 Jacobian，必要时边缘化其他参数。
只有在相关支持区间内已确认先验为常数，才能设成 0。原先验排除的区域无法通过重加权恢复。
参见 `Mandel、Farr 与 Gair（2019） <https://arxiv.org/abs/1809.02063>`_。

.. code-block:: python

   from jinwu.statistics import RelationSource

   # 示例的先验在两维对数坐标上均匀
   source = RelationSource.from_posterior(
       [-.2, -.1, 0.], [.1, .2, .25], weights=[1, 2, 1], log_prior=0.,
   )
   # 来自另一个独立源的二维对数似然，轴顺序为 x、y
   surface = RelationSource.from_likelihood(
       np.linspace(-1, 2, 81), np.linspace(-1, 2, 81),
       lambda x, y: -.5*((x-.8)/.2)**2 - .5*((y-.4*x)/.1)**2,
   )
   joint = LinearRelation(sources=[source, surface], x_population=(0., 1.))
   print(joint.loglike(.1, .4, .3), joint.effective_samples(.1, .4, .3))

``amati.posterior_source(result, log_prior=...)`` 直接接收 ``energetics`` 的结果，使用
``eiso``、``epeak_rest`` 和逐行权重。无峰样本需要单独建模。可将 ``sources`` 与其他独立测量
放入同一个回归模型。联合样本或二维网格的散布必须为正，做最大似然时显式指定能分辨的
``min_scatter``，检查下界敏感性。``effective_samples`` 是权重集中度诊断，不含链自相关修正。

偏相关和样本截断
----------------

``partial_correlation(x, y, control, method="spearman")`` 对同一批完整测量逐列取秩，
回归掉一个或多个控制变量，再相关两组残差。``method="pearson"`` 直接用输入值。
若要控制 :math:`\log_{10}(1+z)`，显式传入该列。控制共同红移不能替代样本选择模型。

若低于阈值的源完全没有进入样本，给定已知单侧硬截断 :math:`L_{\min}(z)`，
可以用 ``efron_petrosian(z, L, Lmin, evolution=k)`` 同时将光度和阈值除以
:math:`(1+z)^k`，检查标准化秩统计量 ``tau``。扫描不同的 k 检查零点，结合
``size``、``rank`` 检查各关联集合。真实效率为平滑函数或存在多重截断时，需要单独建模。
参见 `Efron 与 Petrosian（1992） <https://scixplorer.org/abs/1992ApJ...399..345E/abstract>`_
及 `Bryant 等（2021） <https://arxiv.org/abs/2010.02935>`_。
