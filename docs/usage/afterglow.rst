余辉峰时、初始洛伦兹因子与闭合关系
==================================

:mod:`jinwu.physics.afterglow` 将观测峰时、减速假设和闭合关系分开处理。
只有在初峰可以归因于薄壳前向激波减速时，才把峰时用于初始洛伦兹因子。
提示辐射、反向激波、谱折点穿越、耀发、离轴观测和晚期再增亮都需单独排查。

峰时与折断时刻
--------------

``afterglow_peak`` 直接接收 :func:`jinwu.timing.temporal_fit.fit_binned_lightcurve`
的结果，也可以传入六列光变。时间和曝光为秒，观测值和两侧误差使用同一单位。
示例为模拟数据，真实部分曝光优先提供 ``gtis``。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw
   from jinwu.physics.afterglow import smooth_peak_time

   t = np.geomspace(10., 1000., 19)
   f = 10 / ((t/100)**-3 + t/100)
   bins = np.column_stack((t-1, t+1, f, .05*f, .05*f, np.full(len(t), 2.)))
   peak = jw.afterglow_peak(bins)
   print(peak.status, peak.time, peak.error)
   print(peak.fit.summary["parameters"], peak.fit.summary["chi_square"])
   print(smooth_peak_time(100*u.s, 3., -1., smoothness=1.))

如果已经用 ``fit = jw.fit_binned_lc(bins, model="smoothly_broken_powerlaw")``
完成拟合，直接用 ``peak = jw.afterglow_peak(fit)`` 复用该结果。有效时间区间
``gtis`` 应在拟合时传入。可用 ``jw.table(peak.fit)`` 查看分箱拟合参数。

默认按曝光积分拟合平滑折断幂律，固定平滑度 :math:`k=1`。
JinWu 用带符号的时间幂指数，初期 :math:`a>0`，后期 :math:`b<0`。
平滑折断幂律的最大值位于

.. math::

   t_\mathrm{pk}=t_b\left(-a/b\right)^{1/[k(a-b)]}.

另有拟合参数或成对样本时，可直接传给 ``smooth_peak_time``。
普通尖折断幂律的峰时等于折断时刻。``peak.error`` 由完整局部协方差一阶传播，
不含模型选择和时间零点系统误差。拟合器只使用有效测量，不将上限当作探测。
参数触边、协方差无效或曝光分布不明确会保留 ``requires_review``；
未见先升后降，或峰前峰后缺少完整时间箱时，峰时返回 ``None``。
即便返回 ``measured``，仍需检查残差、拟合优度、观测间隙和物理成分。

薄壳近似
--------

采用 `Molinari 等（2007） <https://swift.gsfc.nasa.gov/results/publist/Molinari_AA_469_L13_2007.pdf>`_
表 1 和式 1、2 的约定。输入为观测者系峰时和各向同性等效动能 :math:`E_{\rm k,iso}`。
文中的归一化对应 :math:`E_{\rm k,iso}\simeq E_{\gamma,\rm iso}/\eta`。
若将效率定义为 :math:`\eta=E_\gamma/(E_\gamma+E_{\rm k})`，则使用
:math:`E_{\rm k}=E_\gamma(1-\eta)/\eta`。请明确采用的定义，
:doc:`energetics` 计算的伽马辐射能量不能直接当作动能。

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   ism = jw.gamma0(160*u.s, 4e53*u.erg, 1.5, density=1/u.cm**3, prompt_duration=50*u.s)
   wind = jw.gamma0(160*u.s, 4e53*u.erg, 1.5, wind_a=3e35/u.cm, peak_limit="upper")
   print(ism.value, wind.limit, wind.value)

令 :math:`t=t_\mathrm{pk}/(1+z)`，取 :math:`\Gamma_0=2\Gamma_\mathrm{dec}`。
均匀介质的粒子数密度 :math:`n` 用 cm⁻³，风介质密度
:math:`n(r)=A r^{-2}` 的系数 :math:`A` 用 cm⁻¹。``wind_a`` 是有量纲的数密度系数，
与无量纲 :math:`A_*` 及质量密度系数不同。

.. math::

   \Gamma_\mathrm{dec,ISM}=\left(\frac{3E_{\rm k,iso}}{32\pi n m_p c^5 t^3}\right)^{1/8},
   \qquad
   \Gamma_\mathrm{dec,wind}=\left(\frac{E_{\rm k,iso}}{8\pi A m_p c^3 t}\right)^{1/4}.

其余量固定时，峰时上限对应 :math:`\Gamma_0` 下限，反之亦然。限值由调用者给定。
可传同一组逐行配对的动能、红移、峰时和密度抽样。``prompt_duration``
仅检查输入峰时是否晚于提示辐射时长，不能证明模型适用。

闭合关系
--------

.. code-block:: python

   import jinwu as jw

   rows = jw.closure(1.15, 1.1, alpha_error=.12, beta_error=.10, covariance=.004)
   print(rows["medium", "cooling", "regime", "p", "chi2", "dof", "status"])

此处采用 :math:`F_\nu\propto t^{-\alpha}\nu^{-\beta}`。衰减指数为正，
从光变拟合的带符号后段指数取 ``alpha=-index2``，从光子指数取 ``beta=Gamma-1``。
提供边缘标准差和两者的协方差。先确认光变与谱覆盖同一辐射段。

程序将 :math:`(\alpha,\beta)` 按测量协方差投影到光学薄、绝热、无能量注入、
喷流折断前的同步辐射分支，按 :math:`\chi^2` 升序列出。光学薄低频段假定
:math:`\nu_a<\min(\nu_m,\nu_c)`。对 :math:`p>2` 的连续分支，最优解落到
:math:`p=2` 时标记 ``p_boundary`` 并留空常规自由度。固定指数分支无法推断电子指数，
对应 ``p`` 列留空。相同预测合并为 ``ISM/wind`` 或 ``slow/fast``，
最小距离不能唯一确定环境，也不代表模型后验概率。
公式见 `Zhang 与 Mészáros（2004） <https://arxiv.org/abs/astro-ph/0311321>`_ 表 1，
使用时已转换指数符号。
