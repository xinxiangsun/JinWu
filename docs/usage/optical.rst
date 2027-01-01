光学消光、暗暴和高红移候选
==========================

:mod:`jinwu.physics.optical` 使用 :math:`F_\nu\propto\nu^{-\beta}`。比较颜色或光学与 X 射线时，
先把观测统一到同一历元。原报测光、出处、上限和校准状态可用 :class:`jinwu.photometry.OpticalObservation`
记录。以下均为演示数据。

按滤镜修正消光
--------------

``Bandpass`` 接收递增波长和光子计数响应。波长裸数为 Å，透过率只需相对归一。
使用非零消光时，可在源码根目录安装 ``python -m pip install -e 'packages/jinwu[optical]'``。
银河系默认用 F99（:math:`R_V=3.1`），宿主默认用 G03 SMC Bar。也可传入实现
``extinguish`` 的 ``mw_law`` 和 ``host_law``。曲线和尘埃参数由调用者提供，无需在线查询。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   band = jw.Bandpass([700, 730, 790, 850, 900] * u.nm, [0, .7, 1, .9, 0])
   a = jw.extinction(band, mw_ebv=.02, host_av=.15, redshift=2., beta=.8)
   print(band.pivot, a, jw.deredden(21.3*u.ABmag, a))
   print(jw.deredden([11., 1.2]*u.uJy, a))  # 同一因子作用于通量密度与误差

银河系的 :math:`E(B-V)` 作用于观测波长，宿主的 :math:`A_V` 作用于
:math:`\lambda_\mathrm{obs}/(1+z)`。两者以 mag 输入。用 ``band_extinction(800*u.nm, ...)``
可以求单色消光。整带消光按以下公式计算，其中 :math:`S` 为光子响应，:math:`T` 为两项尘埃透过率的乘积。

.. math::

   A_\mathrm{band}=-2.5\log_{10}\frac{
   \int F_\nu(\lambda)\,T(\lambda)\,S(\lambda)\,d\lambda/\lambda}{
   \int F_\nu(\lambda)\,S(\lambda)\,d\lambda/\lambda}.

``band.mean_fnu(fnu)`` 使用同样的响应权重。对带单位的光谱，波长对应最后一维。
``deredden`` 从星等中扣除消光，对通量密度乘以 :math:`10^{0.4 A}`。上限方向不变。
这里只传播给定修正因子，消光、红移或谱斜率不确定时应逐样本重算。
已修正前景的记录不要重复修正。给 ``OpticalObservation`` 的 ``galactic_extinction``
仅传银河系分量，并提供 ``extinction_source`` 和原报状态。

光子计数权重见 `Hogg 等（2002） <https://arxiv.org/abs/astro-ph/0210394>`_。
消光曲线及有效波长范围见 `dust_extinction 模型文档 <https://dust-extinction.readthedocs.io/en/stable/dust_extinction/model_flavors.html>`_。

暗暴判据
--------

传入已扣除银河系消光的光学通量密度和去吸收的 X 射线通量密度。裸数为 μJy，
不能直接传能段积分通量。可用 :func:`jinwu.physics.energetics.photon_to_fnu`
换算微分光子谱。``optical`` 和 ``xray`` 接受带单位的频率、波长或能量。
传 ``Bandpass`` 时使用枢轴波长。若有 X 射线光子指数 :math:`\Gamma_X`，传
:math:`\beta_X=\Gamma_X-1` 才会同时评估第二种判据。

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   result = jw.beta_ox(2.0*u.uJy, .08*u.uJy, optical=650*u.nm, xray=3*u.keV,
                       optical_upper=True, xray_error=.01, beta_x=1.1, beta_x_error=.12)
   print(result.beta_ox, result.limit, result.beta_range)
   print(result.jakobsson, result.van_der_horst)

也可直接传入测光记录。此入口读取记录的上限标志及误差，用星等的两端分别换算通量密度。
对已修正的测光不会再次扣除银河系消光。前景状态或必要的标定缺失时会报错。
若记录已匹配含枢轴波长的 ``FilterInfo``，可以省略 ``optical``。

.. code-block:: python

   from jinwu.photometry import OpticalObservation

   obs = OpticalObservation.from_magnitude(
       magnitude=21.3, error=.1, system="AB", band="i", telescope="Example",
       instrument="CCD", time="2025-02-01T01:00:00", source="demo",
       galactic_extinction_status="uncorrected",
       galactic_extinction=jw.extinction(band, mw_ebv=.02, beta=.8),
       extinction_source="F99, E(B-V)=0.02, synthetic i response",
   )
   print(jw.beta_ox(obs, .08*u.uJy, optical=band, xray=1*u.keV))

.. math::

   \beta_\mathrm{OX}=\frac{\ln(F_{\nu,\mathrm{opt}}/F_{\nu,\mathrm X})}
                              {\ln(\nu_{\mathrm X}/\nu_\mathrm{opt})}.

* `Jakobsson 等（2004） <https://arxiv.org/abs/astro-ph/0411036>`_ 的阈值为 0.5。
  原分析用 11 小时的 R 波段和 3 keV。其他历元、滤镜和能量需另行注明。
* `van der Horst 等（2009） <https://arxiv.org/abs/0905.0524>`_ 使用
  :math:`\beta_X-0.5`。指数低于阈值时满足对应暗暴判据。

误差为正距离，可以是标量或 ``(minus, plus)``。程序组合两端点给出保守范围，
只有范围与判据阈值完全分离才给出 ``dark`` 或 ``not_dark``，跨界时返回
``indeterminate``。该范围没有联合置信度解释。光学上限给指数上限，
X 射线上限给指数下限，两边都是上限时拒绝计算。高红移时应检查 IGM 吸收，
也应说明是否扣除了宿主消光。

联合颜色与非探测
----------------

``lyman_break_scan`` 需要至少三个同历元波段。以下模拟两个蓝端 3σ 上限和三个探测。
若已有强制测光结果，直接传带符号的测量值和标准差，将该行的 ``upper_limit`` 设为
``False``。同一测量只用一次。只给上限时需提供测量阈值和对应噪声，拟合的置信区间端点
不能自动当成删失阈值。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   bands = [jw.Bandpass(np.linspace(c-450, c+450, 101), np.ones(101))
            for c in [4800, 6250, 7750, 9400, 12500]]
   scan = jw.lyman_break(
       bands, [1.5, 1.5, 4., 9., 11.]*u.uJy, [.5, .5, .4, .6, .7]*u.uJy,
       np.linspace(0, 9, 181), upper_limit=[True, True, False, False, False],
       beta=[0., .4, .8, 1.2], host_av=[0., .3, 1.], z_cut=5.,
   )
   print(scan.meta["status"], scan.meta["delta_low_high"])
   print(scan[np.argmin(scan["delta_stat"])])

每个试算红移下，程序用所有波段联合约束一个非负归一化，返回最优斜率、宿主消光、
观测者系 1 μm 处未衰减的连续谱通量密度及相对似然。独立高斯测量按残差平方计算。
非探测贡献 :math:`\ln\Phi[(F_\mathrm{lim}-F_\mathrm{model})/\sigma]`，见
`Sawicki（2012） <https://arxiv.org/abs/1210.0285>`_。归一化前的颜色信息通过整带模型进入似然。
``ab_colors`` 给出输入值相对最蓝的红端探测的 AB 颜色，``color_reference_index`` 为从零开始的索引。
非正通量的颜色留空，``color_is_lower_limit`` 标识蓝端上限造成的颜色下界。

``delta_low_high`` 为高红移区最大对数似然减去低红移区最大对数似然后乘 2。
默认候选规则要求最佳红移至少为 5，差值至少为 9，断点蓝侧至少一个上限或低于
2σ 的点，红侧至少两个达到 3σ 的探测。覆盖以枢轴波长判断。``min_delta``
是筛选阈值，未校准为显著性。``grid_boundary`` 为真需扩展红移网格。
请加密红移、斜率和消光网格，检查低红移高消光解。

快速筛查默认以静止系 1215.67 Å 为界，蓝侧透过率为零、红侧为一。
可传 ``igm(wavelength, z)`` 返回观测波长（带单位）对应的 [0, 1] 透过率。
自定义函数在原始滤镜网格上求值，须充分采样吸收边。真实视线的 IGM 涨落、宿主中性氢、
色演化和共同标定误差都可能改变判断。该筛查只给候选，不提供光度红移后验。
相关系统误差见 `Krühler 等（2011） <https://arxiv.org/abs/1011.1205>`_。
