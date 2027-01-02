GRB 本征物理量与误差传播
========================

:mod:`jinwu.physics.energetics` 从联合后验计算各向同性等效能量、光度和静止系谱峰。
读取已有链只需 JinWu 核心包。请使用同一时间窗和吸收约定下的能量通量与入射谱。
推荐传入 Astropy 物理量。裸数默认用 keV、s、:math:`\mathrm{erg\,cm^{-2}}`
和 :math:`\mathrm{erg\,cm^{-2}\,s^{-1}}`。

只有一组测量值
--------------

已知红移和观测者系谱峰，可直接用 ``jw.rest_epeak(150, redshift=2)`` 得到
450 keV。还要计算能量时，用 :ref:`单组 Band 谱示例 <quick-energy>`。
``jw.energetics`` 会计算能段修正并保留带外占比。如果已经独立算过修正系数
``k``，则可以用 ``jw.eiso(fluence, z, k=k)`` 或 ``jw.liso(peak_flux, z, k=k)``。
两者默认 ``k=1``，需确保修正与相应时段的谱形一致。

从联合样本开始
--------------

以下是三行演示数据。每行的谱形、平均通量和红移来自同一次抽样。
固定红移时，删掉样本中的 ``redshift``，改在调用时传入标量。

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   result = jw.energetics(
       alpha=[-1.1, -1.0, -0.9], beta=-2.3, epeak=[12, 18, 25] * u.keV,
       flux=[3.5, 3.1, 2.7] * (1e-10 * u.erg / (u.cm**2 * u.s)),
       redshift=[2.01, 2.00, 1.99], duration=100 * u.s,
       observer_band=(0.5, 4), rest_band=(1, 1e4),
   )
   print(result.samples["epeak_rest", "eiso", "extrapolated_fraction"])
   print(result.summary([0.16, 0.5, 0.84, 0.95]))

已有字典或表格时可作为第一个参数传入，用 ``fixed`` 补充冻结参数。
``samples`` 是按原始行序排列的 ``QTable``。能段、谱模型和宇宙学参数保存在
``samples.meta``。红移同时影响能段、光度距离、谱峰和时间。
参数只接受标量或等长一维数组。若红移与拟合参数相关，必须使用原始联合样本。
只有独立的红移测量误差时，需先明确分布假设，再提供与谱样本逐行配对的红移抽样。

.. list-table::
   :header-rows: 1

   * - 观测者系输入
     - 可计算的量
   * - ``fluence``
     - 目标能段的能量注量 ``target_fluence`` 和 ``eiso``
   * - ``flux``、``log10_flux`` 或 XSPEC 默认 ``norm``
     - ``target_flux`` 和平均光度 ``luminosity``。另给 ``duration`` 后可计算 ``eiso``
   * - ``peak_flux`` 或 ``log10_peak_flux``
     - ``target_peak_flux`` 和峰值光度 ``liso``。请记录峰值时间分辨率

一次调用使用一套谱形。时间积分谱与峰值谱不同时分两次调用。
已有 ``fluence`` 时优先使用它。只有当平均通量代表整个时间窗时，才能直接乘该窗时长。
``summary()`` 默认给出各列的 16%、50%、84% 分位数。等权样本线性插值，
不等权样本使用加权经验分布的逆函数。单列 95% 分位数是边缘量，多个分位数拼起来没有联合覆盖保证。
用整组配对样本做 Amati 或 Yonetoku 回归时，还要处理单源拟合的先验，见 :doc:`relations`。

读取 XSPEC 和 BXA
------------------

``posterior`` 也接受 JinWu 的 ``XspecChainResult``、``BXAFitResult``、
XSPEC 或 BXA 的 ``chain.fits``、UltraNest 的 ``equal_weighted_post.txt``、
``weighted_post.txt`` 及含参数名的采样结果字典。
核对 `cflux <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelCflux.html>`_
的位置与能段，例如 ``tbabs*ztbabs*cflux*powerlaw`` 给出吸收前通量。
下例假定已从拟合记录确认能段和时长。

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   result = jw.energetics(
       "chain.fits", redshift=2.0, duration=100 * u.s,
       observer_band=(0.5, 4), rest_band=(1, 1e4),
       columns={"log10_flux": "lg10Flux__6", "photon_index": "PhoIndex__7"},
   )

已知字段名唯一时可省略 ``columns``。指定后只读取列出的物理字段和权重。
多组同名参数需要用完整列名选择对应组。可将峰值谱的 ``lg10Flux__6`` 映射为
``log10_peak_flux``。``fixed`` 用于补入链中缺少的冻结参数。
``weight`` 或 ``weights`` 按总和归一化。统计量和对数似然列不充当权重。

标准 BXA 对数均匀先验的 ``log(norm)`` 在采样表中按十进对数还原一次，
FITS 中已经是物理值。自定义 ``aftertransform`` 请优先用
`BXA 写出的 FITS <https://johannesbuchner.github.io/BXA/_modules/bxa/xspec/solver.html>`_。
请勿传入 ``weighted_post_untransformed.txt``，该文件中的采样坐标尚未变换为物理参数。
``norm`` 仅适用于下列单成分模型的默认 XSPEC 光子谱归一化，单位为
:math:`\mathrm{ph\,cm^{-2}\,s^{-1}\,keV^{-1}}`。改变 ``POW_EMIN/POW_EMAX`` 后请直接输入能量通量。
从 ``norm`` 换算通量时用 Astropy 的 keV 到 erg 转换值。XSPEC 12.15.1 的 ``calcFlux``
使用的转换常数略有不同，绝对通量有约 :math:`10^{-5}` 的相对差异，常数在能段比中抵消。
链的收敛、先验和模型选择需要在拟合阶段核查，见 :doc:`bxa_fitting`。

谱形、能段和外推
----------------

* ``photon_index`` 是 :math:`\Gamma`，光子谱满足 :math:`N(E)\propto E^{-\Gamma}`。
  加 ``ecut`` 表示 `cutoffpl <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelCutoffpl.html>`_
  的指数折叠能量，XSPEC 列名为 ``HighECut``。
* `Band <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelGrbm.html>`_
  使用带符号的 ``alpha``、``beta`` 和 ``e0``（XSPEC ``tem``）或观测者系 ``epeak``。
  只有 :math:`\alpha>-2` 且 :math:`\beta<-2` 时存在有限唯一的
  :math:`E_{\rm p}=(2+\alpha)E_0`。
* ``gamma1``、``gamma2``、``ebreak`` 为 XSPEC ``bknpower`` 的两侧光子指数和折断能。
  单独计算能段比时也可以传 ``photon_model``，函数接收单个 keV 数值，返回对应的微分光子谱。

纯幂律没有唯一谱峰。对可能有峰的模型，``has_peak`` 标出有效样本。
有正权重的无峰样本时，``epeak_rest`` 的边缘分位数返回 ``NaN``，
``samples.meta["peak_probability"]`` 给出有峰样本的总权重。所有有效能量积分仍参与汇总。

.. note::

   JinWu 使用连续 Band 谱。XSPEC 12.15.1 的原生 ``xsgrbm.f`` 把
   :math:`(\alpha-\beta)E_0` 低于 1 keV 的拼接点抬至 1 keV。
   若放宽过 ``tem`` 的下界，需核对拟合时的实际谱形。读取 ``tem`` 列发现此情形会提示；
   事后按连续模型积分无法修正由不同拟合模型产生的后验。

令 :math:`I(a,b)=\int_a^b E\,N(E)\,dE`。观测归一化带为 :math:`[a,b]`，
静止系目标带为 :math:`[A,B]`。默认 ``rest_band=(1, 1e4)``，光度距离取 Astropy ``Planck18``，
可通过 ``cosmology`` 替换。

.. math::

   k = \frac{I(A/(1+z),B/(1+z))}{I(a,b)},\qquad
   E_{\rm iso}=\frac{4\pi D_L^2 S k}{1+z},\qquad
   L_{\rm iso}=4\pi D_L^2 F_{\rm peak} k_{\rm peak}.

``extrapolated_fraction`` 是目标带移到观测者系后，落在 ``observer_band`` 以外的模型能量占比。
目标带完全落在观测带内时为 0，两者分离时为 1。
多仪器联合拟合时，归一化带外仍可能有其他仪器约束。这一比例不能解释为未探测概率。

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   k, fraction = jw.kcorr(2, (10, 1000), alpha=-1., beta=-2.3,
                          epeak=150*u.keV, return_extrapolation=True)
   energy = jw.eiso(2e-6 * u.erg/u.cm**2, 2, k)
   peak_k = jw.kcorr(2, (10, 1000), photon_index=1., ecut=200*u.keV)
   luminosity = jw.liso(5e-7 * u.erg/u.cm**2/u.s, 2, peak_k)
   ep = jw.rest_epeak(150*u.keV, 2)
   t90 = jw.rest_duration(30*u.s, 2)
   ratio = jw.fluence_ratio((2, 30), (30, 400), alpha=-1., beta=-2.3, epeak=150)
   fnu = jw.photon_to_fnu(1*u.keV, 0.01*u.photon/(u.cm**2*u.s*u.keV))

   curve = jw.rest_lc(
       [20, 100]*u.s, [3e-10, 2e-11], 2, (0.5, 4), (4, 25),
       photon_index=[2.1, 2.3], upper_limit=[False, True],
   )

``fluence_ratio`` 也可直接传同一时窗内的两份能量注量，顺序为 X 射线、伽马射线。
``photon_to_fnu`` 用 :math:`F_\nu=h\,E\,N(E)` 得到观测者系流量密度，单位为微央斯基。
光变的 ``time_rest`` 为相对同一零点的时间除以 :math:`1+z`，
``target_flux`` 为对应能段在地球处的通量，``luminosity`` 单位为 :math:`\mathrm{erg\,s^{-1}}`。
``flux_error`` 可传每箱对称误差或 ``(err_minus, err_plus)`` 两组误差幅度。
误差仅按固定谱形和红移缩放，上限行的误差留空。需要完整误差时按时间箱传入联合样本。
上限保留原置信约定。时长换算仅校正时间膨胀，跨能段比较可能还需要重新测量时长。

公式依据 `Bloom、Frail 与 Sari（2001），式 2–7 <https://arxiv.org/abs/astro-ph/0102371>`_
和 `Tsvetkova 等（2017），第 4.3.2 节 <https://arxiv.org/abs/1710.08746>`_。
后者的 Konus-Wind 目录采用不同的静止系上界，复算时要按原文设置。
