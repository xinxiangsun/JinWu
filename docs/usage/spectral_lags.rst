多能段时滞
==========

用同一次观测中互不重叠的能道，比较单个辐射时段在不同能量下的光变。
**正时滞表示参考带晚到**。例如低能参考带的峰比高能带晚 0.2 s，
相同形状下应得到 +0.2 s。结果是观测者系计数率的时间位移。
能谱演化和多个脉冲都可能改变相关峰，不能直接解释为光子传播时间。

GBM 触发 TTE
------------

以下示例使用 GRB 160625B 的 NaI 6。时间秒数相对 FITS 中的 ``TRIGTIME``。
以 ``reference=0`` 选择第一个能段，每个能段与它比较一次。
改成 ``reference=None`` 会按输入顺序给出全部不重复的能段对，六段共 15 对。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   from jinwu.fermi.gbm import gbm_spectral_lags

   result = gbm_spectral_lags(
       "glg_tte_n6_bn160625945_v00.fit",
       time_edges=np.linspace(180.6, 215.7, 352) * u.s,
       background_intervals=[[145, 175], [235, 265]] * u.s,
       bands=[[10, 25], [25, 50], [50, 100], [100, 200],
              [200, 400], [400, 800]] * u.keV,
       max_lag=6 * u.s, reference=0, background="linear",
       n_simulations=4000, seed=20261226,
   )
   print(result.bands)
   print(result.pairs["band", "status", "lag", "mc_q16", "mc_q84"])

每份 TTE 独立读取 ``EBOUNDS``，只用完整落在请求范围内的道。
若一条道跨越相邻能段边界，两段都跳过它。这样可避免共享光子造成的零延迟自相关。
``bands`` 表保留请求区间、实际能道及能量边界。死时间由 ``EVT_DEAD`` 和
``EVTDEDHI`` 乘以各箱全部普通和溢出事件数得到。溢出道 127 不参与信号选道。
模拟固定实测活时间，未模拟电子学死时间引起的事件间相关。

默认 ``linear`` 对源窗前后各一个 OFF 窗口估计计数率，按窗口中心线性插值，
乘源时间箱的活时间。窗口内近似均匀曝光。若改用 ``constant``，
将一个或多个独立 OFF 窗口的计数与活时间分别合计。先检查 OFF 窗口是否受源污染，
比较 ``off_by_window``、``off_live_s`` 及两个 OFF 窗口的
``off_difference_sigma``。该量用有符号 Li & Ma 统计量表示，正值表示前一窗更亮。
这项检查不能证明窗间背景线性。源窗和 OFF 窗口均须位于有效 GTI 内。

WXT 选区事件
-------------

已有 WXT 指向观测时，使用 :doc:`ep_wxt_fxt` 中构建的 ``job``。
以下窗口示例适用于 EP260119a，须按本次观测检查 ``pointing.duration["t0"]``。

.. code-block:: python

   from jinwu.ep.wxt import wxt_spectral_lags

   pointing = job.run(until="duration", resume=True)
   result = wxt_spectral_lags(
       pointing, time_edges=np.linspace(-10, 140, 301) * u.s,
       max_lag=30 * u.s, n_simulations=2000, seed=43,
   )

默认使用提取时的 soft 和 hard 道，也可传入多个互斥的
``bands=[[0.5, 1], [1, 1.4], [1.4, 4]] * u.keV``。
若本次响应将 PI 399 定义为 3.99–4.00 keV、PI 400 定义为
4.00–4.01 keV，则 4 keV 上限包含前者、排除后者。
自定义能段必须在原事件的 full 道范围内。计数按同一时间箱的源和背景区域分别读取，
沿用已核对的曝光图缩放因子。源、背景须覆盖每个时间箱。
事件窗口全用左闭右开区间，最后一箱也不包含终点。与独立提取的
T90 或 T100 谱对照时，注意 XSELECT 终点事件及实际窗口的差别。

改变时间窗、分箱或搜索范围可以直接复用 ``pointing``。时滞分析是独立步骤，
不会修改原流水线的计时、拟合或报告缓存。

已有分箱计数
------------

``jinwu.timing.spectral_lags`` 接收同一时钟下的原始 ON/OFF 计数。
每行一个能段，共用等宽连续的时间箱和逐箱正曝光。下例构造三段测试脉冲。

.. code-block:: python

   from jinwu.timing import spectral_lags

   on = np.full((3, 32), 10)
   for row, peak in zip(on, (16, 12, 18)):
       row[peak-1:peak+2] += [200, 500, 200]

   result = spectral_lags(
       on, off_counts=np.full_like(on, 50), alpha=0.2,
       time_edges=np.arange(33) * 250 * u.ms,
       bands=[[1, 2], [2, 3], [4, 6]] * u.keV,
       exposure=np.full(32, 0.25) * u.s, max_lag=2 * u.s, seed=45,
   )
   np.testing.assert_allclose(result.pairs["lag"], [1.0, -0.5])

空间背景以 ``alpha`` 将同箱 OFF 缩放到 ON，允许每个能段给出不同的固定比例。
时间背景则传 ``off_weights``，形状为背景窗口数乘以时间箱数。
``off_counts @ off_weights`` 给出各 ON 箱的预期背景计数。
一个 OFF 窗口的噪声由所有使用它的时间箱共享，计算总背景方差时先将这个窗口的
权重按时间求和再平方。不要将净率、已扣背景的计数或拟合出来的背景直接当作原始计数。
事件入口核验 GTI，直接传数组时需调用者事先核验时钟、GTI 和能道一致性。

方法与质量检查
----------------

按 `Bernardini 等 2015 式 1 <https://arxiv.org/abs/1410.5216>`_
计算不减样本均值的线性互相关。令 r 为参考带、y 为比较带，
两者均为扣背景的计数率。每个整数位移 k 取重叠部分的
``sum(y[i] * r[i+k])``，除以两条完整曲线的二范数之积。
使用零填充 FFT 防止首尾相接。搜索 ``max_lag`` 内的网格，
在唯一正的内部最高点及左右邻点上做二次插值得到 ``lag``。
未将拟合整个相关包络的高斯中心用作峰位。

每次以各箱实测 ON 和 OFF 为泊松均值重新抽样，复用同一次各带抽样计算所有能段对。
``mc_q16``、``mc_q50``、``mc_q84`` 是有效峰位置的模拟分位数，
反映给定时窗、分箱和背景模型下的散布，未经置信区间覆盖率校准。
实测峰位置可能落在分位区间外。``simulations`` 表每行是一次完整模拟，
可用于检查共享参考带带来的相关性。

下列是保守的工程筛选，未校准为时滞显著性或多重检验门槛。
未通过的能段对保留相关曲线，``lag`` 和分位数置为 NaN。

* ``weak_signal`` 表示任一能段的积分净计数除以传播后的计数噪声小于 3。
* ``flat``、``nonpositive``、``tied_peak`` 和 ``edge_peak``
  分别表示平坦光变、无正峰、并列最高点、最高点位于搜索边界。
* ``no_variability`` 表示某一带的净率方差与恒定源相容。
  恒定源按非负的平均净率和实测活时间生成，背景按实测 OFF 模型生成。
  ``constant_tail`` 为模拟方差不小于实测值的加一修正比例，超过 0.01 时拦截。
  这是对恒定源的诊断，不能检验时滞是否为零。
* ``unstable`` 表示得到唯一正内部峰的模拟不足 80%。
  ``valid_fraction`` 和 ``edge_fraction`` 记录有效峰、边界峰占全部模拟的比例。

``ok`` 表示可计算峰位。还要检查 ``second_shift``、``second_ccf`` 和
``near_fraction``，后者为模拟离散峰位于原最高点或左右各一箱的比例。
多峰时建议改变时间箱宽度、源窗和背景窗做对照，避免将不同脉冲的相对权重解释成单一延迟。

置信区间与非零时滞检验
----------------------

用已经测好的结果独立计算，直接传入内存对象或从原来的五张表恢复。
无需重抽事件、重跑流水线或重新模拟峰位。

.. code-block:: python

   from jinwu.timing import infer_spectral_lags

   inferred = infer_spectral_lags(result, confidence=0.95)
   print(inferred.pairs["reference", "band", "status", "lag",
                        "p_zero", "p_family", "reject_zero"])
   print(inferred.intervals)

目标是给定时间窗、分箱和搜索范围内，**期望净计数率曲线** 的互相关最高峰，
沿用整数位移和三点二次插值。单位为观测者系秒，正值表示参考带晚到。
分箱过粗、脉冲形状随能量改变、峰在窗外或有多个脉冲时，峰位可能偏离物理平移量。

* ``p_zero`` 为单对能段的近似双侧 p 值，检验该峰是否位于零时滞。
  ``p_family`` 在所有预先计划的能段对上做 Bonferroni 校正。
  ``reject_zero`` 使用校正后的 p 值和 ``1 - confidence``。
  ``sigma`` 和 ``sigma_family`` 为对应双侧高斯等效值。极小的 p 值有数值下限
  ``pairs.meta["p_floor"]``。普通规模的模拟无法验证极端尾概率。
* 默认比较数为本次请求的全部能段对，含未通过质量筛选者。
  如果预先计划同时分析三台探测器，每台五对，请为三个结果分别传
  ``family_size=15``。该校正允许共享参考带。事后选择时间窗、箱宽或背景模型
  带来的试验次数仍需另外考虑。
* ``intervals`` 逐段保存 ``low``、``high``，``scope`` 为 ``pair`` 或
  ``family``，分别表示单对区间与整组同时区间。``ci_parts``、``family_parts``
  是各自的分段数。``ci_low`` 至 ``ci_high`` 及 ``family_low`` 至
  ``family_high`` 只给出最外侧端点。**判断是否包含零要查各段** 。
  例如负、正两个独立峰都可能成立，零仍可被排除，此时不能确定时滞的方向。
* ``ci_limited`` 或 ``family_limited`` 表示集合触及实际搜索边缘，端点受限。
  测量未通过质量筛选时保留原状态。最高点相邻位移没有可估计的斜率噪声时
  标记 ``zero_variance``，保留峰位。两种情况下均不给区间和 p 值，
  ``reject_zero`` 为缺失，无法判断时滞是否为零。

统计假设与算法
^^^^^^^^^^^^^^

假设不相交能段的原始 ON、OFF 是独立泊松计数，活时间已知，背景投影无偏。
空间背景逐箱传播 ON 和按比例缩放的 OFF 方差。时间背景将同一控制窗的
泊松方差投影到所有箱，保留非对角协方差。未包括背景模型偏差、死时间模型误差、
跨仪器时钟误差或系统误差。小计数时正态近似和筛选后的覆盖率均需用注入另行检验。

设 X、Y 是参考带与比较带的净率，P 为零填充平移矩阵。各位移的归一化因子相同，
可直接比较未归一化得分 :math:`S_k=X^T P_k Y`。对任意得分差对应的矩阵
:math:`A=P_j-P_k`，用两带的协方差估计 :math:`V_X,V_Y` 计算

.. math::

   T = \mathrm{tr}(A^T V_X A V_Y), \qquad
   \widehat V = Y^T A^T V_X A Y + X^T A V_Y A^T X - T .

两个二次型各含一份乘积噪声，因此减去一份 T。噪声估计波动时用 T 作为方差下限。
独立随机变量乘积的标量情形见
`Goodman (1960) <https://doi.org/10.1080/01621459.1960.10483369>`_。

对每个候选格点 k，检验它能否是期望最高点。实测最高点从 K 个格点中选出，
故得分差的单侧正态尾概率按 K−1 个可能的竞争格点校正。格内偏移
:math:`q\in[-1/2,1/2]` 再检验抛物线斜率是否为零，

.. math::

   D_k(q) = (S_{k+1}-S_{k-1})/2 + q(S_{k+1}+S_{k-1}-2S_k).

按 `von Luxburg 与 Franz (2009) <https://arxiv.org/abs/0711.0198>`_
介绍的 Fieller 思路反演线性组合检验，直接求解二次不等式，避免除以不确定的曲率。
JinWu 将单对错误预算的 10% 给格点检验、90% 给双侧斜率检验，保留两者都接受的
全部候选时滞。零时滞的组合 p 值取两个 p 值分别除以预算比例后的较小值，上限为 1。
预算划分与格点检验是本实现的选择。区间与检验都采用近似分布，不能保证任意光变的覆盖率。

保存与绘图
----------

.. code-block:: python

   from jinwu.timing import SpectralLagResult
   from jinwu.plotting.lags import plot_spectral_lags, plot_lag_energy

   result.write("lag_run")
   saved = SpectralLagResult.read("lag_run")
   fig = plot_spectral_lags(saved)
   fig.savefig("lag_run/diagnostic.png", dpi=180)
   ax = plot_lag_energy(saved)
   ax.figure.savefig("lag_run/lag_energy.png", dpi=180)
   inferred = infer_spectral_lags(saved)
   inferred.pairs.write("lag_run/inference.ecsv")
   inferred.intervals.write("lag_run/intervals.ecsv")
   ax = plot_lag_energy(inferred)
   ax.figure.savefig("lag_run/lag_confidence.png", dpi=180)

五份 ECSV 分别保存能段、光变、能段对、相关曲线和联合模拟。
默认禁止覆盖。相关曲线的实心点和空心点标记最高峰和次峰。
时滞–能量图的阴影是参考带，横线表示真实能道覆盖，竖线表示模拟分位区间。
选择全部能段对时，可通过 ``plot_lag_energy(saved, reference=1)``
改用另一个参考带，并相应反转时滞符号。
传入 ``LagInference`` 时竖线改画整组同时置信集合，各段分别显示，
三角形标出触及搜索边界的端点。
