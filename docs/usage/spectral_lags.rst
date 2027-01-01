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
以下窗口仅作示例，须按本次观测检查 ``pointing.duration["t0"]``。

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

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   on = np.full((3, 32), 10)
   for row, peak in zip(on, (16, 12, 18)):
       row[peak-1:peak+2] += [200, 500, 200]

   result = jw.lags(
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

多尺度 MCCF
------------

改变普通 CCF 的分箱会同时改变每箱计数、分箱起点的影响和时滞搜索步长。
用 ``mccf`` 可在同一份细网格计数上改变积分窗宽，保持搜索步长固定。
先选定要比较的尺度、时窗和背景。下面仍用 NaI 6，原始计数每箱 5 ms，
比较 50、100 和 150 ms 的积分窗。已有 100 ms 的计数无法恢复 5 ms 的信息，
这时需要从事件重新分箱。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   from jinwu.fermi.gbm import gbm_spectral_lags
   from jinwu.timing import mccf, calibrate_lags
   from jinwu.plotting.lags import plot_lag_stability, plot_lag_energy

   native = gbm_spectral_lags(
       "glg_tte_n6_bn160625945_v00.fit",
       time_edges=np.linspace(180.6, 215.7, 7021) * u.s,
       background_intervals=[[145, 175], [235, 265]] * u.s,
       bands=[[10, 25], [25, 50], [50, 100], [100, 200],
              [200, 400], [400, 800]] * u.keV,
       max_lag=6 * u.s, reference=0, background="linear",
       n_simulations=1000, seed=20261226,
   )
   scan = mccf(native, widths=[50, 100, 150] * u.ms, lag_step=5 * u.ms)
   print(scan.scales["band", "width", "status", "lag", "gain", "selected"])
   print(scan.pairs["band", "lag_min", "lag_max", "lag_span", "same_sign"])

   # 本例预先计划三台探测器，每台五对。只计划当前五对时可省略 family_size。
   fit = calibrate_lags(scan, smoothing=100 * u.ms, n_simulations=9999,
                        seed=271228, family_size=15)
   print(fit.pairs["band", "width", "lag", "p_zero", "p_family", "direction",
                   "scale_status", "span_low", "span_high"])
   print(fit.intervals[fit.intervals["band"] == 4])
   ax = plot_lag_stability(fit, band=4)
   ax.figure.savefig("lag_width.png", dpi=180)
   ax = plot_lag_energy(fit)
   ax.figure.savefig("lag_energy_multiscale.png", dpi=180)

``native`` 也可以是 ``wxt_spectral_lags``、``spectral_lags`` 或
``SpectralLagResult.read`` 的结果。窗宽和搜索步长均为原始箱宽的正整数倍，
两者无需互为整数倍。实际搜索范围取原 ``max_lag`` 内的完整步长，
在最大的位移处每个相位还须有至少两个重叠窗。

滑窗与峰位
^^^^^^^^^^

令一个积分窗覆盖 M 个原始箱。每次前进一个原始箱，只保留完整的窗，
将窗内净计数之和除以活时间之和。按起点对 M 取余划分相位。
每个相位单独减去其完整时间序列的均值，除以该相位的二范数，
再按时间顺序交错排列为比较带 Y 和参考带 X。对位移 k 计算

.. math::

   C_M(k) = M^{-1}\sum_i Y_i X_{i+k}.

这里 k 的单位是原始箱。窗外补零，不循环移位。取相位平均后再找峰。
这一做法沿用 `Li 等 (2004) 式 11 <https://arxiv.org/pdf/astro-ph/0407458#page=5>`_
的相位平均，明确采用完整相位归一化、活时间修正和有限窗边界。
峰位沿用三点二次插值。有限时间窗内减均值会使部分瞬变的峰向零偏移。
对于已扣背景的孤立脉冲，可预先指定 ``subtract_mean=False``，
保留每个相位的净率基线。此时 M 为 1 且步长等于原始箱宽时，相关曲线还原普通 CCF。
两种定义测到的都可能随脉冲演化而变化。使用时要区分相关峰和输入的物理平移量。

例如在同一相位内平移一个完整积分窗，若移出重叠区域的两个端点原本都是零，
减均值后，相关分子相对零位移的增量会额外减去两带均值的乘积。
对较宽的亮脉冲，该项可能超过平移带来的增益。
建议按实际曝光注入已知平移，先算无噪声峰，再分别检查对峰位和平移量的覆盖率。

``scales`` 每行对应一个能段对和一个积分窗宽，按对、从小到大的宽度排列，
与 ``ccf["ccf"]`` 的列一一对应。``peak_ccf`` 是离散最高值。
``gain`` 为插值峰高减零时滞处的相关值。每对自动选择增益最大的窗宽，
精确并列时选较短的窗。``pairs`` 保留所选结果及各宽度有效峰的范围。
``same_sign`` 只描述有效点估计在全部宽度上是否同号。
任一宽度的曲线未定义时不进行不完整的选窗。所选峰未过质量筛选时不改选其他宽度。

细网格上的恒定源检查可能漏掉较慢的变化。MCCF 单独用各宽度净率方差检验，
取每带最小的上尾秩，再和恒定源模拟中同样取最小值的结果比较，包含并列值。
``bands["multiscale_tail"]`` 使用原计数测量的模拟次数和种子，
仍要求不大于 0.01，且净计数信噪比不小于 3。

联合模拟与选择后的检验
^^^^^^^^^^^^^^^^^^^^^^

将完整的 ``scan`` 交给 ``calibrate_lags``，在检验之后再选行。
每次模拟都在互不重叠的原始时间箱上抽取各带 ON 和 OFF 泊松计数，
再生成所有相位、积分窗宽、时滞和能段对。设 K 表示从原始净计数到各窗净率的映射，
V 表示原始净计数的协方差，窗间的协方差为 :math:`K V K^{\mathsf{T}}`。
同一个时间背景窗、参考能段和重叠光子在每次模拟中只抽一次。
直接对各个滑窗独立抽样会丢失上述相关性。

* ``smoothing`` 是预先给定的高斯标准差。按带分别平滑净计数和活时间再相除，
  截去负率，保持每带非负的积分净计数。也可改传独立模型 ``source_rate``，
  形状为能段数乘原始箱数，单位为 ``u.ct / u.s``。二者只能给一个。
  ``off_mean`` 可指定原始 OFF 格上的期望计数，单位为 ``u.ct``。
  默认用实测 OFF，估计模板时空间 OFF 同步平滑。
* 默认零假设采用所有能段合并的同一形状，按带缩放至各自的预期源计数。
  这个假设比各带有零时滞更强。也可传入形状不同的 ``null_rate``，
  其维度和单位与 ``source_rate`` 相同，在每个受检尺度都须有唯一的零时滞峰。
* 每条曲线的损失为插值峰高减候选位置的高度。最高格及相邻两点之间用抛物线，
  其余相邻格之间用直线。源模型在各尺度的无噪声插值峰处计算损失，
  零模型在零时滞处计算损失。每次都重搜正负时滞，并取所有宽度的最大损失。
  因而零模型的统计量重现了最大增益选窗。源模型的同时置信集合覆盖预先列出的宽度，
  可在选窗后读取相应的一行。选择后使用同时推断的原则见
  `Berk 等 (2013) <https://arxiv.org/abs/1306.1059>`_。
* 估计模板时，为防平滑抹掉竞争峰，另抽一份独立计数。若其峰落在本次最高格
  及左右一格以外，损失取无噪声峰与该重复峰处的较大值。
  这是 JinWu 的经验保护措施，可能牺牲检出率。无定义的相关曲线按最坏损失计，
  不对模拟按观测质量筛选后重算分母。有效峰不足 80%、模拟峰无方差或
  无噪声源模型没有唯一内部正峰时，不给对应宽度的区间和 p 值。

结果判读
^^^^^^^^

* ``p_fixed`` 忽略其他宽度，只用于诊断选窗的影响。``p_null`` 和 ``p_profile``
  分别来自零模型和源模型，均已计入宽度搜索。``p_zero`` 取二者的较大值。
  ``p_family`` 再按全部计划能段对做 Bonferroni 校正。
  ``p_family <= 1 - confidence`` 时拒绝零时滞，恰好相等时也拒绝。
  ``p_null_family`` 只采用指定的零模型。不要从这些值中挑最小的报告。
* 用 B 次模拟中损失不小于观测增益的次数 b，取 :math:`(b+1)/(B+1)`。
  ``p_mc_low``、``p_mc_high`` 用两个 97.5% 的 Clopper–Pearson 区间给出
  ``p_zero`` 至少 95% 的模拟误差范围，条件为模型固定。
  ``pairs.meta["resolution_limited"]`` 提醒模拟分辨率能否支持整组拒绝。
  不从有限的模拟次数外推极小的尾概率。
* 反演同一个检验得到 ``intervals``。保留多峰分段，``selected`` 标出自动选择的宽度。
  ``direction`` 只有在所有宽度的整组置信集合均严格同向时才给出正或负。
  ``span_low`` 和 ``span_high`` 是从各尺度的整组集合分别取一个峰时，
  最大时滞减最小时滞可能达到的最小和最大值，单位秒。
  ``scale_status="different"`` 表示这些集合没有共同峰位。
  ``compatible`` 表示仍容许共同峰位，无法证明时滞恒定。
  单一宽度或资料不全时不估计跨度区间。
* ``simulations`` 各列矩阵沿用 ``scales`` 的行顺序。
  在源模型重复观测下，``selected`` 标记每次选窗，``selection_fraction``
  是质量筛选前各宽度胜出的频率，无法替代质量检查。
  ``lag`` 可用于检查峰位之间的相关性。
  观测模板估计、固定曝光和背景模型使校准依赖具体假设。
  若事后又选择起止时间、时滞步长、减均值约定或平滑宽度，必须另行模拟整个选择过程。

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
