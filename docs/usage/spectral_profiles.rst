谱峰能量与联合似然扫描
======================

想判断观测者系 :math:`E_{\rm p}` 是否受数据约束，可以先固定高能指数，
扫描低能指数与谱峰，然后查看不同低能指数下的上界。
``profile_scan`` 支持一个谱或多台探测器的独立计数谱。
各谱保留自己的响应、曝光、背景和选道，共享一个非负的连续谱归一化。
只用内置连续谱和本地响应时，核心包即可运行。

从已准备的能谱开始
------------------

沿用 :doc:`spectral` 中的 ``prepare_spectra`` 或 ``prepare_ogip_spectrum``。
下例的 ``spectra`` 可以是一份 ``PreparedSpectrum``、一份 ``PreparedJointSpectrum``，
或同一源、同一时段的谱列表。请先对齐时间系统、GTI 和观测区间，检查交叉定标，
避免重复加入同一份计数。程序不根据触发名自动判断时间重叠。

.. code-block:: python

   import numpy as np
   import astropy.units as u
   import jinwu as jw

   result = jw.scan(
       spectra, alpha=[-1.9, -1.8, -1.5, -1.0], beta=-2.3,
       epeak=np.geomspace(0.1, 3000, 161) * u.keV,
   )
   print(result.best_fit, result.boundary)
   print(result.metadata["warnings"])
   print(result.limits(delta_stat=2.706, log=True))
   print(result.limits(at={"alpha": -1.8}, delta_stat=2.706, log=True))

``jw.scan`` 将标量作为固定参数，递增数组按写入顺序作为扫描轴。
默认模型是 Band，``model="band"`` 和 ``model="grbm"`` 等价。
已有 ``grid``、``fixed`` 字典时可继续调用 ``jinwu.spectral.profile_scan``。
``result.plot()`` 会按剩余维数绘制一维曲线或二维等高线，更多维可用 ``at`` 指定切片。
``profile()`` 和 ``limits()`` 默认使用唯一待扫描的轴，多轴时优先选择 ``epeak``。

``best_fit`` 是网格中唯一的最优点。存在并列最优点或源振幅为零时返回 ``None``。
``boundary`` 记录最优点碰到的各轴边界。``interval=(start, stop)`` 可记录共同的
秒单位分析窗，程序不会重新截取事件或用墙钟时长代替活曝光。

如何读区间
----------

每个网格点都会连续优化归一化并求各自的背景极大似然。
``statistic`` 采用相对饱和模型的偏差统计量，``delta_stat`` 为
:math:`2(\ln L_{\rm max}-\ln L)`。未固定的其他谱形轴只在给定网格上寻优。
``at`` 中的值须在网格内出现，固定后以该切片自己的最优点为零点。
不加 ``at`` 时以全网格最优点为零点。

.. code-block:: python

   curve = result.profile("epeak")
   print(curve[curve["local_minimum"]])
   bounds = result.limits_by("epeak", by="alpha", delta_stat=2.706, log=True)
   print(bounds["alpha", "region", "lower", "upper", "delta_from_global"])

* ``limits`` 给出所有低于或等于所选阈值的连通区间。默认在参数坐标上线性插值，
  ``log=True`` 在对数坐标上插值，适用于正值网格。
* ``(None, hi)`` 表示只找到高端交点，``(lo, None)`` 表示只找到低端交点。
  ``(None, None)`` 表示两端都没有闭合。表中相应端点带掩码。
  多个区间分行列出，``delta_from_global`` 衡量固定该参数损失的拟合优度。
* ``local_minimum`` 标记一维曲线上的局部极小值，包括平台和单侧边界极小值。
  先加密极值和阈值附近的网格，再向未闭合的方向拓展，核对结论是否稳定。
* 示例中的阈值是显式选择的统计量差。弱信号、参数触边或谱峰不可辨识时，
  不能直接给它标上固定置信度。若要报告覆盖率，需模拟相同的响应、选道、
  背景和搜索流程。此处也不对源强做后验积分。

输入计数与背景
--------------

对准备好的文件，程序读取 ``grouped_pha`` 及 ``background_pha``。
要求 Poisson 源区计数、明确的 ``POISSERR``、正的标量 ``BACKSCAL`` 和曝光，
以及单位 ``AREASCAL``。按源谱 ``GROUPING`` 选完整的谱组，组中任一道在任一谱的
``QUALITY`` 非零时舍弃整组。已按能段分组的产品遵循其通道范围。其他产品依照
``channel_rule`` 选择整组，未指定时使用正交叠。保留全部入射能量行。
Poisson 背景使用原始 OFF 计数，比例为源区与背景区 ``EXPOSURE × BACKSCAL`` 之比。
Gaussian 背景用同一比例换算到源区计数，独立 ``STAT_ERR`` 在组内按方差相加。
缺失或无效的误差需先处理。

已核实的坏道可以在 ``prepare_ogip_spectrum`` 中用 ``exclude_channels`` 指定。
接受整数道号列表或道号到原因的字典，例如 ``exclude_channels={42: "bad background error"}``。
数字是示意的 ``CHANNEL`` 标签，与行号无关。只能排除完整的谱组。
输出副本保留原有非零标记，新增坏道记为 ``QUALITY=5``，原因写入 ``HISTORY``
和准备诊断。默认仍检查 PHA 与响应的能量边界。显式排除时，只有源和背景原来
都标坏的指定道才可额外放过占位能量边界，正常道的冲突仍然报错。
参见 `GRPPHA 的坏道约定 <https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/help/grppha.html>`_。

对于已经核过选道和曝光的数组，使用 ``ScanSpectrum``。下例的 ``obs`` 为
``UpperLimitObservation``，含全响应对应的布尔 ``metadata["channel_mask"]``、
按该顺序选取的计数、以秒为单位的 ``exposure_s`` 和单矩阵 ``response_path``。

.. code-block:: python

   from jinwu.spectral import ScanSpectrum

   detector = ScanSpectrum(
       obs, energy_band=(15, 5000) * u.keV,
       background_likelihood="poisson_gaussian_profile",
       matrix_includes_area=True,
   )
   joint = jw.scan(
       [spectra, detector], alpha=-1.8, beta=-2.3, epeak=np.geomspace(1, 1000, 61),
   )

这里 ``spectra`` 取一份与 ``detector`` 独立的已准备谱。数组入口按原生道折叠，
显式掩码优先于能段。没有掩码时选与能段有正交叠的响应道。
扫描中不能传入固定的 ``unit_source_counts``。
计数和曝光可带 ``u.ct`` 和 ``u.s`` 单位。背景协方差可带 ``u.ct**2``。
用 ``fractional_background_systematic`` 添加逐道独立的额外背景误差时，
不要把同一项重复计入输入的标准差或协方差。

.. list-table::
   :header-rows: 1

   * - 背景似然
     - ``obs`` 中的量
   * - ``poisson_onoff``
     - 原始 ``background_counts`` 与正的 ``alpha``，此处的比例与 Band 低能指数无关
   * - ``known_background``
     - 源区已知的非负背景期望 ``background_model``
   * - ``poisson_gaussian_profile``
     - 源区 ``background_model`` 与 ``background_sigma`` 或 ``background_covariance``，分别以计数和计数平方表示

带符号的净计数率请用 :doc:`upperlimits` 或 :doc:`stacking` 中的 Gaussian 净率接口。
多矩阵 RSP2 须先选择或构造与时间窗对应的单个响应。
若单个探测器的响应已含有效面积，不再乘 ARF。

谱形、吸收和单位
----------------

``grid`` 和 ``fixed`` 的键不区分大小写，输出用小写。所有能量都在观测者系，
裸数按 keV 解释。``norm`` 是光子谱系数，单位为 photon cm⁻² s⁻¹ keV⁻¹。

.. list-table::
   :header-rows: 1

   * - 模型
     - 参数与约定
   * - ``grbm``
     - ``alpha``、``beta`` 与 ``epeak`` 或 ``e0``。100 keV 枢轴的连续 Band 谱，与 :doc:`energetics` 共用参数换算
   * - ``cutoffpl``
     - ``photon_index`` 和 ``ecut`` 或 ``epeak``，采用 1 keV 幂律系数
   * - ``powerlaw``
     - ``photon_index`` 为 :math:`N(E) \propto E^{-\Gamma}` 中的 :math:`\Gamma`
   * - ``bknpower``
     - ``gamma1``、``gamma2`` 和 ``ebreak``，断点处连续，采用低能支的 1 keV 幂律系数

Band 的 :math:`E_{\rm p}=(2+\alpha) E_0` 要求 :math:`\alpha>-2` 和 :math:`\beta<-2`。
转折低于 1 keV 时仍使用连续谱，与部分 XSPEC 版本的 ``grbm`` 行为可能不同。
截断幂律的谱峰要求 :math:`\Gamma<2`。使用 ``e0`` 或 ``ecut`` 时，尺度能量本身不保证有谱峰。

默认无吸收。可以传入 ``transmission(energy_keV)`` 在积分节点求值，
也可以用 ``bin_transmission(lo_keV, hi_keV)`` 指定每个入射能箱的透过率。
二者只选一种，均在扫描前计算。下例用 PyXspec 在能箱上计算固定吸收，
示例柱密度和红移请替换为自己的假设。代码显式设置当前 XSPEC 会话的丰度表。

.. code-block:: python

   import xspec
   from jinwu.integrations.xspec import XspecAbsorption

   xspec.Xset.abund = "wilm"
   absorption = XspecAbsorption(
       galactic_nh=2e20 / u.cm**2, host_nh=1e22 / u.cm**2, redshift=1.0,
   )
   absorbed = jw.scan(
       spectra, model="cutoffpl", epeak=np.geomspace(2, 800, 61),
       photon_index=1.3, bin_transmission=absorption,
   )

``profile_scan`` 和 ``prepare_response`` 默认 ``arf_mode="bin"``，
要求 ARF 和 RMF 的入射网格相配，每行使用对应有效面积。
``arf_mode="interpolate"`` 在 ARF 中心间插值，与原有 ``CallablePhotonModelPredictor``
的计算约定一致。默认每个入射能箱取 8 个
Gauss–Legendre 节点。窄峰、陡峭截断或尖锐吸收边附近需要提高阶数检查收敛性。

保存和出图
----------

.. code-block:: python

   path = result.write("peak.ecsv")
   saved = jw.ProfileScan.read(path)
   ax = saved.plot(at={"alpha": -1.8}, delta_stat=2.706)
   jw.save_figure(ax.figure, "peak_profile")
   ax = saved.plot_contour(levels=[1, 2.706, 6])
   jw.save_figure(ax.figure, "peak_contour")

ECSV 保留全部网格点、固定参数、归一化、统计量、输入与响应信息。默认拒绝覆盖。
计数输入的指纹对应选道、分组和背景缩放后的数组。能量轴采用对数刻度，
图中交点与 ``limits(log=True)`` 一致，阴影延伸到边界表示该侧未闭合。
读取结果和绘图不会重新拟合。
固定谱形下的源振幅和通量上限另见 :doc:`upperlimits`。

方法依据
--------

连续谱参考 `Band 等 1993 <https://scixplorer.org/abs/1993ApJ...413..281B/abstract>`_
和 `GDT 谱形实现 <https://astro-gdt.readthedocs.io/en/latest/_modules/gdt/core/spectra/functions.html>`_。
似然参考 `Cash 1979 <https://scixplorer.org/abs/1979ApJ...228..939C/abstract>`_、
`XSPEC 统计附录 <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSappendixStatistics.html>`_
和 `Anderson 等 2015 <https://arxiv.org/abs/1502.03081>`_。
吸收模型与能箱调用见 `TBabs 手册 <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelTbabs.html>`_
和 `PyXspec 模型函数 <https://heasarc.gsfc.nasa.gov/docs/software/xspec/python/html/modlevfunc.html>`_。
