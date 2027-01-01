快速开始
========

日常分析只需记住 ``import jinwu as jw``。在 Notebook 中输入 ``jw.`` 后按
Tab 查看补全，运行 ``help(jw.fit_lc)`` 查看参数。按任务查找函数见 :ref:`daily-api`。
旧代码可以继续从原模块导入。以下短名需要包含本次改动的 JinWu 源码或对应的新版本。

在仓库根目录运行 ``python docs/quickstart.py``，或在 Jupyter 新内核中执行
``%run docs/quickstart.py``。也可以在 VS Code 逐段运行
:download:`快速入门脚本 <quickstart.py>`。脚本优先使用所在仓库的源码，
只对当前 Python 进程生效。单独下载脚本时，请先安装支持根包短名的版本。

先拟合一条光变
--------------

这段示例用模拟的净计数率，无需文件、网络或 HEASoft。时间单位为秒。
所有点具有相同的标准差，因此只传一个 ``error``，逐点误差也可以传数组。

.. code-block:: python

   import jinwu as jw

   time = [0, 1, 2, 3, 4]
   rate = [-0.2, 1.1, 1.9, 2.8, 4.1]
   fit = jw.fit_lc(time, rate, error=0.2, model="linear")
   print(fit.summary())
   parameters = jw.table(fit, units={"slope": "ct / s2", "intercept": "ct / s"})
   print(parameters)
   ax, residual = fit.plot(ylabel="Net rate (counts/s)")

查看 ``fit.params``、``fit.errors`` 和残差。``fit.plot()`` 对含零或负值的轴使用线性刻度。
拟合成功只表示优化器收敛且数值有限，仍需检查模型、边界与协方差。
复现旧拟合时，请保留相同的拟合方法和依赖版本，见 :doc:`usage/lightcurve`。
用 ``jw.save_figure(ax.figure, "lightcurve")`` 保存 PNG，同名图片会被覆盖。
用 ``jw.export_table(parameters, "parameters")`` 导出参数表，默认拒绝覆盖。
详见 :doc:`usage/results` 和 :doc:`usage/lightcurve`。

从一个能谱开始
--------------

如果已有源谱，在下例中替换路径与观测者系能段。``spectrum`` 在新目录或空目录中
准备副本，使用源谱指向的同目录响应、背景和 ARF。文件位置有变化时，显式传入
``response=``、``background=``、``arf=``。准备好以后可以多次扫描，无需重复准备。

.. code-block:: python

   import numpy as np
   import jinwu as jw

   spec = jw.spectrum("source.pha", band=(0.5, 4), outdir="prepared")
   result = jw.scan(spec, alpha=-1.8, beta=-2.3, epeak=np.geomspace(0.1, 3000, 161))
   print(result.best_fit, result.boundary)
   print(result.limits(delta_stat=2.706, log=True))
   result.plot(delta_stat=2.706)

标量固定，递增数组扫描。例如将 ``alpha`` 改为 ``[-1.9, -1.8, -1.7]``
就能画二维图。联合分析时，把 ``spec`` 换成同一时段的独立谱列表。
这里演示无吸收 Band 谱，能量单位为 keV。区间端点 ``None`` 表示该端未闭合。
示例阈值没有自动对应的置信度。详见 :doc:`usage/spectral_profiles` 和 :doc:`usage/spectral`。

计算 GRB 本征物理量
--------------------

已有去吸收的能量流量对时间的积分（fluence，erg/cm²）及同一时段的谱形时，
可以直接传入参数。下面是模拟数据，``observer_band`` 指测量所在的观测者系能段，
默认目标能段为静止系 1–10000 keV。

.. code-block:: python

   import jinwu as jw

   burst = jw.energetics(
       redshift=2, observer_band=(10, 1000), fluence=2e-6,
       alpha=-1, beta=-2.3, epeak=150,
   )
   print(burst.samples["epeak_rest", "eiso", "extrapolated_fraction"])

同一批后验样本可以按列等长传入，保留样本间的配对。读取已有链、
指定其他能段与计算峰值光度见 :doc:`usage/energetics`。

深入了解 FITS 产品
--------------------

把下面的文件名替换成观测产品路径。源、背景、RMF 与 ARF 应来自同一观测和正确提取区域。

.. code-block:: python

   import numpy as np
   import jinwu as jw
   from jinwu.io import channel_mask_from_ebounds
   from jinwu.ogip.base import EnergyBand
   from jinwu.ogip.datasets import netdata

   pha = jw.read_pha('source.pha')
   rmf = jw.read_rmf('source.rmf')
   arf = jw.read_arf('source.arf')
   src = jw.read_lc('source.lc')
   bkg = jw.read_lc('background.lc')
   print(pha.exposure, len(pha.channels))

PHA 缺少 EBOUNDS 时，从对应 RMF 读取通道能量定义。

.. code-block:: python

   band = EnergyBand(emin=0.3, emin_unit='keV', emax=2.0, emax_unit='keV')
   ebounds = pha.ebounds
   if ebounds is None:
       if any(x is None for x in (rmf.channel, rmf.e_min, rmf.e_max)):
           raise ValueError('需要带 EBOUNDS 的匹配响应')
       ebounds = (rmf.channel, rmf.e_min, rmf.e_max)
   if not np.array_equal(ebounds[0], pha.channels):
       raise ValueError('PHA 与 EBOUNDS 通道顺序不一致，应先按编号映射')
   mask = channel_mask_from_ebounds(ebounds, band)

掩膜按 EBOUNDS 通道顺序返回，应用到 PHA 前核对通道编号与长度。
ARF 的能量网格描述有效面积，不能替代探测器通道定义。

源减背景
------------

对于时间箱和曝光比例严格对齐的两个文件，可直接使用 ``jw.net_lc``。
这里的 ``alpha`` 是已核实的背景计数率缩放，示例值请替换为实际测量。

.. code-block:: python

   net = jw.net_lc('source.lc', 'background.lc', alpha=0.1)
   print(net.net_rate, net.net_error)

若已有光变对象，``netdata`` 可在计数空间处理缩放和重分箱。两种入口的缩放定义
与对齐要求见 :doc:`usage/ogip`。

.. code-block:: python

   # 先确认 time、bin width、GTI 与计数/计数率约定一致
   net = netdata(src, bkg)
   # 有经验证的源/背景缩放时，可显式给 ratio
   # net = netdata(src, bkg, ratio=0.1)

不要把负净计数裁成零。自动缩放依赖产品元数据；曝光不均匀、GTI 不一致或已扣背景的
数据需要单独检查，具体见 :doc:`usage/ogip` 和 :doc:`usage/time_gti`。

进入仪器流程
------------

``import jinwu as jw`` 只需要核心包。装好 EP 插件后，``jw.ep.observe`` 就是
``from jinwu.ep import observe`` 取到的函数。装好 Fermi 插件后可以访问
``jw.fermi.gbm``。各插件分别安装，首次访问才加载，见 :doc:`installation`。

WXT 的可恢复流程示例、区域审批、阶段与产物见 :doc:`usage/ep_wxt_fxt`。
Swift、GBM 与 GW 的输入要求见 :doc:`pipelines`。
能谱从 :doc:`usage/spectral` 开始；需要 BXA 时使用 :doc:`usage/bxa_fitting`。
所有接口定义可从 :doc:`api` 查询。
