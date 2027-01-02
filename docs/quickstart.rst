快速开始
========

先用 11 个点测脉宽、拟合光变、画残差并导出参数。请用 Python 3.11 或更高版本安装核心包。

.. code-block:: bash

   python -m pip install "jinwu>=0.7.1"

逐段运行下面的代码，或 :download:`下载 quickstart.py <quickstart.py>`。
脚本默认不写文件，运行时无需观测文件、网络或 HEASoft。

已有数据可以直接跳到 :ref:`用 jw.readfits 读文件 <quick-files>`、:ref:`源谱和响应 <quick-spectrum>`
或 :ref:`EP 观测号 <ep-local-observe>`。全部短名见 :ref:`daily-api`。

.. _quick-pulse:

测一次脉宽
----------

这是已经扣除背景的净计数率，单位为 count/s。时间从触发前 5 秒到触发后 5 秒，
每秒一个采样点。保留负的测量值。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 测量脉冲
   :end-before: # %% 拟合与残差

输出为 ``0.0 s 3.1 s``。可以直接用这组数检查结果。
最高点为 8 count/s，半高为 4 count/s。相邻采样点之间线性插值得到两个交点，
分别是 −1.5 s 和 1.6 s，相距 3.1 s。

* ``pulse.peak_time`` 是采样峰时。``pulse.rise_time`` 和 ``pulse.decay_time``
  分别为左半高到峰、峰到右半高的时间。
* 默认基线为零。未扣除背景时，先处理背景或用 ``baseline=`` 指定同单位基线。
  用 ``max_gap=`` 限制允许插值的时间间隔，单位为秒。
* 如果 ``pulse.status == "incomplete"``，至少一侧的半高交点没找到。
  此时 ``pulse.fwhm`` 为 ``None``。这个测量本身不估计误差。

.. _quick-fit:

拟合光变并检查残差
------------------

继续使用同一条光变。这里每个样本的标准差都是 0.3 count/s。
各点精度不同时，``error`` 可传与 ``rate`` 等长的正数数组。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 拟合与残差
   :end-before: # %% 生成参数表

.. figure:: _static/quickstart-pulse.png
   :alt: 蓝色净计数率和误差棒、橙色高斯模型及下方的观测减模型残差
   :width: 100%

   上图保留了触发前的样本和负净率，下图给出同一时刻的观测值减模型值。

先看 ``fit.success`` 和 ``fit.message``，再检查残差、参数边界和误差。
本例中 ``fit.chisq`` 约为 9.38，``fit.dof`` 为 8。
拟合中心约为 0.084 s，与采样峰时 0 s 有小差别。高斯中心由全部采样点共同决定，
可以落在两个样本之间。高斯的 ``sigma`` 是模型标准差，脉冲的 ``fwhm`` 是实测半高全宽。

.. code-block:: python

   print(fit.param_names, fit.params)
   print(fit.evaluate(0.0))
   print(fit.residuals)

参数名与数值按相同顺序排列。``fit.evaluate(0.0)`` 给出触发时刻的模型净率，
``fit.residuals`` 与输入样本一一对应。

``jw.fit_lc`` 拟合各采样时刻的值。省略误差且数据中没有误差时使用等权拟合。
宽时间箱或不连续曝光需要按有效曝光积分时，见 :doc:`usage/lightcurve` 中的
``jw.fit_binned_lc``。若从终端运行，想弹出图窗可在有图形界面的环境中执行
``import matplotlib.pyplot as plt`` 和 ``plt.show()``。

.. _quick-export:

同一次拟合，生成图片和表格
--------------------------

``jw.table`` 将拟合结果整理为 Astropy 表，每个参数占一行。
裸数拟合没有携带单位，按数据含义用参数名补上。``minus``、``plus`` 是误差幅度。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 生成参数表
   :end-before: # %% 独立的源区与背景区计数示例

需要落盘时再运行下面三行。传文件名前缀，返回值是按格式索引的路径字典。

.. code-block:: python

   images = jw.save_figure(ax.figure, "results/pulse")
   files = jw.export_table(parameters, "results/parameters")
   print(images["png"], files["ecsv"])

* ``results/pulse.png`` 包含拟合和残差。同名图片会被覆盖。
* ``results/parameters.ecsv`` 保留数值精度，``.tex`` 是 AASTeX 表格片段，
  ``.mrt`` 是机器可读表格。导表默认拒绝覆盖。只要 ECSV 时传 ``formats="ecsv"``。

导出不同置信度、固定参数和上下限的例子见 :doc:`usage/results`。

.. tip::

   整段运行可在终端执行 ``python quickstart.py``，在 Jupyter 中执行 ``%run quickstart.py``，
   或在 VS Code 中按 ``# %%`` 分段执行。在仓库根目录执行 ``python docs/quickstart.py`` 时，
   脚本优先加载当前仓库源码。如需写文件，取消 ``jw.save_figure`` 和 ``jw.export_table`` 两行的注释。

.. _quick-snr:

已有计数，算一次显著性
----------------------

换一个独立例子，以下各段沿用 ``import jinwu as jw``。
源区共观测到 20 个计数（含背景），背景区观测到 80 个计数。
两者为独立 Poisson 计数，已知折算到源区的比例为 0.1。
这里要传入原始总数 20 和 80。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 独立的源区与背景区计数示例
   :end-before: # %% 另一个示例，已知红移和观测谱峰

输出 ``3.33`` 是给定区间和背景假设下的带符号显著性。
若手上的是源区背景期望及其高斯误差，改用 ``method="pg"`` 和 ``background_error=``。
若在多个时窗里挑出最高分，报告搜索显著性还需校准试验次数。见 :doc:`usage/significance`。

.. _quick-energy:

已有红移和谱形，计算 GRB 本征量
--------------------------------

只想换算谱峰能量和持续时间时，给观测者系的 keV、秒和红移即可。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 另一个示例，已知红移和观测谱峰
   :end-before: # %% 由能量注量和 Band 谱计算各向同性等效能量

结果分别为 ``450.0 keV`` 和 ``10.0 s``。这里仅变换时间尺度，
持续时间仍基于原观测能段的测量。

要算各向同性等效能量，另需同一时段的能量注量和入射谱形。
假设 Band 谱的观测者系谱峰为 150 keV，观测者系 10–1000 keV 的能量注量为
2×10⁻⁶ erg/cm²。目标能段默认是静止系 1–10000 keV。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 由能量注量和 Band 谱计算各向同性等效能量
   :end-before: # %% 按需取消注释

本例的 ``k_correction`` 约为 1.251，``eiso`` 约为 2.53×10⁵² erg。
``extrapolated_fraction`` 约为 0.201，即目标能段能量约有 20% 依赖测量能段外的模型外推。
它不表示误差大小。这是一组模拟参数的点估计。

* 已有平均能量通量，传 ``flux`` 和相应的观测者系 ``duration``。
  已有注量，直接传 ``fluence``，无需再乘时长。
* 要求峰值光度，传 ``peak_flux``，读取 ``burst.samples["liso"]``。
  峰值和时间积分谱形不同，分两次计算。
* 有后验链时，保留每行谱参数和通量的对应关系，使用 ``burst.summary()``
  汇总分位数。见 :doc:`usage/energetics`。

.. _quick-files:

用 jw.readfits 读取自己的文件
-----------------------------

从这里开始需要本地文件。请替换文件名、比例和能段。
``jw.readfits(path)`` 是 :ref:`通用读取入口 <readfits-guide>`。
它按文件名和 FITS 结构选择读取器，通过 ``data.kind`` 可以确认读到了哪类产品。
顶层入口需要 JinWu 0.7.1 或更高版本，见 :ref:`readfits-install`。

.. code-block:: python

   import jinwu as jw

   data = jw.readfits("source.lc")
   print(data.kind)
   if data.kind == "lc":
       print(data.time[:5], data.value[:5])

**一份光变文件。** 先确认记录的是每箱计数还是计数率、时间原点和误差。
读取本身不会扣背景。如果上一步已读到光变，直接用 ``lc = data``。
事先知道类型时，以下两种写法任选一种。

.. code-block:: python

   lc = jw.readfits("source.lc", kind="lc")
   # 或用 lc = jw.read_lc("source.lc")
   print(lc.timezero, lc.is_rate)
   print(lc.time[:5], lc.value[:5])

``lc.is_rate`` 为真时，``lc.value`` 是计数率，否则为计数。
``lc.time`` 是相对时间。确认时间单位为秒后，若已知同一任务时钟上的
触发时刻 ``t0_met``，用 ``lc.absolute_time - t0_met`` 得到相对触发时间。
``absolute_time`` 已含时间原点，无需再加 ``timezero``。见 :doc:`usage/time_gti`。

如果读入的是已扣背景的单脉冲，可直接用 ``jw.pulse(lc)``。
若要拟合，``jw.fit_lc(lc, model="gaussian")`` 会读取对象中的误差。
遇到零误差或无效值，先检查计数、有效曝光和误差模型。

**源和背景各一份。** 两份文件须有相同时间参考、对齐的时间箱和相同曝光比例。
下面的 0.1 仅为示例，替换为从背景区折算到源区的计数率比例。

.. code-block:: python

   net = jw.net_lc("source.lc", "background.lc", alpha=0.1)
   print(net.time[:5], net.net_rate[:5], net.net_error[:5])

``net_rate`` 为源区率减去缩放后的背景区率，单位为 count/s。
需要处理已有对象、计数空间的区域缩放或响应通道时，见 :doc:`usage/ogip`。

**源和背景事件。** 有筛选条件匹配、时间参考一致且有效时间区间相同并连续的事件文件时，
可用 ``jw.txx`` 测 T50、T90。此处 ``alpha`` 是背景计数的缩放比例，需要独立核实。

.. code-block:: python

   duration = jw.txx(
       "source.evt", background="background.evt",
       alpha=0.1, nmc=0,
   )
   print(duration["t90"], duration["t90_error_status"])
   if duration["t90_error_status"] == "ok":
       print(duration["t90_err"])  # 下、上误差幅度，单位为秒

``nmc=0`` 关闭 bootstrap 诊断，仍计算给定分析窗口下的条件误差。
即使有 T90 数值，也可能出现 ``unresolved_koshut_crossings``，
表示误差交点没有完整确定。缺失的误差不能填成零。详见 :doc:`usage/duration`。

.. _quick-spectrum:

已有 PHA，准备一次再扫描
-------------------------

例中用观测者系 0.5–4 keV 的源谱。``jw.spectrum`` 会在新目录或空目录中准备副本，
仅自动跟随源谱头中明确指定的同目录文件名。先检查响应、背景和有效面积文件是否配对。

.. code-block:: python

   import numpy as np
   import jinwu as jw

   spec = jw.spectrum("source.pha", band=(0.5, 4), outdir="prepared")
   print(spec.ready, spec.energy_range_keV, spec.diagnostics)
   print(spec.rmf, spec.arf, spec.background_pha)

路径不在同一目录或头部链接失效时，显式传 ``response=``、``background=``、``arf=``。
核对后可反复使用 ``spec``。下面以无吸收 Band 谱为例，固定高低能指数，
仅扫描观测者系谱峰能量。标量表示固定值，递增数组表示扫描轴。

.. code-block:: python

   scan = jw.scan(
       spec, alpha=-1.8, beta=-2.3,
       epeak=np.geomspace(0.1, 3000, 161),
   )
   print(scan.best_fit, scan.boundary)
   print(scan.limits(delta_stat=2.706, log=True))
   scan.plot(delta_stat=2.706)

``alpha`` 在这里是谱的低能指数。改成 ``[-1.9, -1.8, -1.7]`` 即可和谱峰一起扫描。
区间端点为 ``None`` 表示该侧未闭合，不能拿网格边界当作测得的上下限。
示例阈值没有自动对应的置信度。真实分析还需核实吸收、背景和响应假设。

* 同一时段、相互独立的多份谱可以组成列表传给 ``jw.scan``。详见 :doc:`usage/spectral_profiles`。
* 需要 XSPEC 模型时，可将同一份 ``spec`` 交给 ``jw.fit_spectrum``，见 :doc:`usage/spectral`。

.. _quick-plugins:

按需使用仪器包
--------------

有 WXT 或 FXT 的观测号和坐标时，安装 ``jinwu[ep]`` 后用 :ref:`jw.ep.observe <ep-local-observe>`。
Fermi GBM、GECAM 和 GW 等入口见 :doc:`pipelines`。安装新插件后重启 Notebook 内核。
``import jinwu as jw`` 按需加载函数和仪器包，原有 ``jinwu.api`` 和独立导入路径仍可用。

Notebook 中输入 ``jw.`` 后按 Tab 查看补全，``help(jw.fit_lc)`` 可查看参数和示例。
如需查找完整调用和返回对象，请打开 :ref:`daily-api`。
