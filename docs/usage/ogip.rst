OGIP 数据、读写与变换
=====================

.. _readfits-guide:

通用读取入口 jw.readfits
------------------------

读取一份本地 OGIP FITS 产品时，用 ``jw.readfits(path)`` 即可。
结果是对应的数据对象，``data.kind`` 给出类型。以下各段都使用本地产品，
请先替换文件名。顶层入口的版本说明见 :ref:`readfits-install`。

.. code-block:: python

   import jinwu as jw

   data = jw.readfits("source.pha")
   print(data.kind)
   if data.kind == "pha":
       print(data.exposure, len(data.channels))

``kind`` 默认留空。程序按文件名和 FITS 结构推断产品类型，响应还会检查矩阵数量、
分类和面积单位。已知类型时可以直接传 ``kind``，例如读取名为 ``source.fits`` 的事件表，
使用 ``jw.readfits("source.fits", kind="evt")``。该参数选择读取器，不做格式转换。

.. list-table:: 从返回类型找到常用字段
   :header-rows: 1
   :widths: 22 28 50

   * - ``data.kind``
     - 返回对象
     - 常用字段
   * - ``"evt"`` 事件
     - ``EventData``
     - ``time``、``timezero``、``gti_start``、``gti_stop``
   * - ``"lc"`` 光变
     - ``LightcurveData``
     - ``time``、``value``、``error``、``is_rate``
   * - ``"pha"`` 通道谱
     - ``PhaData``
     - ``channels``、``counts``、``rate``、``exposure``
   * - ``"arf"`` 有效面积
     - ``ArfData``
     - ``energ_lo``、``energ_hi``、``specresp``
   * - ``"rmf"`` 重分布矩阵
     - ``RmfData``
     - ``channel``、``e_min``、``e_max``
   * - ``"rsp"`` 单份全响应
     - ``RspData``
     - ``channel``、``energ_lo``、``energ_hi``、``dense_matrix``
   * - ``"rsp2"`` 多时段全响应
     - ``Rsp2Data``
     - ``data[0]`` 是第一份响应，``tstart``、``tstop`` 给出各时段边界

同样的类型对应同一个读取器。``jw.readfits(path, kind="lc")`` 和 ``jw.read_lc(path)``
均返回光变对象。只需读取响应头和通道边界时，使用专用的
``jw.read_rmf(path, read_matrix=False)`` 可以避免载入矩阵。

**读取范围。** 类型推断优先识别 ``.arf``、``.pha`` 和 ``.pi`` 等后缀。
文件名与内容不一致时，先核对扩展和列名再指定类型。普通图像和自定义 FITS 表可用
``astropy.io.fits``。读取函数不会自动运行 ``validate()``、扣除背景或检查多文件配对。
读到对象后还要核实文件中的时间原点、单位和曝光，缺少的可选字段可能为 ``None``。

已知产品类型时
--------------

专用函数与通用入口可以混用。下面的变量供本页后续例子使用。
只读取自己需要的文件即可。

.. code-block:: python

   import jinwu as jw

   event = jw.read_evt("source.evt")
   curve = jw.read_lc("source.lc")
   pha = jw.read_pha("source.pha")
   rmf = jw.read_rmf("source.rmf", read_matrix=False)
   arf = jw.read_arf("source.arf")
   print(pha.exposure, len(pha.channels))
   print(curve.timezero, curve.time[:5], curve.value[:5])

只读源谱时不会跟随文件头加载背景或响应。要将它们准备好用于拟合或扫描，
从 :ref:`jw.spectrum <quick-spectrum>` 开始。要组合多个文件和分析信息，
可以使用 ``LightcurveDataset``、``SpectrumDataset`` 与 ``JointDataset``。

从两个文件或两个光变对象扣背景
--------------------------------

两份文件具有相同的时间参考、分箱和曝光比例时，``jw.net_lc`` 返回净计数率及其误差。
若已经读成光变对象，可用 ``netdata`` 在计数空间相减。以下两种写法按需选择。

.. code-block:: python

   import jinwu as jw

   net = jw.net_lc("source.lc", "background.lc", alpha=0.1)
   print(net.timezero, net.net_rate[:5], net.net_error[:5])

.. code-block:: python

   from jinwu.ogip.datasets import netdata

   src = jw.read_lc("source.lc")
   bkg = jw.read_lc("background.lc")
   combined = netdata(src, bkg)
   print(combined.timezero, combined.value[:5])

``alpha=0.1`` 只是从背景区到源区的计数率比例示例。``netdata`` 默认从区域和曝光
信息推导计数比例，也可显式传 ``ratio=``。曝光不同时要分别核对两种比例。
比较两条结果前还要统一时间零点、有效时间、计数与计数率的约定。
已扣除的背景不要再扣一次。见 :doc:`time_gti` 与 :doc:`lightcurve`。

响应与区域缩放
--------------

RMF 的 EBOUNDS 给出探测器通道的能量边界，矩阵行能量网格描述入射光子。
只需通道边界时使用 ``read_rmf('source.rmf', read_matrix=False)``。
结果的 ``channel``、``e_min``、``e_max`` 与完整读取一致，可用于按能段选道。
ARF 提供有效面积。``read_rsp`` 读取已包含有效面积的单个 RSP/DRM，
``read_rsp2`` 按 FITS 顺序读取多个时段的响应；可用 ``series[i]`` 取一个响应，
用 ``series.tstart`` 和 ``series.tstop`` 查看各时段的边界。
``readfits`` 根据实际矩阵扩展的数量与内容识别响应。用 ``write_rsp``、
``write_rsp2`` 或 ``writefits`` 写出。

.. code-block:: python

   import jinwu as jw
   from jinwu.io import write_rsp

   rsp = jw.readfits("source.rsp")
   write_rsp(rsp, "response-copy.rsp")
   gbm_responses = jw.readfits("gbm.rsp2")
   first_response = gbm_responses[0]

``RspData.fold`` 接收与入射能量格点逐 bin 对齐的积分光子通量
（photon cm⁻² s⁻¹），返回按 EBOUNDS 顺序排列的预测计数率（count s⁻¹）。
拟合时，全响应 RSP 已含有效面积，PHA 的 ``ANCRFILE`` 为 ``NONE``。
GBM 的时段选择与曝光加权由其 pipeline 执行，拟合入口接收选出的单响应。
工具见 :func:`jinwu.ogip.validation.check_response_compatibility` 与
:func:`jinwu.io.channel_mask_from_ebounds`。

PHA 没有 EBOUNDS 时，可从匹配的 RMF 取通道边界。沿用上面的 ``pha`` 和 ``rmf``，
下例为观测者系 0.3–2 keV 的通道选择示意。

.. code-block:: python

   import numpy as np
   from jinwu.io import channel_mask_from_ebounds
   from jinwu.ogip.base import EnergyBand

   band = EnergyBand(emin=0.3, emin_unit="keV", emax=2.0, emax_unit="keV")
   ebounds = pha.ebounds
   if ebounds is None:
       if any(x is None for x in (rmf.channel, rmf.e_min, rmf.e_max)):
           raise ValueError("需要带 EBOUNDS 的匹配响应")
       ebounds = (rmf.channel, rmf.e_min, rmf.e_max)
   if not np.array_equal(ebounds[0], pha.channels):
       raise ValueError("PHA 与 EBOUNDS 通道顺序不一致，应先按编号映射")
   mask = channel_mask_from_ebounds(ebounds, band)

掩码与 EBOUNDS 的通道顺序一致。ARF 的入射能量网格不能替代探测器通道边界。
源和背景的关系还取决于 EXPOSURE、BACKSCAL、AREASCAL 与区域定义。
曝光不均匀的 WXT 区域处理见 :doc:`ep_wxt_fxt`。

轻量 DS9 区域读取器保留 ``-circle`` 等排除区域，并在包含区域的并集后扣除它们。
区域文件中的坐标系统声明作用于后续形状；赤道六十进制经度按时角、纬度按度读取。
天球坐标下裸尺寸为度，``'`` 为角分、``"`` 为角秒，遵循
`DS9 区域格式 <https://ds9.si.edu/doc/ref/region.html>`_，不再按数值大小猜单位。
此修复不构成旋转天球椭圆、仪器畸变或姿态转换的标定验收。

变换与写出
------------

``pha.group("min", 5)`` 通过 HEASoft ``ftgrouppha`` 标记原始道网格上的分组。
输出保留原始 ``CHANNEL`` 和相应的计数或计数率。可按固定道数、源/背景计数、
信噪比、最优分组或模板分组。需要物理合并 PHA 道时，可显式调用
``jinwu.ftools.ftrbnpha``，并核对相应响应的道网格。

``event.rebin(5)`` 返回新的事件表。每个事件保留原始时间和仪器列，并获得从 0 开始的
``TIME_BIN`` 标签。网格或有效时间区间外的行标为 -1。FITS 的 ``BINZERO`` 使用事件
MET 零点，``BINSTART`` 和 ``BINSTOP`` 是相对它的秒数，``BINSIZE`` 是名义宽度。
若末尾有余量，最后一个箱的右端为 ``BINSTOP``。对会话筛选后的事件分箱时，调用
``session.current.rebin(5)``。若要从事件直接生成计数光变，使用
``jinwu.timing.rebin_events_to_lightcurve(event, 5)``。
``jinwu.io`` 提供对应 ``write_*`` 和 ``writefits``。
``event.save()`` 和 ``event.xselect().save_current()`` 写出当前筛选后的 EVT，
保留与事件行对齐的仪器列和 GTI。``write_evt(event, path)`` 写入传入的对象，
活动会话的筛选结果可通过 ``session.current`` 显式传入。

从事件提取产品时，``extract_spectrum()``、``extract_lightcurve()`` 和 ``extract_image()``
默认调用 HEASoft XSELECT。省略道边界或图像几何时采用仪器原生设置。
缺少外部工具或请求的网格无法由 XSELECT 表达时，自动模式会发出中英文警告，并使用
Python 生成可表达的产品。可用 ``backend="heasoft"`` 要求外部工具，
或用 ``backend="python"`` 显式选择 Python。外部命令运行失败时可从异常查看诊断。

.. code-block:: python

   pha = event.extract_spectrum()
   pha.save("source.pha")
   session = event.xselect()
   session.apply_region("source.reg")
   curve = session.extract_lightcurve(binsize=5)
   curve.save("source.lc")

图像保留 ``(image, xedges, yedges)`` 返回接口，通过 ``write_image`` 单独写出。
旧的 ``event.save(kind="pha")`` 等调用迁移为先提取、再写出。
``event.timescale()`` 返回 ``timing.duration.DurationAnalyzer``，用当前选中的事件估计时标。

已有 FITS 可用 ``jinwu.ftools.fits_files`` 调用 HEASoft 生成副本。
例如 ``copy_fits('events.evt', 'filtered.evt', hdu='EVENTS', row_filter='PI > 20')``
筛选事件行并保留其他 HDU。时间筛选需重算 GTI 和曝光时使用 XSELECT。
``edit_fits_header('source.pha', 'linked.pha', hdu='SPECTRUM', updates={'RESPFILE': 'source.rmf'})``
更新副本中的响应引用并检查 FITS 结构和校验和。
选择重分箱规则时核查 counts/rate、误差、分数曝光、GTI 与 QUALITY/GROUPING 的含义。
不要把净谱的 Gaussian 误差问题转成 Poisson 源计数输入。

建议步骤：读取与核查元数据 → 确定时间/通道选择 → 同步处理源与背景 →
检查响应兼容性 → 写入独立目录 → 重新读回并比较关键数组与缩放。
FTOOLS 对应实现及通道映射见 :doc:`ftools_rust`。

API：:mod:`jinwu.ogip.base`、:mod:`jinwu.ogip.data`、:mod:`jinwu.ogip.datasets`、
:mod:`jinwu.io`、:mod:`jinwu.ogip.validation`、:mod:`jinwu.ogip.selection`、
:mod:`jinwu.timing.binning`。
