OGIP 数据、读写与变换
=====================

选择对象
------------

``read_pha``、``read_arf``、``read_rmf``、``read_lc``、``read_evt`` 返回对应 dataclass；
``readfits`` 根据 FITS 内容自动判断类型。对象保留文件路径、header 与 OGIP 元数据。
``LightcurveDataset``、``SpectrumDataset`` 与 ``JointDataset`` 用于组合源、背景与分析信息。

.. code-block:: python

   from jinwu.io import readfits, read_pha, read_rmf
   obj = readfits('source.pha')
   pha = read_pha('source.pha')
   rmf = read_rmf('source.rmf')
   print(obj.kind, pha.exposure, pha.channels.shape)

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

   from jinwu.io import read_rsp, read_rsp2, write_rsp

   rsp = read_rsp("source.rsp")
   write_rsp(rsp, "response-copy.rsp")
   gbm_responses = read_rsp2("gbm.rsp2")
   first_response = gbm_responses[0]

``RspData.fold`` 接收与入射能量格点逐 bin 对齐的积分光子通量
（photon cm⁻² s⁻¹），返回按 EBOUNDS 顺序排列的预测计数率（count s⁻¹）。
拟合时，全响应 RSP 已含有效面积，PHA 的 ``ANCRFILE`` 为 ``NONE``。
GBM 的时段选择与曝光加权由其 pipeline 执行，拟合入口接收选出的单响应。
工具见 :func:`jinwu.ogip.validation.check_response_compatibility` 与
:func:`jinwu.io.channel_mask_from_ebounds`。

源/背景关系依赖 EXPOSURE、BACKSCAL、AREASCAL 与区域定义。
``netdata`` 提供源减背景与误差传播，不能代替不同时间网格、GTI 或曝光图的科学核验。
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
