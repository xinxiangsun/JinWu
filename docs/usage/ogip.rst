OGIP 数据、读写与变换
=====================

选择对象
------------

``read_pha``、``read_arf``、``read_rmf``、``read_lc``、``read_evt`` 返回对应 dataclass；
``readfits`` 根据 FITS 内容自动判断类型。对象保留文件路径、header 与 OGIP 元数据。
``LightcurveDataset``、``SpectrumDataset`` 与 ``JointDataset`` 用于组合源、背景与分析信息。

.. code-block:: python

   from jinwu.ogip.io import readfits, read_pha, read_rmf
   obj = readfits('source.pha')
   pha = read_pha('source.pha')
   rmf = read_rmf('source.rmf')
   print(obj.kind, pha.exposure, pha.channels.shape)

响应与区域缩放
--------------

RMF 的 EBOUNDS 给出探测器通道的能量边界，矩阵行能量网格描述入射光子。
只需通道边界时使用 ``read_rmf('source.rmf', read_matrix=False)``。
结果的 ``channel``、``e_min``、``e_max`` 与完整读取一致，可用于按能段选道。
ARF 提供有效面积。RSP/DRM 可包含有效面积；具体能否另乘 ARF 应核对响应语义，避免重复折叠。
工具见 :func:`jinwu.ogip.validation.check_response_compatibility` 与
:func:`jinwu.ogip.io.channel_mask_from_ebounds`。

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

``jinwu.timing.binning`` 提供光变切片、重分箱与事件到光变转换。
``jinwu.ogip.operations`` 提供 PHA 切片、重分箱和事件切片。
``jinwu.ogip.io`` 提供对应 ``write_*`` 和 ``writefits``。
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
:mod:`jinwu.ogip.io`、:mod:`jinwu.ogip.validation`、:mod:`jinwu.ogip.operations`、
:mod:`jinwu.timing.binning`。
