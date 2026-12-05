FITS / FTOOLS 与 Rust 扩展
==========================

Python 工具
------------

``jinwu.ftools`` 提供 FITS extension 提取、表筛选、PHA 分组/重分箱、RMF 重分箱、
DS9 区域处理、TELDEF 变换、XSELECT mission database 与 PHA/RMF 通道映射。
具体参数与覆盖的 HEASoft 语义见各定义模块 API。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 模块
     - 职责
   * - fextract / ftselect
     - FITS extension 与行筛选
   * - ftgrouppha
     - 通过 HEASoft 写入 OGIP QUALITY 和 GROUPING
   * - grouping_python
     - 内存 PHA 的分组标志或物理通道合并
   * - ftrbnpha / ftrbnrmf
     - 通道/响应网格重分箱，核查整除与 REDIST 归一化
   * - rmf_mapping
     - 通道编号与响应能量映射
   * - region / teldef / teldef_helpers
     - 区域、坐标与姿态变换
   * - xselect_mdb
     - mission database 读取与缓存

谱准备默认调用 HEASoft 的 ``ftgrouppha``。先激活已安装 HEASoft 的环境，再运行：

.. code-block:: python

   from jinwu.ftools.ftgrouppha import ftgrouppha

   result = ftgrouppha("source.pha", "grouped.pha", min_counts=3,
                       channel_range=(51, 126))

``channel_range`` 是包含两端的原生道编号。范围外原先可用的道会标为 ``QUALITY=5``。
工具计算分组及不足阈值的尾组标志，输出沿用原始谱计数、GTI 和缩放。可用
``bkg=``、``rmf=``、``arf=`` 写入输出目录对应的文件名。建议新分析使用独立输出目录，
以便与旧工具的分组和统计量对照。

若在内存中设置分组标志，使用 ``PhaData.group_python`` 或
``jinwu.ftools.grouping_python.grppha_python``。需要物理合并通道时，
可使用 ``group_min_counts_python``。已使用的旧函数名仍可导入。
Python 实现不表示覆盖了原任务全部功能。
迁移科学流程时用相同真实输入比较原 HEASoft 输出，记录版本、参数和容差，
尤其检查矩阵、缩放、分组、边缘通道与元数据。
``jinwu.integrations.xselect`` 的提取仍依赖真实 XSELECT；其产物需做 OGIP 核查。

Rust 是可选后端
---------------

``jinwurs`` 当前提供重分箱底层加速接口，Python 分发和构建源码位于 ``packages/jinwurs``。
核心适配见 :mod:`jinwu.timing.rebin_rs`，缺少扩展时该入口抛出 ImportError，不自动回退；应核对两种实现的语义一致性，
不要把性能优化当成算法校准。

.. code-block:: bash

   python -m pip install jinwurs
   # 从源码构建需按 packages/jinwurs/README.md 准备 Rust / maturin

Rust 的原生函数不是 Sphinx Python autodoc 的完整对象清单；其使用入口、源代码与
当前可用符号以实际安装的扩展为准。

当前原生符号
------------------------------

* ``rebin_counts_core(orig_counts, orig_errors, orig_left, orig_right, orig_width, orig_exposure, new_edges)``：
  按区间交叠分配计数，返回 counts、variance 与 exposure 三个数组。
* ``rebin_finalize(counts, var, exposure, method, empty_nan)``：
  将累计量转换为计数或计数率，返回 value / error 数组。

底层输入要求连续 float64 一维数组与一致长度；可空误差/曝光参数传 None。
优先使用 Python 适配入口的单位和数据校验，不直接向原生 kernel 传入未验证数组。
