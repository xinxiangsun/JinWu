安装与环境
============

先选择要运行的分析
------------------

只想跑 :doc:`quickstart` 的脉宽、光变拟合和 GRB 示例时，在终端安装核心包即可。

.. code-block:: bash

   python -m pip install "jinwu>=0.7.1"
   python -c "import jinwu as jw; print(jw.rest_epeak(150, redshift=2))"

显示 ``450.0 keV`` 表示当前解释器能调用根包短名。若在 Notebook 中安装，
用 ``%pip install "jinwu>=0.7.1"``，重启内核后再导入。

.. _readfits-install:

检查顶层 jw.readfits
--------------------

从 0.7.1 起，核心包直接提供 :ref:`通用读取入口 <readfits-guide>` ``jw.readfits(path)``。
不用安装仪器插件。可在运行分析的环境中检查导入是否成功。

.. code-block:: bash

   python -c "import jinwu as jw; print(jw.readfits is jw.io.readfits)"

输出 ``True`` 表示两个名字指向同一读取函数。
若仍在使用 0.7.0，用 ``from jinwu.io import readfits`` 和 ``readfits(path)`` 即可。

选择仪器插件
------------

核心包负责 FITS、时间、统计与绘图。仪器包共享 ``jinwu`` 命名空间。
各包当前源码版本为 |release|，声明 Python ≥ 3.11，本手册的构建环境为 Python 3.12。
HEASoft、PyXspec、任务校准库与外部任务程序按流程配置，不由普通 pip 安装代替。

``import jinwu as jw`` 提供 :ref:`常用函数 <daily-api>`。按需安装插件后，
可以直接访问 ``jw.ep``、``jw.fermi``、``jw.gecam`` 等子包。
已有的 ``import jinwu.ep``、``from jinwu.fermi import gbm`` 仍然可用。
在打开的 Notebook 中安装插件或调整源码路径后，请重启内核再导入。

从 0.7.0 起，``jinwu-ep`` 支持远端客户端 ``eptatools`` 0.4 和 0.5 系列，导入名仍是 ``eptools``。
升级时请同时更新已安装的 JinWu 插件，使核心和插件处于同一个次版本系列。
下面以 EP 为例。只做通用分析可将 ``jinwu[ep]`` 改为 ``jinwu``。

.. code-block:: bash

   python -m pip install --upgrade 'jinwu[ep]>=0.7.1'
   python -c "import jinwu as jw; print(jw.__file__); print(jw.fit_lc)"

在 Ubuntu 26.04 的 Python 3.14 环境安装 Fermi 插件时，若选择了
``astro-gdt 2.2.x``，其依赖 ``healpy 1.18.x`` 可能需要从源码编译。先安装
``libhealpix-cxx-dev``、``libsharp-dev`` 和 ``libcfitsio-dev``，
再运行 pip。安装后可用 ``python -c "import healpy"`` 检查动态库加载。

当前源码的 ``jinwu[all]`` 包含日常分析依赖。
Swift 相关开发暂缓，仅在显式指定 ``jinwu[swift]`` 或 ``jinwu-swift`` 时安装；
同时需要时可指定 ``jinwu[all,swift]``。
开发暂缓不影响现有 Swift 工作流和历史数据分析的按需使用。

.. list-table:: 依赖选择
   :header-rows: 1
   :widths: 25 35 40

   * - 用途
     - 包 / extra
     - 额外条件
   * - 核心读写、统计、绘图
     - ``jinwu``
     - NumPy、SciPy、Astropy、Matplotlib
   * - WXT pointing
     - ``jinwu-ep``
     - HEASoft / XSELECT、有效事件和响应、曝光图
   * - Swift GRB
     - ``jinwu-swift[ukssdc]``
     - UKSSDC 网络或本地缓存；能谱阶段用 PyXspec
   * - BAT survey
     - ``jinwu-swift[survey]``
     - BatAnalysis、HEASoft、CALDB 与 survey 产品
   * - GBM continuous / TTE
     - ``jinwu-fermi``
     - Astro-GDT；生成响应另选官方程序或 ``[rsp]``
   * - GBM targeted search
     - ``jinwu-fermi[search]``
     - 搜索输入、响应数据库、背景和 FAR 校准样本
   * - GECAM GRD EVT
     - ``jinwu-gecam`` / ``jinwu[gecam]``
     - 官方 GECAMTools ≥ 20240514 另装；响应生成还需 CALDB
   * - GW 接警与覆盖
     - ``jinwu-gw`` / ``jinwu[gw]``
     - 保留 Fermi 依赖。``jinwu-gw[followup]`` 增加目录、应变、联合搜索与后随报告
   * - 观测时段与天图
     - ``jinwu-coordination`` / ``jinwu[coordination]``
     - 基础定位、圆、多边形与 FITS 背景，见 :doc:`usage/visualization`
   * - 天区概率与掩膜
     - ``jinwu-coordination[sky]`` / ``jinwu[sky]``
     - HEALPix、MOC 和曝光图。单独使用 Fermi 几何可装 ``jinwu-fermi[sky]``
   * - EP 公开归档
     - ``jinwu-ep[archive]``
     - Astroquery 的 ESA Einstein Probe 模块，见 :doc:`usage/ep_wxt_fxt`
   * - BXA / UltraNest
     - ``jinwu[bxa]``
     - 可导入的 PyXspec；源码要求 BXA ≥ 5
   * - 银河系与宿主消光
     - ``jinwu[optical]``
     - ``dust_extinction`` 提供 F99 和 SMC Bar 曲线，见 :doc:`usage/optical`
   * - 宿主星表 / 聚类
     - ``jinwu[crossmatch]`` / ``jinwu[cluster]``
     - 星表服务可能需要网络
   * - Rust 加速
     - ``jinwurs`` 或 ``jinwu[rust]``
     - 可选；源码构建需 Rust / maturin

安装发布版
----------

核心与仪器插件为独立发行包。以下以 0.7.1 为例，按需选择插件。

.. code-block:: bash

   python -m pip install 'jinwu==0.7.1'
   # 按需选择仪器插件和 Rust 扩展
   python -m pip install 'jinwu-ep==0.7.1'
   python -m pip install 'jinwu-swift[ukssdc,survey]==0.7.1'
   python -m pip install 'jinwu-fermi[search,rsp]==0.7.1'
   python -m pip install 'jinwu-gw==0.7.1'
   python -m pip install 'jinwurs==0.7.1'

PyPI 的实际文件决定可安装版本与平台。``jinwurs`` 的发布目标为 Linux x86_64 与
macOS arm64；其他平台可使用 Python 实现，或自行构建 Rust 扩展。

用 Conda 安装
-------------

以下命令使用支持 extras 的 Rattler 求解器和 ``conda-forge``、``conda-pypi`` 频道。
在目标环境中任选一种。已有科研环境建议先加 ``--dry-run`` 检查变动。

.. code-block:: bash

   # 只装四个插件及其依赖
   conda install 'jinwu-gw>=0.7.1' jinwu-fermi jinwu-gecam jinwu-coordination
   # 安装日常分析、星表、聚类、BXA 和文档依赖
   conda install 'jinwu=0.7.1[extras=conda]'

新版本发布后，由于索引同步需要时间，若暂时找不到，请先检查频道中是否已有该版本。
Conda 用 ``[extras=conda]`` 选择依赖组。给整个规格加引号可避免 zsh 展开方括号。
与 pip 的 ``jinwu[all]`` 相比，这个组只少了 ``jinwurs``。
``conda-pypi`` 只索引纯 Python wheel，无法直接提供 Rust 扩展。需要加速时，
完成 Conda 安装后可在同一环境运行 ``python -m pip install --only-binary=:all: 'jinwurs==0.7.1'``。
两个组都不自动安装 Swift。

从 0.5.7 起，``jinwu-fermi`` 可使用 ``astro-gdt 2.1.0`` 和 ``astro-gdt-fermi 2.1.1``。
若需保留 SciPy 1.16.1，在上面的命令中加上 ``'scipy=1.16.1'``。
这组旧版 GDT 来自 ``conda-pypi``。使用严格频道优先级时，
可在本次命令中显式指定 ``conda-pypi::astro-gdt=2.1.0``。
``astro-gdt 2.2.3`` 要求 SciPy ≥ 1.16.3、Matplotlib 3.10.x 和 healpy 1.18.x。
只安装 JinWu 核心包时，后两项限制不生效。
排除存在单区间背景构造问题的 ``astro-gdt 2.2.2``，任务包 ``astro-gdt-fermi 2.2.2`` 仍可用。

旧版 ``jinwu-gw`` 在 ``conda-pypi`` 索引中要求 ``ligo-skymap``。
即使装有 conda-forge 的 ``ligo.skymap``，求解器也可能找不到该依赖。
0.5.7 至 0.5.9 的 GW 覆盖报告没有该依赖。0.6.0 起使用 ``numpy>=2`` 和
``ligo.skymap>=2.5.4`` 进行天球投影与 HEALPix 重投影。
`NumPy 2.5 <https://numpy.org/doc/stable/release/2.5.0-notes.html>`_ 移除了
``_add_newdoc_ufunc``。旧环境中若遇到该导入错误，请将 ``ligo.skymap``
升级至 2.5.4 或更高版本。
轻量天图读取使用 ``astropy-healpix>=0.7``，区域计算要求 ``mocpy>=0.17``。
GW 栈使用支持 NumPy 2 的 ``astropy-healpix>=1.0.3``、``astropy>=6.1`` 和
``h5py>=3.11``。这些是各包允许的下限，实际组合还受 Python ABI 与上游依赖约束。
应变分析另选 ``jinwu-gw[strain]``。其中 ``bilby 2.8.3`` 要求 ``numpy<2.4``，
安装前可以用 ``python -m pip install --dry-run 'jinwu-gw[strain]'`` 核对 NumPy 版本变动。
Conda 中的 LAL 绑定可能拆分为
``python-lal``、``python-lalsimulation``，可直接用 ``import lal, lalsimulation`` 核实。

从源码安装时，可以将同时构建的本地 wheel 放到一个临时频道。下例要求安装支持
``conda pypi index`` 和 Rattler 的 Conda，使用空的 ``wheel-channel`` 目录。
候选包来自本地，第三方依赖来自公共频道。

.. code-block:: bash

   mkdir -p wheel-channel/noarch wheel-channel/linux-64 wheel-channel/osx-arm64
   cp dist/*-py3-none-any.whl wheel-channel/noarch/
   conda pypi index "$PWD/wheel-channel"
   conda create -n jinwu-gw-check --solver rattler --override-channels \
       -c "file://$PWD/wheel-channel" -c conda-forge -c defaults -c conda-pypi \
       python=3.12 pip jinwu-gw=0.7.1
   conda run -n jinwu-gw-check python -m pip check
   conda run -n jinwu-gw-check python -c "import ligo.skymap.plot, jinwu.gw"
   conda run -n jinwu-gw-check jinwu-gw plot --event S251014cn --output results/

安装当前源码
--------------

仓库根目录是多包管理入口，不能直接 ``pip install -e .``。
下面从仓库根目录安装核心与实际需要的仪器包：

.. code-block:: bash

   conda activate hea
   python -m pip install -e ./packages/jinwu
   # 日常分析依赖
   python -m pip install -e './packages/jinwu[all]' -e ./packages/jinwu-gecam -e ./packages/jinwu-coordination \
       -e ./packages/jinwu-ep -e ./packages/jinwu-fermi -e ./packages/jinwu-gw
   python -m pip install -e ./packages/jinwu-gecam
   python -m pip install -e ./packages/jinwu-ep
   # 按需选择，extras 必须加引号
   python -m pip install -e './packages/jinwu-swift[ukssdc,survey]'
   python -m pip install -e './packages/jinwu-fermi[search,rsp]'
   python -m pip install -e ./packages/jinwu-fermi -e ./packages/jinwu-coordination -e ./packages/jinwu-gw
   python -m pip install -e './packages/jinwu-coordination[sky]'
   python -m pip install -e './packages/jinwu-gw[followup]' -e ./packages/jinwu-fermi -e ./packages/jinwu-coordination
   python -m pip install -e './packages/jinwu[bxa]'

源码安装适用于开发与尚未发布的后续变更；复现发布版时请检出相应版本标签。

核对运行环境
------------

.. code-block:: python

   from importlib.metadata import version
   import jinwu as jw

   print(jw.__file__, hasattr(jw, "fit_lc"))
   for package in ("jinwu", "numpy", "scipy", "astropy", "matplotlib"):
       print(package, version(package))

editable 源码修改立即生效，但分发元数据可能仍保留旧版本号，需重新安装更新。
若首行显示 ``None False``，当前内核仍在加载旧的命名空间包。
核查模型后端应在真正用于分析的环境中执行：

.. code-block:: bash

   conda activate hea
   python -c 'import xspec; print(xspec.Xset.version)'
   command -v xselect

本机已有 ``hea`` 时先激活环境。其他机器请按
`HEASoft 官方安装说明 <https://heasarc.gsfc.nasa.gov/docs/software/lheasoft/install.html>`_
准备 HEASoft、PyXspec 和任务校准文件。
只有现有安装无法正常初始化时，才检查 :mod:`jinwu.integrations.heasoft` 的环境管理工具。

.. note::

   文档构建会模拟少数可选模块的导入，以展示接口；这不会提供 XSPEC、CALDB 或响应生成能力。
   能运行文档站点与能运行天文分析是两个不同的环境验收。
