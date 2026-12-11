绘图、panel 与分析产物
======================

单对象与多对象
--------------

``LightcurveData`` / dataset 的绘图接口、:mod:`jinwu.plotting.plot`
和 :mod:`jinwu.plotting.plotpanel` 用于光变、谱图、残差、多仪器叠加。

.. code-block:: python

   from jinwu.plotting.plotpanel import overlay, multi_panel
   # lc_a / lc_b 为已经正确标定的光变对象
   fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'XRT'], xmode='relative')
   fig, axes = multi_panel([lc_a, lc_b], labels=['WXT', 'XRT'])
   fig.savefig('comparison.png', dpi=300, bbox_inches=None)

``PanelSpec`` 配置单 panel 的比例、坐标轴和绘图参数。
叠加前核查时间参考、能段、物理单位与背景处理，不能因曲线画在同一张图就直接比较。
``LightcurveFitter.plot_fit`` 返回主图/残差图两个 Axes，见 :doc:`lightcurve`。

多仪器观测时段
--------------

安装 :doc:`../installation` 中的 ``jinwu-coordination`` 后，可以在同一时间轴上
比较各仪器的覆盖区间。每台仪器一行，观测间隔留白。下面的区间为示意数据。

.. code-block:: python

   import astropy.units as u
   from jinwu.time import Time
   from jinwu.coordination import plot_coverage_timeline

   t0 = Time("2026-01-01T00:00:00", scale="utc")
   windows = {
       "Swift/BAT": [(t0 - 40*u.s, t0 + 60*u.s)],
       "SVOM/ECLAIRs": [(t0 - 25*u.s, t0 + 90*u.s)],
       "Fermi/GBM": [(t0 - 45*u.s, t0 + 20*u.s), (t0 + 45*u.s, t0 + 105*u.s)],
       "SVOM/GRM": [(t0 + 10*u.s, t0 + 80*u.s)],
   }
   fig, ax = plot_coverage_timeline(windows, t0=t0, figsize=(8, 3))
   fig.savefig("coverage.png", dpi=300, bbox_inches=None)

默认横轴为相对 ``t0`` 的秒数。用 ``xmode="utc"`` 显示 UTC 日期。
区间端点落在闰秒内时，使用相对秒轴。
传入 ``ax=`` 可以在已有图中绘制，例如与使用同一 ``t0`` 的光变曲线共享横轴。
已确认无覆盖的仪器可用空列表保留空行。同一仪器中重叠及相接的区间合并。
输入是一组已确定的区间。绘制目标覆盖时，先确认区间包含目标在视场内且
观测可用的条件。手工记录、GTI 提取和观测匹配的结果都可以整理成示例中的映射。

用 ``jinwu.coordination.read_gti`` 从 FITS 读出绝对起止时刻，再把各仪器的
结果放入同一个映射，用共同的 ``t0`` 绘图。扩展可以用 ``ext=`` 指定。
找不到 GTI 时会报错，空 GTI 表返回空列表。

.. code-block:: python

   from jinwu.coordination import plot_coverage_timeline, read_gti
   from jinwu.plotting.plotstyle import paper_style
   from jinwu.time import Time

   t0 = Time("2026-01-19T00:13:08.8249", scale="utc")
   windows = {
       "EP/WXT": read_gti("wxt_source.evt"),
       "Swift/BAT": read_gti("bat_survey.dph.gz"),
       "Fermi/GBM": read_gti("gbm_tte.fit.gz"),
       "SVOM/GRM": read_gti("grm_spectrum.pha", time_format="svom"),
   }
   with paper_style(template="aastex701", columns=2):
       fig, ax = plot_coverage_timeline(windows, t0=t0)
       fig.savefig("coverage_gti.png", dpi=300, bbox_inches=None)

缺少历元的 GRM 产品需要先核实使用的时间格式，再传入 ``time_format``。
未校时的 Swift/BAT 文件走 JinWu 的 ``swiftmet`` 转换，使用可选依赖
``swiftbat``。已校时文件使用 FITS 头给出的时间参考。
文件 GTI 反映各自产品的有效时间，谱文件可只包含其谱提取窗。

样式与保存
------------

:mod:`jinwu.plotting.plotstyle` 集中管理四套预设：

* ``paper``：默认白底、蓝橙主色、无网格，适合日常分析；正式论文另用
  ``paper_style`` 指定最终插入尺寸，单独选择主题不能保证排版后的字号。
* ``talk``：白底，16 pt 基础文字、更大的点和更粗的线，适合报告。
* ``dark``：深蓝灰底、近白文字和较亮的系列色，适合深色展示。
* ``mono``：黑灰，用点形、线型和填充纹理辅助辨认，适合打印。

.. code-block:: python

   from jinwu.plotting.plotstyle import apply_style, style_context

   apply_style('paper')
   with style_context('dark'):
       fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'FXT'])
       fig.savefig('dark.png', dpi=300)

``apply_style()`` 首次初始化，之后不覆盖调用者的 rcParams；显式名称会重新应用
主题。``style_context`` 在退出或异常时恢复主题与 rcParams，支持嵌套。
创建和保存应在同一上下文内完成；主题是进程全局设置，不适合线程间并发切换。
不切换 Matplotlib 后端，也不改造已创建的 Figure/Axes。

``get_style()`` 返回当前主题的独立副本，``series_style(i)`` 返回
``color``、``marker``、``linestyle``、``hatch``，调用者只取绘图所需字段。
``PALETTE`` 和 ``SERIES_COLORS`` 保留为默认常量，不是当前主题的动态视图。
普通系列使用颜色与点形/线型双重编码；上下限、固定参数、待审查等科学状态的
符号优先。连续量默认 ``cividis``，``mono`` 使用灰度；不会修改数据归一化。
配色不能保证对所有色觉差异都可辨认，模拟也不能代替使用者观看实际图像。
系列过多时应采用直接标签或分面，而非继续增加难以辨认的颜色。

.. figure:: /_static/plotstyle_four_themes.png
   :alt: paper、talk、dark、mono 四套主题的合成数据对照图
   :width: 100%

   同一份固定合成数据（随机种子 20261209），包含误差与上限、示意时间窗、
   联合谱与残差、连续热图和点线编码；不是观测结果。此处是总览，
   论文版还需按下述最终插入尺寸验收，不能把缩略图直接当投稿图。

普通绘图使用 DejaVu Sans 和实际可用的 CJK 回退；中文需要本机具备相应字体。
显式颜色、点形、线型、cmap、字号和 figsize 优先。统一范围是 JinWu 自有
Matplotlib 绘图，不包括 Seaborn/GDT 内部、第三方 vendor、原生 XSPEC/PGPLOT、
Plotly/Aladin；Swift 专属代码未迁移，存量调用只可能继承共享层的变化。

论文中的最终尺寸
~~~~~~~~~~~~~~~~

先确定图在论文中的最终宽高，再创建图。``width``、``height`` 单位为英寸，
省略 height 时，各 JinWu 入口按面板结构选择标准高度；显式 height 则固定画布。
``paper_style`` 将轴标签、刻度、offset text、图例及标题、
普通注释、色条文字统一到正文目标字号，不再隐式缩小刻度和图例。
论文覆盖优先于主题默认，调用者显式 artist 参数又优先于论文覆盖；
因此 ``style_context`` 与 ``paper_style`` 两种嵌套顺序都保留论文排版设置。

``template='aastex701'`` 专指官方 AASTeX 7.0.1、pdfLaTeX、
``\documentclass[twocolumn]{aastex701}``，且没有额外版心/字体覆盖：

* ``columns=1``：单栏 ``figure``，满宽约 3.352239 in（85.1469 mm）。
* ``columns=2``：跨双栏 ``figure*``，满宽 7.1 in（180.34 mm）。
* 两者均匹配 10 TeX pt 正文，不因双栏宽度而放大字号。
  栏间距包含类文件后加的 6 TeX pt，不能直接套用 3.5/7 in。
  pdfLaTeX 实测正文栏宽为 242.26653 TeX pt、全文宽为 513.11743 TeX pt，
  与上述值的差异小于 0.00001 in（TeX 定点舍入）。

``columns`` 不是文稿的 ``onecolumn`` 或 ``preprint2`` 选项。
模板模式可省略 width，也可显式覆盖；没有模板时必须给 width。
未指定尺寸时使用下一节的标准布局；显式高度仍可用于自定义排版：

.. code-block:: python

   from jinwu.plotting.plotstyle import paper_style, save_figure

   with paper_style(template='aastex701', columns=1):
       fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'FXT'])
       save_figure(fig, 'single_column')

   with style_context('mono'), paper_style(
       template='aastex701', columns=2, height=3.2, render_scale=2
   ):
       fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'FXT'])
       save_figure(fig, 'double_column', formats=('png', 'pdf'))

模板模式默认使用 Matplotlib 自带 ``cmr10`` 与 Computer Modern 数学字体，
不要求安装 LaTeX；非覆盖字形使用字体回退，仍须检查 Unicode/CJK 告警。
原生 Matplotlib 中 1 pt = 1/72 in，而 TeX 中 1 pt = 1/72.27 in，
故默认字号为 ``10 * 72 / 72.27 ≈ 9.9626401`` Matplotlib pt。
若调用者已经启用 ``text.usetex=True``，模板默认传 10，避免重复换算；
该已有配置仍需要用户自己的 TeX 环境，JinWu 不启用它、不改其 preamble。

旧数值调用保持有效，例如
``paper_style(width=3.5, height=2.8, font_size=10)``。
无模板时默认 Times New Roman/STIX，缺字体会警告并报告实际替代字体。
显式 ``font_size`` 保持 Matplotlib 字号参数语义，``font_family`` 可覆盖模板字体。
其它文稿须输入其实测宽高、正文字号和字体；字体的 x-height 不同，即使标称
字号相同也可能看起来不同。AASTeX 是投稿参考，不保证出版社成稿不再缩放。

``render_scale=s`` 表示导出尺寸相对于最终插入尺寸的倍率。宽高、文字、线宽、
点径、误差棒帽、刻度及物理留白同步乘 s，scatter 面积相应乘 s²；嵌套不累乘。
最终按 ``1/s`` 缩回，文字和点线仍保持目标大小。无量纲的布局比例不重复缩放。
这覆盖 JinWu 自有入口及已设置的 rcParams，不是对任意 Matplotlib artist 的改写。
例如直接调用 ``annotate`` 时，Matplotlib 内置的 ``shrinkA`` / ``shrinkB``
端点收缩量不读取 rcParams；需要自行在 ``arrowprops`` 中传 ``2 * s`` （pt），
不能只依赖箭头头部随文字放大。第三方绘图函数的内部固定几何也须单独检查。
显式 figsize 是实际导出尺寸，不再乘 s；显式 artist 字号/线宽也保留原始导出
单位，若使用这些覆盖，调用者需自行补偿，自动等大保证不再适用。

``save_figure`` 默认只保存 PNG（300 dpi）；PDF 等需显式指定 formats。
论文上下文内默认 ``bbox_inches=None`` 保留物理画布，外部的独立调用仍默认裁边。
采用自动标准布局的 JinWu 自管保存入口显式保留完整画布；拿到 Figure 自行保存时，
也须传 ``bbox_inches=None``，否则裁边后的外框不再等于标准尺寸。
显式 ``bbox_inches='tight'`` 仍允许裁边，但不能再以原 figsize 推算插入倍率。
提高 DPI 只提高栅格清晰度，不能补偿文字缩小。图放不下时优先调整高度、
边距、图例位置、分面或跨栏，不靠静默缩小文字解决；检查误差棒和文字是否裁切。

按面板结构选择尺寸
~~~~~~~~~~~~~~~~~~

布局表统一的是外框尺寸，不是按 panel 总数放大字号。主图加残差与两个等高面板
使用不同高度；色条、inset、双坐标轴不计作独立科学面板。表中尺寸为英寸，
论文高度在 render_scale 补偿前定义，包含标题、轴标签和图例留白。

.. list-table:: 论文标准布局（按 AASTeX 7.0.1 正文栏宽验收）
   :header-rows: 1
   :widths: 40 30 15 15

   * - 结构
     - 行高比例
     - 单栏高度
     - 跨栏高度
   * - 单图
     - 1
     - 2.6
     - 3.3
   * - 两层等高
     - 1:1
     - 4.1
     - 4.6
   * - 三层等高
     - 1:1:1
     - 5.6
     - 6.0
   * - 四层等高
     - 1:1:1:1
     - 7.1
     - 7.4
   * - 主图与残差
     - 3:1
     - 3.4
     - 4.0
   * - 双层 / 三层谱
     - 3:2 / 3:3:2
     - 3.8 / 5.4
     - 4.4 / 5.8
   * - 双层 / 三层 Txx
     - 3:0.9 / 2.25:2.1:0.72
     - 3.5 / 5.6
     - 4.0 / 6.0
   * - 光变与两个演化量
     - 3:1:1
     - 5.6
     - 6.0
   * - 1×2 / 2×2 / 3×2 网格
     - 等高
     - 非标准
     - 3.3 / 5.8 / 7.8
   * - corner
     - 方形；2 维单栏，2–4 维跨栏
     - 3.352239
     - 7.1

论文中普通文字保持正文目标大小。AASTeX 双栏样稿已用代表性内容检查 4×1、
跨栏 3×2 和跨栏四维 corner 与图注同页的情况。正式稿件中的长图注、长标签、
密集图例、部分栏宽和自定义字体仍须按插入尺寸检查。横向网格的标准尺寸使用跨栏。

论文上下文外，paper/mono 用日常尺寸，talk/dark 用独立的展示尺寸：

.. list-table:: 屏幕标准布局
   :header-rows: 1
   :widths: 45 25 30

   * - 结构
     - 日常宽×高
     - 报告/深底宽×高
   * - 单图
     - 8×4.8
     - 12×6.5
   * - 2 / 3 / 4 层等高
     - 8×6.4 / 8×8 / 8×9.6
     - 12×6.5 / 12×6.5 / 非标准
   * - 主图与残差、双层谱或 Txx
     - 8×6
     - 12×6.5
   * - 三层谱、Txx 或演化
     - 8×8
     - 12×6.5
   * - 1×2 / 2×2 / 3×2 网格
     - 10×4.8 / 10×8 / 10×11.2
     - 12×5 / 12×6.5 / 非标准
   * - corner 2 / 3 / 4 维
     - 6×6 / 8×8 / 10×10
     - 6.5×6.5 / 6.5×6.5 / 非标准

报告版在 16:9 页面内使用约 12×6.5 in 的图片区域。日常长图适合滚动查看。
dark 论文图按论文栏宽和正文字号排版。

.. code-block:: python

   from jinwu.plotting.plotpanel import multi_panel
   from jinwu.plotting.plotstyle import paper_style, save_figure

   with paper_style(template='aastex701', columns=2):
       fig, axes = multi_panel([lc_a, lc_b, lc_a, lc_b], grid=(2, 2))
       save_figure(fig, 'four_panels', bbox_inches=None)

``multi_panel`` 不传 grid 仍纵向排列；始终返回按输入顺序的 ``list[Axes]``，
空格不创建轴。height_ratios 按行解释；同一行的 PanelSpec.height_ratio 冲突时，
须明确传入行比例。sharex=True 的网格只在每列最下方已占用位置显示 x 标签。
不会自动分页、丢弃面板或替调用者决定共享不同物理量的坐标轴。

``resolve_layout(kind, nrows=..., ncols=..., ...)`` 是不建图、不修改 rcParams 的
查询入口，返回独立的 ``figure_kwargs``、``gridspec_kw``、``savefig_kwargs``。
kind 支持 single、stack、residual、spectrum、txx、evolution、grid、corner；
非单图须传实际结构，调用方提供科学比例，解析器不从 Figure.axes 猜测。
需要直接使用 Matplotlib 时可用这些参数创建图，再按返回的保存参数导出。

优先级为：已有 ax 不改尺寸；否则显式 figsize > 显式论文 height > 自动论文表
> 屏幕表。figsize 是导出英寸，论文 width/height 是最终英寸。显式行比例同样优先。
同一个自动论文上下文内，单图、三层、网格各自选高度，不把结果写回全局画布。
原生 ``plt.subplots`` 不会自动识别多面板语义，须显式使用解析结果；
``paper_figsize`` 保留旧兼容用途，不会从旧默认宽高反推结构。

超出表范围时，既有绘图入口警告并采用原尺寸兜底，不删面板；自动论文模式仍保留
论文宽度，兜底高度可能超页，必须另行调整。直接查询若无显式 figsize 或 fallback，
则报错并提示出口。显式尺寸可画高维 corner，但不表示已经过可读性验收。
GW 天空投影、RAWXY 等固定几何及第三方自管图不套普通网格规则。

LaTeX 插入与实测
~~~~~~~~~~~~~~~~

使用明确的最终插入宽度，例如：

.. code-block:: latex

   \begin{figure}
     \centering
     \includegraphics[width=\columnwidth]{single_column.png}
   \end{figure}
   \begin{figure*}
     \centering
     \includegraphics[width=\textwidth]{double_column.pdf}
   \end{figure*}

AASTeX 的 ``\plotone`` 默认宽度是 ``0.85\linewidth``，``\plottwo`` 每图是
``0.425\linewidth``，并受 ``\epsscale`` 影响。使用这些宏或子图时，应把实际
部分栏宽传入：例如 ``width=0.85 * 3.352239``，而不是满栏生成后再缩小。
以下片段放在首个 ``\section`` 后的正文中（标题区可能仍是单栏全宽），
从编译日志核对实际文稿：

.. code-block:: latex

   \makeatletter
   \typeout{BODY-FONT=\fontname\font, SIZE=\f@size}
   \typeout{COLUMN=\the\columnwidth, TEXT=\the\textwidth, SEP=\the\columnsep}
   \makeatother

最终在完整论文 PDF 中，把图与相邻正文放在同一缩放比例下检查，不能把两张
截图分别缩放后比较。保留原始数值、误差、上下限方向、坐标尺度及模型参数。

corner.py
~~~~~~~~~

``corner_kwargs`` 只返回视觉参数，不导入或强制依赖 corner。
默认散点保留尾部样本、轮廓线不填白色中心：``plot_density=False``、
``fill_contours=False``、``no_fill_contours=True``。先创建目标尺寸的空 Figure，
再传给 corner，避免其自动画布尺寸绕过论文契约。使用 ``layout='none'``，
由 corner 管理面板布局，避免与论文上下文的 constrained layout 冲突：

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   import corner
   from jinwu.plotting.plotstyle import (
       corner_kwargs, paper_style, resolve_layout, save_figure, style_context,
   )

   samples = np.random.default_rng(42).normal(size=(3000, 2))
   with style_context('paper'), paper_style(
       template='aastex701', columns=1
   ):
       layout = resolve_layout('corner', nrows=2, ncols=2)
       fig = plt.figure(**layout['figure_kwargs'])
       visual = corner_kwargs(series=0)
       visual['hist_kwargs']['linewidth'] = 1.5
       corner.corner(samples, fig=fig, labels=['x', 'y'], **visual)
       save_figure(fig, 'corner', **layout['savefig_kwargs'])
       plt.close(fig)

此示例是合成数据。嵌套视觉参数可像上例逐项更新；显式线宽仍是导出单位。
多数据集叠加使用不同的 ``series`` 并复用 Figure。若用户启用填色或密度显示，
需另行检查深色主题。helper 不改变 weights、bins、range、axes_scale、smooth、
levels、quantiles 或 title_quantiles。一维边际分位数与二维等高线不同，
二维高斯的 1σ 半径约包含 39.3% 概率，不能把二维 68% 区域直接叫作“1σ”。
标准尺寸上的分位数标题用简短参数符号（例如 ``r'$\Gamma$'``）验收。
开启 ``show_titles`` 以后，长参数名或较长的数值仍须在成图中核查，必要时使用显式尺寸。
BXA 样本序号轨迹仍是轨迹图，不会被替换成 corner。

参考资料
~~~~~~~~~

* `AASTeX 7.0.1 类文件（2025-05-09） <https://journals.aas.org/wp-content/uploads/2025/05/aastex701.cls>`_
  与 `AAS 模板说明 <https://journals.aas.org/aastex-package-for-manuscript-preparation/>`_。
* `Matplotlib 点单位与线型 <https://matplotlib.org/stable/users/explain/quick_start.html#linewidths-linestyles-and-markersizes>`_
  与 `连续色图选择 <https://matplotlib.org/stable/users/explain/colors/colormaps.html>`_。
* Okabe & Ito，`Color Universal Design <https://jfly.uni-koeln.de/color/>`_；
  Crameri et al. (2020)，`The misuse of colour in science communication <https://www.nature.com/articles/s41467-020-19160-7>`_。
* `corner API <https://corner.readthedocs.io/en/latest/api/>`_ 与
  `二维 sigma 的含义 <https://corner.readthedocs.io/en/latest/pages/sigmas/>`_。

产物辅助
------------

:mod:`jinwu.workflows.products` 提供净光变与通量曲线、环境记录、产物索引和 quicklook 图。
通量表的 ``kind`` 标记分时谱拟合、汇总谱拟合和固定谱形的 quicklook 换算。
EP 观测摘要见 :mod:`jinwu.instruments.ep_reports`。
:mod:`jinwu.utils.provenance` 的 JSON 工具统一处理非有限值和原子写入。
