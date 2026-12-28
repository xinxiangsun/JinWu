绘图、panel 与分析产物
======================

单对象与多对象
--------------

``LightcurveData`` / dataset 的绘图接口、:mod:`jinwu.plotting.plot`
和 :mod:`jinwu.plotting.plotpanel` 用于光变、谱图、残差、多仪器叠加。

.. code-block:: python

   from jinwu.plotting.plotpanel import overlay, multi_panel
   from jinwu.plotting.plotstyle import save_figure

   # lc_a 和 lc_b 已校准，时间已对齐
   fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'FXT'], title='Light curves')
   fig, axes = multi_panel([lc_a, lc_b], labels=['WXT', 'FXT'])
   save_figure(fig, 'comparison.png')

``PanelSpec`` 配置单 panel 的比例、坐标轴和绘图参数。
叠加前核查时间参考、能段、物理单位与背景处理，不能因曲线画在同一张图就直接比较。
``LightcurveFitter.plot_fit`` 返回主图/残差图两个 Axes，见 :doc:`lightcurve`。

多仪器天图
----------

基础图只需 ``jinwu-coordination`` 及其核心依赖。
位置、误差圈和视场分别用 ``Localization`` 与 ``SkyFootprint`` 表示。
下面用示意坐标演示跨 0 度的视场。半径是球面角距，置信度由输入提供。

.. code-block:: python

   import astropy.units as u
   from astropy.coordinates import SkyCoord
   from jinwu.localization import Localization, SkyFootprint
   from jinwu.coordination import plot_sky_coverage

   center = SkyCoord(359.9, 20, unit="deg")
   positions = [
       Localization("Source A", center, 3*u.arcmin, confidence=0.9),
       Localization("Source B", SkyCoord(0.12, 20.15, unit="deg"), 8*u.arcmin),
   ]
   fields = [
       SkyFootprint("Camera A", center=center, radius=1*u.deg),
       SkyFootprint("Camera B", vertices=SkyCoord(
           [358.7, 0.8, 1.2, 359.0], [19.4, 19.1, 20.4, 20.6], unit="deg")),
   ]
   fig, (wide, local) = plot_sky_coverage(
       view="both", center=center, radius=1.8*u.deg,
       localizations=positions, footprints=fields,
   )
   fig.savefig("pointings.png", dpi=250, bbox_inches=None)

``view="allsky"`` 单独画赤经向左的 Mollweide 图。``central_ra=180*u.deg`` 可把接缝移到零度。
``view="local"`` 单独画 WCS 图。空白图的 ``radius`` 为 TAN 投影中心到边中点的角距。
传入 ``background="image.fits"`` 或 ``(image, wcs)`` 时沿用原始 WCS，可省略中心和半径来显示全图。
传入 ``ax=`` 可复用已有坐标轴，组合图传同一 Figure 的两个轴。
函数返回 Figure 和轴，不保存或关闭图。使用同一 ``colors={"Camera A": "#0072B2"}``
可对齐 ``plot_coverage_timeline`` 的颜色。多块探测器可在视场的
``metadata={"instrument": "WXT"}`` 中指定共同的分组名称。

叠加概率图和曝光
~~~~~~~~~~~~~~~~

``jinwu-coordination[sky]`` 增加 HEALPix、MOC 和曝光栅格化依赖，无需 GW 或 Fermi。
给 ``plot_sky_coverage`` 传 ``skymap=load_skymap("map.fits")`` 即可显示概率密度
与 50%、90% 可信区。使用图像背景时局部图保留可信区轮廓。
``levels=()`` 关闭轮廓。全天图上的 MOC 轮廓最多显示到 7 阶，局部图基于原始 MOC
在视窗采样，概率积分始终使用计算用的区域。显示栅格可能看不清很小的区域。

.. code-block:: python

   from jinwu.ep import pointing_exposure
   from jinwu.coordination import ExposureField, coverage_at, coverage_history
   from jinwu.localization import load_skymap
   from jinwu.time import Time

   t0 = Time("2024-09-24T10:32:20", scale="utc")
   events = "ep00000000001wxt14po_cl.evt"
   wxt = ExposureField.from_fits("WXT", pointing_exposure(events), events)
   masks = coverage_at([wxt], time=t0)
   history, union = coverage_history(None, [wxt], time=t0)
   fig, ax = plot_sky_coverage(footprints=[wxt], at=t0)
   fig.savefig("wxt.png", dpi=250, bbox_inches=None)

本例用 ``jinwu-ep`` 从标准事件文件名找配套曝光。也可直接把两份文件路径传给
``ExposureField.from_fits``。固定指向假设下，``at=`` 按半开 GTI 筛选。
没有概率图时，``coverage_history`` 返回平方度，概率列保持掩蔽。
``coverage_at`` 先按仪器求并，再计算当前活跃仪器的并与交。无活跃仪器返回空字典。
累计曝光图不能还原变指向或转动观测在某一瞬间的视场。

对有实测姿态的 GBM，可用 ``jinwu-fermi[sky]`` 提供的
``gbm_footprint(read_gbm_geometry(path, t0))`` 直接构造图层。
有 GW 预警时，可传 :doc:`gw_coverage` 中的 ``gbm.footprint`` 或 ``gbm.geometry_footprint``。
前者包含状态与角度筛选，后者只扣除地球遮挡。预测图层仅作几何估计。
在已加载的报告上可用 ``gw.plot(gbm_detectors="NaI")`` 选择探头标注，
用 ``gw.earthmap()`` 核对 GBM、WXT、GRM 和 ECLAIRs 各自的 SAA 依据及轨迹。


多仪器观测时段
--------------

安装 :doc:`../installation` 中的 ``jinwu-coordination`` 后，可以在同一时间轴上
比较各仪器的覆盖区间。每台仪器一行，观测间隔留白。下面的区间为示意数据。

.. code-block:: python

   import astropy.units as u
   from jinwu.time import Time
   from jinwu.coordination import plot_coverage_timeline
   from jinwu.plotting.plotstyle import save_figure

   t0 = Time("2026-01-01T00:00:00", scale="utc")
   windows = {
       "Swift/BAT": [(t0 - 40*u.s, t0 + 60*u.s)],
       "SVOM/ECLAIRs": [(t0 - 25*u.s, t0 + 90*u.s)],
       "Fermi/GBM": [(t0 - 45*u.s, t0 + 20*u.s), (t0 + 45*u.s, t0 + 105*u.s)],
       "SVOM/GRM": [(t0 + 10*u.s, t0 + 80*u.s)],
   }
   fig, ax = plot_coverage_timeline(windows, t0=t0, figsize=(8, 3))
   save_figure(fig, "coverage.png")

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
   from jinwu.plotting.plotstyle import paper_style, save_figure
   from jinwu.time import Time

   t0 = Time("2025-01-01T00:00:00", scale="utc")
   windows = {
       "EP/WXT": read_gti("wxt_source.evt"),
       "Swift/BAT": read_gti("bat_survey.dph.gz"),
       "Fermi/GBM": read_gti("gbm_tte.fit.gz"),
       "SVOM/GRM": read_gti("grm_spectrum.pha", time_format="svom"),
   }
   with paper_style(template="aastex702", columns=2):
       fig, ax = plot_coverage_timeline(windows, t0=t0)
       save_figure(fig, "coverage_gti.png")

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

   from jinwu.plotting.plotstyle import apply_style, save_figure, style_context

   apply_style('paper')
   with style_context('dark'):
       fig, ax = overlay([lc_a, lc_b], labels=['WXT', 'FXT'])
       save_figure(fig, 'dark.png')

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

论文图与日常图
~~~~~~~~~~~~~~~~

``style_context("paper")`` 选用白底主题，保留日常诊断标题。
``paper_style(...)`` 为文章排版，默认省略 JinWu 创建的整图和面板标题，
把空间留给数据。即便传入 ``title`` 也遵循这条规则。
要保留标题，可指定 ``show_titles=True``。轴标签、图例、参数值、上限、
有效性警告和调用者直接添加的 Matplotlib 文字保留。
原生 Matplotlib 图可用 ``set_plot_title(ax, title)`` 或
``set_plot_title(fig, title)`` 复用该规则。

.. code-block:: python

   from jinwu.plotting.plotpanel import overlay, multi_panel
   from jinwu.plotting.plotstyle import paper_style, save_figure, style_context

   with paper_style(template="aastex702", columns=1):
       fig, ax = overlay([lc_a, lc_b], labels=["WXT", "FXT"])
       save_figure(fig, "single_column.png")

   with style_context("mono"), paper_style(
       template="aastex702", columns=2, render_scale=2
   ):
       fig, axes = multi_panel([lc_a, lc_b], labels=["WXT", "FXT"])
       save_figure(fig, "double_column.png")

``template="aastex702"`` 对应官方 AASTeX 7.0.2 的
``\documentclass[twocolumn]{aastex702}``。用 pdfLaTeX 在正文中实测，
未改版心或字体时，单栏 ``figure`` 宽 242.26653 TeX pt（约 3.35224 in），
跨栏 ``figure*`` 宽 513.11743 TeX pt（7.1 in），正文高 657.3189 TeX pt。
两种栏宽共用 10 TeX pt 正文字号。旧模板 ``aastex701`` 仍可用。
``columns`` 表示图片占用的栏数，``onecolumn`` 和 ``preprint2`` 需另测宽度。
也可用 ``paper_style(width=3.5, height=2.8, font_size=10)`` 指定最终英寸和字号。

模板优先使用 Matplotlib 已登记的 Latin Modern Roman 或 CMU Serif，
否则使用内置 STIXGeneral。公式用 Computer Modern 数学字体。
原生文本中 ``cmr10`` 会将某些度数符号或上标显示为连字，使用自定义字体时
请核对 ``°``、``±``、``²``、不等号和中文。
原生 Matplotlib 中 1 pt = 1/72 in，而 TeX 中 1 pt = 1/72.27 in，
故默认字号为 ``10 * 72 / 72.27 ≈ 9.9626401`` Matplotlib pt。
若调用者已经启用 ``text.usetex=True``，模板默认传 10，避免重复换算；
该已有配置仍需要用户自己的 TeX 环境，JinWu 不启用它、不改其 preamble。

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

裁边和图例
~~~~~~~~~~~~

``save_figure(fig, "plot.png")`` 默认输出 300 dpi 的 PNG。保存时根据实际
渲染范围裁去空白，保留约 3 pt 的边距，并检查长轴标的两端以及图外图例。
若某个自定义注释已用 ``set_in_layout(False)`` 排除，可传
``bbox_extra_artists=[note]`` 补回。Matplotlib 已经针对坐标轴裁掉的点或
误差棒需要核查数据范围，画布裁边不会修改 ``xlim``、``ylim`` 或数据。

* ``paper_style(pad_inches=0.03, ...)`` 指定最终英寸的边距，随
  ``render_scale`` 缩放。``style_context(..., pad_inches=...)`` 和
  ``save_figure(..., pad_inches=...)`` 直接使用导出英寸。可以指定零。
* 在 ``paper_style`` 或 ``style_context`` 中设 ``bbox_inches=None``，
  固定画布、停用自动调高和外扩。需要多图像素对齐时使用，并检查图外文字是否放得下。
  单次 ``save_figure(..., bbox_inches=None)`` 按当前画布导出。
  也可传入英寸单位的 Matplotlib ``Bbox`` 精确截取矩形。
* ``overlay`` 和 ``multi_panel`` 支持 ``legend="auto"``、``"inside"``、
  ``"bottom"``、``"right"``，或用 ``show_legend=False`` 关闭。
  两三个短标签优先放在图内空处，同样空旷时选择右上角。
  多面板按每个面板实际需要判断，四张各有一条曲线的图可各自保留一个图内标签。
  单个面板达到四项，或图例占用过多空间，才移到图外。
* 图外图例按字形实测分列。文章图通常在下方加高度，展示图优先在右侧加宽度。
  显式 ``figsize`` 或论文 ``height`` 保持画布，图例从已有空间中排布。
  固定长宽下内容太多时，请调整网格、放大画布或拆图。
* 标签写能区分曲线的仪器、滤光片或能段。测量值、置信区间、背景条件与
  模型假设适合放到图注。多条曲线同处一个面板时，``multi_panel``
  可以用 ``labels=[["WXT", "FXT"], "GBM"]`` 逐面板提供名称。
  联合谱用 ``plotfit(..., spectrum_labels=["FXTA", "FXTB"])`` 按谱编号命名。
  未提供名称时，多谱用 Spectrum 1、Spectrum 2 等编号区分。

按实际坐标框确定比例
~~~~~~~~~~~~~~~~~~~~

自动论文图在轴标、刻度、色条和图例就位后，测量主坐标框的宽和高。
``panel_aspect`` 表示宽除以高。单栏与跨栏共用以下目标，字号不会为适应比例而缩小。
可以用 ``paper_style(template="aastex702", panel_aspect=1.5)`` 调整目标。

.. list-table:: 自动论文图的主坐标框
   :header-rows: 1
   :widths: 45 23 32

   * - 结构
     - 目标宽高比
     - 行高比例
   * - 单图、1×2、2×2、3×2 网格
     - 1.7
     - 等高
   * - 两层等高、两层谱
     - 2.0
     - 1:1 或 3:2
   * - 三到四层等高、三层谱
     - 2.2
     - 等高或 3:3:2
   * - 主图加残差、两层 Txx
     - 1.7
     - 3:1 或 3:0.9
   * - 三层 Txx、光变加两条校准量
     - 2.2 或 2.0
     - 2.25:2.1:0.72 或 3:1:1
   * - 天区图、探测器图、corner
     - 由投影、等比例像素或方形格子决定
     - 不拉伸图像

高度按最高一行计算，其余行按给定比例保留。时间轴为仪器行名预留最低高度。
自动使用 AASTeX 栏宽时按 8 in 图高给图注留出空间。若 3–4 层跨栏纵排太高，
会居中使用部分版宽。图例太宽或自定义比例与版心冲突时会警告。
8 in 是 JinWu 的排版选择，实际图注长度仍需在论文中检查。
需要铺满跨栏时可明确设置 ``width=7.1`` 并选用两列网格。
手动布局、等比例地图、额外标注的裁边结果会改变外框尺寸。

.. figure:: /_static/plotstyle_panels.png
   :alt: 一栏短图例、一栏外置图例和跨栏外置图例在 AASTeX 7.0.2 正文中的对比
   :width: 100%

   同一组合成曲线在单栏和跨栏中的排版示例。上方两图的坐标框等大，
   右图额外留出图例高度，下方跨栏图沿用相同的坐标框宽高比。

论文上下文外，paper/mono 用日常尺寸，talk/dark 用独立的展示尺寸：

.. list-table:: 屏幕标准布局
   :header-rows: 1
   :widths: 45 25 30

   * - 结构
     - 日常宽×高
     - 报告/深底宽×高
   * - 单图
     - 8×4.8
     - 10.5×6.5
   * - 2 / 3 / 4 层等高
     - 8×6.4 / 8×8 / 8×9.6
     - 9×6.5 / 8×6.5 / 非标准
   * - 主图与残差、双层谱或 Txx
     - 8×6
     - 10×6.5
   * - 三层谱、Txx 或演化
     - 8×8
     - 8×6.5，演化图 10×6.5
   * - 1×2 / 2×2 / 3×2 网格
     - 10×4.8 / 10×8 / 10×11.2
     - 12×5 / 12×6.5 / 非标准
   * - corner 2 / 3 / 4 维
     - 6×6 / 8×8 / 10×10
     - 6.5×6.5 / 6.5×6.5 / 非标准

表中是加图外图例之前的画布尺寸。报告版以 16:9 页面为参考，日常长图适合滚动查看。
dark 论文图按论文栏宽和正文字号排版。

.. code-block:: python

   from jinwu.plotting.plotpanel import multi_panel
   from jinwu.plotting.plotstyle import paper_style, save_figure

   with paper_style(template='aastex702', columns=2):
       fig, axes = multi_panel([lc_a, lc_b, lc_a, lc_b], grid=(2, 2))
       save_figure(fig, 'four_panels.png')

``multi_panel`` 不传 grid 仍纵向排列；始终返回按输入顺序的 ``list[Axes]``，
空格不创建轴。height_ratios 按行解释；同一行的 PanelSpec.height_ratio 冲突时，
须明确传入行比例。sharex=True 的网格只在每列最下方已占用位置显示 x 标签。
不会自动分页、丢弃面板或替调用者决定共享不同物理量的坐标轴。

``resolve_layout(kind, nrows=..., ncols=..., ...)`` 是不建图、不修改 rcParams 的
查询入口，返回独立的 ``figure_kwargs``、``gridspec_kw``、``savefig_kwargs``。
kind 支持 single、stack、residual、spectrum、txx、evolution、grid、image、corner；
非单图须传实际结构，调用方提供科学比例，解析器不从 Figure.axes 猜测。
直接用 Matplotlib 画图时，在添加文字与图例后调用一次 ``fit_panel_aspect``。

.. code-block:: python

   import matplotlib.pyplot as plt
   from jinwu.plotting.plotstyle import (
       fit_panel_aspect, paper_style, place_legend, resolve_layout, save_figure,
   )

   with paper_style(template="aastex702", columns=1):
       layout = resolve_layout()
       fig, ax = plt.subplots(**layout["figure_kwargs"])
       ax.plot([1, 2, 3], [4, 2, 1], label="Model")
       ax.set(xlabel="Time (s)", ylabel="Rate (counts/s)")
       place_legend(ax)
       fit_panel_aspect(ax)
       save_figure(fig, "model.png", **layout["savefig_kwargs"])
       plt.close(fig)

已有 ``ax`` 的尺寸由调用者决定。新建图时，显式 ``figsize`` 优先于
论文 ``height``，之后才使用自动论文尺寸或屏幕尺寸。``resolve_layout`` 返回
初始画布，调整单张图不会修改下一张图的默认大小。``paper_figsize`` 保留兼容用途。
超出标准结构时，既有入口会警告并使用原尺寸兜底，保留全部面板。
直接查询没有提供 ``figsize`` 或 ``fallback`` 时会报错。
不支持自动调整的天区投影或第三方代码应检查最终输出。

参数片段和图注
~~~~~~~~~~~~~~~~

:mod:`jinwu.reporting` 的函数只返回字符串，可以用空格、换行或自己的文字拼接。
``fmt="txt"`` 返回 Unicode 纯文本，``"latex"`` 用 ``\(...\)`` 包裹公式，
``"md"`` 用 ``$...$``，适用于支持数学公式的 Markdown 或 Obsidian。
下面使用示意数值。

.. code-block:: python

   from jinwu.reporting import (
       format_column_density, format_duration, format_fit_statistic,
       format_flux, format_parameter, format_photon_index,
   )

   def caption(fmt):
       return " ".join([
           format_flux(2.34e-11, (2.1e-12, 3.2e-12), band=(0.5, 4),
                       frame="observer", kind="unabsorbed", fmt=fmt),
           format_photon_index(1.8, (0.2, 0.3), fmt=fmt),
           format_fit_statistic("W-stat", 31.2, 29, fmt=fmt),
       ])

   print(caption("txt"))
   print(caption("latex"))
   print(caption("md"))
   print(format_flux(3e-12, limit="upper", confidence=0.90))
   print(format_column_density(2.5e21))
   print(format_duration(14.2, 0.5, name="T90"))
   print(format_parameter("kT", 0.6, 0.1, unit="keV"))

``error`` 使用非负的单个误差或 ``(下侧距离, 上侧距离)``。上下限传界值和
``limit="upper"`` 或 ``"lower"``。只有已知置信水平时才传 0 到 1 之间的
``confidence``。``digits`` 控制中心值的有效数字，误差保留两位有效数字。
``Quantity`` 按单位换算，裸误差跟随中心值的原始单位。纯数值流量使用
erg cm⁻² s⁻¹，能段用 keV，时长用 s，柱密度用 cm⁻²。
例如 XSPEC 中单位为 10²² cm⁻² 的柱密度参数，需先乘 10²²。
通用函数的 ``name=None`` 可输出表格中的单个值。
``format_fit_statistic`` 保留统计量和自由度两个数字。

对于存档单谱，可直接传入 ``format_flux(fit["flux_unabs"], kind="unabsorbed")``
和 ``format_photon_index(fit["parameters"]["powerlaw.PhoIndex"])``。
先核对实际参数名、能段、吸收模型和 ``effective_statistic``。
存档误差只在 ``error_status="ok"`` 时使用，缺失区间不会被解释成上限。
图注中的模型假设、时间窗和区间口径由调用者按实际分析补充。

LaTeX 插入与实测
~~~~~~~~~~~~~~~~

普通满栏图可按对应栏宽插入。部分跨栏宽度、等比例地图和 corner 建议使用
PNG 自带分辨率对应的自然尺寸。``render_scale=2`` 时按一半大小插入。

.. code-block:: latex

   \begin{figure}
     \centering
     \includegraphics[width=\columnwidth]{single_column.png}
   \end{figure}
   \begin{figure*}
     \centering
     \includegraphics[scale=0.5]{double_column.png}
   \end{figure*}

AASTeX 的 ``\plotone`` 默认宽度是 ``0.85\linewidth``，``\plottwo`` 每图是
``0.425\linewidth``，并受 ``\epsscale`` 影响。使用这些宏或子图时，应把实际
部分栏宽传入：例如 ``width=0.85 * 3.352239``。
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
       template='aastex702', columns=1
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

* `AASTeX 7.0.2 模板 <https://journals.aas.org/wp-content/uploads/2026/06/aastex702.zip>`_。
* `Matplotlib 保存图像 <https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html>`_
  与 `约束布局 <https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html>`_。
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
EP 观测摘要见 :mod:`jinwu.reporting.ep`，暂现源值班简报见 :mod:`jinwu.reporting.ta`。
:mod:`jinwu.utils.provenance` 的 JSON 工具统一处理非有限值和原子写入。
