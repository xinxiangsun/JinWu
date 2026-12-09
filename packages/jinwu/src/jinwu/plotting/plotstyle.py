"""jinwu 科学产品的统一绘图样式。

所有绘图模块（plot/products/upperlimit/fit/time 的绘图路径）都应通过本模块
取色、应用 rcParams 并保存图片，避免散落各处的硬编码颜色/字号/dpi。

默认六色取自 Okabe–Ito（Color Universal Design, 2008）；深底适配色尚需
结合实际图像与用户体验验收，不保证对每种色觉都可区分。按科学语义选用
点形、线型、hatch 或直接标签，避免只靠颜色传达身份或显著性。

用法::

    from jinwu.plotting.plotstyle import apply_style, get_style, save_figure

    apply_style("dark")
    ax.plot(x, y, color=get_style()["palette"]["data"])
    save_figure(fig, output_base)  # PNG, 300 dpi

PALETTE/SERIES_COLORS 是保留原色值的默认常量，不是动态主题视图。
注释框底色取 ``mpl.rcParams["axes.facecolor"]``，不要假定为白色。
导入不修改 rcParams、不选择后端；上下文为进程全局，非线程隔离。
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Sequence
import warnings

import numpy as np
import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.transforms import Bbox

__all__ = [
    "PALETTE",
    "SERIES_COLORS",
    "apply_style",
    "style_context",
    "get_style",
    "series_style",
    "corner_kwargs",
    "paper_style",
    "paper_figsize",
    "resolve_layout",
    "save_figure",
    "set_log_axis",
    "format_log_axis",
    "format_math_label",
    "needs_sci",
]

#: 默认语义调色板（非动态视图）；运行时主题通过 get_style() 查询。
PALETTE: dict[str, str] = {
    "data": "#0072B2",        # 蓝 — 源数据点/误差棒
    "model": "#D55E00",       # 朱红 — 折叠模型曲线
    "background": "#8C8C8C",  # 中灰 — 本底（靠明度区分，不依赖色相）
    "net": "#009E73",         # 蓝绿 — 净信号
    "residual": "#0072B2",    # 残差面板数据点
    "reference": "#404040",   # 参考线（零线/阈值）；仍需标签说明含义
    "band": "#E69F00",        # 橙 — 高亮色带 / T90 区间 / 注释
    "secondary": "#CC79A7",   # 红紫 — 次要序列
    "tertiary": "#56B4E9",    # 天蓝 — 次要序列
    "text": "#1F2937",        # 标注正文
    "muted": "#767676",       # 次要标注（坐标数字等弱化文字）
    # Bayesian block 色带：显著块用橙、非显著块用浅蓝交替。
    # 同时保留边界/标签，不仅用色差表达显著性。
    "block_sig": "#E69F00",        # 显著块填充
    "block_sig_edge": "#9C6200",   # 显著块边框
    "block_sig_text": "#5C3D00",   # 显著块内文字
    "block_alt_a": "#9ECAE1",      # 非显著块交替填充（浅蓝两档）
    "block_alt_b": "#C6DBEF",
    "block_alt_edge": "#2C5985",   # 非显著块边框
    "block_alt_text": "#17375E",   # 非显著块内文字
    "block_edge": "#404040",       # 块分隔线
}

#: 默认多序列六色常量（非动态视图）；运行时用 series_style() 取色与冗余编码。
SERIES_COLORS: tuple[str, ...] = (
    PALETTE["data"],        # 蓝（深）
    PALETTE["band"],        # 橙（浅）
    PALETTE["net"],         # 蓝绿（中）
    PALETTE["tertiary"],    # 天蓝（浅）
    PALETTE["model"],       # 朱红（深）
    PALETTE["secondary"],   # 红紫（中）
)

#: 中文字体回退链（标签/标题含中文时避免豆腐块）。
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "WenQuanYi Zen Hei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans CN",
    "SimHei",
    "Microsoft YaHei",
)

_THEMES = {
    "paper": {"palette": PALETTE.copy(), "series_colors": SERIES_COLORS, "cmap": "cividis"},
    "talk": {"palette": PALETTE.copy(), "series_colors": SERIES_COLORS, "cmap": "cividis"},
    "dark": {
        "palette": {
            **PALETTE, "data": "#56B4E9", "model": "#F28E6B",
            "background": "#A7ADB7", "net": "#7CCBA2", "residual": "#56B4E9",
            "reference": "#C9D1DD", "secondary": "#D8A7CF", "tertiary": "#B3DFF2",
            "text": "#F0F3F7", "muted": "#B9C2CF", "block_sig_edge": "#E69F00",
            "block_sig_text": "#F0F3F7", "block_alt_a": "#29465C",
            "block_alt_b": "#365970", "block_alt_edge": "#B3DFF2",
            "block_alt_text": "#F0F3F7", "block_edge": "#C9D1DD",
        },
        "series_colors": ("#56B4E9", "#E69F00", "#7CCBA2", "#B3DFF2", "#F28E6B", "#D8A7CF"),
        "cmap": "cividis",
    },
    "mono": {
        "palette": {
            "data": "#202020", "model": "#606060", "background": "#888888",
            "net": "#404040", "residual": "#202020", "reference": "#505050",
            "band": "#BBBBBB", "secondary": "#707070", "tertiary": "#909090",
            "text": "#202020", "muted": "#606060", "block_sig": "#BBBBBB",
            "block_sig_edge": "#303030", "block_sig_text": "#202020",
            "block_alt_a": "#DDDDDD", "block_alt_b": "#EEEEEE",
            "block_alt_edge": "#707070", "block_alt_text": "#202020", "block_edge": "#505050",
        },
        "series_colors": ("#202020", "#707070", "#404040", "#909090", "#505050", "#808080"),
        "cmap": "Greys",
    },
}
_CURRENT_STYLE = "paper"
_STYLE_APPLIED = False
_PAPER_STYLE_DEPTH = 0
_PAPER_PARAMS = None
_PAPER_LAYOUT = None  # Unscaled width, optional height, columns and render_scale.
_BBOX_DEFAULT = Ellipsis  # Stable when a caller retains save_figure across reloads.


def get_style() -> dict:
    """Return an independent theme snapshot without initializing Matplotlib.

    Keys are ``name``, ``palette`` (semantic colors), ``series_colors`` (tuple)
    and ``cmap``. PALETTE/SERIES_COLORS remain static default-color constants.
    """
    return {"name": _CURRENT_STYLE, **deepcopy(_THEMES[_CURRENT_STYLE])}


def series_style(index: int) -> dict:
    """Return color/marker/linestyle/hatch for a zero-based cyclic series.

    Use only fields appropriate to the scientific meaning (e.g. no marker for
    a continuous model). Six encodings repeat; use direct labels or panels for
    larger collections. This query does not apply a style.
    """
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ValueError("series index must be a nonnegative integer")
    i = index % 6
    return {
        "color": _THEMES[_CURRENT_STYLE]["series_colors"][i],
        "marker": ("o", "s", "D", "P", "X", "h")[i],
        "linestyle": ("-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)))[i],
        "hatch": ("/", "\\", "|", "-", "+", "x")[i],
    }


def corner_kwargs(series: int = 0) -> dict:
    """Return independent visual kwargs for optional corner.py, without importing it.

    This query does not initialize a theme. Fonts, strokes and point diameters
    use current rcParams; colors/line patterns use the selected series. Neither
    this helper nor the theme sets bins, weights, range, axes_scale, smoothing,
    levels or quantiles. The default 1-D histogram is a step outline (corner's
    own default); leaving histtype unset also supports user-selected smooth1d.
    The 2-D view uses sample points and unfilled contours, without a white
    center fill. Probability levels remain the caller's scientific choice.

    Create the figure inside the same context, because corner otherwise picks
    its own canvas. Disable constrained_layout for corner's own subplot layout::

        import corner  # optional, installed separately
        import matplotlib.pyplot as plt

        with style_context("dark"), paper_style(
            template="aastex701", columns=2, height=5,
        ):
            fig = plt.figure(layout="none")
            kwargs = corner_kwargs(series=1)
            kwargs["hist_kwargs"].update(linewidth=1.2)  # explicit export units
            corner.corner(samples, fig=fig, labels=["x", "y"], **kwargs)
            save_figure(fig, "posterior")

    Returned nested dictionaries are independent: update them before passing
    them to corner. For data_kwargs use corner's ms/mec aliases, not duplicate
    markersize/markeredgecolor keys. Truth markers inherit rc sizes from corner.
    Dense or many-parameter plots may need more space, not smaller text.
    """
    from matplotlib.font_manager import FontProperties

    appearance = series_style(series)
    title_kwargs = {
        "fontsize": FontProperties(size=mpl.rcParams["axes.titlesize"]).get_size_in_points(),
        "color": mpl.rcParams["text.color"],
    }
    if _PAPER_LAYOUT is None and _CURRENT_STYLE in ("talk", "dark"):
        # Corner leaves a small fixed top margin for the diagonal titles.
        title_kwargs["pad"] = 0.5 * mpl.rcParams["axes.titlepad"]
    return {
        "color": appearance["color"],
        "truth_color": _THEMES[_CURRENT_STYLE]["palette"]["reference"],
        "plot_density": False, "fill_contours": False, "no_fill_contours": True,
        "label_kwargs": {
            "fontsize": FontProperties(size=mpl.rcParams["axes.labelsize"]).get_size_in_points(),
            "color": mpl.rcParams["axes.labelcolor"],
        },
        "title_kwargs": title_kwargs,
        "hist_kwargs": {
            "color": appearance["color"], "linestyle": appearance["linestyle"],
            "linewidth": mpl.rcParams["lines.linewidth"],
        },
        "contour_kwargs": {
            "colors": [appearance["color"]], "linestyles": [appearance["linestyle"]],
            "linewidths": mpl.rcParams["lines.linewidth"],
        },
        # corner inserts ms/mec itself: use its aliases to avoid conflicting keys.
        "data_kwargs": {
            "color": appearance["color"], "ms": mpl.rcParams["lines.markersize"],
            "mec": "none", "alpha": 0.15,
        },
    }


def _available_cjk_fonts() -> list[str]:
    """筛选可用中文字体 / Find installed CJK fonts in preference order.

    查询 Matplotlib 字体缓存；失败返回空列表，不安装或下载字体。
    Inspect Matplotlib's font cache; return [] on failure, without installing fonts.
    """
    try:
        from matplotlib import font_manager

        available = {font.name for font in font_manager.fontManager.ttflist}
        return [name for name in _CJK_FONT_CANDIDATES if name in available]
    except Exception:
        return []


def _style_params(name: str = "paper") -> dict:
    """Build visual defaults without changing rcParams or the backend."""
    theme = _THEMES[name]
    palette = theme["palette"]
    face = "#151A23" if name == "dark" else "white"
    large = name in ("talk", "dark")
    font_size = 16 if large else 10
    # DejaVu 在前、CJK 在后：matplotlib ≥3.6 按字形逐级回退，
    # 拉丁字母/数学符号（含 U+2212 负号）用 DejaVu，中文字符落到 CJK 字体。
    sans_serif = ["DejaVu Sans", *_available_cjk_fonts()]
    return {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": face,
        "axes.facecolor": face,
        "savefig.facecolor": "auto",
        "text.color": palette["text"],
        "axes.labelcolor": palette["text"],
        "axes.edgecolor": palette["reference"],
        "xtick.color": palette["text"],
        "ytick.color": palette["text"],
        "legend.labelcolor": palette["text"],
        "legend.facecolor": face,
        "legend.edgecolor": palette["reference"],
        "grid.color": palette["muted"],
        "axes.prop_cycle": mpl.cycler(color=theme["series_colors"]),
        "image.cmap": theme["cmap"],
        "font.size": font_size,
        "font.family": "sans-serif",
        "font.sans-serif": sans_serif,
        # mathtext 始终用 DejaVu：CJK 字体缺 U+2212（负号）等数学字形，
        # 混排时会导致 10^-9 这类指数出现豆腐块。
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "figure.titlesize": font_size,
        "figure.labelsize": font_size,
        "axes.titlesize": font_size,
        "axes.titlepad": 12 if large else 8,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "legend.title_fontsize": font_size,
        "legend.frameon": False,
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.linewidth": 1.2 if large else 0.8,
        "lines.linewidth": 2.2 if large else 1.4,
        "lines.markersize": 6 if large else 4,
        "lines.markeredgewidth": 0.9 if large else 0.6,
        "errorbar.capsize": 3 if large else 2,
        "xtick.major.size": 5.5 if large else 3.5,
        "ytick.major.size": 5.5 if large else 3.5,
        "xtick.minor.size": 3 if large else 2,
        "ytick.minor.size": 3 if large else 2,
        "xtick.major.width": 1.2 if large else 0.8,
        "ytick.major.width": 1.2 if large else 0.8,
        "xtick.minor.width": 0.9 if large else 0.6,
        "ytick.minor.width": 0.9 if large else 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.unicode_minus": False,
    }


def apply_style(name: str | None = None) -> None:
    """Apply paper/talk/dark/mono defaults; no-arg calls initialize only once.

    Explicit names reapply visual defaults. Importing/querying never initializes
    Matplotlib. This changes process-global state, not the selected backend or
    existing artists, and is not thread-safe.
    """
    global _STYLE_APPLIED, _CURRENT_STYLE
    if name is None and _STYLE_APPLIED:
        return
    name = _CURRENT_STYLE if name is None else name
    if not isinstance(name, str) or name not in _THEMES:
        raise ValueError(f"Unknown theme {name!r}; choose from {tuple(_THEMES)}")
    params = _style_params(name)
    if _PAPER_PARAMS is not None:
        params.update(_PAPER_PARAMS)
    mpl.rcParams.update(params)
    _CURRENT_STYLE = name
    _STYLE_APPLIED = True


@contextmanager
def style_context(name: str | None = None):
    """Temporarily select a theme, restoring rcParams and paper state on exit.

    ``None`` initializes locally only if needed; otherwise callers' rcParams
    are preserved, including for OO Figure/Agg jobs. Nested contexts and errors
    restore all style state. Like rc_context, this is process-global and does
    not switch or restore the backend.
    """
    global _STYLE_APPLIED, _CURRENT_STYLE, _PAPER_STYLE_DEPTH, _PAPER_PARAMS, _PAPER_LAYOUT
    previous = (_STYLE_APPLIED, _CURRENT_STYLE, _PAPER_STYLE_DEPTH, _PAPER_PARAMS, _PAPER_LAYOUT)
    with mpl.rc_context():
        try:
            apply_style(name)
            yield
        finally:
            (_STYLE_APPLIED, _CURRENT_STYLE, _PAPER_STYLE_DEPTH,
             _PAPER_PARAMS, _PAPER_LAYOUT) = previous


@contextmanager
def paper_style(
    *, height: float | None = None, width: float | None = None, template: str | None = None,
    columns: int = 1, font_size: float | None = None,
    font_family: str | None = None, render_scale: float = 1.0,
):
    """论文图局部排版 / Style new figures for a known final insertion size.

    Parameters
    ----------
    height, width : float
        Final height/width in inches, before render_scale. With height=None,
        resolve_layout selects height per figure; rcParams supplies only the
        single-panel fallback (2.6 / 3.3 inches for columns=1 / 2). Native
        Matplotlib and legacy paper_figsize do not infer panel structure.
        Width is required without a template and overrides template widths.
    template : str
        Only AASTeX 7.0.1 (2025/05/09), pdfLaTeX, twocolumn with no geometry or
        font overrides. Derived widths are (7.1-.3125-6/72.27)/2 and 7.1 inches;
        the default body size is 10 TeX pt. Other manuscripts require measured
        dimensions/fonts. See https://journals.aas.org/aastex-package-for-manuscript-preparation/.
    columns : int
        Single-column figure / spanning figure* within that twocolumn document,
        not the document's onecolumn/preprint2 options. Both use equal text size.
    font_size : float
        All regular text uses this final target, including ticks, offsets,
        legend/title, annotations and colorbars. Explicit values retain the
        Matplotlib size-argument semantics (default 10 without a template).
        Template defaults are 10*72/72.27 Matplotlib pt for native rendering,
        or 10 for an already enabled usetex path, avoiding double conversion.
        Neither text.usetex nor the user's LaTeX preamble is changed.
    font_family : str
        Native template default: bundled cmr10 with CM mathtext; legacy numeric
        calls: Times New Roman with STIX. Explicit font names win. Missing fonts
        warn with the selected fallback; DejaVu Serif and installed CJK fonts
        cover other glyphs. Native rendering is not pixel-identical to TeX.
    render_scale : float
        Positive export/final-size ratio, default 1. Canvas, fonts, default
        strokes, marker diameters, caps, ticks and pt/in padding scale together;
        insert at 1/render_scale. Scatter area follows marker diameter squared,
        annotation arrow mutation size follows fontsize. Fractional layout and
        font-relative legend spacing, or dashes already scaled by linewidth, do
        not scale again. Nested scales start from unscaled defaults.

    Notes
    -----
    Create and save within this process-global (not thread-local) context.
    Explicit artist/figure arguments > paper layout > theme defaults, in either
    nesting order. Theme colors are preserved; exceptions restore all state.
    No existing figure is changed. Explicit figsize remains export inches;
    explicit artist sizes and arrowprops (e.g. shrinkA/B) remain export points,
    and callers must compensate those themselves.

    save_figure defaults to PNG at 300 dpi and bbox_inches=None here, retaining
    the full physical canvas. Explicit cropping, changed canvas dimensions or
    fonts can invalidate the equal-body-size intent. Increasing DPI alone does
    not enlarge text. Prefer full-width includegraphics with columnwidth or
    textwidth. AASTeX plotone defaults to .85*linewidth: pass that actual width,
    not a full-column width, for such an insertion. Layout/font fidelity needs
    validation in the final manuscript; a publisher may rescale it later.
    """
    from matplotlib import font_manager

    if template is not None and (not isinstance(template, str) or template != "aastex701"):
        raise ValueError(f"Unknown paper template {template!r}; choose 'aastex701' or None")
    if isinstance(columns, bool) or not isinstance(columns, Integral) or columns not in (1, 2):
        raise ValueError("columns must be the integer 1 or 2 within a twocolumn manuscript")
    if template == "aastex701":
        if width is None:
            # aastex701.cls v7.0.1: textwidth 7.1in; columnsep .3125in + 6 TeX pt.
            width = (7.1 - 0.3125 - 6 / 72.27) / 2 if columns == 1 else 7.1
        if font_size is None:
            font_size = 10 if mpl.rcParams["text.usetex"] else 10 * 72 / 72.27
    if font_size is None:
        font_size = 10
    if font_family is None:
        font_family = "cmr10" if template else "Times New Roman"
    rc_height = (2.6 if columns == 1 else 3.3) if height is None else height
    for key, value in (("width", width), ("height", rc_height),
                       ("font_size", font_size), ("render_scale", render_scale)):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not all(isfinite(value * render_scale) and value * render_scale > 0
               for value in (width, rc_height, font_size)):
        raise ValueError("scaled dimensions and font_size must be finite and positive")
    if not isinstance(font_family, str) or not font_family.strip():
        raise ValueError("font_family must be a nonempty font name")
    try:
        font_path = font_manager.findfont(
            font_manager.FontProperties(family=font_family), fallback_to_default=False,
        )
    except ValueError:
        font_path = font_manager.findfont(
            font_manager.FontProperties(family=["Liberation Serif", "DejaVu Serif"]),
        )
        warnings.warn(
            f"Font {font_family!r} unavailable; using "
            f"{font_manager.FontProperties(fname=font_path).get_name()!r}.",
            UserWarning, stacklevel=2,
        )
    resolved_font = font_manager.FontProperties(fname=font_path).get_name()
    font_size *= render_scale
    scale = font_size / 10
    params = {
        "figure.figsize": (width * render_scale, rc_height * render_scale),
        "figure.constrained_layout.use": True,
        "font.family": [resolved_font, "DejaVu Serif", *_available_cjk_fonts()],
        "font.size": font_size, "mathtext.fontset": "cm" if template else "stix",
        "axes.formatter.use_mathtext": bool(template),
        "mathtext.default": "it" if template else "regular",
        "figure.titlesize": font_size, "figure.labelsize": font_size,
        "axes.labelsize": font_size, "axes.titlesize": font_size,
        "xtick.labelsize": font_size, "ytick.labelsize": font_size,
        "legend.fontsize": font_size, "legend.title_fontsize": font_size,
        "axes.grid": False, "axes.linewidth": 0.65 * scale,
        "lines.linewidth": scale, "lines.markersize": 4 * scale,
        "lines.markeredgewidth": 0.5 * scale, "errorbar.capsize": 2 * scale,
        "axes.labelpad": 3 * scale, "axes.titlepad": 8 * scale,
        "patch.linewidth": scale, "grid.linewidth": 0.6 * scale,
        "hatch.linewidth": scale,
        "savefig.pad_inches": mpl.rcParamsDefault["savefig.pad_inches"] * render_scale,
        "figure.constrained_layout.w_pad": mpl.rcParamsDefault["figure.constrained_layout.w_pad"] * render_scale,
        "figure.constrained_layout.h_pad": mpl.rcParamsDefault["figure.constrained_layout.h_pad"] * render_scale,
        "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    # Boxplot artists use their own rc sizes; start unscaled even when nested.
    for key in (
        "boxplot.boxprops.linewidth", "boxplot.whiskerprops.linewidth",
        "boxplot.capprops.linewidth", "boxplot.medianprops.linewidth",
        "boxplot.meanprops.linewidth", "boxplot.meanprops.markersize",
        "boxplot.flierprops.markersize",
        "boxplot.flierprops.markeredgewidth",
    ):
        params[key] = mpl.rcParamsDefault[key] * scale
    for axis in ("xtick", "ytick"):
        for level, length, stroke in (("major", 3.5, 0.65), ("minor", 2, 0.45)):
            params[f"{axis}.{level}.size"] = length * scale
            params[f"{axis}.{level}.width"] = stroke * scale
            params[f"{axis}.{level}.pad"] = 3 * scale

    global _PAPER_STYLE_DEPTH, _PAPER_PARAMS, _PAPER_LAYOUT
    with style_context():
        mpl.rcParams.update(params)
        _PAPER_PARAMS = params
        _PAPER_LAYOUT = {"width": width, "height": height,
                         "columns": columns, "render_scale": render_scale}
        _PAPER_STYLE_DEPTH += 1
        yield


def paper_figsize(
    default: tuple[float, float], figsize: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """解析最终画布尺寸 / Resolve the final canvas size.

    显式 ``figsize`` 优先；否则在 ``paper_style`` 内取当前画布，否则用 default。
    不修改 rcParams 或 figure。
    An explicit figsize wins; otherwise use the active paper_style canvas, else
    the caller's default. Does not modify rcParams or any figure.
    """
    if figsize is not None:
        return tuple(figsize)
    if _PAPER_STYLE_DEPTH:
        return tuple(mpl.rcParams["figure.figsize"])
    return default


# Standard outer sizes for representative scientific content.
# Grid/stack share the ordinary grid entries; semantic panels stay distinct.
_SCREEN_LAYOUTS = {
    ("grid", 1, 1): ((8, 4.8), (12, 6.5)),
    ("grid", 2, 1): ((8, 6.4), (12, 6.5)),
    ("grid", 3, 1): ((8, 8.0), (12, 6.5)),
    ("grid", 4, 1): ((8, 9.6), None),
    ("grid", 1, 2): ((10, 4.8), (12, 5.0)),
    ("grid", 2, 2): ((10, 8.0), (12, 6.5)),
    ("grid", 3, 2): ((10, 11.2), None),
    ("residual", 2, 1): ((8, 6.0), (12, 6.5)),
    ("spectrum", 2, 1): ((8, 6.0), (12, 6.5)),
    ("spectrum", 3, 1): ((8, 8.0), (12, 6.5)),
    ("txx", 2, 1): ((8, 6.0), (12, 6.5)),
    ("txx", 3, 1): ((8, 8.0), (12, 6.5)),
    ("evolution", 3, 1): ((8, 8.0), (12, 6.5)),
    ("corner", 2, 2): ((6, 6), (6.5, 6.5)),
    ("corner", 3, 3): ((8, 8), (6.5, 6.5)),
    ("corner", 4, 4): ((10, 10), None),
}


_PAPER_HEIGHTS = {
    ("grid", 1, 1): (2.6, 3.3),
    ("grid", 2, 1): (4.1, 4.6),
    ("grid", 3, 1): (5.6, 6.0),
    ("grid", 4, 1): (7.1, 7.4),
    ("grid", 1, 2): (None, 3.3),
    ("grid", 2, 2): (None, 5.8),
    ("grid", 3, 2): (None, 7.8),
    ("residual", 2, 1): (3.4, 4.0),
    ("spectrum", 2, 1): (3.8, 4.4),
    ("spectrum", 3, 1): (5.4, 5.8),
    ("txx", 2, 1): (3.5, 4.0),
    ("txx", 3, 1): (5.6, 6.0),
    ("evolution", 3, 1): (5.6, 6.0),
}


def _positive_layout_values(values, count, name):
    """Validate a size/ratio sequence, returning a detached tuple."""
    message = f"{name} must contain {count} finite positive numbers"
    if isinstance(values, (str, bytes)):
        raise ValueError(message)
    try:
        values = tuple(values)
    except TypeError:
        raise ValueError(message) from None
    if len(values) != count or any(
        isinstance(value, bool) or not isinstance(value, Real)
        or not isfinite(value) or value <= 0 for value in values
    ):
        raise ValueError(message)
    return values


def resolve_layout(kind="single", *, nrows=1, ncols=1, figsize=None,
                   height_ratios=None, fallback=None) -> dict:
    """Resolve standard outer dimensions without creating figures or changing rc.

    ``nrows``/``ncols`` are the actual scientific subplot structure, not the
    manuscript columns or a count inferred from existing axes. Callers must
    supply them for non-single layouts. Kinds: single (1x1), stack (Nx1),
    residual (2x1), spectrum (Nx1, N>=2), txx (2/3x1), evolution (3x1),
    grid (any positive shape), corner (square parameter grid). Valid shapes
    beyond table capacity remain available through explicit sizes/fallbacks.

    Priority: explicit figsize (export inches), fixed paper height, automatic
    paper table, then screen table (paper/mono daily, talk/dark presentation).
    Paper table height uses the columns category, not a guessed width; corner
    is square at the requested width. Paper dimensions multiply render_scale
    exactly once. No theme/font/backend initialization occurs here.

    Returns fresh ``figure_kwargs`` (figsize, layout='constrained', or 'none'
    for corner), ``gridspec_kw`` (only supplied, unscaled height_ratios), and
    ``savefig_kwargs``. Paper and successful automatic table lookups preserve
    the canvas via bbox_inches=None; nonpaper explicit/fallback sizes retain
    legacy saving defaults via an empty dict. Caller overrides may be merged
    last, including an explicit layout engine or bounding box.

    Unsupported automatic requests raise ValueError unless fallback=(W,H) is
    supplied. Fallback warns and uses that legacy size on screen; auto paper
    retains requested width and treats fallback H as final, unscaled inches.
    Readability at these sizes depends on the amount of text and data shown.
    All dimensions, ratios and structures are validated even when overridden.
    """
    kinds = ("single", "stack", "residual", "spectrum", "txx", "evolution", "grid", "corner")
    if not isinstance(kind, str) or kind not in kinds:
        raise ValueError(f"Unknown layout kind {kind!r}; choose from {kinds}")
    for name, value in (("nrows", nrows), ("ncols", ncols)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    valid_shape = {
        "single": nrows == ncols == 1,
        "stack": ncols == 1,
        "residual": nrows == 2 and ncols == 1,
        "spectrum": nrows >= 2 and ncols == 1,
        "txx": nrows in (2, 3) and ncols == 1,
        "evolution": nrows == 3 and ncols == 1,
        "grid": True,
        "corner": nrows == ncols,
    }[kind]
    if not valid_shape:
        raise ValueError(f"Layout kind {kind!r} is incompatible with shape {nrows}x{ncols}")
    if figsize is not None:
        figsize = _positive_layout_values(figsize, 2, "figsize")
    if fallback is not None:
        fallback = _positive_layout_values(fallback, 2, "fallback")
    gridspec_kw = {}
    if height_ratios is not None:
        gridspec_kw["height_ratios"] = list(
            _positive_layout_values(height_ratios, nrows, "height_ratios"))
    key = ("grid" if kind in ("single", "stack") else kind, nrows, ncols)
    used_fallback = False
    if figsize is not None:
        size = tuple(figsize)
    else:
        if _PAPER_LAYOUT is not None:
            width = _PAPER_LAYOUT["width"]
            height = _PAPER_LAYOUT["height"]
            columns = _PAPER_LAYOUT["columns"]
            if height is None:
                if kind == "corner":
                    height = width if nrows in ((2,) if columns == 1 else (2, 3, 4)) else None
                else:
                    height = _PAPER_HEIGHTS.get(key, (None, None))[columns - 1]
            size = (width, height) if height is not None else None
        else:
            size = _SCREEN_LAYOUTS.get(key, (None, None))[int(_CURRENT_STYLE in ("talk", "dark"))]
        if size is None:
            purpose = (f"paper columns={_PAPER_LAYOUT['columns']}" if _PAPER_LAYOUT is not None
                       else f"screen theme={_CURRENT_STYLE}")
            message = (f"Layout {kind!r} ({nrows}x{ncols}, {purpose}) is not in the standard "
                       "table. Use explicit figsize or provide fallback; consider "
                       "a grid, wider manuscript columns, or splitting the figure.")
            if fallback is None:
                raise ValueError(message)
            warnings.warn(message + " Using the legacy fallback, which is not validated "
                          "and may exceed the page or presentation area.", UserWarning, stacklevel=2)
            size = ((_PAPER_LAYOUT["width"], fallback[1]) if _PAPER_LAYOUT is not None
                    else tuple(fallback))
            used_fallback = True
        if _PAPER_LAYOUT is not None:
            scale = _PAPER_LAYOUT["render_scale"]
            size = tuple(value * scale for value in size)
    size = _positive_layout_values(size, 2, "resolved figsize")
    return {
        "figure_kwargs": {"figsize": size,
                          "layout": "none" if kind == "corner" else "constrained"},
        "gridspec_kw": gridspec_kw,
        "savefig_kwargs": ({"bbox_inches": None}
                           if _PAPER_LAYOUT is not None or (figsize is None and not used_fallback)
                           else {}),
    }


def save_figure(
    fig,
    base: str | Path,
    formats: str | Sequence[str] = ("png",),
    dpi: int = 300,
    *,
    bbox_inches: str | Bbox | None | object = _BBOX_DEFAULT,
) -> dict[str, Path]:
    """把 figure 保存为一种或多种格式，返回 ``{格式: 路径}``。

    这是全库唯一的图片保存入口：统一 dpi、统一 bbox 处理，
    替代原先 savefig(dpi=150)/savefig(density=300) 等各自为政的调用。

    Save fig in one or more formats and return {normalized_format: Path}.
    base's final suffix is replaced; create parent directories and allow
    Matplotlib to overwrite existing files. Outside :func:`paper_style` the
    default is a tight bounding box; inside it the default preserves the
    physical canvas size. An explicit ``bbox_inches`` always wins.
    This does not close the figure or apply_style(). Invalid formats/I/O errors
    propagate. dpi primarily controls raster output; vector formats keep vectors.
    base 的末尾扩展名会被替换；创建父目录、允许覆盖既有图，不关闭 figure。
    dpi 主要控制栅格化输出；格式或 I/O 错误向上传递。
    默认在 paper_style 外裁边、在其内保留画布物理尺寸；显式 bbox_inches 优先。
    保留画布时需在保存前安排边距，避免裁切标签。
    """
    if isinstance(formats, str):
        formats = (formats,)
    if bbox_inches is _BBOX_DEFAULT:
        bbox_inches = None if _PAPER_STYLE_DEPTH else "tight"
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for fmt in formats:
        fmt = fmt.lstrip(".").lower()
        path = base.with_suffix(f".{fmt}")
        with mpl.rc_context({"savefig.bbox": None}):
            fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
        outputs[fmt] = path
    return outputs


def _dedup_legend(ax: Axes, **kwargs) -> None:
    """绘制去重后的图例（跳过 ``_nolegend_`` 与重复标签）。"""
    handles, labels = ax.get_legend_handles_labels()
    seen: set[str] = set()
    h_show: list = []
    l_show: list[str] = []
    for handle, label in zip(handles, labels):
        if label == "_nolegend_" or label in seen:
            continue
        seen.add(label)
        h_show.append(handle)
        l_show.append(label)
    if h_show:
        ax.legend(h_show, l_show, **kwargs)


def set_log_axis(ax, axis: str, bounds, *, linthresh: float | None = None) -> None:
    """Use log for positive bounds and symlog when displayed data reach zero.

    Include bin edges and error bounds in the supplied values to preserve
    all plotted intervals. A symlog threshold is in the same units as the
    bounds. By default it is the smallest nonzero absolute bound.
    """
    import numpy as np

    bounds = np.asarray(bounds, dtype=float)
    finite = bounds[np.isfinite(bounds)]
    if finite.size == 0:
        return
    set_scale = ax.set_xscale if axis == "x" else ax.set_yscale
    if np.all(finite > 0):
        set_scale("log")
    else:
        magnitudes = np.abs(finite[finite != 0])
        threshold = linthresh if linthresh is not None and linthresh > 0 else (
            float(magnitudes.min()) if magnitudes.size else 1.0
        )
        set_scale("symlog", linthresh=threshold)


def format_log_axis(ax, axis: str = "x") -> None:
    """设置小跨度对数轴标签 / Format narrow logarithmic axes with plain numbers.

    axis='x' 操作 x 轴，其他值操作 y 轴；设置 LogLocator，跨度不足一个
    decade 时使用普通数值标签。注册 draw_event 回调以在重绘后更新，
    不负责设置轴的 log scale；重复调用会注册额外回调，返回 None。
    axis='x' selects x; any other value selects y. Set LogLocator and use plain
    labels below one decade. Register a redraw callback; do not set log scale.
    Repeated calls add callbacks. Modify the Axes and return None.
    """
    import matplotlib.ticker as mticker
    import numpy as np

    if axis == "x":
        locator = ax.xaxis
    else:
        locator = ax.yaxis

    def _plain(value, _pos):
        """忽略刻度位置并格式化数值 / Format a tick value, ignoring its position."""
        return f"{value:g}"

    def _apply():
        """按当前正数范围更新标签 / Update labels for the current positive limits.

        无效范围静默跳过；宽范围时保留已有 formatter。
        Skip invalid limits silently; keep existing formatters for wider spans.
        """
        try:
            lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
        except TypeError:  # 空轴
            return
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0:
            return
        decades = np.log10(hi) - np.log10(lo)
        if decades < 1.0:
            fmt = mticker.FuncFormatter(_plain)
            locator.set_major_formatter(fmt)
            locator.set_minor_formatter(mticker.NullFormatter())

    locator.set_major_locator(mticker.LogLocator(base=10))
    _apply()
    # 绘制完成后（autoscale 生效）再校准一次
    ax.figure.canvas.mpl_connect("draw_event", lambda _event: _apply())


def needs_sci(x: float) -> bool:
    """Return True when a label value is better shown with scientific notation."""
    ax = abs(x)
    if ax == 0 or not np.isfinite(ax):
        return False
    exponent = int(np.floor(np.log10(ax)))
    return exponent <= -3 or exponent >= 4


def format_math_label(name_math: str, val: float, lo: float | None, up: float | None) -> str:
    """Format a Matplotlib mathtext value with optional asymmetric errors."""
    use_sci = needs_sci(val)
    if lo is not None and up is not None and np.isfinite(lo) and np.isfinite(up) and (lo > 0 or up > 0):
        if use_sci:
            exponent = int(np.floor(np.log10(abs(val)))) if val != 0 else 0
            scale = 10.0 ** exponent
            value, upper, lower = val / scale, up / scale, lo / scale
            return f"${name_math} = {value:.3g}^{{+{upper:.2g}}}_{{-{lower:.2g}}} \\times 10^{{{exponent}}}$"
        return f"${name_math} = {val:.3g}^{{+{up:.2g}}}_{{-{lo:.2g}}}$"
    if use_sci and val != 0:
        exponent = int(np.floor(np.log10(abs(val))))
        value = val / (10.0 ** exponent)
        return f"${name_math} = {value:.3g} \\times 10^{{{exponent}}}$"
    return f"${name_math} = {val:.3g}$"
