"""jinwu 科学产品的统一绘图样式。

所有绘图模块（plot/products/upperlimit/fit/time 的绘图路径）都应通过本模块
取色、应用 rcParams 并保存图片，避免散落各处的硬编码颜色/字号/dpi。

配色遵循 Okabe-Ito 色觉无障碍调色板（Color Universal Design, 2008）：
在常见色觉缺陷（绿色盲/红色盲/蓝黄色盲）下所有语义色仍保持可分辨，
序列色优先依靠明度与色相的双重差异，不单独依赖红绿对比。

用法::

    from jinwu.plotting.plotstyle import apply_style, PALETTE, save_figure

    apply_style()
    ax.plot(x, y, color=PALETTE["data"])
    save_figure(fig, output_base, formats=("png", "svg"))
"""

from __future__ import annotations

from contextlib import contextmanager
from math import isfinite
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
    "paper_style",
    "paper_figsize",
    "save_figure",
    "set_log_axis",
    "format_log_axis",
    "format_math_label",
    "needs_sci",
]

#: 语义调色板（Okabe-Ito 基准）：绘图代码按语义取色，不直接写十六进制。
PALETTE: dict[str, str] = {
    "data": "#0072B2",        # 蓝 — 源数据点/误差棒
    "model": "#D55E00",       # 朱红 — 折叠模型曲线（蓝/朱红是最稳的色盲安全对比对）
    "background": "#8C8C8C",  # 中灰 — 本底（靠明度区分，不依赖色相）
    "net": "#009E73",         # 蓝绿 — 净信号
    "residual": "#0072B2",    # 残差面板数据点
    "reference": "#404040",   # 参考线（零线/阈值）：中性深灰，不与任何序列混淆
    "band": "#E69F00",        # 橙 — 高亮色带 / T90 区间 / 注释
    "secondary": "#CC79A7",   # 红紫 — 次要序列
    "tertiary": "#56B4E9",    # 天蓝 — 次要序列
    "text": "#1F2937",        # 标注正文
    "muted": "#767676",       # 次要标注（坐标数字等弱化文字）
    # Bayesian block 色带：显著块用橙、非显著块用浅蓝交替——橙/蓝
    # 是色觉缺陷下区分度最高的一对，明度差同时提供冗余编码。
    "block_sig": "#E69F00",        # 显著块填充
    "block_sig_edge": "#9C6200",   # 显著块边框
    "block_sig_text": "#5C3D00",   # 显著块内文字
    "block_alt_a": "#9ECAE1",      # 非显著块交替填充（浅蓝两档）
    "block_alt_b": "#C6DBEF",
    "block_alt_edge": "#2C5985",   # 非显著块边框
    "block_alt_text": "#17375E",   # 非显著块内文字
    "block_edge": "#404040",       # 块分隔线
}

#: 多序列循环取色：Okabe-Ito 六色，按明度交替排列使相邻序列对比最大化。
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

_STYLE_APPLIED = False
_PAPER_STYLE_DEPTH = 0
_BBOX_DEFAULT = Ellipsis  # Stable when a caller retains save_figure across reloads.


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


def _style_params() -> dict:
    """共用基础样式 / Build rcParams shared by diagnostic and paper styles."""
    # DejaVu 在前、CJK 在后：matplotlib ≥3.6 按字形逐级回退，
    # 拉丁字母/数学符号（含 U+2212 负号）用 DejaVu，中文字符落到 CJK 字体。
    sans_serif = ["DejaVu Sans", *_available_cjk_fonts()]
    return {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "font.family": "sans-serif",
        "font.sans-serif": sans_serif,
        # mathtext 始终用 DejaVu：CJK 字体缺 U+2212（负号）等数学字形，
        # 混排时会导致 10^-9 这类指数出现豆腐块。
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "axes.titlesize": 11,
        "axes.titlepad": 8,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.unicode_minus": False,
    }


def apply_style() -> None:
    """应用统一绘图样式 / Apply shared Matplotlib rcParams once per process.

    原位修改全局 rcParams，并设置 _STYLE_APPLIED；无返回值。后续调用
    直接返回，即使调用者已自行改变 rcParams，也不会重新覆盖。
    Mutate global rcParams and set _STYLE_APPLIED; return None. Later calls
    are no-ops, even if a caller has subsequently changed the style settings.
    """
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    mpl.rcParams.update(_style_params())
    _STYLE_APPLIED = True


@contextmanager
def paper_style(
    *, width: float, height: float, font_size: float = 10,
    font_family: str = "Times New Roman",
):
    """论文图局部样式 / Temporarily style figures at their final physical size.

    Parameters
    ----------
    width, height : float
        最终画布宽高，单位英寸；从目标稿件取得，不预设单/双栏宽度。
        Final canvas dimensions in inches, taken from the target manuscript.
    font_size : float
        轴标题字号（pt）；刻度为其 0.9 倍，图例为 0.85 倍，点线同步缩放。
        Axis-label size in points; ticks, legend, markers and strokes scale with it.
    font_family : str
        正文字体；缺失时警告并报告替代字体，数学字符使用 STIX。
        Text font; warn with the resolved fallback if absent. Math uses STIX.

    Yields
    ------
    None
        在上下文内创建并保存图；退出时恢复 rcParams 和旧样式状态。
        Create and save inside the context; restore rcParams and style state on exit.

    Notes
    -----
    仅设置新建对象的默认值，不修改既有图或覆盖调用方显式字号/figsize。
    Defaults affect new artists only; explicit sizes in plotting functions win.
    Inside this context ``save_figure`` preserves the canvas size by default;
    pass ``bbox_inches="tight"`` explicitly to crop.
    If the manuscript later scales the image by q, all physical sizes scale by q;
    increasing DPI does not enlarge text. This context is process-global, not thread-local.
    """
    from matplotlib import font_manager

    if not all(isfinite(value) and value > 0 for value in (width, height, font_size)):
        raise ValueError("width, height and font_size must be finite and positive")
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
    scale = font_size / 10
    params = _style_params()
    params.update({
        "figure.figsize": (width, height), "figure.constrained_layout.use": True,
        "font.family": [resolved_font, *_available_cjk_fonts()],
        "font.size": font_size, "mathtext.fontset": "stix",
        "axes.labelsize": font_size, "axes.titlesize": font_size,
        "xtick.labelsize": 0.9 * font_size, "ytick.labelsize": 0.9 * font_size,
        "legend.fontsize": 0.85 * font_size, "legend.title_fontsize": 0.85 * font_size,
        "axes.grid": False, "axes.linewidth": 0.65 * scale,
        "lines.linewidth": scale, "lines.markersize": 4 * scale,
        "lines.markeredgewidth": 0.5 * scale, "errorbar.capsize": 2 * scale,
        "axes.labelpad": 3 * scale,
        "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    for axis in ("xtick", "ytick"):
        for level, length, stroke in (("major", 3.5, 0.65), ("minor", 2, 0.45)):
            params[f"{axis}.{level}.size"] = length * scale
            params[f"{axis}.{level}.width"] = stroke * scale
            params[f"{axis}.{level}.pad"] = 3 * scale

    global _STYLE_APPLIED, _PAPER_STYLE_DEPTH
    previous = _STYLE_APPLIED
    with mpl.rc_context(params):
        _STYLE_APPLIED = True  # 包内绘图函数的 apply_style() 不覆盖论文设置。
        _PAPER_STYLE_DEPTH += 1
        try:
            yield
        finally:
            _PAPER_STYLE_DEPTH -= 1
            _STYLE_APPLIED = previous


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
