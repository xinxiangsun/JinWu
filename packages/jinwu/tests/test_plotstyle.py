"""Style contracts exercised with the real Matplotlib Agg renderer."""

from contextlib import nullcontext
from copy import deepcopy
import subprocess
import sys

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest

from jinwu.plotting import plotstyle as style


@pytest.fixture(autouse=True)
def isolated_style(monkeypatch):
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.get_backend()  # Resolve Matplotlib's lazy sentinel before snapshots.
        monkeypatch.setattr(style, "_STYLE_APPLIED", False)
        monkeypatch.setattr(style, "_CURRENT_STYLE", "paper", raising=False)
        monkeypatch.setattr(style, "_PAPER_STYLE_DEPTH", 0)
        monkeypatch.setattr(style, "_PAPER_PARAMS", None, raising=False)
        monkeypatch.setattr(style, "_PAPER_LAYOUT", None, raising=False)
        yield


@pytest.mark.parametrize("theme,size", [("paper", (8, 4.8)), ("dark", (10.5, 6.5))])
def test_spectrum_tight_export_matches_standard_layout(tmp_path, theme, size):
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    from PIL import Image
    from jinwu.plotting.plot import plot_spectrum

    pha = SimpleNamespace(kind="pha", channels=np.arange(1, 5), counts=np.array([3, 7, 8, 4]),
                          stat_err=np.ones(4), exposure=2, path="spectrum.pha")
    output = tmp_path / "spectrum.png"
    with style.style_context(theme):
        ax = plot_spectrum(pha, out=output)
        try:
            assert ax.figure.get_size_inches() == pytest.approx(size)
            with Image.open(output) as image:
                assert image.size == pytest.approx(np.array(size) * 300, abs=1)
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), pha.counts / pha.exposure)
        finally:
            plt.close(ax.figure)


def test_import_queries_and_constants_do_not_select_backend_or_require_corner():
    script = '''
import importlib.abc
import sys
import matplotlib as mpl
mpl.use("svg")
mpl.rcParams["lines.linewidth"] = 7.2
before = mpl.rcParams.copy()
class NoCorner(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "corner" or fullname.startswith("corner."):
            raise AssertionError("corner must remain optional")
sys.meta_path.insert(0, NoCorner())
from jinwu.plotting.plotstyle import PALETTE, SERIES_COLORS
from jinwu.plotting import plotstyle as style
style.get_style()
style.series_style(0)
style.corner_kwargs()
style.resolve_layout()
assert not style._STYLE_APPLIED
assert mpl.rcParams == before
assert mpl.get_backend() == "svg"
original = PALETTE.copy(), SERIES_COLORS
style.apply_style("dark")
assert style.PALETTE is PALETTE
assert style.SERIES_COLORS is SERIES_COLORS
assert (PALETTE, SERIES_COLORS) == original
assert mpl.get_backend() == "svg"
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("columns,height", [(1, 2.6), (2, 4.3)])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_auto_paper_singleton_rc_and_legacy_figsize(columns, height, render_scale):
    before = mpl.rcParams.copy()
    width = (7.1 - .3125 - 6 / 72.27) / 2 if columns == 1 else 7.1
    with style.paper_style(template="aastex701", columns=columns, render_scale=render_scale):
        expected = (width * render_scale, height * render_scale)
        assert mpl.rcParams["figure.figsize"] == pytest.approx(expected)
        assert style.paper_figsize((99, 99)) == pytest.approx(expected)
        assert style.paper_figsize((99, 99), (4, 5)) == (4, 5)
        assert mpl.rcParams["font.size"] == pytest.approx(10 * 72 / 72.27 * render_scale)
        with style.style_context("dark"):
            assert mpl.rcParams["figure.figsize"] == pytest.approx(expected)
    assert mpl.rcParams == before


# Base dimensions, before adding any external legend. None marks a combination outside automatic capacity.
_LAYOUT_CASES = [
    ("single", 1, 1, 2.6, 4.3, (8, 4.8), (10.5, 6.5)),
    ("stack", 1, 1, 2.6, 4.3, (8, 4.8), (10.5, 6.5)),
    ("stack", 2, 1, 4.1, 5.8, (8, 6.4), (9, 6.5)),
    ("stack", 3, 1, 5.6, 6.9, (8, 8.0), (8, 6.5)),
    ("stack", 4, 1, 7.1, 7.8, (8, 9.6), None),
    ("residual", 2, 1, 3.4, 5.0, (8, 6.0), (10, 6.5)),
    ("spectrum", 2, 1, 3.8, 5.3, (8, 6.0), (10, 6.5)),
    ("spectrum", 3, 1, 5.4, 6.8, (8, 8.0), (8, 6.5)),
    ("txx", 2, 1, 3.1, 4.8, (8, 6.0), (10, 6.5)),
    ("txx", 3, 1, 5.6, 6.7, (8, 8.0), (8, 6.5)),
    ("evolution", 3, 1, 5.6, 6.7, (8, 8.0), (10, 6.5)),
    ("grid", 1, 1, 2.6, 4.3, (8, 4.8), (10.5, 6.5)),
    ("grid", 2, 1, 4.1, 5.8, (8, 6.4), (9, 6.5)),
    ("grid", 3, 1, 5.6, 6.9, (8, 8.0), (8, 6.5)),
    ("grid", 4, 1, 7.1, 7.8, (8, 9.6), None),
    ("grid", 1, 2, None, 2.7, (10, 4.8), (12, 5.0)),
    ("grid", 2, 2, None, 5.8, (10, 8.0), (12, 6.5)),
    ("grid", 3, 2, None, 7.8, (10, 11.2), None),
    ("corner", 2, 2, "square", "square", (6, 6), (6.5, 6.5)),
    ("corner", 3, 3, None, "square", (8, 8), (6.5, 6.5)),
    ("corner", 4, 4, None, "square", (10, 10), None),
]


def _tight_options(scale=1):
    return {"bbox_inches": "tight", "pad_inches": mpl.rcParamsDefault["figure.constrained_layout.w_pad"] * scale}


@pytest.mark.parametrize("case", _LAYOUT_CASES)
@pytest.mark.parametrize("theme", ["paper", "mono", "talk", "dark"])
def test_screen_layout_candidates(case, theme):
    kind, rows, cols, _, _, daily, talk = case
    expected = talk if theme in ("talk", "dark") else daily
    if expected is None:
        with style.style_context(theme):
            with pytest.raises(ValueError, match="figsize.*fallback"):
                style.resolve_layout(kind, nrows=rows, ncols=cols)
            with pytest.warns(UserWarning, match="not.*standard"):
                result = style.resolve_layout(kind, nrows=rows, ncols=cols, fallback=(9, 13))
            assert result["figure_kwargs"]["figsize"] == (9, 13)
            assert result["savefig_kwargs"] == _tight_options()
        return
    with style.style_context(theme):
        before = mpl.rcParams.copy()
        result = style.resolve_layout(kind, nrows=rows, ncols=cols)
        assert result == {
            "figure_kwargs": {"figsize": expected,
                              "layout": "none" if kind == "corner" else "constrained"},
            "gridspec_kw": {}, "savefig_kwargs": _tight_options(),
        }
        assert mpl.rcParams == before


def test_layout_queries_are_independent_without_initialization():
    before = mpl.rcParams.copy()
    first = style.resolve_layout()
    first["figure_kwargs"]["figsize"] = (99, 99)
    first["gridspec_kw"]["height_ratios"] = [99]
    first["savefig_kwargs"]["bbox_inches"] = None
    assert style.resolve_layout() == {
        "figure_kwargs": {"figsize": (8, 4.8), "layout": "constrained"},
        "gridspec_kw": {}, "savefig_kwargs": _tight_options(),
    }
    assert mpl.rcParams == before
    assert not style._STYLE_APPLIED


@pytest.mark.parametrize("case", _LAYOUT_CASES)
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_paper_layout_candidates(case, columns, render_scale):
    kind, rows, cols, single_h, double_h, _, _ = case
    height = single_h if columns == 1 else double_h
    if height is None:
        with style.paper_style(template="aastex701", columns=columns, render_scale=render_scale):
            with pytest.raises(ValueError, match="figsize.*fallback"):
                style.resolve_layout(kind, nrows=rows, ncols=cols)
            with pytest.warns(UserWarning, match="not.*standard"):
                result = style.resolve_layout(kind, nrows=rows, ncols=cols, fallback=(9, 13))
            assert result["figure_kwargs"]["figsize"] == pytest.approx(
                (mpl.rcParams["figure.figsize"][0], 13 * render_scale))
            assert result["savefig_kwargs"] == _tight_options(render_scale)
        return
    width = (7.1 - .3125 - 6 / 72.27) / 2 if columns == 1 else 7.1
    height = width if height == "square" else height
    with style.paper_style(template="aastex701", columns=columns, render_scale=render_scale):
        before = mpl.rcParams.copy()
        result = style.resolve_layout(kind, nrows=rows, ncols=cols)
        assert result["figure_kwargs"]["figsize"] == pytest.approx(
            (width * render_scale, height * render_scale))
        assert result["savefig_kwargs"] == _tight_options(render_scale)
        assert mpl.rcParams == before


@pytest.mark.parametrize("paper_first", [False, True])
def test_auto_paper_policy_survives_nested_themes_and_errors(paper_first):
    before = mpl.rcParams.copy()
    single = (7.1 - .3125 - 6 / 72.27) / 2
    fraction = (4 - single) / (7.1 - single)
    stack = (8, 2 * (5.6 + fraction * (6.9 - 5.6)))
    contexts = (style.paper_style(width=4, columns=2, font_family="DejaVu Serif", render_scale=2),
                style.style_context("dark"))
    with contexts[0 if paper_first else 1], contexts[1 if paper_first else 0]:
        expected_rc = mpl.rcParams.copy()
        assert style.resolve_layout("stack", nrows=3)["figure_kwargs"]["figsize"] == pytest.approx(stack)
        with pytest.raises(RuntimeError):
            with style.style_context("mono"):
                with style.paper_style(template="aastex701", height=3, render_scale=1):
                    assert style.resolve_layout("stack", nrows=4)["figure_kwargs"]["figsize"][1] == 3
                    with style.paper_style(template="aastex701", columns=2, render_scale=1):
                        assert style.resolve_layout("grid", nrows=2, ncols=2)["figure_kwargs"]["figsize"] == (7.1, 5.8)
                    assert style.resolve_layout()["figure_kwargs"]["figsize"][1] == 3
                assert style.resolve_layout("stack", nrows=3)["figure_kwargs"]["figsize"] == pytest.approx(stack)
                raise RuntimeError("restore auto policy")
        assert mpl.rcParams == expected_rc
        style.apply_style("dark")
        assert style.resolve_layout()["figure_kwargs"]["figsize"] == pytest.approx(
            (8, 2 * (2.6 + fraction * (4.3 - 2.6))))
        assert style.resolve_layout("stack", nrows=3)["figure_kwargs"]["figsize"] == pytest.approx(stack)
    assert mpl.rcParams == before
    assert style.resolve_layout()["figure_kwargs"]["figsize"] == (8, 4.8)


@pytest.mark.parametrize("columns,rows,cols", [(1, 1, 1), (1, 2, 1), (2, 1, 2)])
def test_square_image_cells_keep_native_geometry(columns, rows, cols):
    with style.paper_style(template="aastex702", columns=columns, render_scale=2):
        layout = style.resolve_layout("image", nrows=rows, ncols=cols)
        width, height = layout["figure_kwargs"]["figsize"]
        assert width == mpl.rcParams["figure.figsize"][0]
        assert width / cols == pytest.approx(height / rows)


@pytest.mark.parametrize("height", [None, 2.7])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_layout_explicit_size_wins_over_paper_and_capacity(height, render_scale):
    kwargs = {"kind": "corner", "nrows": 9, "ncols": 9, "figsize": (4, 5)}
    expected = {"figsize": (4, 5), "layout": "none"}
    assert style.resolve_layout(**kwargs)["figure_kwargs"] == expected
    assert style.resolve_layout(**kwargs)["savefig_kwargs"] == _tight_options()
    with style.paper_style(template="aastex701", height=height, render_scale=render_scale):
        assert style.resolve_layout(**kwargs)["figure_kwargs"] == expected
        assert style.resolve_layout(**kwargs)["savefig_kwargs"] == _tight_options(render_scale)
        if height is not None:
            assert style.resolve_layout("stack", nrows=99)["figure_kwargs"]["figsize"] == pytest.approx(
                (mpl.rcParams["figure.figsize"][0], height * render_scale))


@pytest.mark.parametrize("kind,rows,cols", [
    ("stack", 5, 1), ("spectrum", 4, 1), ("grid", 2, 3), ("corner", 5, 5),
])
@pytest.mark.parametrize("paper", [False, True])
def test_outside_capacity_fallback_keeps_old_size_or_paper_width(kind, rows, cols, paper):
    context = style.paper_style(width=4, columns=2, render_scale=2,
                                font_family="DejaVu Serif") if paper else nullcontext()
    with context:
        before = mpl.rcParams.copy()
        with pytest.raises(ValueError, match="figsize.*fallback"):
            style.resolve_layout(kind, nrows=rows, ncols=cols)
        with pytest.warns(UserWarning, match="may exceed.*page"):
            result = style.resolve_layout(kind, nrows=rows, ncols=cols, fallback=(10, 7))
        assert result["figure_kwargs"]["figsize"] == ((8, 14) if paper else (10, 7))
        assert result["savefig_kwargs"] == _tight_options(2 if paper else 1)
        assert mpl.rcParams == before


@pytest.mark.parametrize("override", [
    {"kind": "unknown"}, {"kind": []}, {"kind": None},
    *({key: value} for key in ("nrows", "ncols")
      for value in (0, -1, True, 1.5, "2", None, float("inf"), float("nan"))),
    *({key: value} for key in ("figsize", "fallback")
      for value in (3, "34", (), (3,), (1, 2, 3), (0, 3), (-1, 3),
                    (float("nan"), 3), (3, float("inf")), (True, 3), ("3", 4))),
    *({"height_ratios": value} for value in (3, "3", [], [1, 2], [0], [-1],
                                            [True], [float("nan")], [float("inf")])),
    {"kind": "single", "nrows": 2}, {"kind": "single", "ncols": 2},
    {"kind": "stack", "ncols": 2}, {"kind": "residual", "nrows": 3},
    {"kind": "residual", "nrows": 2, "ncols": 2},
    {"kind": "spectrum", "nrows": 1}, {"kind": "spectrum", "nrows": 3, "ncols": 2},
    {"kind": "txx", "nrows": 4}, {"kind": "evolution", "nrows": 2},
    {"kind": "corner", "nrows": 2, "ncols": 3},
])
def test_invalid_layout_inputs_fail_even_with_explicit_size_without_mutation(override):
    before = mpl.rcParams.copy()
    with pytest.raises(ValueError):
        style.resolve_layout(**{"figsize": (5, 4), **override})
    assert mpl.rcParams == before
    assert not style._STYLE_APPLIED


@pytest.mark.parametrize("kind,ratios", [
    ("residual", [3, 1]), ("spectrum", [3, 2]), ("spectrum", [3, 3, 2]),
    ("txx", [3, .9]), ("txx", [2.25, 2.1, .72]), ("evolution", [3, 1, 1]),
])
def test_layout_ratios_are_explicit_unscaled_independent_values(kind, ratios):
    original = ratios.copy()
    with style.paper_style(template="aastex701", render_scale=2):
        result = style.resolve_layout(kind, nrows=len(ratios), height_ratios=ratios)
        assert result["gridspec_kw"] == {"height_ratios": original}
        result["gridspec_kw"]["height_ratios"][0] = 100
        assert ratios == original
        assert style.resolve_layout(kind, nrows=len(ratios))["gridspec_kw"] == {}


@pytest.mark.parametrize("values", [
    {"width": 1e-300, "render_scale": 1e-300},
    {"height": 1e-300, "render_scale": 1e-300},
    {"font_size": 1e-300, "render_scale": 1e-300},
])
def test_paper_context_rejects_scaled_underflow_before_mutation(values):
    before = mpl.rcParams.copy()
    with pytest.raises(ValueError, match="positive"):
        with style.paper_style(template="aastex701", **values):
            pytest.fail("zero scaled dimension/font entered context")
    assert mpl.rcParams == before


def test_scaled_auto_layout_rejects_overflow_without_changing_state():
    with style.paper_style(width=1, render_scale=1e307, font_size=1,
                           font_family="DejaVu Serif"):
        before = mpl.rcParams.copy()
        with pytest.warns(UserWarning), pytest.raises(ValueError, match="finite"):
            style.resolve_layout("stack", nrows=5, fallback=(1, 100))
        assert mpl.rcParams == before


@pytest.mark.parametrize("render_scale", [1, 2])
def test_auto_layout_resolves_each_figure_without_mutating_existing_artists(tmp_path, render_scale):
    from PIL import Image

    with style.paper_style(template="aastex701", columns=2, render_scale=render_scale):
        before = mpl.rcParams.copy()
        single = Figure(**style.resolve_layout()["figure_kwargs"])
        single_ax = single.subplots()
        single_ax.plot([1, 2], [3, 4])
        original = single.get_size_inches().copy(), single_ax.lines[0].get_linewidth()
        for kind, rows, cols, height in [("stack", 3, 1, 6.9), ("grid", 2, 2, 5.8)]:
            layout = style.resolve_layout(kind, nrows=rows, ncols=cols)
            fig = Figure(**layout["figure_kwargs"])
            FigureCanvasAgg(fig)
            axes = fig.subplots(rows, cols, gridspec_kw=layout["gridspec_kw"], squeeze=False)
            for ax in axes.flat:
                ax.plot([1, 2], [3, 4])
                ax.set(xlabel="Time", ylabel="Rate")
            fig.canvas.draw()
            output = style.save_figure(fig, tmp_path / kind, dpi=50, **layout["savefig_kwargs"])
            with Image.open(output["png"]) as png:
                assert png.size == pytest.approx((7.1 * render_scale * 50,
                                                 height * render_scale * 50), abs=1)
            assert fig.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
        assert single.get_size_inches() == pytest.approx(original[0])
        assert single_ax.lines[0].get_linewidth() == original[1]
        assert mpl.rcParams == before


def test_fixed_canvas_override_wins_over_tight_rc(tmp_path):
    from PIL import Image

    style.apply_style("paper")
    layout = style.resolve_layout()
    fig = Figure(**layout["figure_kwargs"])
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1])
    full = style.save_figure(fig, tmp_path / "full", dpi=50, bbox_inches=None)
    cropped = style.save_figure(fig, tmp_path / "cropped", dpi=50, pad_inches=.25)
    with Image.open(full["png"]) as png:
        assert png.size == (400, 240)
    with Image.open(cropped["png"]) as png:
        assert png.size == pytest.approx((421, 261), abs=1)
    assert mpl.rcParams["savefig.bbox"] == "tight"


def test_content_crop_keeps_overhanging_artists_and_scaled_padding(tmp_path):
    from PIL import Image

    with style.paper_style(template="aastex702", render_scale=2, pad_inches=.05):
        layout = style.resolve_layout()
        fig = Figure(figsize=(4, 2), layout="none", dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([.35, .35, .35, .45])
        ax.plot([0, 1], [0, 1], label="Source")
        ax.set_ylabel("An intentionally long label on a short canvas")
        legend = ax.legend(loc="center left", bbox_to_anchor=(2, .5))
        legend.set_in_layout(False)
        note = fig.text(-.25, .5, "Note")
        note.set_in_layout(False)
        fig.canvas.draw()
        span = legend.get_window_extent().x1 - note.get_window_extent().x0
        height = ax.yaxis.label.get_window_extent().height
        assert span > fig.bbox.width and height > fig.bbox.height
    # The layout carries export settings beyond the original context.
    with style.style_context("dark", bbox_inches=None):
        assert style.resolve_layout()["savefig_kwargs"] == {"bbox_inches": None}
        full = style.save_figure(fig, tmp_path / "fixed", dpi=100)
        options = dict(layout["savefig_kwargs"], bbox_extra_artists=[note], dpi=100)
        padded = style.save_figure(fig, tmp_path / "padded", **options)
        options["pad_inches"] = 0
        tight = style.save_figure(fig, tmp_path / "tight", **options)
        with Image.open(full["png"]) as full_im, Image.open(tight["png"]) as cropped, \
                Image.open(padded["png"]) as padded_im:
            assert full_im.size == (400, 200)
            assert cropped.size == pytest.approx((span, height), abs=1)
            assert padded_im.size == pytest.approx((span + 20, height + 20), abs=1)
    assert not legend.get_in_layout() and not note.get_in_layout()
    assert fig.get_size_inches() == pytest.approx([4, 2])


def test_manual_legend_reserves_external_strip_without_moving_data():
    with style.style_context("mono"):
        fig = Figure(figsize=(4, 3), layout="none")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_xlabel("Time (s)")
        for i in range(6):
            ax.plot([0, 1], [i, i + 1], label=f"Detector {i}")
        original = ax.get_position().bounds
        legend = style.place_legend(ax)
        fig.canvas.draw()
        assert legend.get_window_extent().y1 < ax.get_tightbbox().y0
        assert ax.get_position().bounds == original


def test_long_key_wraps_between_words_and_keeps_math():
    with style.paper_style(template="aastex702"):
        fig = Figure(**style.resolve_layout()["figure_kwargs"])
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        formula = r"$N_\mathrm{H} = 5 \times 10^{19}$"
        label = f"Absorption model with a fixed {formula} column"
        ax.plot([0, 1], [0, 1], label=label)
        key = style.place_legend(ax)
        style.fit_panel_aspect(ax)
        fig.canvas.draw()
        display = key.texts[0].get_text()
        assert "\n" in display and formula in display
        assert " ".join(display.splitlines()) == label
        assert key.get_window_extent().width < fig.bbox.width
        assert not key.get_window_extent().overlaps(ax.get_tightbbox())


def test_numeric_default_font_preserves_legacy_resolution_and_warning():
    from matplotlib import font_manager

    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        warning = nullcontext()
    except ValueError:
        warning = pytest.warns(UserWarning, match="Times New Roman.*unavailable; using")
    with warning, style.paper_style(width=4, height=3):
        assert mpl.rcParams["font.size"] == 10
        assert mpl.rcParams["mathtext.fontset"] == "stix"
    with pytest.warns(UserWarning, match="NoSuchJinWuFont.*unavailable; using"):
        with style.paper_style(width=4, height=3, font_family="NoSuchJinWuFont"):
            assert mpl.rcParams["font.family"][0] in ("Liberation Serif", "DejaVu Serif")


@pytest.mark.parametrize("usetex", [False, True])
def test_explicit_paper_font_size_keeps_matplotlib_units(usetex):
    mpl.rcParams["text.usetex"] = usetex
    with style.paper_style(template="aastex701", height=2, font_size=11,
                           font_family="DejaVu Serif", render_scale=2):
        assert mpl.rcParams["font.size"] == 22
        assert mpl.rcParams["font.family"][0] == "DejaVu Serif"


@pytest.mark.parametrize("render_scale", [1, 2])
def test_saved_png_keeps_final_canvas_and_explicit_overrides(tmp_path, render_scale):
    from PIL import Image
    from matplotlib.transforms import Bbox

    final_width = .85 * (7.1 - .3125 - 6 / 72.27) / 2
    assert style.paper_figsize((8, 5)) == (8, 5)
    with style.paper_style(template="aastex701", height=2.5, width=final_width,
                           render_scale=render_scale):
        assert style.paper_figsize((8, 5)) == pytest.approx((final_width * render_scale, 2.5 * render_scale))
        assert style.paper_figsize((8, 5), figsize=(4, 3)) == (4, 3)
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot([0, 1], [1, 2])
        ax.set_xlabel("Time")
        outputs = style.save_figure(fig, tmp_path / "paper")
        assert set(outputs) == {"png"}
        with Image.open(outputs["png"]) as png:
            assert png.size == pytest.approx((final_width * render_scale * 300,
                                             2.5 * render_scale * 300), abs=1)
            assert png.info["dpi"] == pytest.approx((300, 300), abs=.01)
        cropped = style.save_figure(fig, tmp_path / "crop", dpi=100,
                                    bbox_inches=Bbox.from_bounds(0, 0, 1, 1))
        with Image.open(cropped["png"]) as png:
            assert png.size == (100, 100)
        explicit = Figure(figsize=(4, 3))
        assert explicit.get_size_inches() == pytest.approx((4, 3))
    assert style.paper_figsize((8, 5)) == (8, 5)


@pytest.mark.parametrize("override", [
    {"template": "aastex"}, {"template": []}, {"columns": 0}, {"columns": 3},
    {"columns": True}, {"columns": 1.0}, {"columns": "2"},
    {"height": 0}, {"height": -1}, {"height": float("nan")}, {"height": True},
    {"width": float("inf")}, {"width": "3"}, {"width": False},
    {"font_size": 0}, {"font_size": -1}, {"font_size": float("nan")},
    {"render_scale": 0}, {"render_scale": -1}, {"render_scale": float("inf")},
    {"render_scale": "2"}, {"render_scale": True}, {"render_scale": 1e308},
    {"bbox_inches": "auto"}, {"pad_inches": -1}, {"pad_inches": float("nan")},
    {"panel_aspect": True}, {"panel_aspect": 0}, {"panel_aspect": float("inf")},
    {"show_titles": "yes"},
    {"font_family": ""}, {"font_family": 3},
    {"template": None, "width": None},
])
def test_invalid_paper_inputs_do_not_modify_state(override):
    with style.style_context("dark"):
        with style.paper_style(template="aastex701", height=3, render_scale=2):
            before = mpl.rcParams.copy()
            paper = deepcopy(style._PAPER_PARAMS)
            kwargs = {"template": "aastex701", "height": 2, **override}
            with pytest.raises(ValueError):
                with style.paper_style(**kwargs):
                    pytest.fail("invalid paper context entered")
            assert mpl.rcParams == before
            assert style._PAPER_PARAMS == paper
            assert style._PAPER_STYLE_DEPTH == 1
            assert style.get_style()["name"] == "dark"


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_paper_theme_precedence_is_independent_of_nesting_order(theme):
    before = mpl.rcParams.copy()
    with style.style_context(theme):
        palette = style.get_style()
        with style.paper_style(template="aastex701", height=3, render_scale=2):
            assert style.get_style() == palette
            assert mpl.rcParams["axes.facecolor"] == ("#151A23" if theme == "dark" else "white")
            expected = mpl.rcParams.copy()
            expected_paper = deepcopy(style._PAPER_PARAMS)
            with pytest.raises(RuntimeError):
                with style.style_context("talk"):
                    assert style._PAPER_PARAMS == expected_paper
                    for key in expected_paper:
                        assert mpl.rcParams[key] == expected[key]
                    with style.paper_style(width=4, height=2, font_size=11,
                                           font_family="DejaVu Serif", render_scale=3):
                        assert mpl.rcParams["figure.figsize"] == [12, 6]
                        assert mpl.rcParams["font.size"] == 33
                        assert style._PAPER_STYLE_DEPTH == 2
                    assert style._PAPER_STYLE_DEPTH == 1
                    style.apply_style(theme)
                    assert mpl.rcParams == expected
                    raise RuntimeError("restore paper state")
            assert mpl.rcParams == expected
            assert style._PAPER_PARAMS == expected_paper
    assert mpl.rcParams == before
    assert style._PAPER_STYLE_DEPTH == 0
    assert style._PAPER_PARAMS is None
    with style.paper_style(template="aastex701", height=3, render_scale=2):
        with style.style_context(theme):
            assert mpl.rcParams == expected
    assert mpl.rcParams == before


@pytest.mark.parametrize("height", [None, 3])
def test_render_scale_compensates_physical_geometry_exactly_once(height):
    linear_keys = (
        "font.size", "figure.titlesize", "figure.labelsize", "axes.labelsize",
        "axes.titlesize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize",
        "legend.title_fontsize", "axes.linewidth", "lines.linewidth",
        "lines.markersize", "lines.markeredgewidth", "errorbar.capsize",
        "patch.linewidth", "grid.linewidth", "hatch.linewidth", "axes.labelpad",
        "axes.titlepad", "savefig.pad_inches", "figure.constrained_layout.w_pad",
        "figure.constrained_layout.h_pad",
        *(f"{axis}.{level}.{field}" for axis in ("xtick", "ytick")
          for level in ("major", "minor") for field in ("size", "width", "pad")),
    )
    dimensionless_keys = (
        "legend.borderpad", "legend.labelspacing", "legend.handlelength",
        "legend.handletextpad", "figure.subplot.wspace", "figure.subplot.hspace",
        "figure.constrained_layout.wspace", "figure.constrained_layout.hspace",
        "lines.dashed_pattern", "lines.dashdot_pattern", "lines.dotted_pattern",
    )
    samples = []
    for scale in (1, 2):
        with style.paper_style(template="aastex701", height=height, render_scale=scale):
            fig = Figure()
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            line, caps, bars = ax.errorbar([0, 1], [1, 2], yerr=.2, fmt="o--")
            scatter = ax.scatter([0.3], [1.3])
            annotation = ax.annotate("a", (0.5, 1.5), (0.8, 1.8),
                                     arrowprops={"arrowstyle": "->"})
            explicit = ax.text(.5, 1.2, "explicit", fontsize=7)
            explicit_line, = ax.plot([0, 1], [1.2, 1.4], lw=3)
            fig.canvas.draw()
            assert explicit.get_fontsize() == 7
            assert explicit_line.get_linewidth() == 3
            samples.append((
                {key: mpl.rcParams[key] for key in linear_keys},
                {key: mpl.rcParams[key] for key in dimensionless_keys},
                np.array(fig.get_size_inches()), line.get_markersize(),
                scatter.get_sizes(), caps[0].get_markersize(), bars[0].get_linewidths(),
                annotation.arrow_patch.get_mutation_scale(),
                annotation.arrow_patch.get_linewidth(), np.array(line._dash_pattern[1]),
            ))
    one, two = samples
    for key in linear_keys:
        assert two[0][key] == pytest.approx(2 * one[0][key]), key
    assert two[1] == one[1]
    for i in (2, 3, 5, 6, 7, 8, 9):
        assert two[i] == pytest.approx(2 * one[i])
    assert two[4] == pytest.approx(4 * one[4])


@pytest.mark.parametrize("patch_artist", [False, True])
@pytest.mark.parametrize("part,artists,property_name", [
    ("box", "boxes", "linewidth"),
    ("whisker", "whiskers", "linewidth"),
    ("cap", "caps", "linewidth"),
    ("median", "medians", "linewidth"),
    ("mean", "means", "linewidth"),
    ("mean", "means", "markersize"),
    ("flier", "fliers", "markersize"),
    ("flier", "fliers", "markeredgewidth"),
])
def test_boxplot_render_scale_compensates_default_geometry(patch_artist, part, artists,
                                                         property_name):
    def measure():
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        kwargs = {"showmeans": True, "meanline": property_name == "linewidth", "patch_artist": patch_artist}
        data = [0, 1, 2, 3, 20]  # Includes a visible flier.
        defaults = ax.boxplot(data, **kwargs)
        explicit = ax.boxplot(data, positions=[2], **kwargs,
                              **{f"{part}props": {property_name: 7.3}})
        fig.canvas.draw()
        assert defaults[artists]
        for artist in explicit[artists]:
            assert getattr(artist, f"get_{property_name}")() == 7.3
        return np.array([getattr(artist, f"get_{property_name}")()
                         for artist in defaults[artists]])

    samples, nested = [], []
    before = mpl.rcParams.copy()
    for render_scale in (1, 2):
        with style.paper_style(template="aastex701", height=3, render_scale=render_scale):
            samples.append(measure())
            with style.paper_style(template="aastex701", height=3, render_scale=2):
                nested.append(measure())
    one, two = samples
    assert two == pytest.approx(2 * one)
    base = mpl.rcParamsDefault[f"boxplot.{part}props.{property_name}"]
    assert one == pytest.approx(base * 72 / 72.27)
    for sample in nested:
        assert sample == pytest.approx(two)
    assert mpl.rcParams == before


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("usetex", [False, True])
@pytest.mark.parametrize("template", ["aastex701", "aastex702"])
def test_aastex_defaults_match_final_column_size_and_text_path(columns, usetex, template):
    mpl.rcParams["text.usetex"] = usetex
    mpl.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    before = mpl.rcParams.copy()
    width = (7.1 - 0.3125 - 6 / 72.27) / 2 if columns == 1 else 7.1
    target = 10 if usetex else 10 * 72 / 72.27
    with style.paper_style(template=template, columns=columns, height=2.4):
        assert mpl.rcParams["figure.figsize"] == pytest.approx([width, 2.4])
        assert mpl.rcParams["font.size"] == pytest.approx(target)
        if usetex:
            assert mpl.rcParams["font.family"][0] == "cmr10"
        else:
            from matplotlib.font_manager import findfont
            from matplotlib.ft2font import FT2Font
            font = FT2Font(findfont(mpl.rcParams["font.family"][0]))
            for char in "°²±µ<>|":
                index = font.get_char_index(ord(char))
                assert index and font.get_glyph_name(index) not in {
                    "fl", "ffi", "ffl", "grave", "exclamdown", "questiondown", "endash",
                }
        assert mpl.rcParams["mathtext.fontset"] == "cm"
        assert mpl.rcParams["axes.formatter.use_mathtext"]
        assert mpl.rcParams["text.usetex"] is usetex
        assert mpl.rcParams["text.latex.preamble"] == before["text.latex.preamble"]
        if not usetex:
            fig = Figure()
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ax.plot([0, 1], [1e5, 2e5], label="data")
            ax.set(xlabel="Time", ylabel="Flux", title=r"$x^2$")
            ax.legend(title="Legend")
            ax.annotate("Text", (0.4, 1.5e5))
            fig.canvas.draw()
            for text in (ax.xaxis.label, ax.yaxis.label, ax.title,
                         ax.yaxis.get_offset_text(), *ax.get_xticklabels(),
                         *ax.get_yticklabels(), *ax.get_legend().get_texts(),
                         ax.get_legend().get_title(), *ax.texts):
                assert text.get_fontsize() == pytest.approx(target)
    assert mpl.rcParams == before


def test_numeric_paper_style_uses_one_size_for_all_regular_text():
    with style.paper_style(width=5, height=4, font_size=12, font_family="DejaVu Serif"):
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot([0, 1], [1e5, 2e5], label="data")
        ax.set(xlabel="x", ylabel="y", title="panel")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        legend = ax.legend(title="legend")
        annotation = ax.annotate("annotation", (0.5, 1.5e5))
        image = ax.imshow([[1, 2], [2, 3]], extent=(0, 1, 1e5, 2e5), aspect="auto")
        colorbar = fig.colorbar(image, ax=ax, label="color")
        title = fig.suptitle("figure")
        figure_label = fig.supxlabel("shared x")
        fig.canvas.draw()
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label, title, figure_label,
                 annotation, legend.get_title(), ax.yaxis.get_offset_text(),
                 colorbar.ax.yaxis.label, *legend.get_texts(),
                 *ax.get_xticklabels(), *ax.get_yticklabels(),
                 *colorbar.ax.get_yticklabels()]
        assert all(text.get_fontsize() == 12 for text in texts)
        assert mpl.rcParams["font.family"][0] == "DejaVu Serif"
        assert mpl.rcParams["mathtext.fontset"] == "stix"
        assert tuple(fig.get_size_inches()) == (5, 4)


def test_get_style_is_an_independent_side_effect_free_default_snapshot():
    before = mpl.rcParams.copy()
    constants = deepcopy(style.PALETTE), style.SERIES_COLORS
    snapshot = style.get_style()
    assert snapshot == {
        "name": "paper", "palette": constants[0],
        "series_colors": constants[1], "cmap": "cividis",
    }
    snapshot["palette"]["data"] = "red"
    snapshot["name"] = "dark"
    assert style.get_style()["palette"] == constants[0]
    assert style.get_style()["name"] == "paper"
    assert not style._STYLE_APPLIED
    assert mpl.rcParams == before
    assert isinstance(style.PALETTE, dict)
    assert isinstance(style.SERIES_COLORS, tuple)
    assert (style.PALETTE, style.SERIES_COLORS) == constants


@pytest.mark.parametrize("invalid", ["unknown", "DARK", 3, [], {}])
def test_invalid_theme_fails_before_changing_state(invalid):
    style.apply_style("dark")
    before, current = mpl.rcParams.copy(), style.get_style()
    for operation in (style.apply_style, style.style_context):
        with pytest.raises(ValueError, match="theme"):
            if operation is style.apply_style:
                operation(invalid)
            else:
                with operation(invalid):
                    pytest.fail("invalid context entered")
        assert mpl.rcParams == before
        assert style.get_style() == current
        assert style._STYLE_APPLIED


@pytest.mark.parametrize("initialized", [False, True])
def test_style_context_restores_nested_global_state_on_exception(initialized):
    if initialized:
        style.apply_style("talk")
        mpl.rcParams["lines.linewidth"] = 7.3
    before = mpl.rcParams.copy()
    old_theme = style.get_style()
    with pytest.raises(RuntimeError, match="intentional"):
        with style.style_context():
            if initialized:
                assert mpl.rcParams == before
            else:
                assert style._STYLE_APPLIED
            outer = mpl.rcParams.copy()
            with style.style_context("dark"):
                assert style.get_style()["name"] == "dark"
                with style.style_context("mono"):
                    assert style.get_style()["name"] == "mono"
                assert style.get_style()["name"] == "dark"
            assert mpl.rcParams == outer
            raise RuntimeError("intentional")
    assert mpl.rcParams == before
    assert style.get_style() == old_theme
    assert style._STYLE_APPLIED is initialized
    assert style._PAPER_STYLE_DEPTH == 0
    assert style._PAPER_PARAMS is None


@pytest.mark.parametrize("index", [-1, 1.0, "1", None, True, []])
def test_series_index_must_be_a_nonnegative_integer(index):
    before = mpl.rcParams.copy()
    with pytest.raises(ValueError, match="index"):
        style.series_style(index)
    with pytest.raises(ValueError, match="index"):
        style.corner_kwargs(series=index)
    assert mpl.rcParams == before
    assert not style._STYLE_APPLIED


def test_series_styles_supply_redundant_encodings_without_initializing():
    before = mpl.rcParams.copy()
    markers = ("o", "s", "D", "P", "X", "h")
    for i, marker in enumerate(markers):
        series = style.series_style(i)
        assert set(series) == {"color", "marker", "linestyle", "hatch"}
        assert series["color"] == style.SERIES_COLORS[i]
        assert series["marker"] == marker
        assert series["hatch"]
        assert series == style.series_style(i + 6)
        series["color"] = "pink"
        assert style.series_style(i)["color"] != "pink"
    assert len({repr(style.series_style(i)["linestyle"]) for i in range(6)}) == 6
    assert not style._STYLE_APPLIED
    assert mpl.rcParams == before
    style.apply_style("mono")
    assert style.series_style(0)["color"] == style.get_style()["series_colors"][0]


@pytest.mark.parametrize("name,face,font,lw,cmap", [
    ("paper", "white", 10, 1.4, "cividis"),
    ("talk", "white", 16, 2.2, "cividis"),
    ("dark", "#151A23", 16, 2.2, "cividis"),
    ("mono", "white", 10, 1.4, "Greys"),
])
def test_explicit_theme_sets_visual_defaults(name, face, font, lw, cmap):
    constants = deepcopy(style.PALETTE), style.SERIES_COLORS
    for selected in (name, "dark", name):
        style.apply_style(selected)
    current = style.get_style()
    assert current["name"] == name
    assert set(current["palette"]) == set(style.PALETTE)
    assert current["cmap"] == mpl.rcParams["image.cmap"] == cmap
    assert mpl.rcParams["axes.facecolor"] == face
    assert mpl.rcParams["figure.facecolor"] == face
    assert mpl.rcParams["font.size"] == font
    assert mpl.rcParams["lines.linewidth"] == lw
    assert mpl.rcParams["axes.grid"] is False
    assert mpl.rcParams["font.sans-serif"][0] == "DejaVu Sans"
    assert mpl.rcParams["mathtext.fontset"] == "dejavusans"
    assert mpl.rcParams["axes.prop_cycle"].keys == {"color"}
    assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == list(current["series_colors"])
    for key in ("text.color", "axes.labelcolor", "xtick.color", "ytick.color"):
        assert mpl.rcParams[key] == current["palette"]["text"]
    if name == "dark":
        assert current["series_colors"] == (
            "#56B4E9", "#E69F00", "#7CCBA2", "#B3DFF2", "#F28E6B", "#D8A7CF",
        )
    if name == "mono":
        for color in current["palette"].values():
            r, g, b = mpl.colors.to_rgb(color)
            assert r == g == b
    # No-arg calls preserve the chosen theme and callers' rc customizations.
    mpl.rcParams["lines.linewidth"] = 3.7
    style.apply_style()
    assert mpl.rcParams["lines.linewidth"] == 3.7
    assert style.get_style()["name"] == name
    assert (style.PALETTE, style.SERIES_COLORS) == constants
