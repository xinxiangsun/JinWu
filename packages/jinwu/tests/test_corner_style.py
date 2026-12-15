"""The corner helper changes presentation, never posterior statistics."""

from copy import deepcopy

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pytest

from jinwu.plotting import plotstyle as style


def test_corner_kwargs_are_independent_visual_only_settings():
    with style.style_context("dark"):
        mpl.get_backend()  # Resolve the lazy backend before comparing snapshots.
        before = mpl.rcParams.copy()
        kwargs = style.corner_kwargs(series=1)
        assert kwargs["color"] == style.series_style(1)["color"]
        assert kwargs["truth_color"] == style.get_style()["palette"]["reference"]
        assert kwargs["plot_density"] is False
        assert kwargs["fill_contours"] is False
        assert kwargs["no_fill_contours"] is True
        statistical = {
            "weights", "bins", "range", "axes_scale", "smooth", "smooth1d", "levels",
            "quantiles", "title_quantiles", "hist_bin_factor", "scale_hist",
        }
        assert not statistical.intersection(kwargs)
        original = deepcopy(kwargs)
        kwargs["hist_kwargs"]["color"] = "pink"
        assert style.corner_kwargs(series=1) == original
        assert mpl.rcParams == before


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_corner_statistics_survive_styling_smoothing_and_visual_overrides(theme, monkeypatch):
    corner = pytest.importorskip("corner")
    # Before Matplotlib 3.8 the Axes stores a collection per level. The return
    # value of contour exposes the same levels and segments in both versions.
    contours = []
    original_contour = Axes.contour

    def capture(ax, *args, **kwargs):
        result = original_contour(ax, *args, **kwargs)
        contours.append(result)
        return result

    monkeypatch.setattr(Axes, "contour", capture)
    samples = np.random.default_rng(147).normal(size=(1500, 2))
    original = samples.copy()
    analysis = dict(weights=np.linspace(.5, 1.5, len(samples)), bins=17,
                    range=[(-3, 3), (-3, 3)], levels=(.5, .8),
                    quantiles=(.2, .8), title_quantiles=(.2, .5, .8),
                    smooth=.4, smooth1d=.7, show_titles=True, labels=["x", "y"])
    with style.style_context(theme):
        baseline = Figure(figsize=(7, 5), layout="none")
        styled = Figure(figsize=(7, 5), layout="none")
        for fig in (baseline, styled):
            FigureCanvasAgg(fig)
        kwargs = style.corner_kwargs(series=5)
        kwargs["hist_kwargs"].update(linewidth=4, color="magenta")
        kwargs["data_kwargs"]["ms"] = 1
        kwargs["label_kwargs"]["fontsize"] = 8
        corner.corner(samples, fig=baseline, **analysis)
        corner.corner(samples, fig=styled, **analysis, **kwargs)
        styled.canvas.draw()
        for index in (0, 3):
            plain, themed = baseline.axes[index], styled.axes[index]
            assert themed.get_title() == plain.get_title()
            for actual, expected in zip(themed.lines, plain.lines):
                np.testing.assert_array_equal(actual.get_xdata(), expected.get_xdata())
                np.testing.assert_array_equal(actual.get_ydata(), expected.get_ydata())
            assert themed.lines[0].get_linewidth() == 4
            assert themed.lines[0].get_color() == "magenta"
        plain_contour, themed_contour = contours
        assert not themed_contour.filled
        np.testing.assert_array_equal(themed_contour.levels, plain_contour.levels)
        for expected, actual in zip(plain_contour.allsegs, themed_contour.allsegs, strict=True):
            for before, after in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(after, before)
        assert styled.axes[2].lines[0].get_markersize() == 1
        assert styled.axes[2].xaxis.label.get_fontsize() == 8
    np.testing.assert_array_equal(samples, original)


def test_corner_explicit_text_kwargs_resolve_current_rc_relative_sizes():
    with style.style_context("dark"):
        mpl.rcParams.update({"font.size": 15, "axes.labelsize": "large",
                             "axes.titlesize": "small", "axes.labelcolor": "cyan"})
        kwargs = style.corner_kwargs()
        assert kwargs["label_kwargs"]["fontsize"] == 18
        assert kwargs["label_kwargs"]["color"] == "cyan"
        assert kwargs["title_kwargs"]["fontsize"] == pytest.approx(15 * .833)
        assert kwargs["title_kwargs"]["color"] == mpl.rcParams["text.color"]
        kwargs["label_kwargs"].update(fontsize=8, color="red")
        assert style.corner_kwargs()["label_kwargs"]["fontsize"] == 18


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_real_corner_rendering_obeys_rc_fonts_strokes_and_theme(theme, render_scale):
    corner = pytest.importorskip("corner")
    samples = np.random.default_rng(2026).normal(size=(1200, 2))
    with style.style_context(theme), style.paper_style(
        template="aastex701", columns=2, height=5, render_scale=render_scale,
    ):
        # corner owns subplot positions; do not also run constrained_layout.
        fig = Figure(layout="none")
        FigureCanvasAgg(fig)
        kwargs = style.corner_kwargs(series=1)
        result = corner.corner(samples, fig=fig, labels=["x", "y"],
                               truths=[0, 0], show_titles=True, **kwargs)
        fig.canvas.draw()
        assert result is fig
        assert fig.get_size_inches() == pytest.approx([7.1 * render_scale, 5 * render_scale])
        hist, _, density, other_hist = fig.axes
        series = style.series_style(1)
        expected_dash = Line2D([], [], linestyle=series["linestyle"],
                               linewidth=mpl.rcParams["lines.linewidth"])._dash_pattern
        for ax in (hist, other_hist):
            polygon, = ax.patches
            assert not polygon.get_fill()
            assert polygon.get_edgecolor() == mpl.colors.to_rgba(series["color"])
            assert polygon.get_linewidth() == mpl.rcParams["lines.linewidth"]
            assert polygon._dash_pattern[0] == expected_dash[0]
            assert polygon._dash_pattern[1] == pytest.approx(expected_dash[1])
            assert ax.title.get_fontsize() == mpl.rcParams["font.size"]
        assert density.collections
        for contour in density.collections:
            assert not contour.get_facecolors().size  # No filled probability region.
            assert contour.get_linewidths() == pytest.approx(mpl.rcParams["lines.linewidth"])
            for offset, dashes in contour.get_linestyles():
                assert offset == expected_dash[0]
                assert dashes == pytest.approx(expected_dash[1])
        points = density.lines[0]
        assert points.get_markersize() == mpl.rcParams["lines.markersize"]
        assert points.get_xdata() == pytest.approx(samples[:, 0])
        assert points.get_ydata() == pytest.approx(samples[:, 1])
        assert hist.lines[0].get_color() == style.get_style()["palette"]["reference"]
        assert hist.lines[0].get_linewidth() == mpl.rcParams["lines.linewidth"]
        for ax in fig.axes:
            assert ax.get_facecolor() == mpl.colors.to_rgba(mpl.rcParams["axes.facecolor"])
        for text in (density.xaxis.label, density.yaxis.label,
                     *density.get_xticklabels(), *density.get_yticklabels()):
            assert text.get_fontsize() == pytest.approx(mpl.rcParams["font.size"])
            assert mpl.colors.to_rgba(text.get_color()) == mpl.colors.to_rgba(mpl.rcParams["text.color"])


@pytest.mark.parametrize("ndim", [2, 3, 4])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_actual_corner_automatic_paper_layout_and_overlay(ndim, render_scale):
    """The resolver owns the canvas; corner still owns its N-squared axes."""
    corner = pytest.importorskip("corner")
    samples = np.random.default_rng(20261209).normal(size=(700, ndim))
    original = samples.copy()
    with style.style_context("mono"), style.paper_style(
        template="aastex701", columns=2, render_scale=render_scale,
    ):
        layout = style.resolve_layout("corner", nrows=ndim, ncols=ndim)
        assert layout["figure_kwargs"]["layout"] == "none"
        assert layout["savefig_kwargs"]["bbox_inches"] == "tight"
        fig = Figure(**layout["figure_kwargs"])
        FigureCanvasAgg(fig)
        analysis = dict(labels=[f"p{i}" for i in range(ndim)], bins=16,
                        quantiles=(.16, .5, .84), show_titles=True)
        corner.corner(samples, fig=fig, **analysis, **style.corner_kwargs())
        axes = list(fig.axes)
        corner.corner(samples + .2, fig=fig, bins=16, **style.corner_kwargs(1))
        fig.canvas.draw()
        assert len(axes) == ndim ** 2
        assert fig.axes == axes
        assert fig.get_layout_engine() is None
        assert fig.get_size_inches() == pytest.approx([7.1 * render_scale] * 2)
        assert axes[-1].xaxis.label.get_fontsize() == pytest.approx(
            10 * 72 / 72.27 * render_scale)
    np.testing.assert_array_equal(samples, original)


def test_actual_corner_overflow_warning_and_explicit_escape():
    corner = pytest.importorskip("corner")
    samples = np.random.default_rng(83).normal(size=(700, 5))
    with style.style_context("paper"), style.paper_style(
        template="aastex701", columns=2,
    ):
        with pytest.raises(ValueError, match="explicit figsize"):
            style.resolve_layout("corner", nrows=5, ncols=5)
        with pytest.warns(UserWarning, match="not validated") as recorded:
            fallback = style.resolve_layout("corner", nrows=5, ncols=5, fallback=(9, 9))
        assert len(recorded) == 1
        assert fallback["figure_kwargs"]["figsize"] == pytest.approx((7.1, 9))
        layout = style.resolve_layout("corner", nrows=5, ncols=5, figsize=(10, 10))
        fig = Figure(**layout["figure_kwargs"])
        FigureCanvasAgg(fig)
        corner.corner(samples, fig=fig, labels=list("abcde"), **style.corner_kwargs())
        fig.canvas.draw()
        assert len(fig.axes) == 25
        assert fig.get_size_inches() == pytest.approx((10, 10))
        assert fig.get_layout_engine() is None


@pytest.mark.parametrize("theme", ["talk", "dark"])
def test_presentation_corner_quantile_titles_fit_standard_canvas(theme):
    corner = pytest.importorskip("corner")
    samples = np.random.default_rng(20261209).normal(size=(1200, 3))
    labels = [r"$\alpha$", r"$\Gamma$", r"$N_\mathrm{H}$"]
    with style.style_context(theme):
        layout = style.resolve_layout("corner", nrows=3, ncols=3)
        fig = Figure(dpi=300, **layout["figure_kwargs"])
        FigureCanvasAgg(fig)
        corner.corner(samples, fig=fig, labels=labels, show_titles=True, **style.corner_kwargs())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert fig.get_size_inches() == pytest.approx([6.5, 6.5])
        for i in (0, 4, 8):
            title = fig.axes[i].title
            bbox = title.get_window_extent(renderer)
            assert title.get_fontsize() == 16
            assert fig.bbox.contains(*bbox.p0)
            assert fig.bbox.contains(*bbox.p1)
