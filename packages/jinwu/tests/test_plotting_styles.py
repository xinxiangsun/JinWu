"""Artist-level regressions for JinWu-owned plotting (synthetic inputs)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pytest

from jinwu.plotting import plotstyle
from jinwu.plotting.plotpanel import overlay


@pytest.fixture(autouse=True)
def plotting_defaults():
    plotstyle.apply_style("paper")
    with matplotlib.rc_context():
        yield
    plotstyle.apply_style("paper")
    plt.close("all")


def curve(n=3):
    x = np.arange(n, dtype=float) + 1
    return {"time": x, "rate": 2 * x, "rate_err": np.full(n, 0.25)}


def test_overlay_uses_rc_geometry_and_legend():
    matplotlib.rcParams.update({"lines.markersize": 8, "lines.linewidth": 2.7,
                                "errorbar.capsize": 4, "legend.fontsize": 17})
    fig, ax = overlay([curve()], labels=["synthetic"])
    data, caps, bars = ax.containers[0].lines
    assert data.get_markersize() == 8
    assert data.get_linewidth() == 2.7
    assert caps[0].get_markersize() == 8
    assert ax.legend_.texts[0].get_fontsize() == 17
    np.testing.assert_array_equal(data.get_xdata(), curve()["time"])
    np.testing.assert_array_equal(data.get_ydata(), curve()["rate"])
    np.testing.assert_allclose(bars[0].get_segments()[0], [[1, 1.75], [1, 2.25]])
    fig.canvas.draw()


@pytest.mark.parametrize("columns,scale", [(1, 1), (1, 2), (2, 1)])
def test_actual_paper_axes_survive_external_legends(columns, scale):
    items = [curve() for _ in range(6)]
    names = [f"Band {i}" for i in range(6)]
    with plotstyle.paper_style(template="aastex702", columns=columns, render_scale=scale):
        small, first = overlay(items, labels=names[:2], title="Transient")
        dense, second = overlay(items, labels=names, title="Transient")
        for fig, ax in ((small, first), (dense, second)):
            fig.set_dpi(180)
            fig.canvas.draw()
            assert not ax.get_title()
            assert ax.bbox.width / ax.bbox.height == pytest.approx(1.7, rel=.035)
        assert first.legend_ and not small.legends
        assert second.legend_ is None and len(dense.legends) == 1
        key = dense.legends[0]
        assert [t.get_text() for t in key.texts] == names
        assert key.get_window_extent().y1 < second.get_tightbbox().y0
        np.testing.assert_allclose(second.bbox.size, first.bbox.size, rtol=.025)
        assert dense.get_figheight() > small.get_figheight()


def test_tall_stack_local_keys_and_unequal_rows():
    from jinwu.plotting.plotpanel import multi_panel

    item = ([0, 1, 2], [3, 2, 1])
    with plotstyle.paper_style(template="aastex702", columns=2):
        fig, axes = multi_panel([item] * 4, labels=list("ABCD"), title="Analysis")
        fig.canvas.draw()
        assert not fig.legends and fig._suptitle is None
        assert fig.get_figheight() <= 8 and fig.get_figwidth() < 7.1
        for ax in axes:
            assert ax.bbox.width / ax.bbox.height == pytest.approx(2.2, rel=.03)
            key = ax.legend_.get_window_extent()
            assert key.x0 > ax.bbox.x0 + .5 * ax.bbox.width
            assert key.y0 > ax.bbox.y0 + .5 * ax.bbox.height
    with plotstyle.paper_style(template="aastex702", panel_aspect=1.5):
        fig, (strip, main) = multi_panel([item, [item] * 4],
                                        labels=["A", list("BCDE")], height_ratios=[1, 3])
        fig.canvas.draw()
        assert main.bbox.height == pytest.approx(3 * strip.bbox.height)
        assert main.bbox.width / main.bbox.height == pytest.approx(1.5, rel=.03)
        assert strip.legend_ and not main.legend_
        assert [text.get_text() for text in fig.legends[0].texts] == list("BCDE")
        assert len(main.lines) == 4


def test_titles_and_explicit_geometry_are_local():
    with plotstyle.style_context("paper"):
        fig, ax = overlay([curve()], title="Daily")
        assert ax.get_title() == "Daily"
        original = fig.get_size_inches()
        with plotstyle.paper_style(template="aastex702", panel_aspect=1.2):
            overlay([curve()], ax=ax, title="Skipped")
            assert ax.get_title() == "Daily"
            np.testing.assert_array_equal(fig.get_size_inches(), original)
            fixed, panel = overlay([curve()], figsize=(4, 3), title="Paper")
            assert not panel.get_title()
            np.testing.assert_array_equal(fixed.get_size_inches(), [4, 3])
        with plotstyle.paper_style(template="aastex702", show_titles=True, height=3):
            fixed, panel = overlay([curve()], title="Debug")
            assert panel.get_title() == "Debug" and fixed.get_figheight() == 3


@pytest.mark.parametrize("n", [3, 5001])
@pytest.mark.parametrize("kw", [
    {"fmt": "r^:", "lw": 3},
    {"color": "purple", "marker": "D", "linestyle": "--", "linewidth": 3},
])
def test_overlay_explicit_artist_options(n, kw):
    fig, ax = overlay([curve(n)], figsize=(5, 3), **kw)
    line = ax.lines[0]
    assert to_rgba(line.get_color()) == to_rgba("red" if "fmt" in kw else "purple")
    assert line.get_marker() == ("^" if "fmt" in kw else "D")
    assert line.get_linestyle() == (":" if "fmt" in kw else "--")
    assert line.get_linewidth() == 3
    np.testing.assert_allclose(fig.get_size_inches(), [5, 3])
    np.testing.assert_array_equal(line.get_ydata(), curve(n)["rate"])


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("n", [3, 5001])
def test_panel_series_read_current_theme(theme, n):
    from jinwu.plotting.plotpanel import multi_panel

    plotstyle.apply_style(theme)
    fig, ax = overlay([curve(n), curve(n)], labels=["A", "B"])
    lines = [container.lines[0] for container in ax.containers] if n < 5000 else ax.lines
    for i, line in enumerate(lines):
        style = plotstyle.series_style(i)
        assert to_rgba(line.get_color()) == to_rgba(style["color"])
        assert line.get_linestyle() == style["linestyle"]
        assert line.get_marker() == (style["marker"] if n < 5000 else "None")
        np.testing.assert_array_equal(line.get_ydata(), curve(n)["rate"])
    if n > 5000:
        assert len(ax.collections) == 2
        assert all(band.get_linewidths()[0] > 0 for band in ax.collections)
        assert all(len(band.get_paths()[0].vertices) >= n for band in ax.collections)
    fig.canvas.draw()
    _, axes = multi_panel([curve(3), curve(3)])
    assert axes[1].containers[0].lines[0].get_marker() == plotstyle.series_style(1)["marker"]


@pytest.mark.parametrize("count, shape", [(1, (1, 1)), (4, (2, 2)), (5, (3, 2))])
@pytest.mark.parametrize("sharex", [True, False])
def test_multi_panel_grid_preserves_order_labels_and_data(count, shape, sharex):
    from jinwu.plotting.plotpanel import multi_panel

    inputs = [curve(i + 3) for i in range(count)]
    fig, axes = multi_panel(inputs, grid=shape, sharex=sharex, figsize=(10, 8))
    assert isinstance(axes, list)
    assert len(fig.axes) == len(axes) == count
    np.testing.assert_allclose(fig.get_size_inches(), (10, 8))
    for i, ax in enumerate(axes):
        spec = ax.get_subplotspec()
        assert (spec.rowspan.start, spec.colspan.start) == divmod(i, shape[1])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), inputs[i]["time"])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), inputs[i]["rate"])
        bottom = i + shape[1] >= count
        assert bool(ax.get_xlabel()) == (not sharex or bottom)
        if i:
            assert ax.get_shared_x_axes().joined(axes[0], ax) is sharex
    fig.canvas.draw()


def test_multi_panel_grid_rejects_conflicting_row_ratios_before_figure():
    from jinwu.plotting.plotpanel import multi_panel, PanelSpec

    before = plt.get_fignums()
    with pytest.raises(ValueError, match="height_ratio"):
        multi_panel([curve()] * 4, grid=(2, 2),
                    panels=[PanelSpec(height_ratio=r) for r in [1, 2, 1, 1]])
    assert plt.get_fignums() == before
    fig, axes = multi_panel([curve()] * 4, grid=(2, 2), height_ratios=[3, 1],
                           panels=[PanelSpec(height_ratio=r) for r in [1, 2, 1, 1]])
    assert axes[0].get_gridspec().get_height_ratios() == [3, 1]


@pytest.mark.parametrize("shape", [(1, 2), (0, 2), (2, True), (2.5, 2), (2,), "2x2"])
def test_multi_panel_invalid_grid_does_not_create_figure(shape):
    from jinwu.plotting.plotpanel import multi_panel

    before = plt.get_fignums()
    with pytest.raises(ValueError, match="grid"):
        multi_panel([curve()] * 4, grid=shape)
    assert plt.get_fignums() == before


@pytest.mark.parametrize("theme, single, stack", [
    ("paper", (8, 4.8), (8, 8)), ("dark", (10.5, 6.5), (8, 6.5)),
])
def test_entrypoints_use_screen_layout_table(theme, single, stack, tmp_path):
    from PIL import Image
    from jinwu.plotting.plotpanel import multi_panel
    from jinwu.plotting.plot import plot_lightcurve
    from jinwu.ogip.datasets import LightcurveDataset

    plotstyle.apply_style(theme)
    fig, _ = overlay([curve()])
    np.testing.assert_allclose(fig.get_size_inches(), single)
    ax = plot_lightcurve(lc_object())
    np.testing.assert_allclose(ax.figure.get_size_inches(), single)
    axes = LightcurveDataset([lc_object()] * 3).plot(multiband=True)
    np.testing.assert_allclose(axes[0].figure.get_size_inches(), stack)
    fig, _ = multi_panel([curve()] * 3, out=tmp_path / "panels")
    np.testing.assert_allclose(fig.get_size_inches(), stack)
    with Image.open(tmp_path / "panels.png") as image:
        np.testing.assert_allclose(image.size, np.array(stack) * 300, atol=1)


@pytest.mark.parametrize("scale", [1, 2])
def test_different_panel_layouts_share_auto_paper_context(scale):
    from jinwu.plotting.plotpanel import multi_panel
    from jinwu.plotting.plot import plot_event_txx, plot_lightcurve
    from jinwu.ogip.datasets import LightcurveDataset

    with plotstyle.paper_style(template="aastex701", columns=2, render_scale=scale):
        before = matplotlib.rcParams.copy()
        single, _ = overlay([curve()])
        stack, _ = multi_panel([curve()] * 3)
        grid, _ = multi_panel([curve()] * 4, grid=(2, 2))
        txx, returned = plot_event_txx(*duration_input(), forpaper=True)
        axes = LightcurveDataset([lc_object()] * 3).plot(multiband=True)
        lc = lc_object()
        lc.value = np.column_stack([lc.value] * 3)
        lc.error = np.column_stack([lc.error] * 3)
        bands = plot_lightcurve(lc, multiband=True)
        assert len(returned) == 2
        assert isinstance(bands, list) and len(bands) == 3
        for group in (axes, bands):
            assert [ax.get_xlabel() for ax in group[:-1]] == ["", ""]
            assert group[-1].get_xlabel().startswith("Time since")
        for fig, aspect in [(single, 1.7), (stack, 2.2), (grid, 1.7), (txx, 1.7),
                            (axes[0].figure, 2.2), (bands[0].figure, 2.2)]:
            fig.canvas.draw()
            assert fig.get_figwidth() <= 7.1 * scale
            assert fig.get_figheight() <= 8 * scale
            box = fig.axes[0].bbox
            assert box.width / box.height == pytest.approx(aspect, rel=.04)
            assert all(not a.get_title() for a in fig.axes)
            assert fig._suptitle is None
        assert matplotlib.rcParams == before


def response_object(kind):
    from jinwu.ogip.data import ArfData, RmfData, EventData

    common = dict(header={}, meta=None, headers_dump=None)
    if kind == "arf":
        return ArfData(**common, path="synthetic.arf", energ_lo=np.array([1., 2.]),
                       energ_hi=np.array([2., 3.]), specresp=np.array([10., 20.]))
    if kind == "rmf":
        return RmfData(**common, path="synthetic.rmf", matrix=np.array([[.2, .8], [.6, .4]]))
    return EventData(**common, path="synthetic.evt", raw_columns={
        "RA": np.array([10., 10.1, 10.2]), "DEC": np.array([20., 20.1, 20.2])})


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("kind", ["arf", "rmf", "event"])
def test_response_plots_use_theme_before_creating_axes(theme, kind):
    plotstyle.apply_style(theme)
    obj = response_object(kind)
    ax = obj.plot(**({"bins": 2} if kind == "event" else {}))
    assert to_rgba(ax.get_facecolor()) == to_rgba(matplotlib.rcParams["axes.facecolor"])
    if kind == "arf":
        assert ax.lines[0].get_linewidth() == matplotlib.rcParams["lines.linewidth"]
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [10, 20])
    else:
        image = ax.images[0] if kind == "rmf" else ax.collections[0]
        assert image.get_cmap().name == plotstyle.get_style()["cmap"]
        if kind == "rmf":
            np.testing.assert_array_equal(image.get_array(), obj.matrix)
        else:
            assert image.get_array().sum() == 3
            assert ax.xaxis_inverted()
        cbax = ax.figure.axes[-1]
        assert cbax.yaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize()
    ax.figure.canvas.draw()


@pytest.mark.parametrize("kind", ["arf", "rmf", "event"])
def test_response_default_grid_and_explicit_options(kind):
    obj = response_object(kind)
    matplotlib.rcParams["axes.grid"] = False
    if kind == "event":
        ax = obj.plot(bins=2, cmap="viridis")
        assert ax.collections[0].get_cmap().name == "viridis"
    else:
        kw = {"kind": "row"} if kind == "rmf" else {}
        ax = obj.plot(linewidth=3.3, color="purple", **kw)
        assert ax.lines[0].get_linewidth() == 3.3
        assert ax.lines[0].get_color() == "purple"
    assert not any(line.get_visible() for line in ax.get_xgridlines())


@pytest.mark.parametrize("visible", [False, True])
def test_event_explicit_grid_overrides_theme(visible):
    matplotlib.rcParams["axes.grid"] = not visible
    ax = response_object("event").plot(bins=2, show_grid=visible)
    assert any(line.get_visible() for line in ax.get_xgridlines()) is visible


def lc_object():
    return SimpleNamespace(kind="lc", time=np.array([1., 2., 3.]),
                           value=np.array([2., 4., 6.]), error=np.array([.2, .4, .6]),
                           is_rate=True, timezero=0., path="synthetic.lc")


@pytest.mark.parametrize("kind", ["lightcurve", "spectrum"])
def test_basic_plot_geometry_follows_rc(kind):
    from jinwu.plotting.plot import plot_lightcurve, plot_spectrum

    matplotlib.rcParams.update({"lines.linewidth": 2.8, "lines.markersize": 8,
                                "errorbar.capsize": 4})
    if kind == "lightcurve":
        ax = plot_lightcurve(lc_object(), fmt="o")
    else:
        pha = SimpleNamespace(kind="pha", channels=np.array([1., 2., 3.]),
                              counts=np.array([20., 40., 60.]), stat_err=np.array([2., 4., 6.]),
                              exposure=10., path="synthetic.pha")
        ax = plot_spectrum(pha)
    line, caps, bars = ax.containers[0].lines
    assert line.get_linewidth() == 2.8
    assert line.get_markersize() == 8
    assert caps[0].get_markersize() == 8
    np.testing.assert_allclose(line.get_ydata(), [2, 4, 6])
    np.testing.assert_allclose(bars[-1].get_segments()[0], [[1, 1.8], [1, 2.2]])


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_basic_plots_read_runtime_palette(theme):
    from jinwu.plotting.plot import plot_lightcurve, plot_spectrum

    plotstyle.apply_style(theme)
    lc = lc_object()
    ax = plot_lightcurve(lc)
    assert ax.lines[0].get_color() == plotstyle.get_style()["palette"]["data"]
    pha = SimpleNamespace(kind="pha", channels=lc.time, counts=lc.value,
                          stat_err=lc.error, exposure=1., path="synthetic.pha")
    ax = plot_spectrum(pha)
    assert ax.lines[0].get_color() == plotstyle.get_style()["palette"]["data"]


@pytest.mark.parametrize("kw", [
    {"fmt": "r^:", "linewidth": 3.2},
    {"marker": "D", "linestyle": "--", "c": "purple", "lw": 3.2},
])
def test_lightcurve_explicit_format_wins(kw):
    from jinwu.plotting.plot import plot_lightcurve

    ax = plot_lightcurve(lc_object(), **kw)
    line = ax.lines[0]
    assert to_rgba(line.get_color()) == to_rgba("red" if "fmt" in kw else "purple")
    assert line.get_linestyle() == (":" if "fmt" in kw else "--")
    assert line.get_marker() == ("^" if "fmt" in kw else "D")
    assert line.get_linewidth() == 3.2


@pytest.mark.parametrize("multiband", [False, True])
def test_dataset_theme_and_paper_canvas(multiband):
    from jinwu.ogip.datasets import LightcurveDataset

    plotstyle.apply_style("mono")
    dataset = LightcurveDataset([lc_object(), lc_object()], labels=["A", "B"])
    with plotstyle.paper_style(width=6, height=4, font_family="DejaVu Sans"):
        result = dataset.plot(multiband=multiband)
        axes = list(result) if multiband else [result]
        np.testing.assert_allclose(axes[0].figure.get_size_inches(), [6, 4])
        if multiband:
            assert isinstance(result, np.ndarray)
            lines = [ax.containers[0].lines[0] for ax in axes]
        else:
            lines = [container.lines[0] for container in result.containers]
        for i, line in enumerate(lines):
            style = plotstyle.series_style(i)
            assert line.get_color() == style["color"]
            assert line.get_marker() == style["marker"]
            assert line.get_linestyle() == style["linestyle"]
            np.testing.assert_array_equal(line.get_ydata(), [2., 4., 6.])
        axes[0].figure.canvas.draw()


def test_dataset_shared_time_axis_retains_distinct_metadata():
    from jinwu.ogip.datasets import LightcurveDataset

    curves = [lc_object(), lc_object(), lc_object()]
    curves[-1].timezero = 1.
    axes = LightcurveDataset(curves).plot(multiband=True)
    labels = [ax.get_xlabel() for ax in axes]
    assert labels[0] == ""
    assert labels[1] == "Time since 0.000 (s)"
    assert labels[2] == "Time since 1.000 (s)"


@pytest.mark.parametrize("multiband", [False, True])
def test_dataset_stairs_preserve_bin_geometry(multiband):
    from jinwu.ogip.datasets import LightcurveDataset
    curves = [lc_object(), lc_object()]
    for lc in curves:
        lc.bin_lo = np.array([.5, 1.5, 2.5])
        lc.bin_hi = np.array([1.5, 2.5, 3.5])
    result = LightcurveDataset(curves).plot(multiband=multiband, stairs=True)
    axes = list(result) if multiband else [result]
    patches = [patch for ax in axes for patch in ax.patches]
    assert len(patches) == 2
    for patch in patches:
        values = patch.get_data()
        np.testing.assert_array_equal(values.values, [2., 4., 6.])
        np.testing.assert_array_equal(values.edges, [.5, 1.5, 2.5, 3.5])
    axes[0].figure.canvas.draw()


@pytest.mark.parametrize("count", [1, 2])
def test_dataset_explicit_canvas_and_artist_options(count):
    from jinwu.ogip.datasets import LightcurveDataset

    ds = LightcurveDataset([lc_object()] * count)
    ax = ds.plot(multiband=False, figsize=(5, 3), fmt="r^:", linewidth=3.2)
    np.testing.assert_allclose(ax.figure.get_size_inches(), [5, 3])
    for container in ax.containers:
        line = container.lines[0]
        assert line.get_color() == "r"
        assert line.get_marker() == "^"
        assert line.get_linestyle() == ":"
        assert line.get_linewidth() == 3.2


def duration_input():
    event = SimpleNamespace(kind="evt", time=np.array([.2, .4, 1.2, 1.5, 1.8, 2.2]),
                            timezero=0., path="synthetic.evt")
    result = dict(bb_edges_time=[0., 1., 2., 3.], evt_binsize=1.,
                  bb_block_bkg_model_counts=[1., 1., 1.], bb_block_snr=[1., 8., 1.],
                  bb_snr_threshold=5., t100_tstart=1., t100_tstop=2.,
                  t90_tstart=1.1, t90_tstop=1.9, t90=.8)
    return event, result


@pytest.mark.parametrize("forpaper", [False, True])
def test_duration_uses_theme_geometry_without_changing_panels(forpaper):
    from jinwu.plotting.plot import plot_event_txx

    plotstyle.apply_style("dark")
    matplotlib.rcParams.update({"font.size": 12, "axes.labelsize": 12,
        "axes.titlesize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 12, "lines.linewidth": 2.6, "errorbar.capsize": 4})
    fig, axes = plot_event_txx(*duration_input(), forpaper=forpaper)
    assert len(fig.axes) == (2 if forpaper else 3)
    rate = fig.axes[0 if forpaper else 1]
    assert rate.get_ylabel() == "Rate (counts/s)"
    for ax in fig.axes:
        assert ax.xaxis.label.get_fontsize() == 12
        assert ax.yaxis.label.get_fontsize() == 12
        for text in ax.texts:
            assert text.get_fontsize() == 12
        if ax.legend_:
            assert all(text.get_fontsize() == 12 for text in ax.legend_.texts)
    line = rate.lines[0]
    assert line.get_color() == plotstyle.get_style()["palette"]["data"]
    assert line.get_linewidth() == 2.6
    np.testing.assert_array_equal(line.get_ydata(), [2, 3, 1])
    for ax in fig.axes:
        for container in ax.containers:
            if isinstance(container, matplotlib.container.ErrorbarContainer):
                assert container.lines[1][0].get_markersize() == 8
                assert container.lines[2][0].get_linewidths()[0] == 2.6
    fig.canvas.draw()
    if not forpaper:
        assert fig.axes[0].texts[0].get_window_extent().y0 > fig.axes[0].bbox.y1
    assert all(not fig.legends[0].get_window_extent().overlaps(ax.bbox) for ax in fig.axes)


@pytest.mark.parametrize("columns,scale", [(1, 1), (1, 2), (2, 1)])
def test_duration_diagnostic_legends_do_not_cover_annotations(columns, scale):
    from jinwu.plotting.plot import plot_event_txx

    with plotstyle.paper_style(template="aastex701", columns=columns, render_scale=scale):
        fig, returned = plot_event_txx(*duration_input(), srcname="Synthetic")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        from matplotlib.legend import Legend
        for legend in fig.findobj(Legend):
            box = legend.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0)
            assert fig.bbox.contains(box.x1, box.y1)
            for ax in fig.axes:
                for text in ax.texts:
                    assert not box.overlaps(text.get_window_extent(renderer))
        assert len(returned) == 2
        assert fig.axes[0].get_gridspec().get_height_ratios() == [2.25, 2.1, .72]
        for ax in fig.axes:
            for text in ax.texts:
                assert text.get_fontsize() == pytest.approx(matplotlib.rcParams["font.size"])


def test_duration_paper_canvas_and_explicit_old_default():
    from jinwu.plotting.plot import plot_event_txx

    with plotstyle.paper_style(width=7, height=5, font_family="DejaVu Sans"):
        fig, _ = plot_event_txx(*duration_input(), forpaper=True)
        np.testing.assert_allclose(fig.get_size_inches(), [7, 5])
        fig, _ = plot_event_txx(*duration_input(), forpaper=True, figsize=(10.5, 8.2))
        np.testing.assert_allclose(fig.get_size_inches(), [10.5, 8.2])


@pytest.mark.parametrize("forpaper", [False, True])
@pytest.mark.parametrize("figsize", [None, (10.5, 8.2)])
def test_timescale_wrapper_preserves_paper_canvas(forpaper, figsize):
    from jinwu.ogip.base import EventDataBase
    from jinwu.ogip.data import timescale

    event, result = duration_input()
    analyzer = timescale(EventDataBase(path=Path(event.path), header={}, meta=None, headers_dump=None,
                                       time=event.time, timezero=event.timezero))
    options = {} if figsize is None else {"figsize": figsize}
    with plotstyle.paper_style(template="aastex701", columns=2, height=5):
        fig, _, returned = analyzer.plot(result, forpaper=forpaper, **options)
    np.testing.assert_allclose(fig.get_size_inches(), (7.1, 5) if figsize is None else figsize)
    assert returned is result


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_transient_theme_preserves_scientific_symbols(theme, tmp_path, monkeypatch):
    from jinwu.plotting.transient import plot_transient_evolution

    plotstyle.apply_style(theme)
    rows = [dict(instrument=name, t_start=1. + i * 4, t_center=2. + i * 4,
                 t_stop=3. + i * 4, flux_band_keV=[.5, 4.], flux_kind="absorbed",
                 flux=dict(value=1e-10, status=status),
                 gamma=dict(value=2., status="fixed"),
                 additional_nh_1e22=dict(value=.2, status="boundary_limited"),
                 extra_nh_interpretation="at_provided_redshift")
            for i, (name, status) in enumerate([("A", "conditional_flux"), ("B", "upper_limit")])]
    closed = []
    close = plt.close
    def capture(fig):
        if hasattr(fig, "axes"):
            closed.append(fig)
        close(fig)
    monkeypatch.setattr(plt, "close", capture)
    path = plot_transient_evolution(rows, tmp_path / theme)
    assert path.is_file()
    fig = closed[-1]
    for i, name in enumerate(["A", "B"]):
        line = fig.axes[0].containers[i].lines[0]
        assert line.get_color() == plotstyle.series_style(i)["color"]
        assert line.get_marker() == ("x" if i == 0 else "o")
        assert fig.axes[1].containers[i].lines[0].get_marker() == "+"
        nh = fig.axes[2].containers[i].lines[0]
        assert nh.get_marker() == "D"
        assert nh.get_markerfacecolor() == "none"
        if theme == "mono":
            assert all(name in [text.get_text() for text in ax.texts] for ax in fig.axes)
    assert not any(line.get_visible() for line in fig.axes[0].get_xgridlines())


class SyntheticXspecPlot:
    """Fixed plot arrays at the external PyXspec boundary; no fitting."""
    command = "ldata"

    def __call__(self, command):
        self.command = command

    def setGroup(self, value):
        pass

    def x(self, group):
        return [1., 2., 3.]

    def y(self, group):
        return [-.5, 0., .5] if self.command == "delchi" else [2. * group, 4. * group, 6. * group]

    def xErr(self, group):
        return [.1, .2, .3]

    def yErr(self, group):
        return [.2, .4, .6]

    def model(self, group):
        return [2.1 * group, 4.1 * group, 6.1 * group]


def test_crowded_joint_spectrum_preserves_legend_gaps_and_markers(tmp_path, monkeypatch):
    import sys
    from PIL import Image, ImageChops
    from matplotlib.figure import Figure
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=9)))
    save = Figure.savefig
    gaps = []

    def preview_then_export(fig, *args, **kwargs):
        def measure(event):
            key = fig.legends[0].get_window_extent(event.renderer)
            label = fig.axes[-1].xaxis.label.get_window_extent(event.renderer)
            gaps.append(label.y0 - key.y1)
        cid = fig.canvas.mpl_connect("draw_event", measure)
        fig.canvas.draw()
        try:
            return save(fig, *args, **kwargs)
        finally:
            fig.canvas.mpl_disconnect(cid)

    monkeypatch.setattr(Figure, "savefig", preview_then_export)
    with plotstyle.paper_style(template="aastex702", pad_inches=.15):
        path, fig = plotfit("example", "joint", 1, "powerlaw", outputdir=tmp_path,
                            output_format="png", dpi=200)
        fig.canvas.draw()
        legend, = fig.legends
        assert len(gaps) >= 2 and min(gaps) > 0
        assert legend.get_bbox_to_anchor() is fig.bbox
        assert [text.get_text() for text in legend.texts] == [f"Spectrum {i}" for i in range(1, 10)]
        assert legend.get_window_extent().y1 < fig.axes[-1].xaxis.label.get_window_extent().y0
        for ax in fig.axes:
            assert len({item.lines[0].get_marker() for item in ax.containers}) == 9
            ticks = [t.label1.get_window_extent() for t in ax.yaxis._update_ticks()
                     if t.label1.get_visible() and t.label1.get_text()]
            assert len(ticks) >= 2
            assert not any(a.overlaps(b) for i, a in enumerate(ticks) for b in ticks[i + 1:])
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            bg = Image.new("RGB", image.size, rgb.getpixel((0, 0)))
            left, top, right, bottom = ImageChops.difference(rgb, bg).getbbox()
            # The rotated label at the left includes the font's descent.
            em = fig.axes[0].yaxis.label.get_fontsize() * 200 / 72
            assert 27 <= left <= 30 + .36 * em
            assert (top, image.width - right, image.height - bottom) == pytest.approx([30]*3, abs=3)


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("labels", [None, ["A", "B"]])
def test_joint_spectrum_keeps_group_encoding_across_panels(theme, labels, tmp_path, monkeypatch):
    import sys
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=2)))
    plotstyle.apply_style(theme)
    _, fig = plotfit("synthetic", "joint", 1, "powerlaw", outputdir=tmp_path,
                     output_format="", spectrum_labels=labels)
    for ax in fig.axes:
        for i, container in enumerate(ax.containers):
            line, caps, bars = container.lines
            style = plotstyle.series_style(i)
            assert line.get_color() == style["color"]
            assert line.get_marker() == style["marker"]
            assert line.get_markersize() == matplotlib.rcParams["lines.markersize"]
            assert caps[0].get_markersize() == 2 * matplotlib.rcParams["errorbar.capsize"]
            assert bars[0].get_linewidths()[0] == matplotlib.rcParams["lines.linewidth"]
            np.testing.assert_array_equal(line.get_xdata(), [1., 2., 3.])
            if ax is fig.axes[-1]:
                np.testing.assert_allclose(line.get_ydata(), [-.5, 0., .5])
            else:
                np.testing.assert_allclose(line.get_ydata(), np.array([2., 4., 6.]) * (i + 1))
        if ax is not fig.axes[-1]:
            models = [line for line in ax.lines if line.get_marker() == "None"]
            for i, model in enumerate(models):
                assert model.get_color() == plotstyle.series_style(i)["color"]
                assert model.get_linestyle() == plotstyle.series_style(i)["linestyle"]
                assert model.get_linewidth() == matplotlib.rcParams["lines.linewidth"]
    fig.canvas.draw()


@pytest.mark.parametrize("panels,aspect,ratios", [
    ("ldata", 1.7, (3,)), ("ldata delchi", 2.0, (3, 2)),
    ("ldata eeufspec delchi", 2.2, (3, 3, 2)),
])
@pytest.mark.parametrize("columns,scale", [(1, 1), (1, 2), (2, 1)])
def test_plotfit_auto_layout_preserves_ratios(panels, aspect, ratios, columns, scale, tmp_path, monkeypatch):
    import sys
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=2)))
    with plotstyle.paper_style(template="aastex701", columns=columns, render_scale=scale):
        _, fig = plotfit("synthetic", "joint", 1, "powerlaw", outputdir=tmp_path,
                         output_format="", plottype=panels)
        width = (3.352239, 7.1)[columns - 1]
        assert fig.get_figwidth() <= (width + 1e-5) * scale
        assert fig.get_figheight() <= 8 * scale
        assert fig.axes[0].get_title() == ""
        np.testing.assert_allclose(fig.axes[0].get_gridspec().get_height_ratios(), ratios)
        fig.canvas.draw()
        assert fig.axes[0].bbox.width / fig.axes[0].bbox.height == pytest.approx(aspect, rel=.04)
        assert all(axis.get_xscale() == "log" for axis in fig.axes)
        for upper, lower in zip(fig.axes, fig.axes[1:]):
            assert upper.get_shared_x_axes().joined(upper, lower)
            assert upper.bbox.y0 == pytest.approx(lower.bbox.y1, abs=0.5)


@pytest.mark.parametrize("scale", [1, 2])
def test_plotfit_single_column_generated_title_fits(scale, tmp_path, monkeypatch):
    import sys
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=1),
        Fit=SimpleNamespace(statMethod="W-stat", statistic=42.96, dof=41)))
    with plotstyle.paper_style(template="aastex702", render_scale=scale, show_titles=True):
        _, fig = plotfit("TestBurstB", "WXT", 1, "TBabs*cflux*powerlaw",
                         outputdir=tmp_path, output_format="")
        fig.canvas.draw()
        title = fig.axes[0].title
        box = title.get_window_extent(fig.canvas.get_renderer())
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width
        assert box.y1 <= fig.bbox.height
        assert "TBabs*cflux*powerlaw" in title.get_text()
        assert "W-stat=42.96/41" in title.get_text()
        assert title.get_fontsize() == pytest.approx(matplotlib.rcParams["font.size"])
        spectrum = fig.axes[0]
        legend = spectrum.get_legend()
        legend_box = legend.get_window_extent(fig.canvas.get_renderer())
        assert legend_box.x1 > spectrum.bbox.x0 + 0.9 * spectrum.bbox.width
        assert legend_box.y1 > spectrum.bbox.y0 + 0.9 * spectrum.bbox.height
        assert legend.get_frame_on() and legend.get_frame().get_alpha() == pytest.approx(0.3)
        energy_axis = fig.axes[-1]
        assert energy_axis.get_xscale() == "log"
        visible_labels = [tick.label1 for tick in energy_axis.xaxis._update_ticks()
                          if tick.label1.get_visible() and tick.label1.get_text()]
        assert len(visible_labels) >= 3
        tick_boxes = [label.get_window_extent(fig.canvas.get_renderer()) for label in visible_labels]
        assert not any(left.overlaps(right) for left, right in zip(tick_boxes, tick_boxes[1:]))


@pytest.mark.parametrize("options", [
    {"fmt": "r^:", "lw": 3.4},
    {"c": "purple", "marker": "D", "ls": "--", "linewidth": 3.4},
])
def test_plotfit_explicit_artists_override_defaults(options, tmp_path, monkeypatch):
    import sys
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=2)))
    _, fig = plotfit("synthetic", "joint", 1, "powerlaw", outputdir=tmp_path,
                     output_format="", figsize=(6, 4), **options)
    np.testing.assert_allclose(fig.get_size_inches(), [6, 4])
    for ax in fig.axes:
        for container in ax.containers:
            line = container.lines[0]
            assert to_rgba(line.get_color()) == to_rgba("red" if "fmt" in options else "purple")
            assert line.get_marker() == ("^" if "fmt" in options else "D")
            assert line.get_linestyle() == (":" if "fmt" in options else "--")
            assert line.get_linewidth() == 3.4


@pytest.mark.parametrize("fontsize", [None, 19])
def test_fit_annotation_uses_dark_background_and_rc_text(fontsize):
    from jinwu.plotting.plot import _place_lightcurve_fit_labels

    plotstyle.apply_style("dark")
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 10)
    ax.set_ylim(.1, 10)
    result = SimpleNamespace(model_name="broken_powerlaw", model=None,
        params=[1., 2., 3., 1.], param_names=["index1", "index2", "t_break", "norm"],
        errors_lower=None, errors_upper=None, errors=None)
    x = np.array([1., 2., 4., 8.])
    _place_lightcurve_fit_labels(ax, result, x, 1 / x, None, x,
        show_norm_in_labels=True, **({"label_fontsize": fontsize} if fontsize else {}))
    assert len(ax.texts) == 4
    for text in ax.texts:
        assert text.get_fontsize() == (fontsize or matplotlib.rcParams["font.size"])
        np.testing.assert_allclose(text.get_bbox_patch().get_facecolor()[:3],
                                   to_rgba(matplotlib.rcParams["axes.facecolor"])[:3])
    assert ax.lines[0].get_linewidth() == matplotlib.rcParams["lines.linewidth"]
    assert ax.lines[0].get_color() == plotstyle.get_style()["palette"]["reference"]
    fig.canvas.draw()


def test_multiband_lightcurve_legend_uses_rc():
    from jinwu.plotting.plot import plot_lightcurve

    lc = lc_object()
    lc.value = np.column_stack([lc.value, lc.value * 2])
    lc.error = np.column_stack([lc.error, lc.error * 2])
    matplotlib.rcParams["legend.fontsize"] = 16
    axes = plot_lightcurve(lc)
    assert all(ax.legend_.texts[0].get_fontsize() == 16 for ax in axes)


def test_duration_reference_strokes_and_band_edges_follow_rc():
    from jinwu.plotting.plot import plot_event_txx

    plotstyle.apply_style("mono")
    matplotlib.rcParams.update({"lines.linewidth": 2.9, "patch.linewidth": 2.3})
    fig, _ = plot_event_txx(*duration_input())
    for ax in fig.axes[1:]:
        for line in ax.lines:
            assert line.get_linewidth() == 2.9
    counts, rate, blocks = fig.axes
    assert counts.containers[0].patches[0].get_hatch() != counts.containers[1].patches[0].get_hatch()
    fill = next(col for col in rate.collections if isinstance(col, matplotlib.collections.PolyCollection))
    assert fill.get_linewidths()[0] == 2.9
    assert len(fill.get_edgecolors()) > 0
    for ax in [rate, blocks]:
        for patch in ax.patches:
            assert patch.get_linewidth() == 2.3
            assert patch.get_edgecolor()[-1] > 0
    t90 = next(p for p in rate.patches if p.get_label().startswith("T90 interval"))
    # Span patches are polygons before Matplotlib 3.9 and rectangles thereafter.
    bounds = t90.get_path().get_extents(t90.get_patch_transform())
    assert bounds.intervalx == pytest.approx((1.1, 1.9))
    assert blocks.patches[1].get_hatch() == "///"
    assert r"Li-Ma $> 5.0\sigma$" in blocks.patches[1].get_label()
    keys = [text.get_text() for text in fig.legends[0].texts]
    assert keys.count("T100") == 1
    assert {"Net rate", "Source rate", "T90", "Significant blocks"} <= set(keys)
    assert not any("Li-Ma" in label or ":" in label for label in keys)


def test_plotfit_reference_stroke_and_band_edge_follow_rc(tmp_path, monkeypatch):
    import sys
    from jinwu.plotting.plot import plotfit

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(
        Plot=SyntheticXspecPlot(), AllData=SimpleNamespace(nSpectra=2)))
    matplotlib.rcParams.update({"lines.linewidth": 2.9, "patch.linewidth": 2.3})
    _, fig = plotfit("synthetic", "joint", 1, "powerlaw", outputdir=tmp_path, output_format="")
    residual = fig.axes[-1]
    assert residual.lines[-1].get_linewidth() == 2.9
    band = residual.patches[0]
    assert band.get_linewidth() == 2.3
    assert band.get_edgecolor()[-1] > 0
    bounds = band.get_path().get_extents(band.get_patch_transform())
    assert bounds.intervaly == pytest.approx((-3, 3))


@pytest.mark.parametrize("status, marker, shared, review", [
    ("measurement", "o", False, False), ("upper_limit", "o", False, False),
    ("lower_limit", "o", False, False), ("fixed", "+", False, False),
    ("conditional_flux", "x", False, False), ("measurement", "D", True, False),
    ("boundary_limited", "s", False, True),
])
def test_transient_estimate_rc_preserves_status(status, marker, shared, review):
    from jinwu.plotting.transient import _draw_estimate

    matplotlib.rcParams.update({"lines.linewidth": 2.6, "lines.markersize": 8,
                                "errorbar.capsize": 4})
    fig, ax = plt.subplots()
    row = dict(t_start=1., t_center=2., t_stop=4.)
    estimate = dict(value=5., status=status, error_minus=1., error_plus=2., shared=shared)
    _draw_estimate(ax, row, estimate, color="purple", marker=marker,
                   arrow_length=0.8, review=review)
    line, caps, bars = ax.containers[0].lines
    assert line.get_markersize() == 8
    assert caps[0].get_markersize() == 8
    assert line.get_marker() == marker
    assert line.get_markerfacecolor() == ("none" if review else "purple")
    assert all(np.allclose(bar.get_linewidths(), 2.6) for bar in bars)
    if shared:
        np.testing.assert_allclose(ax.collections[0].get_segments(), [[[1, 5], [4, 5]]])
        assert ax.collections[0].get_linewidths()[0] == 2.6
    if status == "upper_limit":
        assert any(cap.get_marker() == matplotlib.markers.CARETDOWNBASE for cap in caps)
    if status == "lower_limit":
        assert any(cap.get_marker() == matplotlib.markers.CARETUPBASE for cap in caps)
    fig.canvas.draw()


def test_transient_fixed_galactic_reference_follows_rc(tmp_path, monkeypatch):
    from jinwu.plotting.transient import plot_transient_evolution

    captured = []
    monkeypatch.setattr(plotstyle, "save_figure", lambda fig, output, **kw:
                        captured.append(fig) or {"png": output})
    row = dict(instrument="synthetic", t_start=1., t_center=2., t_stop=3.,
               galactic_nh_1e22=dict(value=.3, status="fixed"))
    with plotstyle.paper_style(template="aastex701", height=6, render_scale=2):
        expected = matplotlib.rcParams["lines.linewidth"]
        plot_transient_evolution([row], tmp_path / "evolution.png")
    reference = captured[0].axes[2].lines[0]
    assert reference.get_linewidth() == expected
    np.testing.assert_array_equal(reference.get_ydata(), [.3, .3])


@pytest.mark.parametrize("kind", ["arf", "rmf", "event"])
@pytest.mark.parametrize("figsize", [None, (7, 3)])
def test_response_owned_canvas_layout_and_existing_axes(kind, figsize):
    obj = response_object(kind)
    options = {"bins": 2} if kind == "event" else {}
    with plotstyle.paper_style(template="aastex701", render_scale=2):
        ax = obj.plot(figsize=figsize, **options)
        if figsize:
            np.testing.assert_allclose(ax.figure.get_size_inches(), figsize)
        else:
            assert ax.figure.get_figwidth() == pytest.approx(2 * 3.352239)
            ax.figure.canvas.draw()
            assert ax.bbox.width / ax.bbox.height == pytest.approx(1.7, rel=.04)
        assert ax.figure.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
        # Current axes, including implicit ones, take priority over requested size.
        fig, existing = plt.subplots(figsize=(4, 2), layout="none")
        assert obj.plot(figsize=(9, 9), **options) is existing
        assert obj.plot(ax=existing, figsize=(9, 9), **options) is existing
        np.testing.assert_allclose(fig.get_size_inches(), (4, 2))
        assert fig.get_layout_engine() is None
        plt.close("all")
        empty = plt.figure(figsize=(5, 2), layout="none")
        assert obj.plot(figsize=(9, 9), **options).figure is empty
        np.testing.assert_allclose(empty.get_size_inches(), (5, 2))


@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("figsize", [None, (14, 6)])
def test_time_intervals_standard_layout_and_save(both, figsize, tmp_path, monkeypatch):
    from PIL import Image
    from jinwu.time import Time, plot_time_intervals

    intervals = [dict(name="synthetic", start=Time(100, format="ep"),
                      end=Time(200, format="ep"))]
    saved = []
    original = plotstyle.save_figure
    def capture(fig, path, **kwargs):
        saved.append(kwargs)
        return original(fig, path, **kwargs)
    monkeypatch.setattr(plotstyle, "save_figure", capture)
    path = tmp_path / "intervals.png"
    fig = plot_time_intervals(intervals, show_utc=both, figsize=figsize, save_path=path)
    expected = figsize or (8, 6.4 if both else 4.8)
    np.testing.assert_allclose(fig.get_size_inches(), expected)
    assert len(fig.axes) == 1 + both
    assert fig.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
    assert saved[0]["bbox_inches"] == "tight"
    with Image.open(path) as image:
        np.testing.assert_allclose(image.size, np.array(expected) * 300, atol=1)
    patch = fig.axes[-1].patches[0]
    assert patch.get_x() == pytest.approx(0)
    assert patch.get_width() == pytest.approx(100)


@pytest.mark.parametrize("columns", [1, 2])
def test_time_intervals_annotations_keep_final_layout_at_higher_render_scale(columns):
    from jinwu.time import Time, plot_time_intervals

    intervals = [dict(name="Fermi", start=Time(100, format="ep"),
                      end=Time(200, format="ep"))]
    annotations = []
    for scale in (1, 4):
        with plotstyle.paper_style(template="aastex701", columns=columns, render_scale=scale):
            fig = plot_time_intervals(intervals, show_utc=False)
        ax, = fig.axes
        annotations.append([text.get_text() for text in ax.get_yticklabels()])
        assert ax.get_legend() is None
        assert not ax.get_title()
        assert ax.bbox.width / ax.bbox.height == pytest.approx(1.7, rel=.04)
        assert ax.patches[0].get_width() == pytest.approx(100)
    assert annotations[0] == annotations[1]
    assert annotations[0][0].split() == ["Fermi", "100.0", "s"]


@pytest.mark.parametrize("method", ["find_optimal_clusters", "visualize_clusters",
                                     "visualize_pca_scree", "visualize_pca_biplot"])
@pytest.mark.parametrize("figsize", [None, (12, 8)])
def test_cluster_standard_layout_preserves_results(method, figsize):
    from jinwu.cluster.cluster import ClusterAnalyzer
    from threadpoolctl import threadpool_limits

    data = np.random.default_rng(42).normal(size=(20, 3))
    analyzer = ClusterAnalyzer(data)
    with threadpool_limits(limits=1):
        analyzer.fit_predict(2)
        labels = analyzer.labels.copy()
        scaled = analyzer.scaled_data.copy()
        with plotstyle.paper_style(template="aastex701", columns=2):
            result = getattr(analyzer, method)(**({"max_k": 3} if method == "find_optimal_clusters" else {}),
                                                figsize=figsize)
    fig = plt.gcf() if method == "find_optimal_clusters" else result
    if figsize:
        np.testing.assert_allclose(fig.get_size_inches(), figsize)
    else:
        assert fig.get_figwidth() == pytest.approx(7.1)
        assert fig.axes[0].bbox.width / fig.axes[0].bbox.height == pytest.approx(1.7, rel=.04)
    assert len(fig.axes) == (2 if method == "find_optimal_clusters" else 1)
    assert fig.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
    np.testing.assert_array_equal(analyzer.labels, labels)
    np.testing.assert_array_equal(analyzer.scaled_data, scaled)
    if method == "find_optimal_clusters":
        assert result in (2, 3)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), [2, 3])


@pytest.fixture
def layout_exports(monkeypatch):
    from pathlib import Path
    from matplotlib.figure import Figure

    saved = {}
    original = Figure.savefig
    def capture(fig, filename, *args, **kwargs):
        saved[Path(filename).name] = (fig, kwargs)
        return original(fig, filename, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", capture)
    return saved


@pytest.mark.parametrize("nparams", [1, 3, 5])
@pytest.mark.parametrize("canvas", ["screen", "paper", "explicit"])
def test_bxa_trace_standard_stack(tmp_path, layout_exports, nparams, canvas):
    from contextlib import nullcontext
    from PIL import Image
    from jinwu.spectral.bxa_fit import _generate_bxa_diagnostics

    samples = np.arange(6 * nparams, dtype=float).reshape(6, nparams)
    context = (plotstyle.paper_style(width=5, render_scale=2, font_family="DejaVu Sans")
               if canvas == "paper" else nullcontext())
    options = {"figsize": (6, 2 * nparams)} if canvas == "explicit" else {}
    warning = pytest.warns(UserWarning, match="legacy fallback") if nparams == 5 and not options else nullcontext()
    with context, warning:
        paths, warnings = _generate_bxa_diagnostics(
            output=tmp_path, label="fit", srcname="source", instname="test",
            group_min=None, model_name="powerlaw", redshift=0., posterior=samples,
            paramnames=[f"p{i}" for i in range(nparams)], plot_fit=False, plot_posterior=True, **options)
    assert warnings == []
    fig, save_options = layout_exports["fit_bxa_posterior.png"]
    if canvas == "paper" and nparams < 5:
        assert fig.get_figwidth() == 10
        box = fig.axes[0].bbox
        assert box.width / box.height == pytest.approx(1.7 if nparams == 1 else 2.2, rel=.04)
    else:
        expected = ((10, 20) if canvas == "paper" else
                    (6, 2 * nparams) if canvas == "explicit" or nparams == 5 else
                    (8, {1: 4.8, 3: 8}[nparams]))
        np.testing.assert_allclose(fig.get_size_inches(), expected)
    assert fig.get_constrained_layout()
    assert len(fig.axes) == nparams
    for i, ax in enumerate(fig.axes):
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), samples[:, i])
        assert bool(ax.get_xlabel()) == (i == nparams - 1)
    assert save_options["bbox_inches"] == "tight"
    with Image.open(paths[0]) as image:
        np.testing.assert_allclose(image.size, fig.get_size_inches() * 300, atol=1)


@pytest.mark.parametrize("figsize", [None, (7, 5)])
def test_upperlimit_diagnostic_single_layout(tmp_path, layout_exports, figsize):
    from jinwu.spectral.upperlimit import _write_diagnostic_plots
    from PIL import Image

    result = SimpleNamespace(likelihood_scan={"amplitude": [0, 1, 2], "delta_stat": [0, 1, 4]},
        observed_upper_bound=SimpleNamespace(construction="profile", amplitude_upper=1.6,
            level=SimpleNamespace(delta_stat=2.71, label="threshold")),
        sensitivity_diagnostics={"tested_amplitudes": [2, 0, 1], "detection_powers": [.9, .1, .5]},
        detection_sensitivity=SimpleNamespace(target_power=.9))
    paths = _write_diagnostic_plots(result, tmp_path, figsize=figsize)
    assert set(paths) == {"likelihood_png", "likelihood_svg", "sensitivity_png", "sensitivity_svg"}
    for name, values in [("likelihood", [0, 1, 4]), ("sensitivity", [.1, .5, .9])]:
        fig, options = layout_exports[f"upper_limit_{name}.png"]
        np.testing.assert_allclose(fig.get_size_inches(), figsize or (8, 4.8))
        assert fig.get_constrained_layout()
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), [0, 1, 2])
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), values)
        assert options["bbox_inches"] == "tight"
        if figsize is None:
            with Image.open(paths[f"{name}_png"]) as image:
                np.testing.assert_allclose(image.size, [2400, 1440], atol=1)


@pytest.mark.parametrize("figsize", [None, (7.2, 4.4)])
def test_ta_flux_standard_single(tmp_path, layout_exports, figsize):
    from PIL import Image
    from jinwu.ep.ta_prepared import save_ta_flux_curve

    rows = [dict(instrument=instrument, obsid="001", detector="32", segment="all",
                 t_start=10., t_stop=20., t_center=15., exposure_s=8., flux=1e-12,
                 error_minus=2e-13, error_plus=3e-13, is_upper_limit=instrument == "FXT")
            for instrument in ("WXT", "FXT")]
    outputs = save_ta_flux_curve(rows, tmp_path, title="Synthetic", formats=("png",), figsize=figsize)
    fig, options = layout_exports["flux_curve.png"]
    np.testing.assert_allclose(fig.get_size_inches(), figsize or (8, 4.8))
    assert fig.get_constrained_layout()
    assert options["bbox_inches"] == "tight"
    assert len(fig.axes[0].containers) == 2
    if figsize is None:
        with Image.open(outputs["plot_png"]) as image:
            np.testing.assert_allclose(image.size, [2400, 1440], atol=1)


@pytest.mark.parametrize("figsize", [None, (9, 3)])
def test_cosmic_counts_standard_but_rawxy_remains_special(tmp_path, layout_exports, figsize):
    from astropy.io import fits
    from PIL import Image
    from jinwu.ep.wxt.cosmic_rays import screen_cosmic_ray_frames

    event = tmp_path / "events.fits"
    columns = [fits.Column(name=name, format="D", array=values) for name, values in {
        "TIME": np.r_[np.ones(6), [2, 2]], "X": np.arange(8), "Y": np.arange(8),
        "PI": np.ones(8) * 100, "CMOSFRAM": np.r_[np.ones(6), [2, 2]],
        "RAWX": np.arange(8) + 10, "RAWY": np.arange(8) + 20,
    }.items()]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="EVENTS")]).writeto(event)
    result = screen_cosmic_ray_frames(event, event, event, tmp_path, figsize=figsize)
    fig, options = layout_exports["frame_counts.png"]
    np.testing.assert_allclose(fig.get_size_inches(), figsize or (8, 4.8))
    assert options["bbox_inches"] == "tight"
    assert fig.get_constrained_layout()
    assert result["candidate_frames"] == [1]
    assert result["frame_counts"] == [6, 2]
    rawxy, raw_options = layout_exports["frame_1_rawxy.png"]
    np.testing.assert_allclose(rawxy.get_size_inches(), (5, 5))
    assert rawxy.axes[0].get_aspect() == 1
    assert raw_options["bbox_inches"] == "tight"
    if figsize is None:
        with Image.open(result["outputs"]["frame_counts_plot"]) as image:
            np.testing.assert_allclose(image.size, [2400, 1440], atol=1)


@pytest.mark.parametrize("figsize", [None, (7, 3.8)])
def test_source_analysis_owned_single_canvases(tmp_path, layout_exports, figsize):
    from astropy.table import Table
    import astropy.units as u
    from PIL import Image
    from jinwu.workflows.source_analysis import SourceAnalysisInput, SourceAnalysisPipeline, LightcurveProduct

    table = Table({"time_start": [1., 3.] * u.s, "time_stop": [3., 5.] * u.s,
                   "value": [4., 2.] * u.ct/u.s, "error": [.4, .2] * u.ct/u.s})
    table.write(tmp_path / "lc.ecsv", format="ascii.ecsv")
    reference = "2026-01-01T00:00:00"
    pipeline = SourceAnalysisPipeline(SourceAnalysisInput(
        target_id="synthetic", root=tmp_path, output_root=tmp_path, reference_utc=reference,
        lightcurves=(LightcurveProduct("lc.ecsv", "WXT", "0.5-4 keV", reference),)))
    epochs = [dict(epoch="one", members=[dict(key="a", instrument="WXT", module=None, detector=None,
                    start_utc="2026-01-01T00:00:01", stop_utc="2026-01-01T00:00:05")],
        fit=dict(per_group=[dict(member_spectra=["a"], flux_unabs=dict(erg_cm2_s=1e-12,
            energy_range_keV=[.5, 4.], frame="observer", definition="unabsorbed",
            error_lo=2e-13, error_hi=3e-13, error_status="ok"))], energy_ranges={"a": [.5, 4.]},
            noticed_energy_ranges={"a": [.5, 4.]}, xspec_settings={"error_delta_stat": 1.},
            cflux_extrapolated_spectra=[]))]
    result = pipeline._lightcurves(tmp_path, epochs, figsize=figsize)
    for name in ("lightcurve_000.png", "flux_lightcurve.png"):
        fig, options = layout_exports[name]
        np.testing.assert_allclose(fig.get_size_inches(), figsize or (8, 4.8))
        assert fig.get_constrained_layout()
        assert len(fig.axes) == 1
        assert options["bbox_inches"] == "tight"
        if figsize is None:
            with Image.open(tmp_path / name) as image:
                np.testing.assert_allclose(image.size, [2400, 1440], atol=1)
    np.testing.assert_array_equal(layout_exports["lightcurve_000.png"][0].axes[0].lines[0].get_ydata(), [4., 2.])
    assert result.data["flux_rows"][0]["flux"] == 1e-12


@pytest.mark.parametrize("figsize", [None, (8, 4)])
@pytest.mark.parametrize("paper", [False, True])
def test_gbm_owned_single_layout_is_local(tmp_path, layout_exports, figsize, paper):
    from contextlib import nullcontext
    from pathlib import Path
    from PIL import Image
    pytest.importorskip("jinwu.fermi")
    from gdt.core.data_primitives import Ebounds, EventList, Gti
    from gdt.missions.fermi.gbm.headers import TteHeaders
    from gdt.missions.fermi.gbm.tte import GbmTte
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from jinwu.instruments.config import GBMContinuous
    from jinwu.workflows.pipeline import StageResult
    from jinwu.fermi.gbm.pipeline import GBMPipeline, GBMPipelineInput

    job = GBMPipelineInput(target_id="synthetic", root=tmp_path, output_root=tmp_path / "out",
        source_name="Synthetic", ra_deg=10, dec_deg=20,
        start_utc="2024-07-16T12:00:00", stop_utc="2024-07-16T12:00:30")
    start, stop = job.interval.start_met, job.interval.stop_met
    events = EventList(times=np.array([start + .001, stop - .001]), channels=np.array([0, 0]),
                      ebounds=Ebounds.from_bounds(np.arange(1, 129), np.arange(2, 130)))
    # GDT 2.1 requires a TZERO offset when writing even absolute MET.
    tte = GbmTte.from_data(events, gti=Gti.from_list([(start, stop)]), headers=TteHeaders(), trigger_time=0.)
    tte.write(tmp_path, filename="tte.fit", overwrite=True)
    pipe = GBMPipeline(job, config=GBMContinuous(nai_band_keV=(1., 2.), lc_bin_s=4.))
    context = {"windows": StageResult(data={"segment_met": [start, stop]}),
        "detectors": StageResult(data={"all_detectors": ["n0"], "nai": ["n0"]}),
        "download": StageResult(data={"tte": {"n0": [str(tmp_path / "tte.fit")]}})}
    with plotstyle.style_context("dark"), (plotstyle.paper_style(width=5, render_scale=2,
            font_family="DejaVu Sans") if paper else nullcontext()):
        before, backend, figures = matplotlib.rcParams.copy(), matplotlib.get_backend(), plt.get_fignums()
        expected = plotstyle.resolve_layout(figsize=figsize)["figure_kwargs"]["figsize"]
        result = pipe._stage_lightcurve(context, figsize=figsize)
        assert matplotlib.rcParams == before
        assert matplotlib.get_backend() == backend
        assert plt.get_fignums() == figures
    assert result.data["warnings"] == ()
    fig, options = layout_exports["gbm_n0_lightcurve.png"]
    if paper and not figsize:
        assert fig.get_figwidth() == expected[0]
        assert fig.axes[0].bbox.width / fig.axes[0].bbox.height == pytest.approx(1.7, rel=.04)
    else:
        np.testing.assert_allclose(fig.get_size_inches(), expected)
    assert fig.get_constrained_layout()
    assert isinstance(fig.canvas, FigureCanvasAgg) and fig.canvas.manager is None
    assert options["bbox_inches"] == "tight"
    directory = Path(result.outputs["lightcurve_dir"])
    with np.load(directory / "gbm_n0_lightcurve.npz") as data:
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), data["rate"])
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), data["time"] - start)
    if paper or figsize is None:
        with Image.open(directory / "gbm_n0_lightcurve.png") as image:
            np.testing.assert_allclose(image.size, fig.get_size_inches() * 300, atol=1)
