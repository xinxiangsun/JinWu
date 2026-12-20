"""Instrument-owned artists respect shared styles without changing scientific data."""
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
import numpy as np
import pytest

from jinwu.plotting import plotstyle


@pytest.fixture
def saved_figures(monkeypatch):
    """Retain real rendered figures for artist-level assertions."""
    saved = {}
    save = Figure.savefig

    def capture(self, filename, *args, **kwargs):
        saved[Path(filename).name] = (self, kwargs)
        return save(self, filename, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    return saved


def _assert_text_inside_canvas(fig):
    FigureCanvasAgg(fig).draw()
    renderer = fig.canvas.get_renderer()
    texts = [text for ax in fig.axes for text in (ax.xaxis.label, ax.yaxis.label, ax.title)]
    texts += [text for ax in fig.axes if ax.get_legend() for text in ax.get_legend().get_texts()]
    for text in texts:
        if not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        assert box.x0 >= -1 and box.y0 >= -1, text.get_text()
        assert box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1, text.get_text()


def _assert_crop_margins(image, options, fig):
    """Verify visible content, including axis-label ends outside a short canvas."""
    from PIL import Image, ImageChops

    rgb = image.convert("RGB")
    background = Image.new("RGB", image.size, rgb.getpixel((0, 0)))
    left, top, right, bottom = ImageChops.difference(rgb, background).getbbox()
    margins = np.array([left, top, image.width - right, image.height - bottom])
    pad = options["pad_inches"] * options["dpi"]
    # Strokes can extend past spines. Matplotlib 3.11 includes the font's
    # full descent even for labels whose glyphs do not extend below baseline.
    em = fig.axes[-1].xaxis.label.get_fontsize() * options["dpi"] / 72
    assert np.all(margins > pad * .55) and np.all(margins < pad + .36 * em), margins


def _assert_xy_tick_labels_separate(ax):
    renderer = ax.figure.canvas.get_renderer()
    def tick_boxes(axis):
        return [tick.label1.get_window_extent(renderer) for tick in axis._update_ticks()
                if tick.label1.get_visible() and tick.label1.get_text()]
    assert not any(x.overlaps(y) for x in tick_boxes(ax.xaxis) for y in tick_boxes(ax.yaxis))


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
def test_ta_preserves_instrument_markers_and_errors_at_paper_size(tmp_path, saved_figures, theme):
    from jinwu.ep.ta_prepared import save_ta_flux_curve

    rows = [dict(instrument=instrument, obsid="001", detector="32", segment="all",
                 t_start=10., t_stop=20., t_center=15., exposure_s=8., flux=1e-12,
                 error_minus=2e-13, error_plus=3e-13, is_upper_limit=instrument == "FXT")
            for instrument in ("WXT", "FXT")]
    with plotstyle.style_context(theme), plotstyle.paper_style(width=5, height=3, font_family="DejaVu Sans", font_size=10), mpl.rc_context({
        "lines.markersize": 9, "lines.linewidth": 2.5, "errorbar.capsize": 4,
    }):
        result = save_ta_flux_curve(rows, tmp_path, title="Synthetic WXT/FXT", formats=("png",))
        fig, kwargs = saved_figures["flux_curve.png"]
        np.testing.assert_allclose(fig.get_size_inches(), [5, 3])
        ax = fig.axes[0]
        assert ax.get_facecolor() == to_rgba(mpl.rcParams["axes.facecolor"])
        assert not any(line.get_visible() for line in ax.get_xgridlines())
        for i, (container, marker) in enumerate(zip(ax.containers, ("o", "s"), strict=True)):
            line, caps, bars = container.lines
            assert line.get_color() == plotstyle.series_style(i)["color"]
            assert line.get_marker() == marker
            assert line.get_markersize() == 9
            np.testing.assert_allclose(line.get_xdata(orig=False), [15])
            np.testing.assert_allclose(line.get_ydata(orig=False), [1e-12])
            np.testing.assert_allclose(bars[0].get_segments()[0], [[10, 1e-12], [20, 1e-12]])
            assert bars[0].get_linewidths()[0] == 2.5
        np.testing.assert_allclose(ax.containers[0].lines[2][1].get_segments()[0],
                                   [[15, 8e-13], [15, 1.3e-12]])
        np.testing.assert_allclose(ax.containers[1].lines[2][1].get_segments()[0],
                                   [[15, 7.5e-13], [15, 1e-12]])
        assert kwargs["dpi"] == 300
        assert ax.get_xscale() == ax.get_yscale() == "log"
        assert "plot_png" in result


@pytest.fixture
def mvt_summary(tmp_path):
    import json

    np.savez(tmp_path / "lc.npz", counts=[2., 4., 6., 8.], edges_s=np.arange(5.) / 10)
    np.savez(tmp_path / "haar.npz", tau=[.01, .02, .04], power=[2., 4., -1.], power_error=[.2, .4, .1])
    (tmp_path / "samples.json").write_text(json.dumps({"samples": [
        {"mvt_s": .02, "estimator_status": "measurement"},
        {"mvt_s": .03, "estimator_status": "measurement"},
        {"mvt_s": .04, "estimator_status": "upper_limit"},
    ]}))
    summary = dict(resolutions=[dict(
        products={"lightcurve": str(tmp_path / "lc.npz"), "haar": str(tmp_path / "haar.npz"),
                  "resamples": str(tmp_path / "samples.json")}, bin_width_s=.1,
        base={"estimator_status": "measurement"},
        resampling={"percentiles_s": [.01, .02, .04], "state_counts": {"measurement": 2}},
        validation={"snr_mvt": 10., "mvt_ms": 20.})],
        source_interval_s=[0, .4], background={"n0": {"source_average_rate_cps": 3.}},
        selected_detectors=["n0"], stability_passed=True, energy_range_keV=[10, 1000],
        interpretation="Synthetic measurement")
    return summary


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
def test_mvt_local_style_preserves_band_and_process_state(tmp_path, saved_figures, theme, mvt_summary):
    from jinwu.fermi.gbm.mvt.plots import make_mvt_plots
    from jinwu.fermi.gbm.mvt.engine import load_validation_curve

    summary = mvt_summary
    with plotstyle.style_context(theme), plotstyle.paper_style(width=8, height=6, font_family="DejaVu Sans", font_size=10), mpl.rc_context({
        "font.size": 14, "axes.titlesize": 14, "legend.fontsize": 14,
        "figure.titlesize": 14, "lines.markersize": 8, "lines.linewidth": 2,
    }):
        before = dict(mpl.rcParams)
        backend = mpl.get_backend()
        outputs = make_mvt_plots(summary, tmp_path)
        assert dict(mpl.rcParams) == before
        assert mpl.get_backend() == backend
        fig, kwargs = saved_figures["mvt_diagnostics.png"]
        np.testing.assert_allclose(fig.get_size_inches(), [8, 6])
        lc, haar, stable, curve = fig.axes
        np.testing.assert_allclose(lc.patches[0].get_data().values, [20, 40, 60, 80])
        np.testing.assert_allclose(haar.containers[0].lines[0].get_xdata(), [10, 20])
        np.testing.assert_allclose(haar.containers[0].lines[0].get_ydata(), [2, 4])
        assert haar.containers[0].lines[0].get_markersize() == 8
        assert lc.get_legend().get_texts()[0].get_fontsize() == 14
        assert fig._suptitle is None
        band = curve.collections[0]
        np.testing.assert_allclose(band.get_facecolors()[0], to_rgba(plotstyle.get_style()["palette"]["band"], .25))
        np.testing.assert_allclose(band.get_edgecolors()[0], to_rgba(plotstyle.get_style()["palette"]["band"]))
        assert band.get_linewidths()[0] == 2
        assert band.get_label() == "Paper bootstrap 95% band"
        model = load_validation_curve()
        vertices = band.get_paths()[0].vertices
        np.testing.assert_allclose(vertices[:, 0].min(), (10 ** model["snr_lower_log"]).min())
        np.testing.assert_allclose(vertices[:, 0].max(), (10 ** model["snr_upper_log"]).max())
        assert kwargs["dpi"] == 300
        assert set(outputs) == {"diagnostics_plot", "resampling_plot"}


@pytest.mark.parametrize("theme", ["talk", "dark"])
def test_mvt_standard_labels_and_log_ticks_fit(tmp_path, saved_figures, mvt_summary, theme):
    from jinwu.fermi.gbm.mvt.plots import make_mvt_plots

    mvt_summary["interpretation"] = "likely_upper_limit"
    mvt_summary["resolutions"][-1]["base"]["estimator_status"] = "upper_limit"
    mvt_summary["resolutions"][-1]["resampling"]["percentiles_s"] = [.023, .030, .042]
    mvt_summary["resolutions"][-1]["resampling"]["state_counts"]["upper_limit"] = 1
    with plotstyle.style_context(theme):
        make_mvt_plots(mvt_summary, tmp_path)
        fig = saved_figures["mvt_diagnostics.png"][0]
        fig.set_dpi(300)
        _assert_text_inside_canvas(fig)
        _assert_xy_tick_labels_separate(fig.axes[0])
        renderer = fig.canvas.get_renderer()
        for ax in (fig.axes[0], fig.axes[3]):
            legend_box = ax.get_legend().get_window_extent(renderer)
            assert not legend_box.overlaps(ax.get_window_extent(renderer))
            assert fig.bbox.contains(*legend_box.p0) and fig.bbox.contains(*legend_box.p1)
        for ax in fig.axes:
            assert not ax.yaxis.label.get_window_extent(renderer).overlaps(
                fig._suptitle.get_window_extent(renderer))
        axis = fig.axes[1].xaxis
        labels = [tick.label1 for tick in axis._update_ticks()
                  if tick.label1.get_visible() and tick.label1.get_text()]
        for i, label in enumerate(labels):
            for other in labels[i + 1:]:
                assert not label.get_window_extent(renderer).overlaps(other.get_window_extent(renderer))
        assert fig.axes[2].yaxis.label.get_fontsize() == 16
        assert sum(bool(tick.label1.get_text()) for tick in fig.axes[2].yaxis._update_ticks()) >= 2
        assert fig.axes[1].get_title().endswith("upper limit")
        assert fig.axes[3].get_legend().texts[-1].get_text() == "likely upper limit"
        assert "upper limit: 1" in saved_figures["mvt_resampling.png"][0].axes[0].get_title()


@pytest.mark.parametrize("figsize", [None, (10, 8)])
@pytest.mark.parametrize("render_scale", [None, 1, 2])
def test_mvt_crop_matches_constrained_layout(tmp_path, saved_figures, mvt_summary, figsize, render_scale):
    from contextlib import nullcontext
    from PIL import Image
    from jinwu.fermi.gbm.mvt.plots import make_mvt_plots

    paper = (nullcontext() if render_scale is None else plotstyle.paper_style(
        width=7.1, columns=2, render_scale=render_scale, font_family="DejaVu Sans"))
    with plotstyle.style_context("dark"), paper:
        before, backend = dict(mpl.rcParams), mpl.get_backend()
        outputs = make_mvt_plots(mvt_summary, tmp_path, figsize=figsize)
        assert dict(mpl.rcParams) == before
        assert mpl.get_backend() == backend
    for name in ("mvt_diagnostics.png", "mvt_resampling.png"):
        fig, options = saved_figures[name]
        if render_scale and not figsize:
            assert fig.get_figwidth() == pytest.approx(7.1 * render_scale)
            assert fig.axes[0].bbox.width / fig.axes[0].bbox.height == pytest.approx(1.7, rel=.04)
        else:
            standard = (12 if name == "mvt_diagnostics.png" else 10.5, 6.5)
            np.testing.assert_allclose(fig.get_size_inches(), figsize or standard)
        assert fig.get_constrained_layout()
        assert isinstance(fig.canvas, FigureCanvasAgg)
        assert fig.canvas.manager is None
        assert options["bbox_inches"] == "tight"
        with Image.open(tmp_path / name) as image:
            # The fractional outer axes and raster crop each round to pixels.
            np.testing.assert_allclose(image.size, fig.get_size_inches() * options["dpi"], atol=2)
            _assert_crop_margins(image, options, fig)
    assert len(saved_figures["mvt_diagnostics.png"][0].axes) == 4
    assert set(outputs) == {"diagnostics_plot", "resampling_plot"}


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
def test_search_local_style_preserves_scores_and_rates(tmp_path, saved_figures, theme):
    from types import SimpleNamespace
    from astropy.table import QTable
    import astropy.units as u
    from jinwu.fermi.gbm.subthreshold.plots import make_search_plots

    full = QTable({"tstart": [0., .25] * u.s, "duration": [.25, .5] * u.s, "loglr": [2., 5.]})
    prepared = SimpleNamespace(detectors=["n0", "b0"], edges=np.arange(5.) * .128,
                               counts=np.full((4, 2, 8), 10.), rates=np.full((4, 2, 8), 2.),
                               exposure=np.full((4, 2), .128))
    with plotstyle.style_context(theme), plotstyle.paper_style(width=7, height=4, font_family="DejaVu Sans", font_size=10), mpl.rc_context({
        "lines.linewidth": 2.5, "lines.markersize": 8, "image.cmap": "plasma",
    }):
        before = dict(mpl.rcParams)
        outputs = make_search_plots(full, full[:1], prepared, tmp_path, ranking="loglr")
        assert dict(mpl.rcParams) == before
        fig, kwargs = saved_figures["waterfall.png"]
        np.testing.assert_allclose(fig.get_size_inches(), [7, 4])
        scatter = fig.axes[0].collections[0]
        assert scatter.get_cmap().name == "plasma"
        np.testing.assert_allclose(scatter.get_array(), [2, 5])
        np.testing.assert_allclose(scatter.get_offsets(), [[.125, .25], [.5, .5]])
        assert (scatter.norm.vmin, scatter.norm.vmax) == (2, 5)
        assert fig.axes[1].get_ylabel() == "loglr (uncalibrated score)"
        assert kwargs["dpi"] == 300
        lightcurves, _ = saved_figures["lightcurves.png"]
        lightcurves.canvas.draw()
        _assert_xy_tick_labels_separate(lightcurves.axes[-1])
        for i, ax in enumerate(lightcurves.axes):
            observed, model = ax.lines
            assert observed.get_linewidth() == model.get_linewidth() == 2.5
            assert observed.get_linestyle() != model.get_linestyle()
            np.testing.assert_allclose(observed.get_xdata(), [.128, .384])
            np.testing.assert_allclose(observed.get_ydata(), [468.75, 468.75] if i == 0 else [625, 625])
            np.testing.assert_allclose(model.get_ydata(), [12, 12] if i == 0 else [16, 16])
            assert ax.patches[0].get_x() == 0
            assert ax.patches[0].get_width() == .25
            assert ax.patches[0].get_edgecolor()[-1] > 0
        assert set(outputs) == {"waterfall", "lightcurves"}


@pytest.mark.parametrize("nrows", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("figsize", [None, (11, 4)])
@pytest.mark.parametrize("render_scale", [None, 2])
def test_search_stack_layout_preserves_all_detectors(tmp_path, saved_figures, nrows, figsize, render_scale):
    from contextlib import nullcontext
    from PIL import Image
    from types import SimpleNamespace
    from astropy.table import QTable
    from jinwu.fermi.gbm.subthreshold.plots import make_search_plots

    prepared = SimpleNamespace(detectors=[f"n{i}" for i in range(nrows)], edges=np.arange(5.) * .128,
                               counts=np.full((4, nrows, 8), 10.), rates=np.full((4, nrows, 8), 2.),
                               exposure=np.full((4, nrows), .128))
    warning = pytest.warns(UserWarning, match="(?i)(standard|fallback)") if nrows == 5 and figsize is None else nullcontext()
    paper = (nullcontext() if render_scale is None else plotstyle.paper_style(
        width=5, render_scale=render_scale, font_family="DejaVu Sans"))
    with plotstyle.style_context("mono"), paper, warning:
        before, backend = dict(mpl.rcParams), mpl.get_backend()
        outputs = make_search_plots(QTable(), [], prepared, tmp_path, ranking="loglr", figsize=figsize)
        assert dict(mpl.rcParams) == before
        assert mpl.get_backend() == backend
    fig, options = saved_figures["lightcurves.png"]
    standard = ((11, 6) if nrows == 5 else (8, {1: 4.8, 2: 6.4, 3: 8, 4: 9.6}[nrows]))
    if render_scale and not figsize and nrows <= 4:
        assert fig.get_figwidth() == 5 * render_scale
        box = fig.axes[0].bbox
        assert box.width / box.height == pytest.approx({1: 1.7, 2: 2}.get(nrows, 2.2), rel=.04)
    else:
        np.testing.assert_allclose(fig.get_size_inches(), figsize or ((10, 12) if render_scale else standard))
    assert len(fig.axes) == nrows
    assert fig.get_constrained_layout()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    assert fig.canvas.manager is None
    for i, axis in enumerate(fig.axes):
        assert axis.get_ylabel() == prepared.detectors[i]
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [468.75, 468.75])
        assert bool(axis.get_xlabel()) == (i == nrows - 1)
    assert options["bbox_inches"] == "tight"
    with Image.open(outputs["lightcurves"]) as image:
        # A short explicit stack can overhang vertically by up to one point.
        width, height = fig.get_size_inches() * options["dpi"]
        assert image.width == pytest.approx(width, abs=1)
        assert height - 1 <= image.height <= height + options["dpi"] / 72
    assert set(outputs) == {"waterfall", "lightcurves"}


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_cosmic_ray_screen_keeps_counts_and_threshold(tmp_path, saved_figures, theme, render_scale):
    from astropy.io import fits
    from jinwu.ep.wxt.cosmic_rays import screen_cosmic_ray_frames

    event = tmp_path / "events.fits"
    columns = [fits.Column(name=name, format="D", array=values) for name, values in {
        "TIME": np.r_[np.ones(6), [2, 2]], "X": np.arange(8), "Y": np.arange(8),
        "PI": np.ones(8) * 100, "CMOSFRAM": np.r_[np.ones(6), [2, 2]],
        "RAWX": np.arange(8) + 10, "RAWY": np.arange(8) + 20,
    }.items()]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="EVENTS")]).writeto(event)
    with plotstyle.style_context(theme), plotstyle.paper_style(width=6, height=4, font_family="DejaVu Sans",
                                                             font_size=10, render_scale=render_scale):
        result = screen_cosmic_ray_frames(event, event, event, tmp_path, threshold=5)
        assert result["candidate_frames"] == [1]
        assert result["frame_counts"] == result["source_frame_counts"] == [6, 2]
        assert result["screening_threshold"] == 5
        assert result["screening_is_classification"] is False
        fig, kwargs = saved_figures["frame_counts.png"]
        np.testing.assert_allclose(fig.get_size_inches(), np.array([6, 4]) * render_scale)
        all_events, source, threshold = fig.axes[0].lines
        assert all_events.get_linewidth() == mpl.rcParams["lines.linewidth"]
        assert source.get_markersize() == mpl.rcParams["lines.markersize"]
        assert source.get_marker() == plotstyle.series_style(1)["marker"]
        assert source.get_color() == plotstyle.series_style(1)["color"]
        np.testing.assert_array_equal(all_events.get_xdata(), [0, 1])
        np.testing.assert_array_equal(all_events.get_ydata(), [6, 2])
        np.testing.assert_array_equal(source.get_ydata(), [6, 2])
        np.testing.assert_array_equal(threshold.get_ydata(), [5, 5])
        assert threshold.get_linestyle() == "--"
        rawxy, _ = saved_figures["frame_1_rawxy.png"]
        points = rawxy.axes[0].collections[0]
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack((np.arange(6) + 10, np.arange(6) + 20)))
        assert points.get_sizes()[0] == mpl.rcParams["lines.markersize"] ** 2
        assert kwargs["dpi"] == 300


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_daily_curves_follow_style_without_recalibrating(tmp_path, saved_figures, theme):
    from jinwu.ep.daily_products import _render_curves, DEFAULT_REFERENCE_MODEL

    # start, stop, exposure, on, off, SNR, corrected net counts, rate, error
    rows = np.array([[0, 5, 4, 20, 2, 4, 16, 4, 1], [5, 10, 4, 8, 2, 2, 4, 1, 1.5]], dtype=float)
    native = {"edges": np.array([0, 5, 10])}
    summary = {"target": "Synthetic", "t0_utc": "2026-01-01T00:00:00", "galactic_nh_1e22_cm2": .03,
               "calibration": {"flux_per_arf_corrected_count_erg_cm2": 1e-12,
                               "mean_flux_erg_cm2_s": 2.5e-12, "reference_model": DEFAULT_REFERENCE_MODEL},
               "t100": {"photon_index": {"value": 2., "error_lo": .2, "error_hi": .3, "error_status": "ok"}}}
    style = {"trigger_offset_s": 2., "flux_bin_seconds": 5.}
    with plotstyle.style_context(theme), plotstyle.paper_style(width=8, height=6, font_family="DejaVu Sans", font_size=12):
        _render_curves(native, summary, tmp_path, rows, rows, style)
        count, _ = saved_figures["count_rate.png"]
        flux, _ = saved_figures["flux_curve.png"]
        for fig in (count, flux):
            np.testing.assert_allclose(fig.get_size_inches(), [8, 6])
            assert fig.axes[0].get_facecolor() == to_rgba(mpl.rcParams["axes.facecolor"])
            trigger = next(line for line in fig.axes[0].lines if line.get_label() == "Trigger")
            assert trigger.get_linewidth() == mpl.rcParams["lines.linewidth"]
            assert trigger.get_color() == plotstyle.get_style()["palette"]["reference"]
            np.testing.assert_array_equal(trigger.get_xdata(), [2, 2])
        ax, gamma, nh = flux.axes
        line, _, bars = ax.containers[0].lines
        assert line.get_markersize() == mpl.rcParams["lines.markersize"]
        assert bars[0].get_linewidths()[0] == mpl.rcParams["lines.linewidth"]
        np.testing.assert_allclose(line.get_ydata(orig=False), [4e-12, 1e-12], atol=0)
        np.testing.assert_allclose(bars[1].get_segments()[1], [[7.5, -.5e-12], [7.5, 2.5e-12]], atol=0)
        assert ax.get_yscale() == "symlog"
        band = gamma.collections[1]
        np.testing.assert_allclose(band.get_paths()[0].vertices[:, 1].min(), 1.8)
        np.testing.assert_allclose(band.get_paths()[0].vertices[:, 1].max(), 2.3)
        assert band.get_edgecolors().size
        assert band.get_linewidths()[0] == mpl.rcParams["lines.linewidth"]
        np.testing.assert_allclose(np.loadtxt(tmp_path / "flux_curve.csv", delimiter=",", skiprows=1)[:, -2:],
                                   [[4e-12, 1e-12], [1e-12, 1.5e-12]], atol=0)


@pytest.mark.parametrize("theme, expected", [("mono", [(8, 4.8), (8, 8)]),
                                            ("dark", [(10.5, 6.5), (10, 6.5)])])
@pytest.mark.parametrize("canvas", ["screen", "paper", "explicit"])
def test_daily_curves_resolve_single_and_evolution_layouts(tmp_path, saved_figures, theme, expected, canvas):
    from contextlib import nullcontext
    from PIL import Image
    from jinwu.ep.daily_products import _render_curves, DEFAULT_REFERENCE_MODEL

    rows = np.array([[0, 5, 4, 20, 2, 4, 16, 4, 1], [5, 10, 4, 8, 2, 2, 4, 1, 1.5]], dtype=float)
    summary = {"target": "Synthetic", "t0_utc": "2026-01-01T00:00:00", "galactic_nh_1e22_cm2": .03,
               "calibration": {"flux_per_arf_corrected_count_erg_cm2": 1e-12,
                               "mean_flux_erg_cm2_s": 2.5e-12, "reference_model": DEFAULT_REFERENCE_MODEL},
               "t100": {"photon_index": {"value": 2., "error_status": "unavailable"}}}
    paper = (nullcontext() if canvas == "screen" else
             plotstyle.paper_style(width=5, render_scale=2, font_family="DejaVu Sans"))
    options = {"figsize": (8, 3.5)} if canvas == "explicit" else {}
    if canvas == "explicit":
        expected = [(8, 3.5)] * 2
    with plotstyle.style_context(theme), paper:
        result = _render_curves({"edges": np.array([0, 5, 10])}, summary, tmp_path, rows, rows,
                                {"trigger_offset_s": None, "flux_bin_seconds": 5.}, **options)
    for name, size in zip(("count_rate.png", "flux_curve.png"), expected, strict=True):
        fig, options = saved_figures[name]
        if canvas == "paper":
            assert fig.get_figwidth() == 10
            box = fig.axes[0].bbox
            assert box.width / box.height == pytest.approx(1.7 if name == "count_rate.png" else 2, rel=.04)
        else:
            np.testing.assert_allclose(fig.get_size_inches(), size)
        assert fig.get_constrained_layout()
        assert bool(fig.axes[0].get_title()) == (canvas == "screen")
        assert options["bbox_inches"] == "tight"
        with Image.open(tmp_path / name) as image:
            _assert_crop_margins(image, options, fig)
            assert image.width == pytest.approx(fig.get_figwidth() * options["dpi"], abs=1)
            if canvas == "explicit":
                # The long rotated labels overhang the requested 3.5 inch canvas.
                assert image.height > fig.get_figheight() * options["dpi"]
            else:
                assert image.height == pytest.approx(fig.get_figheight() * options["dpi"], abs=1)
    flux, _ = saved_figures["flux_curve.png"]
    assert flux.axes[0].get_subplotspec().get_gridspec().get_height_ratios() == [3, 1, 1]
    assert len(flux.axes) == 3
    assert result["count_bins"] == result["flux_bins"] == 2


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_gw_preserves_probability_ra_left_and_pdf_keys(tmp_path, saved_figures, theme, render_scale):
    from matplotlib.legend import Legend
    from matplotlib.markers import MarkerStyle
    from matplotlib.text import Annotation
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u
    from mocpy import MOC
    from jinwu.gw.models import SkyMap, SkyFootprint, CoverageResult, Localization
    from jinwu.gw.plot import plot_allsky, plot_gbm_diagnostic

    probability = np.arange(12, dtype=float) / 66
    area = np.full(12, np.pi / 3)
    sky = SkyMap(np.arange(4, 16), np.zeros(12, dtype=int), np.arange(12),
                 probability / area, area, probability, Table())
    region = SkyFootprint("Region", MOC.from_cone(lon=30*u.deg, lat=10*u.deg, radius=10*u.deg, max_depth=3))
    coverages = [CoverageResult(name, "observed", .5, footprint=region) for name in ("GBM", "EP")]
    centers = {name: [(30 + 25 * i) % 360, -30 + 5 * i]
               for i, name in enumerate([*(f"n{i:x}" for i in range(12)), "b0", "b1"])}
    diagnostic = CoverageResult("GBM", "observed", .5, footprint=region, geometry_footprint=region,
                                state_footprint=region, metadata={"detector_centers": centers,
                                "geometry_state": {"saa": False, "good": True}})
    localizations = [Localization("Candidate", SkyCoord(30*u.deg, 10*u.deg), radius=3*u.deg)]
    with plotstyle.style_context(theme), plotstyle.paper_style(width=8, height=5, font_family="DejaVu Sans",
                                                             font_size=12, render_scale=render_scale):
        result = plot_allsky(sky, output=tmp_path / "allsky", event_label="Synthetic sky", coverages=coverages,
                             localizations=localizations)
        diag_result = plot_gbm_diagnostic(sky, diagnostic, output=tmp_path / "diagnostic", dpi=91)
        fig, kwargs = saved_figures["allsky.png"]
        np.testing.assert_allclose(fig.get_size_inches(), np.array([8, 5]) * render_scale)
        assert kwargs["dpi"] == 300
        ax = fig.axes[0]
        points = ax.collections[0]
        assert points.get_cmap().name == plotstyle.get_style()["cmap"]
        floor = np.percentile((probability / area)[1:], .5)
        expected = np.ma.masked_where(probability <= 0, np.log10(np.maximum(probability / area, floor)))
        np.testing.assert_allclose(points.get_array().compressed(), expected.compressed())
        assert points.norm.vmin == expected.min()
        assert points.norm.vmax == expected.max()
        np.testing.assert_allclose(points.get_offsets()[:, 0].compressed(),
                                   -sky.skycoord.ra.wrap_at(180*u.deg).radian[1:])
        covered = [line for line in ax.lines if line.get_label().startswith(("GBM (", "EP ("))]
        assert len(covered) == 2
        assert covered[0].get_linestyle() != covered[1].get_linestyle()
        assert all(line.get_linewidth() == mpl.rcParams["lines.linewidth"] for line in covered)
        # pyplot.close detaches the original renderer on Matplotlib 3.11.
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        map_legend = fig.legends[0]
        box = map_legend.get_window_extent(renderer)
        assert fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1)
        assert not any(box.overlaps(panel.get_tightbbox(renderer)) for panel in fig.axes)
        assert all(r"$^\circ$" in text.get_text() for text in ax.get_xticklabels())
        diagnostic_fig, diagnostic_kwargs = saved_figures["diagnostic.png"]
        diagnostic_ax = diagnostic_fig.axes[0]
        assert diagnostic_ax.collections[0].get_cmap().name == "Greys"
        np.testing.assert_allclose(diagnostic_ax.collections[0].get_array(), probability)
        labels = {text.get_text(): text for text in diagnostic_ax.texts if isinstance(text, Annotation)}
        assert set(labels) == set(centers), "each of the 12 NaI and 2 BGO directions needs a direct name"
        detector_points = {point.get_label(): point for point in diagnostic_ax.collections[1:]}
        legends = diagnostic_fig.findobj(Legend)
        assert len(legends) == 1
        legend_names = {text.get_text() for text in legends[0].get_texts()}
        assert not set(centers) & legend_names
        assert {"NaI", "BGO"} <= legend_names
        FigureCanvasAgg(diagnostic_fig).draw()
        for name, (ra, dec) in centers.items():
            expected_xy = [-np.deg2rad((ra + 180) % 360 - 180), np.deg2rad(dec)]
            point, label = detector_points[name], labels[name]
            np.testing.assert_allclose(point.get_offsets(), [expected_xy], atol=1e-14)
            marker = MarkerStyle("^" if name.startswith("n") else "s")
            expected_path = marker.get_path().transformed(marker.get_transform())
            np.testing.assert_array_equal(point.get_paths()[0].vertices, expected_path.vertices)
            np.testing.assert_array_equal(point.get_paths()[0].codes, expected_path.codes)
            np.testing.assert_allclose(point.get_sizes(), [1.25 * mpl.rcParams["lines.markersize"] ** 2])
            assert label.xycoords == "data"
            np.testing.assert_allclose(label.xy, expected_xy, atol=1e-14)
            assert label.anncoords == "offset points"
            offset = .6 * mpl.rcParams["font.size"] * np.array([1, 1 if dec >= 0 else -1])
            assert label.get_verticalalignment() == ("bottom" if dec >= 0 else "top")
            np.testing.assert_allclose(label.get_position(), offset)
            np.testing.assert_allclose(label.get_transform().transform(label.get_position())
                                       - diagnostic_ax.transData.transform(expected_xy),
                                       offset * diagnostic_fig.dpi / 72)
            assert label.get_fontsize() == 12 * render_scale
            assert to_rgba(label.get_color()) == to_rgba(plotstyle.get_style()["palette"]["text"])
        state_text = next(text for text in diagnostic_ax.texts if text.get_text().startswith("SAA="))
        box = state_text.get_bbox_patch()
        np.testing.assert_allclose(box.get_facecolor()[:3], to_rgba(mpl.rcParams["axes.facecolor"])[:3])
        assert state_text.get_fontsize() == mpl.rcParams["font.size"]
        assert diagnostic_kwargs["dpi"] == 91
        assert set(result) == {"allsky_png", "allsky_pdf"}
        assert set(diag_result) == {"gbm_png", "gbm_pdf"}
        assert all(Path(path).is_file() for path in [*result.values(), *diag_result.values()])


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
@pytest.mark.parametrize("paper_canvas", ["screen", "fixed", "automatic"])
def test_gbm_rendered_legend_has_own_space(tmp_path, saved_figures, theme, paper_canvas):
    from contextlib import nullcontext
    from matplotlib.legend import Legend
    from matplotlib.text import Annotation
    from astropy.table import Table
    import astropy.units as u
    from mocpy import MOC
    from jinwu.gw.models import SkyMap, SkyFootprint, CoverageResult
    from jinwu.gw.plot import plot_gbm_diagnostic

    probability = np.arange(12, dtype=float) / 66
    area = np.full(12, np.pi / 3)
    sky = SkyMap(np.arange(4, 16), np.zeros(12, dtype=int), np.arange(12),
                 probability / area, area, probability, Table())
    region = SkyFootprint("Region", MOC.from_cone(lon=30*u.deg, lat=10*u.deg, radius=10*u.deg, max_depth=3))
    centers = {name: [(30 + 25 * i) % 360, -30 + 5 * i]
               for i, name in enumerate([*(f"n{i:x}" for i in range(12)), "b0", "b1"])}
    coverage = CoverageResult("GBM", "observed", .5, footprint=region, geometry_footprint=region,
                              state_footprint=region, metadata={"detector_centers": centers,
                              "geometry_state": {"saa": False, "good": True}})
    canvases = {"screen": (nullcontext(), [12, 6.8]),
                "fixed": (plotstyle.paper_style(width=8, height=5, font_family="DejaVu Sans", font_size=12), [8, 5]),
                "automatic": (plotstyle.paper_style(template="aastex701", columns=2), [7.1, 4.3])}
    canvas, expected = canvases[paper_canvas]
    with plotstyle.style_context(theme), canvas:
        result = plot_gbm_diagnostic(sky, coverage, output=tmp_path / "layout", dpi=120)
        fig, _ = saved_figures["layout.png"]
        if paper_canvas == "fixed":
            np.testing.assert_allclose(fig.get_size_inches(), expected)
        else:
            assert np.all(fig.get_size_inches() >= expected)
            assert np.any(fig.get_size_inches() > expected)
        assert fig.get_constrained_layout()
        assert set(result) == {"gbm_png", "gbm_pdf"}
        assert all(Path(path).is_file() for path in result.values())
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        legends = fig.findobj(Legend)
        assert len(legends) == 1
        legend = legends[0]
        assert {text.get_text() for text in legend.texts} == {
            "NaI", "BGO", "Earth-visible geometry", "POSHIST state", "GBM (observed)"}
        assert all(text.get_fontsize() == mpl.rcParams["legend.fontsize"] for text in legend.texts)
        legend_bbox = legend.get_window_extent(renderer)
        assert not legend_bbox.overlaps(ax.get_window_extent(renderer))
        assert not legend_bbox.overlaps(ax.get_tightbbox(renderer))
        assert fig.bbox.contains(*legend_bbox.p0)
        assert fig.bbox.contains(*legend_bbox.p1)
        tick_boxes = [text.get_window_extent(renderer) for text in ax.get_xticklabels()]
        assert not any(left.overlaps(right) for left, right in zip(tick_boxes, tick_boxes[1:]))
        assert bool(ax.get_title()) == (paper_canvas == "screen")
        texts = [*ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
        if ax.get_title():
            texts.append(ax.title)
        assert len([text for text in texts if isinstance(text, Annotation)]) == 14
        for text in texts:
            box = text.get_window_extent(renderer)
            assert not legend_bbox.overlaps(box), text.get_text()
            if isinstance(text, Annotation):
                assert not any(box.overlaps(tick) for tick in tick_boxes), text.get_text()
            assert fig.bbox.contains(*box.p0), text.get_text()
            assert fig.bbox.contains(*box.p1), text.get_text()


@pytest.mark.real_data
@pytest.mark.heasoft
@pytest.mark.parametrize("theme", ["dark", "mono"])
@pytest.mark.parametrize("canvas", ["fixed", "automatic", "explicit"])
def test_daily_spectrum_replay_uses_theme_without_refitting(tmp_path, saved_figures, theme, canvas):
    import json
    import os
    from PIL import Image
    from jinwu.ep.daily_products import _plot_fit

    location = os.environ.get("JINWU_WXT_REPLAY_RESULT")
    if not location:
        pytest.skip("Set JINWU_WXT_REPLAY_RESULT to a WXT fit JSON with a restorable XCM")
    pytest.importorskip("xspec")
    source = Path(location).expanduser().resolve()
    result = json.loads(source.read_text())
    result["fit_products"]["xcm"] = str(source.parent / result["fit_products"]["xcm"])
    before = json.dumps(result, sort_keys=True)
    options = {"figsize": (7.3, 6.4)} if canvas == "explicit" else {}
    with plotstyle.style_context(theme), plotstyle.paper_style(
        width=8, height=7 if canvas == "fixed" else None, columns=2,
        font_family="DejaVu Sans", font_size=12,
    ):
        _plot_fit(result, tmp_path / "spectrum.png", "WXT replay", 1, **options)
        fig, save_options = saved_figures["spectrum.png"]
        if canvas == "automatic":
            assert fig.get_figwidth() == 8
            assert fig.axes[0].bbox.width / fig.axes[0].bbox.height == pytest.approx(2.2, rel=.04)
        else:
            np.testing.assert_allclose(fig.get_size_inches(), [8, 7] if canvas == "fixed" else [7.3, 6.4])
        assert save_options["bbox_inches"] == "tight"
        with Image.open(tmp_path / "spectrum.png") as image:
            assert image.width == pytest.approx(fig.get_figwidth() * 300, abs=1)
            _assert_crop_margins(image, save_options, fig)
        fig.set_dpi(300)
        _assert_text_inside_canvas(fig)
        renderer = fig.canvas.get_renderer()
        labels = [axis.yaxis.label.get_window_extent(renderer) for axis in fig.axes]
        assert not any(top.overlaps(bottom) for top, bottom in zip(labels, labels[1:]))
        assert all(not axis.get_xticklabels(which="both") for axis in fig.axes[:-1])
        assert not any(tick.get_text() for tick in fig.axes[-1].get_xticklabels(minor=True))
        for index, axis in enumerate(fig.axes[:2]):
            model, = (line for line in axis.lines if line.get_linestyle() == "-")
            if index == 0:
                assert model.get_label() == "Model"
            assert model.get_color() == plotstyle.get_style()["palette"]["model"]
            assert model.get_linewidth() == mpl.rcParams["lines.linewidth"]
            assert np.all(model.get_ydata() > 0)
            assert axis.get_yscale() == axis.get_xscale() == "log"
        assert json.dumps(result, sort_keys=True) == before


def test_fxt_pipeline_does_not_override_flux_curve_appearance(tmp_path, saved_figures, monkeypatch):
    from types import SimpleNamespace
    from astropy.io import fits
    from jinwu.spectral.spectrum_prep import PreparedSpectrum
    from jinwu.ep.fxt import FXTInput, FXTPipeline
    from jinwu.ep.fxt import pipeline

    path = tmp_path / "fxt.pha"
    hdu = fits.BinTableHDU.from_columns([fits.Column(name="CHANNEL", format="J", array=[0]),
                                        fits.Column(name="COUNTS", format="J", array=[10])])
    hdu.header.update(TSTART=100., TSTOP=200., MJDREFI=58849, MJDREFF=.00080074074074074,
                      TIMESYS="TT", TIMEUNIT="s")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    spectrum = PreparedSpectrum("FXT", "001", "FXTA", None, None, path, path, path, path, path, 1, (.5, 10))
    count = dict(instrument="FXT", obsid="001", module="FXTA", n_on=10, n_off=5, alpha=.1, alpha_rate=.1,
                 exposure_s=90., background_exposure_s=90., net_rate=9.5/90, net_rate_error=.02, significance=3.)
    monkeypatch.setattr(pipeline, "_count_observation", lambda *args: (SimpleNamespace(name="FXTA"), count.copy()))
    fit = {"model": "powerlaw", "flux_unabs": {"erg_cm2_s": 2e-12, "error_lo": 2e-13, "error_hi": 3e-13}}
    monkeypatch.setattr(pipeline, "fit_xray_models", lambda *args, **kwargs: SimpleNamespace(
        adopted_fit=fit, adopted_key="powerlaw_nh0", warnings=(), to_dict=lambda: {"adopted_key": "powerlaw_nh0"}))
    runner = FXTPipeline(FXTInput(target_id="Synthetic", root=tmp_path / "inputs", output_root=tmp_path / "out",
                                 ra_deg=10, dec_deg=20, spectra=(spectrum,)),
                         galactic_nh_1e22=.02, curve_plot_formats=("png",))
    with plotstyle.style_context("dark"), plotstyle.paper_style(width=6, height=4, font_family="DejaVu Sans", font_size=12):
        result = runner.run()
        assert result.status == "completed"
        assert result.flux_rows[0]["flux"] == 2e-12
        fig, kwargs = saved_figures["flux_curve.png"]
        np.testing.assert_allclose(fig.get_size_inches(), [6, 4])
        assert kwargs["dpi"] == 300
        assert fig.axes[0].get_facecolor() == to_rgba(mpl.rcParams["axes.facecolor"])
        epoch, _ = saved_figures["FXTA_epoch_count_curve.png"]
        np.testing.assert_allclose(epoch.get_size_inches(), [6, 4])
        assert epoch.axes[0].containers[0].lines[0].get_markersize() == mpl.rcParams["lines.markersize"]
        # Existing shared entry still honors explicitly supplied export settings.
        curve = pipeline.NetLightcurve(np.array([150.]), np.array([100.]), np.array([.9]),
            np.array([10/90]), np.array([np.sqrt(10)/90]), np.array([5/90]), np.array([np.sqrt(5)/90]),
            np.array([9.5/90]), np.array([.02]), .1, 0.)
        pipeline.plot_net_lightcurve(curve, tmp_path / "explicit", title="Explicit", formats=("png",), figsize=(9, 5), dpi=83)
        explicit, options = saved_figures["explicit.png"]
        np.testing.assert_allclose(explicit.get_size_inches(), [9, 5])
        assert options["dpi"] == 83


@pytest.fixture
def gbm_lightcurve_case(tmp_path):
    """Reuse the real synthetic GDT input for rendering and process-state checks."""
    pytest.importorskip("jinwu.fermi")
    from gdt.core.data_primitives import Ebounds, EventList, Gti
    from gdt.missions.fermi.gbm.headers import TteHeaders
    from gdt.missions.fermi.gbm.tte import GbmTte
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
    tte.write(tmp_path, filename="glg_tte_n0_test.fit", overwrite=True)
    pipe = GBMPipeline(job, config=GBMContinuous(nai_band_keV=(1., 2.), lc_bin_s=4.))
    context = {"windows": StageResult(data={"segment_met": [start, stop]}),
               "detectors": StageResult(data={"all_detectors": ["n0"], "nai": ["n0"]}),
               "download": StageResult(data={"tte": {"n0": [str(tmp_path / "glg_tte_n0_test.fit")]}})}
    return pipe, context


def test_gbm_owned_lightcurve_preserves_gdt_rates(gbm_lightcurve_case, saved_figures):
    pipe, context = gbm_lightcurve_case
    start, stop = context["windows"].data["segment_met"]
    with plotstyle.style_context("mono"), plotstyle.paper_style(width=6, height=4, font_family="DejaVu Sans", font_size=12):
        result = pipe._stage_lightcurve(context)
        assert result.data["warnings"] == ()
        fig, options = saved_figures["gbm_n0_lightcurve.png"]
        np.testing.assert_allclose(fig.get_size_inches(), [6, 4])
        assert options["dpi"] == 300
        ax = fig.axes[0]
        line, _, bars = ax.containers[0].lines
        assert line.get_markersize() == mpl.rcParams["lines.markersize"]
        assert line.get_color() == plotstyle.series_style(0)["color"]
        assert bars[0].get_linewidths()[0] == mpl.rcParams["lines.linewidth"]
        with np.load(Path(result.outputs["lightcurve_dir"]) / "gbm_n0_lightcurve.npz") as lc:
            np.testing.assert_allclose(line.get_xdata(), lc["time"] - start)
            np.testing.assert_allclose(line.get_ydata(), lc["rate"])
            expected = np.zeros(8)
            expected[0], expected[-1] = 1 / (4 - 2.6e-6), 1 / (2 - 2.6e-6)
            np.testing.assert_allclose(lc["rate"], expected)
            np.testing.assert_allclose(lc["rate_err"], expected)
        assert ax.patches[0].get_label() == "source window"
        assert ax.patches[0].get_width() == stop - start
        assert ax.patches[0].get_edgecolor()[-1] > 0
        assert ax.get_legend().get_texts()[0].get_fontsize() == mpl.rcParams["legend.fontsize"]


@pytest.mark.parametrize("save_error", ["none", "ValueError", "OSError", "MemoryError"])
def test_gbm_first_call_preserves_backend_and_rc_even_on_error(gbm_lightcurve_case, tmp_path, save_error):
    import json
    import subprocess
    import sys
    import textwrap
    from dataclasses import asdict

    pipe, context = gbm_lightcurve_case
    payload = {"input": asdict(pipe.input), "context": {key: stage.data for key, stage in context.items()}}
    result = subprocess.run([sys.executable, "-c", textwrap.dedent('''
        import builtins
        import json
        from pathlib import Path
        import sys
        import matplotlib as mpl
        mpl.use("svg")
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from jinwu.plotting import plotstyle
        from jinwu.instruments.config import GBMContinuous
        from jinwu.workflows.pipeline import StageResult
        from jinwu.fermi.gbm.pipeline import GBMPipeline, GBMPipelineInput

        payload = json.loads(sys.stdin.read())
        pipe = GBMPipeline(GBMPipelineInput(**payload["input"]),
                           config=GBMContinuous(nai_band_keV=(1., 2.), lc_bin_s=4.))
        context = {key: StageResult(data=data) for key, data in payload["context"].items()}
        # No outer style_context: this is the first style initialization in a fresh process.
        mpl.rcParams.update({"font.size": 29, "lines.linewidth": 4.25})
        user_figure = plt.figure()
        user_canvas = user_figure.canvas
        backend, before, theme = mpl.get_backend(), dict(mpl.rcParams), plotstyle.get_style()
        error_type = getattr(builtins, sys.argv[1], None)
        rendered = []
        save = Figure.savefig
        def capture(self, *args, **kwargs):
            rendered.append(self)
            if error_type is not None:
                raise error_type("synthetic save failure")
            return save(self, *args, **kwargs)
        Figure.savefig = capture
        try:
            outcome = pipe._stage_lightcurve(context)
        except (OSError, MemoryError) as exc:
            assert type(exc) is error_type
        else:
            assert error_type not in (OSError, MemoryError), "system errors must propagate"
            expected = ("det_n0:lightcurve_failed:synthetic save failure",) if error_type else ()
            assert outcome.data == {"warnings": expected}
            assert outcome.outputs == {"lightcurve_dir": str(pipe.workspace / "lightcurve")}
            if error_type is None:
                assert (Path(outcome.outputs["lightcurve_dir"]) / "gbm_n0_lightcurve.png").is_file()
        assert len(rendered) == 1, "exercise the real plotting and save path"
        assert mpl.get_backend() == backend, "GBM must not switch the user's SVG backend"
        assert dict(mpl.rcParams) == before, "GBM must restore rcParams before returning/raising"
        assert plotstyle.get_style() == theme
        assert isinstance(rendered[0].canvas, FigureCanvasAgg)
        assert rendered[0].canvas.manager is None, "batch figure must not be pyplot-managed"
        assert plt.get_fignums() == [user_figure.number]
        assert user_figure.canvas is user_canvas
        plotstyle.apply_style()
        assert mpl.rcParams["font.size"] != 29, "GBM must not leak first-use initialization"
    '''), save_error], input=json.dumps(payload, default=str), cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_batch_plotting_restores_uninitialized_state_even_on_error(tmp_path):
    import subprocess
    import sys
    import textwrap

    result = subprocess.run([sys.executable, "-c", textwrap.dedent('''
        from pathlib import Path
        from types import SimpleNamespace
        import matplotlib as mpl
        import numpy as np
        from astropy.table import QTable
        from jinwu.plotting import plotstyle
        backend = mpl.get_backend()
        mpl.rcParams["font.size"] = 29
        before, theme = dict(mpl.rcParams), plotstyle.get_style()
        from jinwu.fermi.gbm.mvt.plots import make_mvt_plots
        from jinwu.fermi.gbm.subthreshold.plots import make_search_plots
        assert dict(mpl.rcParams) == before
        prepared = SimpleNamespace(detectors=["n0"], edges=np.arange(5.) * .128,
            counts=np.ones((4, 1, 8)), exposure=np.full((4, 1), .128), rates=np.ones((4, 1, 8)))
        make_search_plots(QTable(), [], prepared, Path.cwd(), ranking="loglr")
        assert dict(mpl.rcParams) == before
        try:
            make_mvt_plots({}, Path.cwd())
        except KeyError:
            pass
        else:
            raise AssertionError("missing MVT data must still raise")
        assert dict(mpl.rcParams) == before
        assert plotstyle.get_style() == theme
        assert mpl.get_backend() == backend
        plotstyle.apply_style()
        assert mpl.rcParams["font.size"] != 29  # initialization was not leaked
    ''')], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
