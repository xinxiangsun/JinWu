"""Artist-level regressions for shared scientific plotting entry points."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
import numpy as np
import pytest

from jinwu.plotting import plotstyle


@pytest.fixture(autouse=True)
def isolated_figures():
    with plotstyle.style_context():
        yield
    plt.close("all")


@pytest.fixture
def fitted_curve():
    from jinwu.timing.fit import FitResult, LightcurveFitter

    time = np.array([1., 2., 4.])
    data = np.array([4., 2., 1.])
    errors = np.array([.4, .3, .2])
    result = FitResult(
        model_name="powerlaw", params=np.array([3.8, -1.]),
        param_names=("norm", "index"), covariance=None, errors=np.array([.1, .1]),
        time=time, data=data, data_err=errors, fitted_curve=3.8 / time,
        residuals=data - 3.8 / time, model=lambda t, norm, index: norm * t**index,
    )
    return LightcurveFitter((time, data, errors)), result


@pytest.mark.parametrize("theme,size", [("paper", (8, 4.8)), ("dark", (10.5, 6.5))])
def test_flux_points_owns_standard_single_canvas(flux_points, theme, size):
    from jinwu.workflows.products import plot_flux_points
    with plotstyle.style_context(theme):
        ax = plot_flux_points(flux_points)
        np.testing.assert_allclose(ax.figure.get_size_inches(), size)
        assert ax.figure.get_constrained_layout()
        fig, existing = plt.subplots(figsize=(5, 3), layout="none")
        assert plot_flux_points(flux_points, ax=existing) is existing
        np.testing.assert_allclose(fig.get_size_inches(), (5, 3))
        assert fig.get_layout_engine() is None


@pytest.mark.parametrize("residuals,size", [(True, (8, 6)), (False, (8, 4.8))])
def test_plot_fit_standard_layout(fitted_curve, residuals, size):
    fitter, result = fitted_curve
    with plotstyle.style_context("paper"):
        plt.rcParams["figure.constrained_layout.use"] = False
        ax, residual = fitter.plot_fit(result, show_residuals=residuals)
        np.testing.assert_allclose(ax.figure.get_size_inches(), size)
        assert ax.figure.get_constrained_layout()
        if residuals:
            assert ax.get_shared_x_axes().joined(ax, residual)
            assert ax.get_subplotspec().get_gridspec().get_height_ratios() == [3, 1]
        else:
            assert residual is None
        ax.figure.canvas.draw()
        explicit, _ = fitter.plot_fit(result, figsize=(10, 8), show_residuals=residuals)
        np.testing.assert_allclose(explicit.figure.get_size_inches(), (10, 8))
        fig, existing = plt.subplots(figsize=(5, 3), layout="none")
        returned, other = fitter.plot_fit(result, ax=existing, figsize=(99, 99))
        assert returned is existing and other is None
        np.testing.assert_allclose(fig.get_size_inches(), (5, 3))
        assert fig.get_layout_engine() is None


def test_plot_fit_explicit_errorbar_kwargs_win(fitted_curve):
    fitter, result = fitted_curve
    ax, residual = fitter.plot_fit(
        result, fmt="s--", color="purple", lw=3.7, ms=8,
        alpha=.9, label="Measured", annotate_params=False,
    )
    line = ax.containers[0].lines[0]
    assert line.get_marker() == "s"
    assert line.get_linestyle() == "--"
    assert line.get_color() == "purple"
    assert line.get_linewidth() == 3.7
    assert line.get_markersize() == 8
    assert line.get_alpha() == .9
    assert ax.containers[0].get_label() == "Measured"
    np.testing.assert_array_equal(line.get_xdata(), result.time)
    np.testing.assert_array_equal(line.get_ydata(), result.data)
    np.testing.assert_array_equal(residual.containers[0].lines[0].get_ydata(), result.residuals)
    assert (ax.get_xscale(), ax.get_yscale(), residual.get_yscale()) == ("log", "log", "linear")


@pytest.mark.parametrize("kwargs,color", [
    ({"fmt": "rs--"}, "r"),
    ({"fmt": "rs--", "c": "purple"}, "purple"),
    ({"fmt": "rs--", "color": "purple"}, "purple"),
    ({"c": "purple"}, "purple"),
    ({"color": "purple"}, "purple"),
])
def test_plot_fit_explicit_color_encoding_wins(fitted_curve, kwargs, color):
    fitter, result = fitted_curve
    if "fmt" in kwargs and ("c" in kwargs or "color" in kwargs):
        with pytest.warns(UserWarning, match="color is redundantly defined"):
            ax, residual = fitter.plot_fit(result, annotate_params=False, **kwargs)
    else:
        ax, residual = fitter.plot_fit(result, annotate_params=False, **kwargs)
    line = ax.containers[0].lines[0]
    assert line.get_color() == color
    assert line.get_marker() == ("s" if "fmt" in kwargs else "o")
    assert line.get_linestyle() == ("--" if "fmt" in kwargs else "None")
    np.testing.assert_array_equal(line.get_xdata(), result.time)
    np.testing.assert_array_equal(line.get_ydata(), result.data)
    model = next(line for line in ax.lines if line.get_label().startswith("Fit:"))
    np.testing.assert_allclose(model.get_ydata(), result.evaluate(model.get_xdata()))
    np.testing.assert_array_equal(residual.containers[0].lines[0].get_ydata(), result.residuals)


def test_plot_fit_honors_current_rc(fitted_curve):
    fitter, result = fitted_curve
    with matplotlib.rc_context({"font.size": 17, "lines.linewidth": 3.4,
                                "axes.facecolor": "#151a23"}):
        ax, _ = fitter.plot_fit(result)
        model = next(line for line in ax.lines if line.get_label().startswith("Fit:"))
        assert model.get_linewidth() == 3.4
        annotation = ax.texts[0]
        assert annotation.get_fontsize() == 17
        np.testing.assert_allclose(annotation.get_bbox_patch().get_facecolor()[:3],
                                   to_rgba(plt.rcParams["axes.facecolor"])[:3])
        np.testing.assert_allclose(model.get_ydata(), result.evaluate(model.get_xdata()))


@pytest.mark.parametrize("kwargs,fontsize", [({}, 17), ({"label_fontsize": 11}, 11)])
def test_plot_fit_smart_labels_honor_fontsize(fitted_curve, kwargs, fontsize):
    fitter, result = fitted_curve
    with matplotlib.rc_context({"font.size": 17, "font.family": "DejaVu Sans"}):
        ax, _ = fitter.plot_fit(
            result, smart_labels=True, annotate_params=False,
            label_num_candidates=3, **kwargs,
        )
        assert ax.texts
        assert all(text.get_fontsize() == fontsize for text in ax.texts)


@pytest.fixture
def flux_points():
    from jinwu.workflows.products import FluxPoint
    return [FluxPoint("bin", 1., 3., 2., 1., 4., .5, .8, .5, 4., "fit", True)]


@pytest.mark.parametrize("kwargs,color", [({"fmt": "rs--", "lw": 3.2}, "r"),
                                           ({"fmt": "s", "c": "purple"}, "purple")])
def test_flux_points_explicit_format_wins(flux_points, kwargs, color):
    from jinwu.workflows.products import plot_flux_points
    ax = plot_flux_points(flux_points, **kwargs)
    line, _, bars = ax.containers[0].lines
    assert line.get_color() == color
    assert line.get_marker() == "s"
    np.testing.assert_array_equal(line.get_xydata(), [[2., 4.]])
    np.testing.assert_allclose(bars[0].get_segments(), [[[1., 4.], [3., 4.]]])
    np.testing.assert_allclose(bars[1].get_segments(), [[[2., 3.5], [2., 4.8]]])


@pytest.fixture
def saved_figures(monkeypatch):
    from matplotlib.figure import Figure
    saved = []
    # Intercept only disk rendering; inspect the real figures and artists below.
    def capture(figure, path, **kwargs):
        saved.append((figure, path, kwargs))
    monkeypatch.setattr(Figure, "savefig", capture)
    return saved


def test_bxa_posterior_trace_uses_paper_canvas(tmp_path, saved_figures):
    from jinwu.spectral.bxa_fit import _generate_bxa_diagnostics
    samples = np.arange(12.).reshape(6, 2)
    with plotstyle.paper_style(width=5, height=4, font_family="DejaVu Sans"):
        plt.rcParams["lines.linewidth"] = 2.9
        paths, warnings = _generate_bxa_diagnostics(
            output=tmp_path, label="fit", srcname="source", instname="test",
            group_min=None, model_name="powerlaw", redshift=0., posterior=samples,
            paramnames=["index", "norm"], plot_fit=False, plot_posterior=True,
        )
    assert warnings == []
    assert paths == [str(tmp_path / "fit_bxa_posterior.png")]
    fig, _, options = saved_figures[0]
    np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
    assert options["dpi"] == 300
    for i, ax in enumerate(fig.axes):
        line = ax.lines[0]
        np.testing.assert_array_equal(line.get_xdata(), np.arange(6))
        np.testing.assert_array_equal(line.get_ydata(), samples[:, i])
        assert line.get_linewidth() == 2.9
    assert fig.axes[-1].get_xlabel() == "posterior sample"


@pytest.mark.parametrize("theme", ["paper", "talk", "dark", "mono"])
def test_flux_points_read_runtime_theme(theme, flux_points):
    from jinwu.workflows.products import plot_flux_points
    with plotstyle.style_context(theme):
        ax = plot_flux_points(flux_points, upper_limits=True)
        line, caps, bars = ax.containers[0].lines
        assert line.get_color() == plotstyle.get_style()["palette"]["data"]
        assert line.get_markersize() == plt.rcParams["lines.markersize"]
        assert line.get_linewidth() == plt.rcParams["lines.linewidth"]
        np.testing.assert_array_equal(line.get_xydata(), [[2., 4.]])
        np.testing.assert_allclose(bars[1].get_segments(), [[[2., 3.], [2., 4.]]])
        from matplotlib.markers import CARETDOWNBASE
        assert any(cap.get_marker() == CARETDOWNBASE for cap in caps)


@pytest.fixture
def evolution_rows():
    return [dict(
        instrument="WXT" if i == 0 else "FXT", t_start=1. + 4*i,
        t_center=2. + 4*i, t_stop=3. + 4*i,
        flux_kind="unabsorbed", flux_band_keV=[.5, 4.],
        flux=dict(value=4e-12 / (i + 1), status="measurement", error_minus=1e-12, error_plus=2e-12),
        gamma=dict(value=2. + i, status="upper_limit" if i else "measurement",
                   error_minus=.2, error_plus=.3),
        galactic_nh_1e22=dict(value=.02, status="fixed"),
        additional_nh_1e22=dict(value=.1, status="measurement", error_minus=.01, error_plus=.02),
        total_effective_nh_1e22=dict(value=.12, status="measurement", error_minus=.01, error_plus=.02),
        extra_nh_interpretation="observer_frame_effective",
    ) for i in range(2)]


@pytest.mark.parametrize("figsize,expected", [
    (None, (8, 8)), ((8, 7.5), (8, 7.5)),
])
def test_transient_standard_layout(tmp_path, saved_figures, evolution_rows, figsize, expected):
    from jinwu.plotting.transient import plot_transient_evolution
    with plotstyle.style_context("paper"):
        path = plot_transient_evolution(evolution_rows, tmp_path / "evolution", figsize=figsize)
    fig, _, options = saved_figures[0]
    assert fig.get_figwidth() == expected[0]
    if figsize is None:
        assert fig.get_figheight() > expected[1]
    else:
        assert fig.get_figheight() == expected[1]
    assert fig.get_constrained_layout()
    assert len(fig.axes) == 3
    assert fig.axes[0].get_subplotspec().get_gridspec().get_height_ratios() == [1, 1, 1]
    assert fig.axes[0].get_shared_x_axes().joined(fig.axes[0], fig.axes[2])
    assert options["bbox_inches"] == "tight"
    assert path == tmp_path / "evolution.png"
    np.testing.assert_allclose(fig.axes[0].containers[0].lines[0].get_xydata(), [[2., 4e-12]])
    fig.canvas.draw()


@pytest.fixture
def net_curve():
    from jinwu.workflows.products import NetLightcurve
    return NetLightcurve(
        time=np.array([1., 3.]), bin_width=np.array([2., 2.]),
        fractional_exposure=np.ones(2), source_rate=np.array([8., 5.]),
        source_error=np.array([2., 1.]), background_rate=np.array([2., 3.]),
        background_error=np.array([.5, .5]), net_rate=np.array([7., 3.5]),
        net_error=np.sqrt(np.array([4., 1.]) + .25**2), alpha=.5, timezero=100.,
    )


@pytest.mark.parametrize("figsize,expected", [
    (None, (8, 6.4)), ((10, 7), (10, 7)),
])
def test_net_lightcurve_standard_layout(tmp_path, saved_figures, net_curve, figsize, expected):
    from jinwu.workflows.products import plot_net_lightcurve
    with plotstyle.style_context("paper"):
        outputs = plot_net_lightcurve(net_curve, tmp_path / "net", title="Net",
                                      figsize=figsize, formats=("png",))
    fig, _, options = saved_figures[0]
    np.testing.assert_allclose(fig.get_size_inches(), expected)
    assert fig.get_constrained_layout()
    top, bottom = fig.axes
    assert top.get_shared_x_axes().joined(top, bottom)
    assert top.get_subplotspec().get_gridspec().get_height_ratios() == [1, 1]
    assert options["bbox_inches"] == "tight"
    assert outputs == (tmp_path / "net.png",)
    fig.canvas.draw()


def test_net_lightcurve_uses_runtime_roles(tmp_path, saved_figures, net_curve):
    from jinwu.workflows.products import plot_net_lightcurve
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=6, height=5, font_family="DejaVu Sans",
    ):
        outputs = plot_net_lightcurve(net_curve, tmp_path / "net", title="Net", timezero=101.,
                                      formats=("png",), dpi=123)
        palette = plotstyle.get_style()["palette"]
        fig, _, options = saved_figures[0]
        np.testing.assert_array_equal(fig.get_size_inches(), [6, 5])
        top, bottom = fig.axes
        for container, role, values in zip(
            [*top.containers, bottom.containers[0]], ["data", "background", "net"],
            [net_curve.source_rate, net_curve.alpha * net_curve.background_rate, net_curve.net_rate],
        ):
            line = container.lines[0]
            assert line.get_color() == palette[role]
            np.testing.assert_array_equal(line.get_xdata(), [0., 2.])
            np.testing.assert_array_equal(line.get_ydata(), values)
        assert top.containers[0].lines[0].get_marker() != top.containers[1].lines[0].get_marker()
        assert bottom.lines[0].get_color() == palette["reference"]
        assert bottom.lines[0].get_linewidth() == plt.rcParams["lines.linewidth"]
    assert outputs == (tmp_path / "net.png",)
    assert options["dpi"] == 123


@pytest.mark.parametrize("has_quick,single", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("figsize", [None, (10, 8)])
def test_flux_curve_standard_layout(tmp_path, saved_figures, flux_points, has_quick, single, figsize):
    from jinwu.workflows.products import FluxCurveResult, save_flux_curve
    result = FluxCurveResult(tuple(flux_points), quicklook_points=tuple(flux_points) if has_quick else ())
    with plotstyle.style_context("paper"):
        outputs = save_flux_curve(result, tmp_path / "flux", formats=("png",),
                                  single_panel_without_quicklook=single, figsize=figsize)
    stacked = has_quick or not single
    fig, _, options = saved_figures[0]
    np.testing.assert_allclose(fig.get_size_inches(), figsize or (8, 6.4 if stacked else 4.8))
    assert fig.get_constrained_layout()
    assert len(fig.axes) == (2 if stacked else 1)
    assert options["bbox_inches"] == "tight"
    if stacked:
        assert fig.axes[0].get_subplotspec().get_gridspec().get_height_ratios() == [1, 1]
        assert fig.axes[0].get_shared_x_axes().joined(*fig.axes)
    assert set(outputs) == {"ecsv", "csv", "manifest", "plot_png"}
    fig.canvas.draw()


def test_flux_curve_uses_current_geometry(tmp_path, saved_figures, flux_points):
    from dataclasses import replace
    from astropy.table import Table
    from jinwu.workflows.products import FluxCurveResult, save_flux_curve
    limit = replace(flux_points[0], time=5., start=4., stop=6., is_detection=False)
    result = FluxCurveResult(tuple(flux_points + [limit]), quicklook_points=tuple(flux_points))
    with plotstyle.style_context("dark"):
        plt.rcParams.update({"lines.markersize": 9, "lines.linewidth": 3.1})
        outputs = save_flux_curve(result, tmp_path / "flux", formats=("png",),
                                  upper_limits=True, xlog=True)
        science, quick = saved_figures[0][0].axes
        assert science.containers[0].lines[0].get_markersize() == 9
        assert science.containers[1].lines[0].get_marker() == "v"
        assert science.containers[1].lines[0].get_markersize() == 9
        assert quick.containers[0].lines[0].get_color() == plotstyle.get_style()["palette"]["background"]
        zero = next(line for line in quick.lines if np.array_equal(line.get_ydata(), [0, 0]))
        assert zero.get_color() == plotstyle.get_style()["palette"]["reference"]
        assert zero.get_linewidth() == 3.1
        assert (science.get_xscale(), science.get_yscale()) == ("log", "log")
    table = Table.read(outputs["ecsv"])
    np.testing.assert_array_equal(table["flux"], [4., 4., 4.])
    np.testing.assert_array_equal(table["error_high"], [.8, .8, .8])


@pytest.mark.parametrize("theme", ["dark", "mono"])
def test_plot_fit_uses_runtime_role_colors(theme, fitted_curve):
    fitter, result = fitted_curve
    with plotstyle.style_context(theme):
        ax, residual = fitter.plot_fit(result)
        palette = plotstyle.get_style()["palette"]
        assert ax.containers[0].lines[0].get_color() == palette["data"]
        assert ax.lines[-1].get_color() == palette["model"]
        assert residual.containers[0].lines[0].get_color() == palette["residual"]
        assert residual.lines[-1].get_color() == palette["reference"]
        np.testing.assert_allclose(residual.containers[0].lines[2][0].get_segments(),
            [[[t, r-e], [t, r+e]] for t, r, e in zip(result.time, result.residuals, result.data_err)])


@pytest.mark.parametrize("figsize,expected", [(None, (8, 4.8)), ((8, 4.5), (8, 4.5))])
def test_binned_fit_standard_layout(tmp_path, saved_figures, figsize, expected):
    from jinwu.timing.temporal_fit import BinnedLightcurveFit, save_binned_lightcurve_fit
    bins = np.array([[1., 3., 4., .5, .8, 2.], [3., 5., 2., .3, .4, 2.]])
    fit = BinnedLightcurveFit({}, bins, np.array([3.8, 2.1]), lambda t: 8 / t)
    with plotstyle.style_context("paper"):
        before = dict(plt.rcParams)
        assert save_binned_lightcurve_fit(
            fit, tmp_path, xlabel="Time", ylabel="Rate", figsize=figsize,
        ) is None
        assert dict(plt.rcParams) == before
    fig, path, options = saved_figures[0]
    np.testing.assert_allclose(fig.get_size_inches(), expected)
    assert fig.get_constrained_layout()
    assert Path(path).name == "fit.png"
    assert options["bbox_inches"] == "tight"
    fig.canvas.draw()
    table = np.loadtxt(tmp_path / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(table[:, 8], fit.predictions)
    fit.predictions[:] = 5.
    with pytest.raises(ValueError, match="figsize"):
        save_binned_lightcurve_fit(fit, tmp_path, xlabel="Time", ylabel="Rate", figsize=(0, 2))
    np.testing.assert_array_equal(
        np.loadtxt(tmp_path / "predictions.csv", delimiter=",", skiprows=1), table,
    )


def test_binned_fit_uses_local_paper_style(tmp_path, saved_figures):
    from jinwu.timing.temporal_fit import BinnedLightcurveFit, save_binned_lightcurve_fit
    bins = np.array([[1., 3., 4., .5, .8, 2.], [3., 5., 2., .3, .4, 2.]])
    fit = BinnedLightcurveFit({}, bins, np.array([3.8, 2.1]), lambda t: 8 / t)
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        before = dict(plt.rcParams)
        save_binned_lightcurve_fit(fit, tmp_path, xlabel="Time", ylabel="Rate",
                                  limits=[(5., 7., 1.)], log_axes=False)
        assert dict(plt.rcParams) == before
        fig, _, options = saved_figures[0]
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        ax = fig.axes[0]
        assert ax.containers[0].lines[0].get_color() == plotstyle.get_style()["palette"]["data"]
        model = next(line for line in ax.lines if line.get_label() == "Temporal model")
        assert model.get_linewidth() == plt.rcParams["lines.linewidth"]
        np.testing.assert_allclose(model.get_ydata(), 8 / model.get_xdata())
        np.testing.assert_allclose(ax.containers[0].lines[2][1].get_segments(),
                                   [[[2., 3.5], [2., 4.8]], [[4., 1.7], [4., 2.4]]])
        assert ax.get_xscale() == ax.get_yscale() == "linear"
        assert options["dpi"] == 300
    table = np.loadtxt(tmp_path / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(table[:, 8], fit.predictions)


def test_source_lightcurve_uses_paper_artists(tmp_path, saved_figures):
    import astropy.units as u
    from astropy.table import Table
    from jinwu.workflows.source_analysis import (
        LightcurveProduct, SourceAnalysisInput, SourceAnalysisPipeline,
    )
    reference = "2026-01-19T00:00:00"
    Table({"time_start": [1., 3.] * u.s, "time_stop": [3., 5.] * u.s,
           "value": [4., 2.] * u.ct/u.s, "error": [.5, .3] * u.ct/u.s}).write(
               tmp_path / "lc.ecsv", format="ascii.ecsv")
    pipeline = SourceAnalysisPipeline(SourceAnalysisInput(
        "target", tmp_path, lightcurves=(LightcurveProduct("lc.ecsv", "WXT", "0.5–4 keV", reference),),
        reference_utc=reference,
    ))
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        result = pipeline._lightcurves(tmp_path, [])
        fig = saved_figures[0][0]
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        line = fig.axes[0].containers[0].lines[0]
        assert line.get_color() == plotstyle.get_style()["palette"]["data"]
        assert line.get_markersize() == plt.rcParams["lines.markersize"]
        assert line.get_linewidth() == plt.rcParams["lines.linewidth"]
        np.testing.assert_array_equal(line.get_xydata(), [[2., 4.], [4., 2.]])
        assert fig.axes[0].get_xscale() == fig.axes[0].get_yscale() == "linear"
    assert result.data["lightcurves"][0]["unit"] == "ct / s"


def test_source_flux_series_keep_identity_without_color(tmp_path, saved_figures):
    from jinwu.workflows.source_analysis import SourceAnalysisInput, SourceAnalysisPipeline
    pipeline = SourceAnalysisPipeline(SourceAnalysisInput(
        "target", tmp_path, reference_utc="2026-01-19T00:00:00",
    ))
    epochs = []
    for index, instrument in enumerate(["WXT", "FXT", "WXT"]):
        flux = dict(erg_cm2_s=4., error_lo=.5, error_hi=.8,
                    error_status="ok" if index < 2 else "unavailable",
                    energy_range_keV=[.5, 4.], frame="observer", definition="unabsorbed")
        member = dict(key="a", instrument=instrument, module=None, detector=None,
                      start_utc="2026-01-19T00:00:01", stop_utc="2026-01-19T00:00:03")
        fit = dict(per_group=[dict(flux_unabs=flux, member_spectra=["a"])],
                   energy_ranges={"a": [.5, 4.]}, noticed_energy_ranges={"a": [.5, 4.]},
                   cflux_extrapolated_spectra=[], xspec_settings={"error_delta_stat": 2.706})
        epochs.append(dict(epoch=str(index), members=[member], fit=fit))
    with plotstyle.style_context("mono"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        stage = pipeline._lightcurves(tmp_path, epochs)
        fig = saved_figures[0][0]
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        ax = fig.axes[0]
        lines = [c.lines[0] for c in ax.containers]
        for line, index in zip(lines, [0, 1, 0]):
            style = plotstyle.series_style(index)
            assert line.get_color() == style["color"]
            assert line.get_marker() == style["marker"]
            assert line.get_markersize() == plt.rcParams["lines.markersize"]
            np.testing.assert_allclose(line.get_xydata(), [[2., 4.]], atol=1e-8)
        assert lines[2].get_markerfacecolor() == "none"
        legend = ax.get_legend()
        assert legend.texts[0].get_fontsize() == plt.rcParams["legend.fontsize"]
        assert {t.get_text() for t in legend.texts} == {"WXT", "FXT", "WXT (no interval)"}
    assert [row["flux"] for row in stage.data["flux_rows"]] == [4., 4., 4.]


def test_time_interval_bars_use_runtime_encoding():
    from matplotlib.dates import date2num
    from jinwu.time import Time, plot_time_intervals
    intervals = [dict(name="A", start=Time(100., format="ep"), end=Time(110., format="ep")),
                 dict(name="B", start=Time(105., format="ep"), end=Time(125., format="ep"), color="purple")]
    coordinates = []
    for theme in ("paper", "dark", "mono"):
        with plotstyle.style_context(theme):
            fig = plot_time_intervals(intervals, reference_time=intervals[0]["start"])
            palette = plotstyle.get_style()["palette"]
            for ax in fig.axes:
                for index, bar in enumerate(ax.patches):
                    style = plotstyle.series_style(index)
                    color = style["color"] if index == 0 else "purple"
                    np.testing.assert_allclose(bar.get_facecolor(), to_rgba(color, .7))
                    assert bar.get_hatch() == style["hatch"]
                assert ax.get_yticklabels()[0].get_fontsize() == plt.rcParams["font.size"]
            for bar, interval in zip(fig.axes[0].patches, intervals):
                endpoints = date2num([interval[key].utc.datetime for key in ("start", "end")])
                np.testing.assert_allclose([bar.get_x(), bar.get_x() + bar.get_width()],
                                           endpoints, atol=1e-10, rtol=0)
            relative = fig.axes[1]
            assert relative.get_yticklabels()[1].get_text().split() == ["B", "20.0", "s"]
            assert relative.lines[0].get_linewidth() == plt.rcParams["lines.linewidth"]
            assert relative.lines[0].get_color() == palette["reference"]
            np.testing.assert_allclose([p.get_width() for p in relative.patches], [10., 20.], atol=1e-8)
            coordinates.append([(p.get_x(), p.get_width()) for ax in fig.axes for p in ax.patches])
    np.testing.assert_array_equal(coordinates[0], coordinates[1])
    np.testing.assert_array_equal(coordinates[0], coordinates[2])


@pytest.mark.parametrize("construction", ["profile", "rapid_xmm"])
def test_upperlimit_diagnostics_preserve_thresholds(tmp_path, saved_figures, construction):
    from jinwu.spectral.upperlimit import _write_diagnostic_plots
    result = SimpleNamespace(
        likelihood_scan={"amplitude": [0., 1., 2.], "delta_stat": [0., 1., 4.]},
        observed_upper_bound=SimpleNamespace(construction=construction, amplitude_upper=1.7,
                                             level=SimpleNamespace(delta_stat=2.706, label="bound")),
        sensitivity_diagnostics={"tested_amplitudes": [2., 0., 1.], "detection_powers": [.9, .1, .5]},
        detection_sensitivity=SimpleNamespace(target_power=.8),
    )
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        outputs = _write_diagnostic_plots(result, tmp_path)
        palette = plotstyle.get_style()["palette"]
        fig = saved_figures[0][0]
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        scan = fig.axes[0].lines
        np.testing.assert_array_equal(scan[0].get_xydata(), [[0, 0], [1, 1], [2, 4]])
        assert scan[0].get_color() == palette["data"]
        assert scan[0].get_linewidth() == plt.rcParams["lines.linewidth"]
        np.testing.assert_array_equal(scan[-1].get_xdata(), [1.7, 1.7])
        assert scan[-1].get_color() == palette["reference"]
        assert len(scan) == (2 if construction == "rapid_xmm" else 3)
        if construction != "rapid_xmm":
            np.testing.assert_array_equal(scan[1].get_ydata(), [2.706, 2.706])
        power = saved_figures[2][0].axes[0]
        np.testing.assert_array_equal(power.lines[0].get_xydata(), [[0, .1], [1, .5], [2, .9]])
        np.testing.assert_array_equal(power.lines[1].get_ydata(), [.8, .8])
        assert power.get_ylim() == (0., 1.02)
    assert set(outputs) == {"likelihood_png", "likelihood_svg", "sensitivity_png", "sensitivity_svg"}


def test_bxa_traces_have_runtime_series_identity(tmp_path, saved_figures):
    from jinwu.spectral.bxa_fit import _generate_bxa_diagnostics
    samples = np.arange(15.).reshape(5, 3)
    with plotstyle.style_context("mono"):
        _, warnings = _generate_bxa_diagnostics(
            output=tmp_path, label="fit", srcname="source", instname="test",
            group_min=None, model_name="powerlaw", redshift=0., posterior=samples,
            paramnames=[], plot_fit=False, plot_posterior=True,
        )
        assert warnings == []
        for index, ax in enumerate(saved_figures[0][0].axes):
            style = plotstyle.series_style(index)
            line = ax.lines[0]
            assert line.get_color() == style["color"]
            assert line.get_linestyle() == style["linestyle"]
            assert line.get_marker() == "None"
            np.testing.assert_array_equal(line.get_ydata(), samples[:, index])


@pytest.fixture
def absorption_budget_for_plot():
    """Synthetic opacity tables covering all series without XSPEC or research data."""
    import astropy.units as u
    from astropy.table import QTable
    from jinwu.physics.absorption import AbsorptionBudget, SUPPORTED

    energy = np.geomspace(.3, 10, 24)
    weights = np.geomspace(1, .001, len(SUPPORTED))
    fractions = weights / weights.sum()
    cross_sections = 2e-23 * energy ** -2.6
    tau = 4e22 * cross_sections
    totals = QTable({
        "energy_rest": energy * u.keV,
        "sigma_total": cross_sections * u.cm**2,
        "tau_total": tau,
        "status": ["ok"] * len(energy),
    })
    elements = QTable({
        "element": np.repeat(SUPPORTED, len(energy)),
        "sigma_element": np.outer(weights, cross_sections).ravel() * u.cm**2,
        "sigma_weighted": np.outer(fractions, cross_sections).ravel() * u.cm**2,
        "sigma_fraction_pct": 100 * np.repeat(fractions, len(energy)),
        "tau": np.outer(fractions, tau).ravel(),
        "tau_fraction_pct": 100 * np.repeat(fractions, len(energy)),
    })
    return AbsorptionBudget(totals, elements, {"backend": "ztbabs"})


@pytest.mark.parametrize("unweighted", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_absorption_standard_layout(tmp_path, saved_figures, absorption_budget_for_plot, unweighted, explicit):
    budget = absorption_budget_for_plot
    figsize = ((10, 6) if unweighted else (13, 9)) if explicit else None
    with plotstyle.style_context("paper"):
        plt.rcParams["figure.constrained_layout.use"] = False
        fig, axes = budget.plot(elements=["H", "He", "O", "Fe"], unweighted=unweighted, figsize=figsize)
    if figsize:
        np.testing.assert_allclose(fig.get_size_inches(), figsize)
    else:
        assert fig.get_figwidth() == (8 if unweighted else 10)
        assert fig.get_figheight() > (4.8 if unweighted else 8)
    assert fig.get_constrained_layout()
    assert (axes is fig.axes[0]) if unweighted else axes.shape == (2, 2)
    assert all(ax.get_aspect() == "auto" for ax in fig.axes)
    # Saving is deliberately outside the creation context: this object's canvas
    # policy must survive without modifying Figure or its savefig method.
    with plotstyle.style_context("paper", bbox_inches=None):
        paths = budget.savefig(tmp_path / "absorption")
    assert set(paths) == {"png", "pdf"}
    assert all(options["bbox_inches"] == "tight"
               for _, _, options in saved_figures)
    fig.canvas.draw()


@pytest.mark.parametrize("unweighted", [False, True])
def test_absorption_artists_follow_paper_style(tmp_path, saved_figures, absorption_budget_for_plot, unweighted):
    budget = absorption_budget_for_plot
    before = np.asarray(budget.elements["sigma_fraction_pct"]).copy()
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=9, height=8, font_family="DejaVu Sans", font_size=13, show_titles=True,
    ):
        fig, axes = budget.plot(elements=["H", "He", "O", "Fe"], unweighted=unweighted)
        np.testing.assert_array_equal(fig.get_size_inches(), [9, 8])
        panels = [axes] if unweighted else list(axes.flat)
        first = panels[0].lines[0]
        assert first.get_color() == plotstyle.get_style()["palette"]["data"]
        assert first.get_marker() == "o"
        assert panels[0].lines[1].get_marker() == "s"
        assert first.get_markersize() == plt.rcParams["lines.markersize"]
        assert first.get_markeredgewidth() == plt.rcParams["lines.markeredgewidth"]
        assert first.get_linewidth() == plt.rcParams["lines.linewidth"]
        assert to_rgba(first.get_markerfacecolor()) == to_rgba(plt.rcParams["axes.facecolor"])
        assert panels[0].xaxis.label.get_fontfamily() == plt.rcParams["font.family"]
        assert fig._suptitle.get_fontsize() == 13
        assert fig.legends[0].texts[0].get_fontsize() == 13
        if not unweighted:
            annotation = panels[2].texts[0]
            assert annotation.get_fontsize() == 13
            np.testing.assert_allclose(annotation.get_bbox_patch().get_facecolor()[:3],
                                       to_rgba(plt.rcParams["axes.facecolor"])[:3])
            assert panels[2].get_yscale() == "log"
        outputs = budget.savefig(tmp_path / "opacity")
    assert set(outputs) == {"png", "pdf"}
    assert all(options["dpi"] == 300 for _, _, options in saved_figures)
    np.testing.assert_array_equal(budget.elements["sigma_fraction_pct"], before)


@pytest.mark.parametrize("height", [None, 4.2])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_scientific_layouts_share_paper_context(
    tmp_path, saved_figures, fitted_curve, net_curve, flux_points, evolution_rows,
    absorption_budget_for_plot, height, render_scale,
):
    from jinwu.plotting.transient import plot_transient_evolution
    from jinwu.timing.temporal_fit import BinnedLightcurveFit, save_binned_lightcurve_fit
    from jinwu.workflows.products import FluxCurveResult, plot_net_lightcurve, save_flux_curve
    fitter, fit = fitted_curve
    bins = np.array([[1., 3., 4., .5, .8, 2.], [3., 5., 2., .3, .4, 2.]])
    binned = BinnedLightcurveFit({}, bins, np.array([3.8, 2.1]), lambda t: 8 / t)
    with plotstyle.paper_style(template="aastex701", columns=2, height=height,
                               render_scale=render_scale, font_family="DejaVu Sans"):
        before = dict(plt.rcParams)
        residual, _ = fitter.plot_fit(fit)
        single, _ = fitter.plot_fit(fit, show_residuals=False)
        explicit, _ = fitter.plot_fit(fit, figsize=(10, 8))
        np.testing.assert_allclose(explicit.figure.get_size_inches(), (10, 8))
        save_binned_lightcurve_fit(binned, tmp_path, xlabel="Time", ylabel="Rate")
        plot_transient_evolution(evolution_rows, tmp_path / "evolution")
        plot_net_lightcurve(net_curve, tmp_path / "net", title="Net", formats=("png",))
        result = FluxCurveResult(tuple(flux_points))
        save_flux_curve(result, tmp_path / "flux", formats=("png",))
        save_flux_curve(result, tmp_path / "single", formats=("png",), single_panel_without_quicklook=True)
        grid, axes = absorption_budget_for_plot.plot(elements=["H", "He", "O", "Fe"])
        assert axes.shape == (2, 2)
        assert dict(plt.rcParams) == before
        figures = [residual.figure, single.figure, *(item[0] for item in saved_figures), grid]
        for figure, aspect in zip(figures, [1.7, 1.7, 1.7, 2.2, 2., 2., 1.7, 1.7], strict=True):
            if height is not None:
                np.testing.assert_allclose(figure.get_size_inches(), np.array([7.1, height]) * render_scale)
            else:
                figure.canvas.draw()
                assert figure.get_figwidth() <= 7.1 * render_scale
                assert figure.get_figheight() <= 8 * render_scale
                box = figure.axes[0].bbox
                assert box.width / box.height == pytest.approx(aspect, rel=.04)
            assert figure.get_constrained_layout()
        assert all(options["bbox_inches"] == "tight" for _, _, options in saved_figures)


@pytest.mark.parametrize("mode", ["screen", "cross-column", "dark"])
def test_fixed_scientific_export_dimensions(
    tmp_path, net_curve, flux_points, evolution_rows, absorption_budget_for_plot, mode,
):
    from contextlib import nullcontext
    from PIL import Image
    from jinwu.plotting.transient import plot_transient_evolution
    from jinwu.timing.temporal_fit import BinnedLightcurveFit, save_binned_lightcurve_fit
    from jinwu.workflows.products import FluxCurveResult, plot_net_lightcurve, save_flux_curve
    context = (plotstyle.paper_style(template="aastex701", columns=2, font_family="DejaVu Sans")
               if mode == "cross-column" else nullcontext())
    with plotstyle.style_context("dark" if mode == "dark" else "paper"), context, plotstyle.style_context(bbox_inches=None):
        paths = []
        paths.append(plot_net_lightcurve(net_curve, tmp_path / "net", title="Net", formats=("png",))[0])
        paths.append(save_flux_curve(FluxCurveResult(tuple(flux_points)), tmp_path / "flux",
                                     formats=("png",))["plot_png"])
        paths.append(plot_transient_evolution(evolution_rows, tmp_path / "evolution"))
        bins = np.array([[1., 3., 4., .5, .8, 2.], [3., 5., 2., .3, .4, 2.]])
        fit = BinnedLightcurveFit({}, bins, np.array([3.8, 2.1]), lambda t: 8 / t)
        save_binned_lightcurve_fit(fit, tmp_path, xlabel="Time", ylabel="Rate")
        paths.append(tmp_path / "fit.png")
        budget = absorption_budget_for_plot
        budget.plot(elements=["H", "He", "O", "Fe"])
    # The absorption owner must preserve standard export even after paper exit.
    outputs = budget.savefig(tmp_path / "absorption")
    paths.append(outputs["png"])
    sizes = ([(8, 6.4), (8, 6.4), (8, 8), (8, 4.8), (10, 8)] if mode == "screen" else
             [(7.1, 5.8), (7.1, 5.8), (7.1, 6.9), (7.1, 4.3), (7.1, 5.8)])
    if mode == "dark":
        sizes = [(9, 6.5), (9, 6.5), (8, 6.5), (10.5, 6.5), (12, 6.5)]
    for path, size in zip(paths, sizes, strict=True):
        with Image.open(path) as image:
            np.testing.assert_allclose(image.size, np.array(size) * 300, atol=1, rtol=0)
    import re
    media_box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", outputs["pdf"].read_bytes())
    assert media_box is not None
    np.testing.assert_allclose([float(v) for v in media_box.groups()], np.array(sizes[-1]) * 72, atol=.001)


@pytest.mark.parametrize("mode", ["cross-column", "screen", "dark"])
@pytest.mark.parametrize("kind", ["transient", "absorption", "unweighted"])
def test_standard_scientific_legends_fit_after_draw(
    tmp_path, saved_figures, evolution_rows, absorption_budget_for_plot, mode, kind,
):
    from contextlib import nullcontext
    from jinwu.plotting.transient import plot_transient_evolution
    context = (plotstyle.paper_style(template="aastex701", columns=2, font_family="DejaVu Sans")
               if mode == "cross-column" else nullcontext())
    with plotstyle.style_context("dark" if mode == "dark" else "paper"), context:
        if kind == "transient":
            plot_transient_evolution(evolution_rows, tmp_path / "evolution", title="Transient evolution")
            fig = saved_figures[0][0]
            FigureCanvasAgg(fig)  # pyplot.close can detach the original renderer.
        else:
            fig, _ = absorption_budget_for_plot.plot(unweighted=kind == "unweighted")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = fig.legends[0]
        box = legend.get_window_extent(renderer)
        assert fig.bbox.contains(*box.p0)
        assert fig.bbox.contains(*box.p1)
        assert not any(box.overlaps(ax.get_tightbbox(renderer)) for ax in fig.axes)
        if mode == "cross-column":
            assert fig._suptitle is None
        else:
            assert not box.overlaps(fig._suptitle.get_window_extent(renderer))
        assert all(text.get_fontsize() == plt.rcParams["legend.fontsize"] for text in legend.texts)
        for ax in fig.axes:
            assert ax.bbox.height / fig.dpi > .5
            assert ax.bbox.width / fig.dpi > 1.
            for text in (ax.xaxis.label, ax.yaxis.label):
                extent = text.get_window_extent(renderer)
                assert fig.bbox.contains(*extent.p0)
                assert fig.bbox.contains(*extent.p1)
        ylabels = [ax.yaxis.label.get_window_extent(renderer) for ax in fig.axes]
        assert not any(left.overlaps(right) for i, left in enumerate(ylabels) for right in ylabels[i + 1:]), [
            (ax.get_ylabel(), tuple(box.bounds)) for ax, box in zip(fig.axes, ylabels)
        ]


@pytest.mark.parametrize("constrained", [True, False])
@pytest.mark.parametrize("unweighted", [False, True])
@pytest.mark.parametrize("elements", [["H", "He", "O", "Fe"], None])
def test_absorption_rendered_legend_has_own_space(absorption_budget_for_plot, constrained, unweighted, elements):
    budget = absorption_budget_for_plot
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=9, height=8, font_family="DejaVu Sans", font_size=13, show_titles=True,
    ):
        plt.rcParams["figure.constrained_layout.use"] = constrained
        fig, _ = budget.plot(elements=elements, unweighted=unweighted)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = fig.legends[0]
        legend_bbox = legend.get_window_extent(renderer)
        assert all(text.get_fontsize() == 13 for text in legend.texts)
        assert not any(legend_bbox.overlaps(ax.get_tightbbox(renderer)) for ax in fig.axes)
        assert not legend_bbox.overlaps(fig._suptitle.get_window_extent(renderer))
        assert fig.bbox.contains(*legend_bbox.p0)
        assert fig.bbox.contains(*legend_bbox.p1)
        title_bbox = fig._suptitle.get_window_extent(renderer)
        assert fig._suptitle.get_fontsize() == 13
        assert not any(title_bbox.overlaps(ax.get_tightbbox(renderer)) for ax in fig.axes)
        assert fig.bbox.contains(*title_bbox.p0)
        assert fig.bbox.contains(*title_bbox.p1)


@pytest.mark.parametrize("mode", ["paper", "dark", "cross-column"])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_absorption_validity_warning_has_reserved_space(absorption_budget_for_plot, mode, render_scale):
    from contextlib import nullcontext
    budget = absorption_budget_for_plot
    budget.totals["status"] = np.asarray(budget.totals["status"], dtype="U16")
    budget.totals["status"][0] = "invalid"
    context = (plotstyle.paper_style(template="aastex701", columns=2, render_scale=render_scale)
               if mode == "cross-column" else nullcontext())
    with plotstyle.style_context("dark" if mode == "dark" else "paper"), context:
        fig, _ = budget.plot(elements=["H", "He", "O", "Fe"])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        warning = next(text for text in fig.texts if "masked" in text.get_text())
        bounds = warning.get_window_extent(renderer)
        assert fig.bbox.contains(*bounds.p0) and fig.bbox.contains(*bounds.p1)
        assert not bounds.overlaps(fig.legends[0].get_window_extent(renderer))
        assert not any(bounds.overlaps(ax.get_tightbbox(renderer)) for ax in fig.axes)
        assert warning.get_fontsize() == plt.rcParams["font.size"]


@pytest.mark.parametrize("elements", [["H", "He", "O", "Fe"], None])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_absorption_single_column_unweighted_legend_fits(absorption_budget_for_plot, elements, render_scale):
    from jinwu.physics.absorption import SUPPORTED
    budget = absorption_budget_for_plot
    with plotstyle.paper_style(template="aastex701", columns=1, render_scale=render_scale):
        fig, ax = budget.plot(elements=elements, unweighted=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = fig.legends[0]
        box = legend.get_window_extent(renderer)
        assert fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1)
        assert not box.overlaps(ax.get_tightbbox(renderer))
        assert ax.bbox.height / (fig.dpi * render_scale) > .6
        assert {text.get_text() for text in legend.texts} == set(elements or SUPPORTED)
        assert all(text.get_fontsize() == plt.rcParams["legend.fontsize"] for text in legend.texts)


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_transient_single_column_labels_fit(tmp_path, saved_figures, evolution_rows, columns, render_scale):
    from jinwu.plotting.transient import plot_transient_evolution
    reference_utc = "2025-03-14T00:13:08.8249"
    for row in evolution_rows:
        row["t0_utc"] = reference_utc
    with plotstyle.paper_style(template="aastex701", columns=columns, render_scale=render_scale):
        plot_transient_evolution(evolution_rows, tmp_path / "evolution", title="Transient evolution")
        fig = saved_figures[0][0]
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        legend_bounds = fig.legends[0].get_window_extent(renderer)
        assert fig._suptitle is None
        for text in [*[a.xaxis.label for a in fig.axes], *[a.yaxis.label for a in fig.axes]]:
            if text.get_text():
                bounds = text.get_window_extent(renderer)
                assert fig.bbox.contains(*bounds.p0) and fig.bbox.contains(*bounds.p1), text.get_text()
                assert not bounds.overlaps(legend_bounds), text.get_text()
        assert fig.bbox.contains(*legend_bounds.p0) and fig.bbox.contains(*legend_bounds.p1)
        assert reference_utc in fig.axes[-1].get_xlabel()
        assert all(ax.bbox.height / fig.dpi / render_scale > .5 for ax in fig.axes)
        assert all(t.get_fontsize() == plt.rcParams["font.size"] for t in fig.legends[0].texts)


def test_absorption_warning_text_is_dark_readable(absorption_budget_for_plot):
    budget = absorption_budget_for_plot
    budget.totals["status"] = np.full(len(budget.totals), "invalid")
    budget.elements["sigma_fraction_pct"][:] = np.nan
    with plotstyle.style_context("dark"):
        fig, axes = budget.plot(elements=["H"])
        warning = next(text for text in fig.texts if "masked" in text.get_text())
        assert warning.get_color() == plotstyle.get_style()["palette"]["model"]
        assert warning.get_fontsize() == plt.rcParams["font.size"]
        empty = axes[0, 1].texts[0]
        assert empty.get_color() == warning.get_color()
        assert "No validated" in empty.get_text()


@pytest.fixture
def clusters():
    from jinwu.cluster.cluster import ClusterAnalyzer
    rng = np.random.default_rng(19)
    return ClusterAnalyzer(np.r_[rng.normal(0, .2, (12, 4)), rng.normal(3, .2, (12, 4))])


def test_cluster_selection_uses_paper_styles(clusters):
    from sklearn.cluster import KMeans
    with plotstyle.style_context("mono"), plotstyle.paper_style(
        width=6, height=4, font_family="DejaVu Sans", font_size=12,
    ):
        assert clusters.find_optimal_clusters(max_k=3) == 2
        fig = plt.gcf()
        np.testing.assert_array_equal(fig.get_size_inches(), [6, 4])
        assert fig._suptitle is None
        for index, ax in enumerate(fig.axes):
            line = ax.lines[0]
            style = plotstyle.series_style(index)
            assert line.get_color() == style["color"]
            assert line.get_marker() == style["marker"]
            assert line.get_linestyle() == style["linestyle"]
            np.testing.assert_array_equal(line.get_xdata(), [2, 3])
        expected = [KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
                    .fit(clusters.scaled_data).inertia_ for k in (2, 3)]
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), expected)


@pytest.mark.parametrize("theme", ["dark", "mono"])
@pytest.mark.parametrize("render_scale", [1, 2])
def test_cluster_visualization_own_artists_follow_theme(clusters, theme, render_scale):
    from matplotlib.figure import Figure
    from sklearn.decomposition import PCA
    clusters.fit_predict(2)
    scaled = clusters.scaled_data.copy()
    labels = clusters.labels.copy()
    centers = clusters.kmeans_model.cluster_centers_.copy()
    pca = PCA(n_components=2)
    scores = pca.fit_transform(scaled)
    with plotstyle.style_context(theme), plotstyle.paper_style(
        width=6, height=4, font_family="DejaVu Sans", font_size=13,
        render_scale=render_scale,
    ):
        plt.rcParams["lines.markersize"] = 7 * render_scale
        fig = clusters.visualize_clusters()
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        centroid = ax.collections[-1]
        np.testing.assert_allclose(ax.collections[0].get_offsets(), scores)
        np.testing.assert_allclose(centroid.get_offsets(), pca.transform(centers))
        np.testing.assert_array_equal(clusters.scaled_data, scaled)
        np.testing.assert_array_equal(clusters.labels, labels)
        np.testing.assert_array_equal(clusters.kmeans_model.cluster_centers_, centers)
        palette = plotstyle.get_style()["palette"]
        assert {
            "figsize": tuple(fig.get_size_inches()),
            "centroid_color": tuple(centroid.get_facecolors()[0]),
            "centroid_area": tuple(centroid.get_sizes()),
            "title_color": to_rgba(ax.title.get_color()),
            "title_fontsize": ax.title.get_fontsize(),
        } == {
            "figsize": (6 * render_scale, 4 * render_scale),
            "centroid_color": to_rgba(palette["reference"]),
            "centroid_area": ((2 * plt.rcParams["lines.markersize"]) ** 2,),
            "title_color": to_rgba(palette["text"]),
            "title_fontsize": plt.rcParams["axes.titlesize"],
        }


def test_pca_scree_uses_theme_encoding(clusters):
    from sklearn.decomposition import PCA
    with plotstyle.style_context("mono"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        fig = clusters.visualize_pca_scree()
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        ax = fig.axes[0]
        bars, cumulative = plotstyle.series_style(0), plotstyle.series_style(1)
        assert ax.patches[0].get_hatch() == bars["hatch"]
        np.testing.assert_allclose(ax.patches[0].get_facecolor(), to_rgba(bars["color"], .7))
        assert ax.lines[0].get_color() == cumulative["color"]
        assert ax.lines[0].get_marker() == cumulative["marker"]
        assert ax.lines[0].get_linestyle() == cumulative["linestyle"]
        variance = PCA().fit(clusters.scaled_data).explained_variance_ratio_
        np.testing.assert_allclose([p.get_height() for p in ax.patches], variance)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.cumsum(variance))


@pytest.mark.parametrize("grouped", [False, True])
def test_pca_3d_keeps_scores_with_noncolor_markers(clusters, grouped):
    from sklearn.decomposition import PCA
    if grouped:
        clusters.fit_predict(2)
    with plotstyle.style_context("mono"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans",
    ):
        fig = clusters.visualize_clusters_3d()
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        scores = PCA(n_components=3).fit_transform(clusters.scaled_data)
        for index, line in enumerate(fig.axes[0].lines):
            style = plotstyle.series_style(index)
            assert line.get_color() == style["color"]
            assert line.get_marker() == style["marker"]
            assert line.get_markersize() == plt.rcParams["lines.markersize"]
            assert line.get_linestyle() == "None"
            expected = scores[clusters.labels == index] if grouped else scores
            np.testing.assert_allclose(np.array(line.get_data_3d()).T, expected)


@pytest.mark.parametrize("grouped", [False, True])
def test_biplot_own_arrows_follow_theme(clusters, grouped):
    from sklearn.decomposition import PCA
    if grouped:
        clusters.fit_predict(2)
    with plotstyle.style_context("dark"), plotstyle.paper_style(
        width=5, height=4, font_family="DejaVu Sans", font_size=13,
    ):
        fig = clusters.visualize_pca_biplot(top_features=2, scale_arrows=1.5)
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
        ax = fig.axes[0]
        pca = PCA(n_components=2).fit(clusters.scaled_data)
        scores = pca.transform(clusters.scaled_data)
        for arrow, text in zip(ax.patches, ax.texts):
            np.testing.assert_allclose(arrow.get_facecolor(),
                to_rgba(plotstyle.get_style()["palette"]["reference"], .6))
            assert arrow.get_linewidth() == plt.rcParams["lines.linewidth"]
            assert text.get_color() == plotstyle.get_style()["palette"]["text"]
            assert text.get_fontsize() == 13
            component = pca.components_[:, int(text.get_text())]
            expected = component * np.ptp(scores, axis=0) * .2 * 1.5
            np.testing.assert_allclose([arrow._dx, arrow._dy], expected)
        np.testing.assert_allclose(ax.collections[0].get_offsets(), scores)
