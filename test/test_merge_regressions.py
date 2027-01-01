"""Regression contracts for scientific and data failures fixed before beta -> master."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from shutil import which
import sys
from threading import Event
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import QTable, Table

from jinwu.spectral import fit
from jinwu.instruments.config import BATSurvey, GECAM, GBM, SwiftBATSurveyConfig, instrument
from jinwu.settings import UpperLimitConfig
from jinwu.ogip.data import EventData, LightcurveData, PhaData, RmfData
from jinwu.ogip.io import read_evt, read_pha, read_rmf, write_evt, write_pha, write_rmf
from jinwu.timing.binning import BayesianBlocksBinner, bayesian_blocks_exposure
from jinwu.ogip.operations import slice_pha
from jinwu.workflows.products import load_net_lightcurve
from jinwu.spectral.spectrum_prep import _stage_ancillary_file
from jinwu.time import Time
from jinwu.time import extract_time_interval
from jinwu.integrations.xselect import extract_image
from jinwu.integrations.xspec.session import xspec_session
from jinwu.gw.gracedb import normalize_superevent_id
from jinwu.gw.models import scalar_time
from jinwu.fermi.gbm.pipeline import _as_scalar_time
from jinwu.ftools.grouping_python import group_min_counts_python
from jinwu.fermi.gbm.subthreshold import GBMTargetedSearchConfig, GBMTargetedSearchInput, GBMTargetedSearchPipeline


def test_native_plotfit_closes_postscript_before_conversion(monkeypatch, tmp_path):
    from jinwu.plotting import plot

    class BufferedPlot:
        xAxis, xLog, yLog = "channel", False, False
        commands = ("color 2",)
        _device = "/null"

        @property
        def device(self):
            return self._device

        @device.setter
        def device(self, value):
            if self._device.endswith("/cps"):
                with Path(self._device.removesuffix("/cps")).open("ab") as handle:
                    handle.write(b"%%Trailer\n%%BoundingBox: 0 0 80 120\n%%EOF\n")
            self._device = value

        def __call__(self, *panels):
            assert panels == ("ldata", "ratio")
            assert len(self.device.split()) == 1
            Path(self.device.removesuffix("/cps")).write_bytes(
                b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: (atend)\n",
            )

    native = BufferedPlot()
    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(Plot=native))

    def fail_rasterization(path):
        assert path.read_bytes().endswith(b"%%EOF\n")
        raise OSError("Unable to locate Ghostscript on paths")

    monkeypatch.setattr(plot.Image, "open", fail_rasterization)
    outputdir = tmp_path / "with spaces"
    options = dict(backend="xspec", outputdir=outputdir, plottype="ldata_ratio", title="Native")
    ps_path, figure = plot.plotfit("source", "WXT", 1, "powerlaw", output_format="ps", **options)
    assert figure is None and ps_path.read_bytes().endswith(b"%%EOF\n")

    png_path = ps_path.with_suffix(".png")
    png_path.write_bytes(b"previous output")
    with pytest.raises(RuntimeError, match="Ghostscript"):
        plot.plotfit("source", "WXT", 1, "powerlaw", **options)
    assert png_path.read_bytes() == b"previous output"
    assert set(outputdir.iterdir()) == {ps_path, png_path}
    assert (native.device, native.xAxis, native.xLog, native.yLog, native.commands) == (
        "/null", "channel", False, False, ("color 2",),
    )


def test_matplotlib_plotfit_uses_log_energy_and_log_y_for_spectra_only(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt
    from jinwu.plotting import plot

    def plot_arrays(xspec, panel, *, model):
        item = {
            "x": np.array([1.0, 2.0]),
            "y": np.array([1.0, -2.0]) if model else np.array([-0.5, 0.5]),
            "xerr": np.array([0.1, 0.1]),
            "yerr": np.array([0.2, 0.2]),
        }
        if model:
            item["model"] = np.array([1.2, 1.8])
        return [item]

    monkeypatch.setitem(sys.modules, "xspec", SimpleNamespace(Plot=SimpleNamespace()))
    monkeypatch.setattr(plot, "_xspec_plot_arrays", plot_arrays)
    _, figure = plot.plotfit(
        "source", "WXT", 1, "powerlaw", plottype="ldata_eeufspec_eeuf_delchi_ratio",
        outputdir=tmp_path, output_format="", title="Y-axis scales",
    )
    try:
        assert all(ax.get_xscale() == "log" for ax in figure.axes)
        assert [ax.get_yscale() for ax in figure.axes] == ["log", "log", "log", "linear", "linear"]
        for ax in figure.axes[:3]:
            np.testing.assert_array_equal(ax.containers[0].lines[0].get_ydata(), [1.0])
            model = next(line for line in ax.lines if line.get_linestyle() == "-")
            np.testing.assert_array_equal(model.get_ydata(), [1.2, 1.8])
        np.testing.assert_array_equal(figure.axes[3].containers[0].lines[0].get_ydata(), [-0.5, 0.5])
    finally:
        plt.close(figure)


def test_fit_prepared_rejects_photon_index_max_below_initial_value(tmp_path):
    from jinwu.integrations.xspec.fit import fit_prepared

    with pytest.raises(ValueError, match="photon_index_max must be finite and at least 2"):
        fit_prepared(None, outdir=tmp_path, photon_index_max=1.5)


@pytest.mark.parametrize("initial", [-0.1, 5.1])
def test_prepared_parameter_rejects_either_limit_before_assignment(initial):
    from jinwu.integrations.xspec.prepare import _set_prepared_parameter_bounds

    original = [2.0, 0.01, -10.0, -9.0, 9.0, 10.0]
    parameter = SimpleNamespace(name="BreakE", values=original.copy())

    with pytest.raises(ValueError, match=r"BreakE.*\[0, 5\]"):
        _set_prepared_parameter_bounds(parameter, initial, 0.0, 5.0)

    assert parameter.values == original


def test_bxa_prior_rejects_limits_excluding_current_value():
    from jinwu.spectral.bxa_fit import _unify_soft_bounds

    original = [2.0, 0.01, -3.0, -2.0, 9.0, 10.0]
    parameter = SimpleNamespace(name="PhoIndex", values=original.copy())

    with pytest.raises(ValueError, match=r"PhoIndex.*\[3, 9\]"):
        _unify_soft_bounds(parameter, low=3.0)

    assert parameter.values == original


@pytest.mark.heasoft
@pytest.mark.parametrize("component_name", ["powerlaw", "zpowerlw"])
@pytest.mark.parametrize("upper", [2.0, 9.0, 20.0])
def test_prepared_photon_index_bounds_in_xspec(component_name, upper):
    xspec = pytest.importorskip("xspec")
    from jinwu.integrations.xspec.prepare import _configure_prepared_model

    xspec.AllModels.clear()
    try:
        model = xspec.Model(component_name)
        _configure_prepared_model(
            model, model_name=component_name, emin=0.5, emax=10.0, redshift=0.0,
            galactic_nh_1e22=None, freeze_galactic_nh=True, photon_index_max=upper,
        )
        initial, _, hard_low, soft_low, soft_high, hard_high = getattr(model, component_name).PhoIndex.values
        assert initial == 2.0
        assert (hard_low, soft_low, soft_high, hard_high) == pytest.approx((0.0, 0.0, upper, upper))
    finally:
        xspec.AllModels.clear()


def test_prepare_spectrum_replaces_stale_ancillary_link(tmp_path):
    old_source = tmp_path / "old" / "response.rmf"
    current_source = tmp_path / "current" / "response.rmf"
    staged_dir = tmp_path / "prepared"
    old_source.parent.mkdir(parents=True)
    current_source.parent.mkdir(parents=True)
    staged_dir.mkdir()
    old_source.write_bytes(b"old response")
    current_source.write_bytes(b"current response")
    staged = staged_dir / "response.rmf"
    staged.symlink_to(old_source)

    result = _stage_ancillary_file(
        staged_dir, current_source, name="response.rmf"
    )

    assert result == staged
    assert result.is_symlink()
    assert result.resolve() == current_source.resolve()


def test_met_utc_epochs_and_scalar_calendar_boundaries():
    assert Time(0, format="gecam").utc.isot == "2019-01-01T00:00:00.000"
    assert Time(0, format="hxmt").utc.isot == "2012-01-01T00:00:00.000"
    boundary = Time("2023-12-23T23:59:50", scale="utc").tt
    assert _as_scalar_time(boundary).datetime.hour == 23
    assert scalar_time(boundary).datetime.hour == 23


def test_swift_compatibility_label_uses_bundled_met_format(monkeypatch):
    monkeypatch.delitem(Time.FORMATS, "swift", raising=False)
    pha = SimpleNamespace(header={"TSTART": 100., "TSTOP": 200.})
    interval = extract_time_interval(pha, "BAT", time_format="swift")
    assert interval["start"].utc.isot == Time(100., format="swiftmet").utc.isot
    from jinwu.swift.bat.survey import _time_value, _time_utc_iso
    assert _time_value(interval["start"]) == pytest.approx(100.)
    assert _time_value(interval["start"].utc.isot) == pytest.approx(100., abs=.001)
    assert _time_utc_iso(100.) == interval["start"].utc.isot


@pytest.mark.parametrize("raw,canonical", [
    ("MS230615az", "MS230615az"),
    ("ts230615abc", "TS230615abc"),
    ("s230615az", "S230615az"),
])
def test_gracedb_id_preserves_lowercase_suffix(raw, canonical):
    assert normalize_superevent_id(raw) == canonical


def test_config_replace_and_science_defaults():
    policy = UpperLimitConfig()
    assert replace(policy, default_sigma=4).default_sigma == 4
    with pytest.raises(ValueError, match="empirical calibration_mode"):
        UpperLimitConfig(calibration="bootstrap", calibration_mode="empirical_global_search")
    selection = SwiftBATSurveyConfig(detthresh=9000)
    survey = SwiftBATSurveyConfig(detthresh=8000)
    bat = BATSurvey(survey=survey, selection=selection)
    assert bat.selection is selection and bat.survey is survey
    assert replace(GBM(detector="BGO_1"), group_min_counts=10).detector == "BGO_1"
    assert replace(GECAM(detector="GRD01", energy_range_keV=(10, 100)), group_min_counts=10).detector == "GRD01"
    wxt = instrument("WXT")
    wxt.response_type = "rsp"
    assert not wxt.response_requires_arf
    with pytest.raises(ValueError, match="energy_range"):
        wxt.energy_range_keV = (4, 0.5)
    for name, band, minimum in (
        ("WXT", (0.5, 4.0), 1), ("FXT", (0.3, 10.0), 3), ("GRM", (30.0, 5000.0), 5),
    ):
        spectrum = instrument(name).spectrum
        assert (spectrum.fit_energy_range_keV, spectrum.group_min_counts) == (band, minimum)
        assert (spectrum.group_channel_range, spectrum.channel_rule) == ("fit", "contained")


def test_slice_pha_keeps_ebounds_aligned():
    channels = np.arange(1, 7)
    pha = PhaData(path=Path("synthetic.pha"), header={}, meta=None, headers_dump=None,
                  channels=channels, counts=np.ones(6), exposure=10,
                  ebounds=(channels, channels.astype(float), channels.astype(float) + 1))
    selected = slice_pha(pha, ch_lo=3, ch_hi=4)
    np.testing.assert_array_equal(selected.ebounds[0], [3, 4])


def test_bayesian_block_bin_membership_conserves_counts(monkeypatch):
    import astropy.stats

    monkeypatch.setattr(astropy.stats, "bayesian_blocks", lambda *args, **kwargs: np.array([0., 1.5, 4.]))
    counts = np.array([10., 10., 20., 20.])
    lc = LightcurveData(path=Path("synthetic.lc"), time=np.arange(4) + .5,
                        value=counts, error=np.sqrt(counts), dt=1., exposure=4.,
                        is_rate=False, counts=counts, counts_err=np.sqrt(counts),
                        header={}, meta={}, headers_dump={}, columns=("TIME", "COUNTS"))
    binner = BayesianBlocksBinner()
    result = binner.fit(lc)
    assert result.counts.sum() == 60
    assert sum(map(len, binner.last_merged_indices)) == 4


def test_bayesian_blocks_exposure_matches_exhaustive_partitions():
    cases = [
        (np.array([5.0]), np.array([1.0]), 0.0),
        (np.array([0.0, 100.0]), np.ones(2), 0.0),
        (np.array([0.0, 100.0, 0.0]), np.ones(3), 20.0),
        (np.array([0.0, 100.0, 0.0, 100.0]), np.ones(4), 4.0),
        (np.array([1.0, 3.0, 11.0, 2.0]), np.ones(4), 6.0),
        (np.array([0.0, 5.0]), np.array([0.0, 1.0]), 0.0),
    ]

    def score(counts, exposure, edges, prior):
        total = 0.0
        for start, stop in zip(edges[:-1], edges[1:]):
            n_block = float(np.sum(counts[start:stop]))
            t_block = float(np.sum(exposure[start:stop]))
            if t_block == 0:
                assert n_block == 0
                fitness = 0.0
            else:
                fitness = n_block * np.log(n_block / t_block) if n_block > 0 else 0.0
            total += fitness - prior
        return total

    for counts, exposure, prior in cases:
        edges = bayesian_blocks_exposure(counts, exposure, ncp_prior=prior)
        assert edges[0] == 0
        assert edges[-1] == counts.size
        assert np.all(np.diff(edges) > 0)

        best_score = -np.inf
        n = counts.size
        for mask in range(1 << (n - 1)):
            interior = [i for i in range(1, n) if mask & (1 << (i - 1))]
            candidate = np.asarray([0, *interior, n], dtype=int)
            best_score = max(best_score, score(counts, exposure, candidate, prior))
        assert score(counts, exposure, edges, prior) == pytest.approx(best_score)


def test_bayesian_blocks_exposure_rejects_invalid_poisson_inputs():
    invalid_inputs = [
        ([-1.0], [1.0]),
        ([np.nan], [1.0]),
        ([1.0], [np.inf]),
        ([1.0], [0.0]),
        ([0.0], [-1.0]),
    ]
    for counts, exposure in invalid_inputs:
        with pytest.raises(ValueError):
            bayesian_blocks_exposure(counts, exposure)


def test_bayesian_blocks_binner_preserves_single_exposure_bin():
    counts = np.array([5.0])
    lc = LightcurveData(
        path=Path("single-bin.lc"), time=np.array([11.0]), value=counts,
        error=np.sqrt(counts), dt=2.0, exposure=2.0, is_rate=False,
        counts=counts, counts_err=np.sqrt(counts), bin_exposure=np.array([2.0]),
        bin_lo=np.array([10.0]), bin_hi=np.array([12.0]), bin_width=np.array([2.0]),
        header={}, meta={}, headers_dump={}, columns=("TIME", "COUNTS"),
    )
    binner = BayesianBlocksBinner(use_exposure=True)

    result = binner.fit(lc)

    assert len(result.time) == 1
    assert result.counts.sum() == pytest.approx(counts.sum())
    assert binner.last_edges == pytest.approx([10.0, 12.0])


def _min_counts_pha() -> PhaData:
    channels = np.arange(1, 7)
    counts = np.array([2.0, 3.0, 4.0, 1.0, 1.0, 1.0])
    return PhaData(
        path=Path("min-counts.pha"), channels=channels, counts=counts,
        stat_err=np.arange(1.0, 7.0), quality=np.array([0, 1, 0, 0, 3, 0]),
        exposure=20.0, ebounds=(channels, channels.astype(float), channels + 1.0),
        header={}, meta={"source": "synthetic"}, headers_dump={},
        columns=("CHANNEL", "COUNTS"),
    )


def test_ftgrouppha_preserves_loadmin_tail_and_quality_semantics():
    pha = _min_counts_pha()

    grouped = group_min_counts_python(pha, min_counts=5)

    np.testing.assert_array_equal(grouped.channels, [1, 3, 5, 6])
    np.testing.assert_allclose(grouped.counts, [5.0, 5.0, 1.0, 1.0])
    np.testing.assert_allclose(grouped.stat_err, np.sqrt([5.0, 5.0, 1.0, 1.0]))
    np.testing.assert_array_equal(grouped.quality, [1, 0, 2, 2])
    assert grouped.ebounds is pha.ebounds
    assert grouped.meta is pha.meta


def test_ftgrouppha_keeps_incomplete_tail_channels_separate():
    pha = _min_counts_pha()

    grouped = group_min_counts_python(pha, min_counts=100)

    np.testing.assert_array_equal(grouped.channels, pha.channels)
    np.testing.assert_allclose(grouped.counts, pha.counts)
    np.testing.assert_array_equal(grouped.quality, [2, 2, 2, 2, 2, 2])


@pytest.mark.heasoft
def test_pha_group_uses_current_channels_and_preserves_in_memory_values(tmp_path):
    import shutil

    if not shutil.which("ftgrouppha"):
        pytest.skip("Set up HEASoft to test PHA grouping")
    path = tmp_path / "full.pha"
    pha = _min_counts_pha()
    pha.header["POISSERR"] = False
    write_pha(pha, path)
    original = path.read_bytes()

    class CustomPha(PhaData):
        pass

    from jinwu.io.spectrum import read_spectrum

    current = read_spectrum(path, CustomPha).slice(ch_lo=1, ch_hi=4)
    current.counts[:] = [7.0, 4.0, 2.0, 3.0]
    current.stat_err[0] = 1.23456789012345
    grouped = current.group("min", 5)
    assert isinstance(grouped, CustomPha)
    np.testing.assert_array_equal(grouped.channels, current.channels)
    np.testing.assert_array_equal(grouped.counts, current.counts)
    np.testing.assert_array_equal(grouped.stat_err, current.stat_err)
    np.testing.assert_array_equal(grouped.grouping, [1, 1, -1, 1])
    np.testing.assert_array_equal(grouped.quality, [0, 1, 0, 2])
    for actual, expected in zip(grouped.ebounds, current.ebounds):
        np.testing.assert_array_equal(actual, expected)
    assert path.read_bytes() == original
    assert not hasattr(current, "rebin")
    with pytest.raises(ValueError, match="ftrbnpha"):
        current.group_python(min_counts=5, rebin=True)


def test_gbm_effective_time_uses_full_windows(tmp_path, monkeypatch):
    import jinwu.fermi.gbm.subthreshold.pipeline as pipeline_module
    import jinwu.fermi.gbm.subthreshold.search as search_module

    config = GBMTargetedSearchConfig(min_duration=1.024 * u.s, max_duration=1.024 * u.s,
                                     num_steps=8, search_interval=[0, 2] * u.s)
    inp = GBMTargetedSearchInput(target_id="test", root=tmp_path / "data",
                                 output_root=tmp_path / "out", trigger_time="2017-08-17T12:41:04.429126",
                                 template_root=tmp_path / "templates")
    pipe = GBMTargetedSearchPipeline(inp, config=config)
    pipe.workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline_module.PreparedSearchData, "open", lambda _: object())
    monkeypatch.setattr(pipeline_module, "MeasuredHistory", lambda _: object())
    table = QTable({"tstart": [0., .128, .256] * u.s,
                    "duration": [1.024] * 3 * u.s,
                    "atmospheric_response": [True] * 3,
                    "loglr": [1., 1., 1.], "prior_loglr": [1., 1., 1.]})
    monkeypatch.setattr(search_module, "run_search_grid", lambda *args, **kwargs: (table, {"failed_windows": []}))
    monkeypatch.setattr(search_module, "select_search_candidates", lambda tab, **kwargs: (tab[:1], ["kept"] * len(tab)))
    context = {"background": SimpleNamespace(outputs={"prepared": "stub"}, data={"quality_passed": True}),
               "data": SimpleNamespace(data={"poshist": []})}
    stage = pipe._stage_search(context)
    intervals = stage.data["effective_intervals_met"]
    assert len(intervals) == 1
    assert intervals[0][1] - intervals[0][0] == pytest.approx(1.280)


def test_event_timezero_survives_write_read(tmp_path):
    evt = EventData(path=tmp_path / "original.evt", header={"TIMEZERO": 0.0}, meta=None, headers_dump=None,
                    time=np.array([0., 1.]), timezero=100., x=np.array([2., 3.]), y=np.array([4., 5.]))
    path = tmp_path / "roundtrip.evt"
    write_evt(evt, path)
    out = read_evt(path)
    np.testing.assert_allclose(out.time + out.timezero, [100., 101.])
    with fits.open(path) as hdus:
        assert hdus["EVENTS"].header["TIMEZERO"] == 100.


def test_rate_only_pha_does_not_relabel_rates_as_counts(tmp_path):
    pha = PhaData(path=Path("synthetic.pha"), header={"EXPOSURE": float("nan")}, meta=None,
                  headers_dump=None, channels=np.array([1, 2]), counts=np.array([.2, .3]),
                  rate=np.array([.2, .3]), exposure=float("nan"))
    path = tmp_path / "rate.pha"
    write_pha(pha, path)
    with fits.open(path) as hdus:
        names = hdus["SPECTRUM"].columns.names
        assert "RATE" in names and "COUNTS" not in names
        assert "EXPOSURE" not in hdus["SPECTRUM"].header


def test_rmf_first_channel_keyword_follows_actual_column(tmp_path):
    rmf = RmfData(path=Path("synthetic.rmf"), header={}, meta=None, headers_dump=None,
                  energ_lo=np.array([1.]), energ_hi=np.array([2.]),
                  f_chan=np.array([np.array([1])], dtype=object),
                  n_chan=np.array([np.array([2])], dtype=object),
                  matrix=np.array([np.array([.5, .5])], dtype=object), tlmin=1,
                  channel=np.array([1, 2]), e_min=np.array([1., 1.]), e_max=np.array([2., 2.]))
    path = tmp_path / "response.rmf"
    write_rmf(rmf, path)
    with fits.open(path) as hdus:
        mat = hdus["MATRIX"]
        assert mat.columns.names[2] == "F_CHAN"
        assert mat.header["TLMIN3"] == 1
        assert "TLMIN4" not in mat.header


def test_ogip_preparation_uses_full_response_once(tmp_path):
    from jinwu.spectral.spectrum_prep import prepare_ogip_spectrum

    source, response, series = (tmp_path / name for name in ("source.pha", "matrix.rsp", "series.rsp"))
    pha = _min_counts_pha()
    write_pha(pha, source)
    region = fits.BinTableHDU.from_columns([
        fits.Column(name="X", format="PE()", array=[[10.0, 12.0]]),
    ], name="REGION")
    with fits.open(source, mode="append") as hdus:
        hdus.append(region)
    channels, lower, upper = pha.ebounds
    matrix = fits.BinTableHDU.from_columns([
        fits.Column(name="ENERG_LO", format="E", unit="keV", array=[1.0]),
        fits.Column(name="ENERG_HI", format="E", unit="keV", array=[7.0]),
        fits.Column(name="N_GRP", format="I", array=[1]),
        fits.Column(name="F_CHAN", format="I", array=[1]),
        fits.Column(name="N_CHAN", format="I", array=[6]),
        fits.Column(name="MATRIX", format="6E", unit="cm2", array=[[10.0] * 6]),
    ], name="MATRIX")
    matrix.header.update(HDUCLAS3="FULL", DETCHANS=6, TLMIN4=1)
    ebounds = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="J", array=channels),
        fits.Column(name="E_MIN", format="E", unit="keV", array=lower),
        fits.Column(name="E_MAX", format="E", unit="keV", array=upper),
    ], name="EBOUNDS")
    primary = fits.PrimaryHDU()
    primary.header["DRM_NUM"] = 2
    fits.HDUList([primary, matrix, ebounds]).writeto(response)
    fits.HDUList([primary, matrix, ebounds, matrix.copy()]).writeto(series)
    output = tmp_path / "prepared"
    settings = dict(outdir=output, instrument="TEST", energy_range=[1.0, 7.0] * u.keV, source_poisson=True)
    arf = tmp_path / "separate.arf"
    fits.PrimaryHDU().writeto(arf)
    with pytest.raises(ValueError, match="already includes effective area"):
        prepare_ogip_spectrum(source, response=response, arf=arf, **settings)
    with pytest.raises(ValueError, match="Select a single response"):
        prepare_ogip_spectrum(source, response=series, **settings)
    assert not output.exists()

    prepared = prepare_ogip_spectrum(source, response=response, **settings)
    assert prepared.arf is None
    assert prepared.rmf.read_bytes() == response.read_bytes()
    with fits.open(prepared.grouped_pha, checksum=True) as hdus:
        assert hdus["SPECTRUM"].header["ANCRFILE"] == "NONE"
        np.testing.assert_array_equal(hdus["REGION"].data["X"][0], [10.0, 12.0])


def test_rmf_ebounds_without_accessing_matrix_data(tmp_path, monkeypatch):
    matrix = fits.BinTableHDU.from_columns([
        fits.Column(name="ENERG_LO", format="E", array=[0.5]),
        fits.Column(name="ENERG_HI", format="E", array=[1.5]),
        fits.Column(name="MATRIX", format="2E", array=[[0.25, 0.75]]),
    ], name="SPECRESP MATRIX")
    ebounds = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="I", array=[1, 2]),
        fits.Column(name="E_MIN", format="E", array=[0.5, 1.0]),
        fits.Column(name="E_MAX", format="E", array=[1.0, 1.5]),
    ], name="EBOUNDS")
    path = tmp_path / "response.rmf"
    fits.HDUList([fits.PrimaryHDU(), matrix, ebounds]).writeto(path)
    full = read_rmf(path)
    assert full.matrix_loaded
    np.testing.assert_array_equal(full.matrix, [[0.25, 0.75]])

    original_data = fits.BinTableHDU._get_tbdata

    def bounds_data(hdu):
        assert hdu.name != "SPECRESP MATRIX"
        return original_data(hdu)

    monkeypatch.setattr(fits.BinTableHDU, "_get_tbdata", bounds_data)
    response = read_rmf(path, read_matrix=False)
    assert not response.matrix_loaded
    assert not response.matrix.size
    for field in ("channel", "e_min", "e_max"):
        np.testing.assert_array_equal(getattr(response, field), getattr(full, field))
    with pytest.raises(ValueError, match="requires read_matrix=True"):
        write_rmf(response, tmp_path / "incomplete.rmf")


@pytest.mark.heasoft
def test_fits_row_filter_preserves_other_hdus_and_checksums(tmp_path):
    from jinwu.ftools.fits_files import copy_fits

    if not all(which(tool) for tool in ("ftcopy", "ftchecksum")):
        pytest.skip("HEASoft ftcopy and ftchecksum are required")
    events = fits.BinTableHDU.from_columns([
        fits.Column(name="PI", format="I", array=[10, 30]),
    ], name="EVENTS")
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name="START", format="D", array=[10.0]),
        fits.Column(name="STOP", format="D", array=[20.0]),
    ], name="GTI")
    path = tmp_path / "original.evt"
    fits.HDUList([fits.PrimaryHDU(), events, gti]).writeto(path, checksum=True)
    output = copy_fits(path, tmp_path / "filtered.evt.gz", hdu="EVENTS", row_filter="PI > 20")
    with fits.open(path) as source, fits.open(output) as filtered:
        np.testing.assert_array_equal(source["EVENTS"].data["PI"], [10, 30])
        np.testing.assert_array_equal(filtered["EVENTS"].data["PI"], [30])
        np.testing.assert_array_equal(filtered["GTI"].data, source["GTI"].data)
        assert all(hdu.verify_checksum() == hdu.verify_datasum() == 1 for hdu in filtered)


def test_filtered_event_image_uses_selected_rows():
    event = EventData(path=None, header={}, meta=None, headers_dump=None,
                      time=np.array([0., 1., 2.]), x=np.array([1., 2., 3.]), y=np.array([1., 2., 3.]))
    image, _, _ = extract_image(event, bins=(4, 4), tmin=1, tmax=2)
    assert image.sum() == 2


def test_net_lightcurve_fits_uppercase_metadata(tmp_path):
    t = Table()
    for name in ("time", "bin_width", "fractional_exposure", "source_rate", "source_error",
                 "background_rate", "background_error", "net_rate", "net_error"):
        t[name] = [1.0]
    t.meta["ALPHA"] = 0.2
    t.meta["TIMEZERO"] = 100.0
    path = tmp_path / "net.fits"
    t.write(path)
    result = load_net_lightcurve(path)
    assert result.alpha == 0.2 and result.timezero == 100.0


def test_lightcurve_invalid_errors_are_rejected_without_mutation():
    from jinwu.timing.fit import LightcurveFitter
    errors = np.array([0., 1., 1.])
    fitter = LightcurveFitter((np.arange(3.), np.array([0., 1., 2.]), errors))
    with pytest.raises(ValueError, match='positive measurement errors'):
        fitter.fit('linear')
    np.testing.assert_array_equal(errors, [0., 1., 1.])


def test_astropy_fit_reports_evaluation_limit_as_failure():
    from astropy.modeling import models
    from jinwu.timing.fit import LightcurveFitter
    time = np.linspace(.1, 10., 40)
    values = 5 * np.exp(-time / 2.)
    fitter = LightcurveFitter((time, values, np.full(40, .1)))
    result = fitter.fit(models.Exponential1D, p0=[1., -20.], fitter_method='trf', maxiter=1)
    assert not result.success
    assert np.all(np.isnan(result.errors))


@pytest.mark.parametrize('delta', [1., 3., 2.706])
def test_xspec_error_delta_is_always_a_real_literal(delta):
    from jinwu.integrations.xspec.results import _prepared_error_parameters
    model = SimpleNamespace(componentNames=['powerlaw'], powerlaw=SimpleNamespace(
        parameterNames=['PhoIndex', 'norm'],
        PhoIndex=SimpleNamespace(index=1, frozen=False, link=''),
        norm=SimpleNamespace(index=2, frozen=False, link='')))
    command = _prepared_error_parameters(model, delta_stat=delta)
    token = command.split()[0]
    assert '.' in token
    assert float(token) == delta


def test_sparse_rmf_mapping_handles_subset_duplicate_and_invalid_channels():
    from scipy.sparse import csr_matrix
    from jinwu.ftools.rmf_mapping import map_channels_to_energy
    matrix = np.array([[1., 0., 0.], [1., 1., 0.], [0., 1., 1.], [0., 0., 0.]])
    channels = np.array([2, 0, 2, 3, -1, 4])
    sparse = map_channels_to_energy(csr_matrix(matrix), np.array([1., 2., 3.]), channels)
    dense = map_channels_to_energy(matrix, np.array([1., 2., 3.]), channels, prefer_sparse=False)
    np.testing.assert_allclose(sparse, [2.5, 1., 2.5, np.nan, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(sparse, dense, equal_nan=True)


def test_ftselect_preserves_boolean_precedence_and_chained_comparisons():
    from jinwu.ftools.ftselect import expression_to_mask
    ev = SimpleNamespace(time=np.arange(4.), pha=np.array([0, 10, 20, 30]))
    np.testing.assert_array_equal(expression_to_mask(ev, 'PHA>5 && PHA<25 || PHA==0'), [1, 1, 1, 0])
    np.testing.assert_array_equal(expression_to_mask(ev, '!(5 < PHA < 25)'), [1, 0, 0, 1])
    np.testing.assert_array_equal(expression_to_mask(ev, 'TIME >= 1e0 && PHA / 10 < 3'), [0, 1, 1, 0])
    with pytest.raises(ValueError, match='Unsupported'):
        expression_to_mask(ev, 'PHA.__class__')


def test_teldef_alignment_is_invertible_for_tilted_detector():
    from scipy.spatial.transform import Rotation
    from jinwu.ftools.teldef import Teldef
    teldef = Teldef()
    teldef.align = Rotation.from_euler('xyz', [.05, -.02, .1], degrees=True).as_matrix()
    teldef.focal_length = 3500.
    teldef.det_xscl, teldef.det_yscl = .04, .04
    teldef.optaxis = (300., 300.)
    for ra, dec in [(50., 30.), (50.1, 30.1), (49.9, 29.9)]:
        pixels = teldef.sky_to_det_with_pointing(ra, dec, 50., 30.)
        recovered = teldef.det_to_sky_with_pointing(*pixels, 50., 30.)
        np.testing.assert_allclose(recovered, [ra, dec], rtol=0, atol=1e-10)


@pytest.mark.parametrize('index', range(12))
def test_gbm_fits_detector_aliases_are_zero_based(index):
    from jinwu.fermi.gbm.response import _normalise_detector
    assert _normalise_detector(f'NAI_{index:02d}') == (f'n{index:x}', index)
    assert _normalise_detector('BGO_0') == ('b0', 12)
    assert _normalise_detector('BGO_1') == ('b1', 13)


@pytest.mark.parametrize('keyword', ['BACKFILE', 'ANCRFILE', 'RESPFILE'])
def test_explicit_missing_spectrum_link_does_not_select_another_candidate(keyword):
    from jinwu.instruments.ep import _choose_related
    source = SimpleNamespace(path=Path('source.pha'), header={keyword: 'missing.fits'})
    candidate = SimpleNamespace(path=Path('another.fits'))
    diagnostics = []
    assert _choose_related(source, [candidate], relation=keyword, label='auxiliary', diagnostics=diagnostics) is None
    assert 'references missing' in diagnostics[0]
    source.header = {}
    assert _choose_related(source, [candidate], relation=keyword, label='auxiliary', diagnostics=[]) is candidate


@pytest.mark.parametrize('unit,scale', [('h', 3600), ('hr', 3600), ('ks', 1000), ('d', 86400), ('ms', .001)])
def test_bat_timeunit_is_explicit(unit, scale):
    from jinwu.swift.bat.survey import _timeunit_scale
    assert _timeunit_scale(unit) == scale
    with pytest.raises(ValueError, match='TIMEUNIT'):
        _timeunit_scale('fortnight')


@pytest.mark.parametrize('unit,scale', [('h', 3600.), ('ks', 1000.), ('s', 1.)])
def test_bat_gti_timeunit_and_timezero_are_scaled_together(tmp_path, unit, scale):
    from jinwu.swift.bat.survey import read_gti_intervals
    table = fits.BinTableHDU.from_columns([
        fits.Column(name='START', format='D', array=[1.]),
        fits.Column(name='STOP', format='D', array=[2.]),
    ])
    table.header['TIMEUNIT'] = unit
    table.header['TIMEZERO'] = 10.
    path = tmp_path / 'time.gti'
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    assert read_gti_intervals(path) == ((11.*scale, 12.*scale),)


def test_mosaic_missing_source_never_uses_pointing_catalog(tmp_path, monkeypatch):
    import jinwu.swift.bat.survey as survey
    mosaic = tmp_path / 'sources_tot.cat'
    member = tmp_path / 'point_123' / 'sources.cat'
    mosaic.touch()
    member.parent.mkdir()
    member.touch()
    visited = []
    def read(path, **kwargs):
        visited.append(path)
        if path == mosaic:
            return []
        pytest.fail('member pointing catalog must not determine mosaic detection')
    monkeypatch.setattr(survey, 'read_bat_survey_rates', read)
    result = survey._mosaic_source_measurements(tmp_path, source_name='absent', detection_threshold=5.)
    assert visited == [mosaic]
    assert result[0]['status'] == 'not_detected'


def test_extract_exposure_tracks_selected_time_and_empty_energy_band():
    from jinwu.ftools.fextract import extract
    from jinwu.ogip.operations import estimate_exposure_from_eventdata

    ev = EventData(path=Path('synthetic.evt'), time=np.array([1., 3., 6., 8.]),
                   pi=np.array([20, 30, 40, 50]), channel=None,
                   gti_start=np.array([0., 5.]), gti_stop=np.array([4., 10.]),
                   header={}, meta=None, columns=(), headers_dump={})
    pha = extract(ev, tmin=2., tmax=7.)
    assert pha.exposure == 4.
    assert pha.counts.sum() == 2
    empty = extract(ev, tmin=2., tmax=7., ch_min=100)
    assert empty.exposure == 4.
    assert len(empty.channels) == 0
    fixed = extract(ev, tmin=2., tmax=7., ch_min=100, nbins=128)
    assert len(fixed.channels) == 128 and fixed.counts.sum() == 0


@pytest.mark.parametrize('bad_map', [[-1, 0], [0, .5], [0, np.nan], [[0, 1]]])
def test_rmf_rebin_rejects_invalid_channel_or_row_maps(bad_map):
    from jinwu.ftools.ftrbnrmf import rebin_rmf
    with pytest.raises(ValueError, match='channel_map'):
        rebin_rmf(np.eye(2), bad_map)
    with pytest.raises(ValueError, match='row_map'):
        rebin_rmf(np.eye(2), [0, 1], row_map=bad_map)


def test_cached_fits_requires_all_data_blocks(tmp_path):
    from jinwu.fermi.gbm.pipeline import _is_valid_fits
    good = tmp_path / 'complete.fit'
    table = fits.BinTableHDU.from_columns([fits.Column(name='TIME', format='D', array=np.arange(1000.))])
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(good)
    assert _is_valid_fits(good)
    truncated = tmp_path / 'truncated.fit'
    truncated.write_bytes(good.read_bytes()[:-2880])
    assert not _is_valid_fits(truncated)
    empty = tmp_path / 'primary.fit'
    fits.PrimaryHDU().writeto(empty)
    assert not _is_valid_fits(empty)


def test_grppha_exit_zero_fatal_and_empty_output_are_failures(tmp_path):
    from jinwu.ftools.grppha_hsp import _grppha_output_error
    output = tmp_path / 'grouped.pha'
    fits.PrimaryHDU().writeto(output)
    assert _grppha_output_error(output, 0, 'UPDPHA: FATAL ERROR') is not None
    assert _grppha_output_error(output, 0, 'grppha: INCOMPLETE EXECUTION') is not None
    assert _grppha_output_error(output, 0, '') is not None


def test_stmag_is_not_silently_treated_as_vega():
    from jinwu.photometry import FilterInfo, Magnitude
    filt = FilterInfo('test', 5000*u.AA, 1000*u.AA, 3000*u.Jy)
    with pytest.raises(ValueError, match='STmag'):
        filt * (20*u.STmag)
    with pytest.raises(ValueError, match='STmag'):
        Magnitude(20*u.STmag, filt)


@pytest.mark.parametrize('interval', [(0, 1), [0, np.nan]*u.s, [1, 0]*u.s, [0, 1, 2]*u.s])
def test_tte_reader_rejects_bad_interval_before_opening_data(interval):
    from jinwu.fermi.gbm.tte import read_detector_events
    with pytest.raises((ValueError, TypeError)):
        read_detector_events([], Time(0, format='fermi'), interval)


@pytest.mark.parametrize('invalid', ['shifted', 'nonfinite', 'negative_area'])
def test_response_compatibility_checks_arf_physical_grid(invalid):
    from jinwu.ogip.validation import check_response_compatibility
    pha = SimpleNamespace(path=Path('s.pha'), channels=np.arange(2))
    rmf = SimpleNamespace(tlmin=0, det_chans=2, energ_lo=np.array([.1, .2]), energ_hi=np.array([.2, .3]))
    arf = SimpleNamespace(energ_lo=rmf.energ_lo.copy(), energ_hi=rmf.energ_hi.copy(), specresp=np.array([10., 20.]))
    assert check_response_compatibility(pha, rmf, arf=arf).ok
    if invalid == 'shifted':
        arf.energ_lo += .01
        arf.energ_hi += .01
    elif invalid == 'nonfinite':
        arf.energ_lo[0] = np.nan
    else:
        arf.specresp[0] = -1
    report = check_response_compatibility(pha, rmf, arf=arf)
    assert not report.ok
    assert report.errors()[0].code == 'INCOMPATIBLE_ARF'


def test_galactic_absorption_is_shared_across_model_groups():
    from jinwu.integrations.xspec.prepare import _link_default_prepared_model_groups
    ref = SimpleNamespace(componentNames=['TBabs'], TBabs=SimpleNamespace(nH=SimpleNamespace(index=1, frozen=False)))
    second = SimpleNamespace(componentNames=['TBabs'], TBabs=SimpleNamespace(nH=SimpleNamespace(index=4, frozen=False)))
    _link_default_prepared_model_groups([ref, second])
    assert second.TBabs.nH.link is ref.TBabs.nH


@pytest.mark.parametrize('freeze', [False, True])
def test_galactic_absorption_freeze_honored_without_replacing_initial_value(freeze):
    from jinwu.integrations.xspec.prepare import _configure_prepared_model
    nh = SimpleNamespace(frozen=not freeze, values=[.2])
    model = SimpleNamespace(TBabs=SimpleNamespace(nH=nh))
    _configure_prepared_model(model, model_name='tbabs*powerlaw', emin=.3, emax=10.,
                              redshift=0., galactic_nh_1e22=None, freeze_galactic_nh=freeze)
    assert model.TBabs.nH is nh
    assert nh.values == [.2]
    assert nh.frozen is freeze


def test_bat_sao_fallback_when_optional_backend_missing(monkeypatch):
    import jinwu.swift.bat.bat_observation as mod
    monkeypatch.setattr(mod, 'BatSao', None)
    observation = mod.BATObservation()
    calls = []
    monkeypatch.setattr(observation, '_load_from_attitude', calls.append)
    with pytest.warns(UserWarning, match='Attitude'):
        observation._load_from_sao('observation.sao')
    assert calls == ['observation.sao']


def test_netdata_rejects_misaligned_absolute_time_and_bin_width():
    from jinwu.ogip.datasets import netdata
    def curve(time, width=1., origin=0.):
        return LightcurveData(path=Path('synthetic.lc'), time=np.asarray(time), value=np.ones(3),
                              error=np.ones(3), dt=width, is_rate=False, timezero=origin,
                              header={}, meta={}, headers_dump={}, columns=('TIME', 'COUNTS'))
    src = curve(np.arange(3.) + 100000.5)
    with pytest.raises(ValueError, match='align'):
        netdata(src, curve(src.time + .9), ratio=1.)
    with pytest.raises(ValueError, match='TIMEZERO'):
        netdata(src, curve(src.time, origin=1.), ratio=1.)
    with pytest.raises(ValueError, match='align'):
        netdata(src, curve(src.time, width=2.), ratio=1.)
    np.testing.assert_array_equal(netdata(src, curve(src.time), ratio=1.).value, np.zeros(3))


def test_cflux_coverage_uses_actual_xspec_group_edges():
    from jinwu.integrations.xspec.results import _record_energy_coverage

    spectra = [SimpleNamespace(energies=[(0.5, 0.9), (0.9, 1.28)]),
               SimpleNamespace(energies=[(0.8, 1.2), (1.2, 3.0)])]
    result = {}
    _record_energy_coverage(result, spectra, ["short", "full"], (0.8, 3.0))
    assert result["noticed_energy_ranges"]["short"] == {"emin": 0.5, "emax": 1.28}
    assert result["cflux_extrapolated_spectra"] == ["short"]
    edge = SimpleNamespace(energies=[(float(np.float32(.7)), float(np.float32(1.4)))])
    _record_energy_coverage(result, [edge], ["native"], (.7, 1.4))
    assert result["cflux_extrapolated_spectra"] == []
    _record_energy_coverage(result, [edge], ["native"], (.7, 1.401))
    assert result["cflux_extrapolated_spectra"] == ["native"]


@pytest.mark.parametrize('flux_failure', [False, True])
def test_bxa_flux_chain_restores_model_even_on_failure(flux_failure):
    from jinwu.spectral.bxa_fit import _create_flux_chain_at_best_fit
    class Solver:
        current = 'best'
        def create_flux_chain(self, spectrum, erange):
            self.current = 'posterior_sample'
            if flux_failure:
                raise RuntimeError('flux evaluation failed')
            return np.array([1., 2.])
        def set_best_fit(self):
            self.current = 'best'
    solver = Solver()
    messages = []
    chain = _create_flux_chain_at_best_fit(solver, None, '.3 5.', messages)
    assert solver.current == 'best'
    assert bool(messages) == flux_failure
    if flux_failure:
        assert chain is None
    else:
        np.testing.assert_array_equal(chain, [1., 2.])


def test_ds9_exclusions_and_four_parameter_ellipse(tmp_path):
    from jinwu.ogip.data import EventData
    from jinwu.ftools.region import parse_ds9_region_file, apply_region_mask_to_events, points_in_shape
    path = tmp_path/'mask.reg'
    path.write_text('physical\ncircle(10,10,4)\n-circle(10,10,1)\nellipse(20,20,3,2)\n')
    shapes = parse_ds9_region_file(path)
    assert shapes[1]['include'] is False
    assert shapes[2]['angle'] == 0
    assert shapes[2]['x'] == 20
    np.testing.assert_array_equal(points_in_shape(np.array([20,0]),np.array([20,0]),shapes[2]),[True,False])
    ev = EventData(path=Path('dummy.evt'),time=np.arange(4.),x=np.array([10,12,20,30]),y=np.array([10,10,20,30]),pi=np.arange(4),channel=None,gti_start=None,gti_stop=None,header={},meta=None,columns=(),headers_dump={})
    selected = apply_region_mask_to_events(ev, shapes)
    np.testing.assert_array_equal(selected.pi,[1,2])
    np.testing.assert_array_equal(apply_region_mask_to_events(ev,[shapes[1]]).pi,[1,2,3])


def test_ds9_sexagesimal_and_coordinate_header(tmp_path):
    from jinwu.ftools.region import parse_ds9_region_file
    path=tmp_path/'sky.reg'
    path.write_text("fk5\ncircle(12:30:00,-30:00:00,2')\n")
    shape,=parse_ds9_region_file(path)
    assert shape['coordsys']=='fk5'
    assert shape['x']==pytest.approx(187.5,abs=1e-12)
    assert shape['y']==-30
    assert shape['r_unit']=='arcmin'
    assert shape['r']==2


@pytest.mark.parametrize('size',['0.01',"0.6'",'36"'])
def test_ds9_sky_size_equivalent_units(tmp_path,size,monkeypatch):
    from astropy.wcs import WCS
    from jinwu.ogip.data import EventData
    from jinwu.ftools.region import parse_ds9_region_line, apply_region_mask_to_events
    import jinwu.ftools.teldef as td
    wcs=WCS(naxis=2)
    wcs.wcs.crpix=[11,11];wcs.wcs.crval=[100,20];wcs.wcs.cdelt=[-.01,.01];wcs.wcs.ctype=['RA---TAN','DEC--TAN']
    table=fits.BinTableHDU.from_columns([fits.Column(name='TIME',format='D',array=[0,1,2])])
    table.header.update(wcs.to_header())
    path=tmp_path/'sky.evt';fits.HDUList([fits.PrimaryHDU(),table]).writeto(path)
    ev=EventData(path=path,time=np.arange(3.),x=np.array([10,10.5,12]),y=np.array([10,10,10]),pi=np.arange(3),channel=None,gti_start=None,gti_stop=None,header={},meta=None,columns=(),headers_dump={})
    monkeypatch.setattr(td,'find_teldef_from_event',lambda ev:None)
    selected=apply_region_mask_to_events(ev,[parse_ds9_region_line(f'fk5;circle(100,20,{size})')])
    np.testing.assert_array_equal(selected.pi,[0,1])



def test_file_ftgrouppha_keeps_input_metadata_and_quality(tmp_path, monkeypatch):
    from jinwu.integrations import heasoft_grouping

    source, output = tmp_path / "source.pha", tmp_path / "output.pha"
    columns = [
        fits.Column(name="CHANNEL", format="I", array=[1, 2, 3, 4]),
        fits.Column(name="COUNTS", format="J", array=[1, 4, 3, 1]),
        fits.Column(name="QUALITY", format="I", array=[0, 0, 0, 2]),
    ]
    spectrum = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    spectrum.header["EXPOSURE"] = 1.2345678901234567
    spectrum.header["BACKSCAL"] = 0.01234
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name="START", format="D", array=[0.1]),
        fits.Column(name="STOP", format="D", array=[1.4]),
    ], name="GTI")
    fits.HDUList([fits.PrimaryHDU(), spectrum, gti]).writeto(source)
    original_bytes = source.read_bytes()
    monkeypatch.setattr(heasoft_grouping.shutil, "which", lambda name: "/hea/bin/" + name)

    def run(args, **kwargs):
        assert args[0] == "/hea/bin/ftgrouppha"
        assert {"grouptype=min", "minchannel=2", "maxchannel=3"} <= set(args)
        masked = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("infile=")))
        assert masked != source
        np.testing.assert_array_equal(fits.getdata(masked, "SPECTRUM")["QUALITY"], [5, 0, 0, 2])
        private_pfiles = Path(kwargs["env"]["PFILES"].split(";")[0])
        assert private_pfiles.is_dir() and private_pfiles.parent.parent == tmp_path
        raw_output = next(arg.split("=", 1)[1] for arg in args if arg.startswith("outfile="))
        flags = fits.Column(name="GROUPING", format="I", array=[1, 1, -1, 1])
        tool_spectrum = fits.BinTableHDU.from_columns(columns + [flags], name="SPECTRUM")
        tool_spectrum.header["EXPOSURE"] = 1.2346
        fits.HDUList([fits.PrimaryHDU(), tool_spectrum]).writeto(raw_output)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(heasoft_grouping.subprocess, "run", run)
    result = heasoft_grouping.ftgrouppha(source, output, 5, channel_range=(2, 3), rmf="dir/resp.rmf")
    assert result["success"] and result["backend"] == "ftgrouppha"
    assert source.read_bytes() == original_bytes
    with fits.open(source) as before, fits.open(output, checksum=True) as after:
        assert after["SPECTRUM"].header["EXPOSURE"] == before["SPECTRUM"].header["EXPOSURE"]
        assert after["SPECTRUM"].header["BACKSCAL"] == before["SPECTRUM"].header["BACKSCAL"]
        assert after["SPECTRUM"].header["RESPFILE"] == "resp.rmf"
        np.testing.assert_array_equal(after["SPECTRUM"].data["COUNTS"], [1, 4, 3, 1])
        np.testing.assert_array_equal(after["SPECTRUM"].data["GROUPING"], [1, 1, -1, 1])
        np.testing.assert_array_equal(after["SPECTRUM"].data["QUALITY"], [5, 0, 0, 2])
        np.testing.assert_array_equal(after["GTI"].data["START"], before["GTI"].data["START"])

    saved = output.read_bytes()
    monkeypatch.setattr(heasoft_grouping.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr="FATAL"))
    assert not heasoft_grouping.ftgrouppha(source, output, 5)["success"]
    assert output.read_bytes() == saved


def test_min_grouping_restarts_after_native_and_background_bad_channels(tmp_path, monkeypatch):
    from jinwu.integrations import heasoft_grouping

    src, bkg, out = [tmp_path / name for name in ("on.pha", "off.pha", "fit.pha")]
    for path, quality in ((src, [0, 2, 0, 0, 0, 0]), (bkg, [0, 0, 0, 5, 0, 0])):
        hdu = fits.BinTableHDU.from_columns([
            fits.Column(name="CHANNEL", format="I", array=np.arange(49, 55)),
            fits.Column(name="COUNTS", format="J", array=np.ones(6)),
            fits.Column(name="QUALITY", format="I", array=quality),
            fits.Column(name="GROUPING", format="I", array=[1, -1, -1, -1, -1, -1]),
        ], name="SPECTRUM")
        hdu.writeto(path)
    originals = src.read_bytes(), bkg.read_bytes()
    calls = []

    def group(args, **kwargs):
        options = dict(arg.split("=", 1) for arg in args[1:])
        calls.append((int(options["minchannel"]), int(options["maxchannel"])))
        with fits.open(options["infile"]) as hdus:
            spectrum = hdus["SPECTRUM"].data
            np.testing.assert_array_equal(spectrum["QUALITY"], [5, 2, 0, 5, 0, 0])
            np.testing.assert_array_equal(spectrum["GROUPING"], np.ones(6))
            spectrum["QUALITY"][:] = 0
            spectrum["QUALITY"][-1] = 2
            hdus.writeto(options["outfile"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(heasoft_grouping.shutil, "which", lambda name: "/hea/bin/" + name)
    monkeypatch.setattr(heasoft_grouping.subprocess, "run", group)
    assert heasoft_grouping.ftgrouppha(src, out, 1, channel_range=(50, 54), bkg=bkg)["success"]
    assert calls == [(51, 51), (53, 54)]
    assert (src.read_bytes(), bkg.read_bytes()) == originals
    np.testing.assert_array_equal(fits.getdata(out, "SPECTRUM")["QUALITY"], [5, 2, 0, 5, 0, 2])


def test_mle_to_chain_holds_one_reentrant_session(monkeypatch, tmp_path):
    in_fit = Event()
    attempted = Event()
    operations = []

    def compete():
        attempted.set()
        with xspec_session():
            operations.append("next fit")

    def mle(*args, **kwargs):
        with xspec_session():
            operations.append("fit")
        in_fit.set()
        assert attempted.wait(timeout=2)
        return {}

    def chain(**kwargs):
        with xspec_session():
            operations.append("chain")
        return 1

    monkeypatch.setattr(fit, "fit_prepared", mle)
    monkeypatch.setattr(fit, "run_xspec_chain", chain)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = pool.submit(fit.fit_spectral, None, method="chain", outdir=tmp_path)
        assert in_fit.wait(timeout=2)
        contender = pool.submit(compete)
        assert result.result(timeout=3)["xspec_chain"] == 1
        contender.result(timeout=3)
    assert operations == ["fit", "chain", "next fit"]


def test_fit_settings_override_is_restored_before_the_next_session():
    from jinwu import settings
    from jinwu.settings import fit_settings, get_fit_settings

    original = get_fit_settings()
    method = "chain" if original.method == "mle" else "mle"
    attempted = Event()

    def fit_in_other_thread():
        attempted.set()
        with xspec_session():
            return settings.get_fit_settings()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="stop fit"):
            with fit_settings(method=method):
                following_fit = pool.submit(fit_in_other_thread)
                assert attempted.wait(timeout=2)
                with pytest.raises(TimeoutError):
                    following_fit.result(timeout=0.1)
                assert get_fit_settings().method == method
                raise RuntimeError("stop fit")
        assert following_fit.result(timeout=3) is original


def test_model_comparison_resolves_outputs_inside_xspec_lock(monkeypatch, tmp_path):
    original = tmp_path / "work"
    temporary = tmp_path / "fit_session"
    original.mkdir()
    temporary.mkdir()
    monkeypatch.chdir(original)
    started = Event()

    def fail_fit(*args, **kwargs):
        raise RuntimeError("simulated failed fit")

    def compare():
        started.set()
        with pytest.raises(RuntimeError, match="simulated failed fit"):
            fit.fit_xray_models(None, outdir="comparison", candidate_keys=("powerlaw_fixed_gal",),
                                galactic_nh_1e22=0.03)

    monkeypatch.setattr(fit, "fit_prepared", fail_fit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with xspec_session(), chdir(temporary):
            following_fit = pool.submit(compare)
            assert started.wait(timeout=2)
            with pytest.raises(TimeoutError):
                following_fit.result(timeout=0.1)
        following_fit.result(timeout=3)
    assert (original / "comparison" / "models" / "powerlaw_fixed_gal" / "fit_failure.json").is_file()
    assert not (temporary / "comparison").exists()


def test_domain_exports_resolve_to_defining_modules():
    from jinwu import ogip, spectral, timing
    from jinwu.ep import WXT as EPWXT
    from jinwu.ep.reporting import render_observation_summary as ep_summary
    from jinwu.instruments.config import WXT
    from jinwu.instruments.ep_reports import render_observation_summary
    from jinwu.integrations.xspec.fit import fit_prepared
    from jinwu.ogip.data import PhaData
    from jinwu.ogip.io import read_pha
    from jinwu.spectral.bxa_fit import fit_prepared_bxa
    from jinwu.spectral.spectrum_prep import PreparedSpectrum
    from jinwu.spectral.upperlimit import UpperLimitObservation, source_flux_likelihood
    from jinwu.statistics import rapid_xmm_upper_limit
    from jinwu.statistics.upperlimit import rapid_xmm_upper_limit as count_limit
    from jinwu.timing.fit import LightcurveFitter
    from jinwu.timing.temporal_fit import fit_binned_lightcurve
    from jinwu.workflows import flux, lightcurve, products

    assert "LightcurveFitter" not in fit.__all__
    assert timing.LightcurveFitter is LightcurveFitter
    assert timing.fit_binned_lightcurve is fit_binned_lightcurve
    assert spectral.fit_prepared is fit_prepared
    assert spectral.fit_prepared_bxa is fit_prepared_bxa
    assert spectral.PreparedSpectrum is PreparedSpectrum
    assert spectral.UpperLimitObservation is UpperLimitObservation
    assert spectral.source_flux_likelihood is source_flux_likelihood
    assert products.NetLightcurve is lightcurve.NetLightcurve
    assert products.load_net_lightcurve is lightcurve.load_net_lightcurve
    assert products.build_quicklook_flux_curve is flux.build_quicklook_flux_curve
    assert ogip.read_pha is read_pha
    assert ogip.PhaData is PhaData
    assert rapid_xmm_upper_limit is count_limit
    assert render_observation_summary is ep_summary
    assert WXT is EPWXT


def test_upper_limit_config_roundtrips_through_pickle():
    import pickle

    from jinwu.settings import UpperLimitConfig, _DerivedAliasFloat

    restored = pickle.loads(pickle.dumps(UpperLimitConfig()))
    assert isinstance(restored, UpperLimitConfig)
    assert type(restored.upper_confidence_sigma) is _DerivedAliasFloat


def _jinwu_source_imports(module):
    import ast
    from importlib.util import resolve_name

    source_root = Path(__file__).resolve().parents[1] / "packages/jinwu/src/jinwu"

    path = source_root.joinpath(*module.split(".")).with_suffix(".py")
    package = "jinwu." + module.rpartition(".")[0]
    targets = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            origin = resolve_name("." * node.level + (node.module or ""), package)
            targets.add(origin)
            targets.update(f"{origin}.{alias.name}" for alias in node.names)
    return targets


def test_ogip_rendering_keeps_one_way_imports():
    render_module = "jinwu.plotting.libogip"
    public_module = "jinwu.plotting.plot"
    assert render_module in _jinwu_source_imports("plotting.plot")
    for caller in ("timing.duration", "ogip.lightcurve", "ogip.spectrum", "ogip.datasets"):
        targets = _jinwu_source_imports(caller)
        assert render_module in targets, caller
        assert public_module not in targets, caller

    forbidden = {"jinwu.ogip", "jinwu.ogip.data", "jinwu.ogip.io", public_module}
    assert not forbidden.intersection(_jinwu_source_imports("plotting.libogip"))


def test_lightcurve_binning_keeps_shared_implementation_below_its_callers():
    implementation = "jinwu.ogip.bins"
    public_module = "jinwu.timing.binning"
    for caller in ("ogip.rebin", "ogip.lightcurve", "ogip.datasets", "timing.timescale"):
        targets = _jinwu_source_imports(caller)
        assert implementation in targets, caller
        assert public_module not in targets, caller

    forbidden = {"jinwu.ogip.data", "jinwu.ogip.events", "jinwu.io", public_module}
    for module in ("ogip.bins", "timing.blocks", "timing.timescale", "timing.duration_inputs",
                   "timing.duration_quantiles", "timing.iterative"):
        assert not forbidden.intersection(_jinwu_source_imports(module)), module

    timescale_targets = _jinwu_source_imports("timing.timescale")
    assert {"jinwu.timing.duration_inputs", "jinwu.timing.duration_quantiles",
            "jinwu.timing.iterative"} <= timescale_targets
    assert {"jinwu.io.fits", "jinwu.io.lightcurve", "jinwu.ogip.rebin"} <= _jinwu_source_imports(
        "timing.duration_inputs"
    )
    assert {"jinwu.ogip.rebin", "jinwu.timing.blocks"} <= _jinwu_source_imports("timing.iterative")
    assert "jinwu.ogip.extract" in _jinwu_source_imports("ogip.events")
    assert "jinwu.integrations.libxselect" in _jinwu_source_imports("ogip.extract")


def test_ogip_models_use_shared_writers_without_adapter_back_edges():
    models = {
        "ogip.events": "io.events",
        "ogip.lightcurve": "io.lightcurve",
        "ogip.spectrum": "io.spectrum",
    }
    forbidden = {"jinwu.ogip.data", "jinwu.io", "jinwu.io.api", "jinwu.integrations.xselect"}
    forbidden.update("jinwu." + model for model in models)
    for model, fits_io in models.items():
        assert "jinwu." + fits_io in _jinwu_source_imports(model)
    for module in (*models.values(), "io.fits", "io.product", "io.response"):
        assert not forbidden.intersection(_jinwu_source_imports(module)), module

    assert "jinwu.integrations.xselect" not in _jinwu_source_imports("ogip.events")
    assert "jinwu.ogip.events" in _jinwu_source_imports("integrations.xselect")


def test_ogip_filtered_event_writer_preserves_row_metadata_and_time(tmp_path):
    from jinwu.ogip import read_evt, write_evt
    from jinwu.ogip.selection import filter_energy

    payload = np.empty(3, dtype=object)
    payload[:] = [np.array([1]), np.array([2, 3]), np.array([4, 5, 6])]
    original = EventData(
        path=tmp_path / 'source.evt',
        header={'TELESCOP': 'EP', 'TIMESYS': 'TT', 'TIMEUNIT': 's',
                'MJDREFI': 51910, 'MJDREFF': 0.25,
                'TTYPE1': 'TIME', 'TTYPE2': 'AMP', 'TUNIT2': 'adu',
                'TTYPE3': 'PAYLOAD', 'TFORM3': 'PJ()'},
        meta=None, headers_dump=None, timezero=100.,
        time=np.array([0., 2., 4.]), pi=np.array([3, 7, 7]),
        raw_columns={'TIME': np.array([12., 14., 16.]), 'AMP': np.array([12, 31, 42]),
                     'PAYLOAD': payload},
        gti_start=np.array([0., 3.]), gti_stop=np.array([2.5, 5.]),
    )
    filtered = filter_energy(original.slice(tmin=1.), pi_min=7)
    direct = write_evt(filtered, tmp_path / 'direct.evt')
    method = filtered.save(tmp_path / 'method.evt')
    for output in (direct, method):
        result = read_evt(output)
        np.testing.assert_array_equal(result.raw_columns['AMP'], [31, 42])
        assert [row.tolist() for row in result.raw_columns['PAYLOAD']] == [[2, 3], [4, 5, 6]]
        np.testing.assert_array_equal(result.absolute_time, [102., 104.])
        np.testing.assert_array_equal(result.timezero + result.gti_start, [100., 103.])
        np.testing.assert_array_equal(result.timezero + result.gti_stop, [102.5, 105.])
        assert result.meta.timesys == 'TT'
        assert result.meta.mjdref == 51910.25
        with fits.open(output) as hdus:
            assert hdus['EVENTS'].columns['AMP'].unit == 'adu'

    empty = filtered.slice(tmin=5.)
    reread = read_evt(write_evt(empty, tmp_path / 'empty.evt'))
    assert len(reread.time) == 0
    assert reread.raw_columns['AMP'].size == reread.raw_columns['PAYLOAD'].size == 0
    np.testing.assert_array_equal(reread.timezero + reread.gti_start, [100., 103.])
    np.testing.assert_array_equal(original.raw_columns['AMP'], [12, 31, 42])


def test_ogip_lightcurve_writer_retains_clock_and_legacy_value_columns(tmp_path):
    from jinwu.integrations.xselect import write_curve
    from jinwu.ogip.io import read_lc, write_lc

    lc = LightcurveData(
        path=tmp_path / 'source.lc', header={'TIMESYS': 'TT', 'MJDREFI': 51910, 'MJDREFF': 0.25},
        meta=None, headers_dump=None, timezero=100.,
        time=np.array([2.5, 3.5]),
        value=np.array([4., 9.]), error=np.array([2., 3.]),
        bin_lo=np.array([2., 3.]), bin_hi=np.array([3., 4.]), dt=1.,
        fracexp=np.array([0.5, 1.]), quality=np.array([0, 1]),
        gti_start=np.array([2.5]), gti_stop=np.array([4.]), exposure=1.5,
    )
    for i, writer in enumerate((write_lc, write_curve)):
        result = read_lc(writer(lc, tmp_path / f'output-{i}.lc'))
        np.testing.assert_array_equal(result.counts, [4., 9.])
        np.testing.assert_array_equal(result.counts_err, [2., 3.])
        np.testing.assert_array_equal(result.fracexp, [0.5, 1.])
        np.testing.assert_array_equal(result.quality, [0, 1])
        np.testing.assert_array_equal(result.timezero + result.time, [102.5, 103.5])
        np.testing.assert_array_equal(result.timezero + result.bin_lo, [102., 103.])
        np.testing.assert_array_equal(result.timezero + result.bin_hi, [103., 104.])
        np.testing.assert_array_equal(result.timezero + result.gti_start, [102.5])
        np.testing.assert_array_equal(result.timezero + result.gti_stop, [104.])
        assert result.exposure == 1.5
        assert result.meta.timesys == 'TT'
        assert result.meta.mjdref == 51910.25


def test_legacy_ogip_class_paths_resolve_to_same_objects():
    import pickle

    from jinwu.integrations import xselect
    from jinwu.ogip import data, events, lightcurve, response, spectrum
    from jinwu.timing.duration import DurationAnalyzer

    assert data.EventData is events.EventData
    assert data.timescale is events.timescale is DurationAnalyzer
    assert pickle.loads(b"cjinwu.ogip.data\ntimescale\n.") is DurationAnalyzer
    assert pickle.loads(b"cjinwu.ogip.events\ntimescale\n.") is DurationAnalyzer
    assert data.LightcurveData is lightcurve.LightcurveData
    assert data.PhaData is spectrum.PhaData
    assert data.RmfData is response.RmfData
    assert data.ArfData is response.ArfData
    assert xselect.XSelectSession is events.XSelectSession
    assert pickle.loads(b"cjinwu.ogip.data\nEventData\n.") is events.EventData
    assert pickle.loads(b"cjinwu.integrations.xselect\nXSelectSession\n.") is events.XSelectSession


def test_event_session_and_energy_runtime_type_hints():
    from dataclasses import fields
    from typing import Any, get_type_hints

    from jinwu.integrations.xselect import XSelectSession
    from jinwu.ogip.base import EventDataBase
    from jinwu.timing.duration import DurationAnalyzer

    session_field = next(f for f in fields(EventDataBase) if f.name == "_xselect_session")
    assert (session_field.default, session_field.init, session_field.repr, session_field.compare) == (None, False, False, False)
    assert EventData._xselect_session is EventDataBase._xselect_session
    assert get_type_hints(EventDataBase)["_xselect_session"] is Any
    assert get_type_hints(EventData)["_xselect_session"] == XSelectSession | None
    assert get_type_hints(EventData.xselect)["return"] is XSelectSession
    assert get_type_hints(EventData.timescale)["return"] is DurationAnalyzer
    assert get_type_hints(EventData.get_energy)["rmf"] == RmfData | None

    assert "jinwu.integrations.xselect" not in _jinwu_source_imports("ogip.base")


def test_ogip_rsp2_classifies_hdus_and_roundtrips_gbm_channel_origin(tmp_path):
    from astropy import units as u

    from jinwu.ogip import Rsp2Data, read_rsp, read_rsp2, readfits, writefits

    primary = fits.PrimaryHDU()
    primary.header.update({'INSTRUME': 'GBM', 'DRM_NUM': 1, 'TIMESYS': 'TT', 'TIMEUNIT': 's',
                           'MJDREFI': 51910, 'MJDREFF': 0.00074287037})
    bounds = fits.BinTableHDU.from_columns([
        fits.Column(name='CHANNEL', format='J', array=[0, 1, 2]),
        fits.Column(name='E_MIN', format='E', unit='keV', array=[1, 2, 3]),
        fits.Column(name='E_MAX', format='E', unit='keV', array=[2, 3, 4]),
    ], name='EBOUNDS')
    bounds.header['TLMIN1'] = 0
    matrices = []
    for i, name in enumerate(('MATRIX', 'SPECRESP MATRIX')):
        matrix = fits.BinTableHDU.from_columns([
            fits.Column(name='ENERG_LO', format='E', unit='eV', array=[1000, 2000]),
            fits.Column(name='ENERG_HI', format='E', unit='eV', array=[2000, 3000]),
            fits.Column(name='N_GRP', format='J', array=[1, 1]),
            fits.Column(name='F_CHAN', format='2J', array=[[2, 0], [3, 0]]),
            fits.Column(name='N_CHAN', format='2J', array=[[1, 0], [1, 0]]),
            fits.Column(name='MATRIX', format='2E', unit='m**2', array=[[i + 1, 0], [2, 0]]),
        ], name=name)
        matrix.header.update({'TSTART': i * 10., 'TSTOP': (i + 1) * 10., 'DETCHANS': 3})
        matrices.append(matrix)
    source = tmp_path / 'mislabeled.rsp'
    fits.HDUList([primary, bounds, *matrices]).writeto(source)

    series = readfits(source)
    assert isinstance(series, Rsp2Data)
    assert len(series) == 2 and series[0].tlmin == 0 and series[0].f_chan_origin == 1
    np.testing.assert_array_equal(series[0].energ_lo, [1, 2])
    np.testing.assert_array_equal(series[0].dense_matrix, [[0, 10_000, 0], [0, 0, 20_000]])
    np.testing.assert_array_equal(
        series[0].fold([2, 3] * u.ph / (u.cm**2 * u.s)).to_value(u.ct / u.s),
        [0, 20_000, 60_000],
    )
    with pytest.raises(ValueError, match='found 2 MATRIX extensions'):
        read_rsp(source)
    with pytest.raises(ValueError, match='found 2 MATRIX extensions'):
        read_rmf(source, read_matrix=False)

    output = writefits(series, tmp_path / 'response.rsp2.gz')
    written = read_rsp2(output)
    np.testing.assert_array_equal(written.tstart, [0, 10])
    np.testing.assert_array_equal(written.tstop, [10, 20])
    assert written.meta.timesys == 'TT'
    assert written.meta.mjdref == series.meta.mjdref
    for before, after in zip(series, written):
        np.testing.assert_array_equal(before.channel, after.channel)
        np.testing.assert_array_equal(before.dense_matrix, after.dense_matrix)
    with fits.open(output) as hdul:
        assert hdul[0].header['DRM_NUM'] == 2
        assert hdul[2].header['HDUCLAS3'] == 'FULL'
        assert hdul[2].header['TLMIN4'] == 1
        assert hdul[1].header['TLMIN1'] == 0

    # A single physical matrix remains a single response even with DRM_NUM=7.
    primary.header['DRM_NUM'] = 7
    single = tmp_path / 'single.rsp2'
    fits.HDUList([primary, bounds, matrices[0]]).writeto(single)
    assert readfits(single).kind == 'rsp'
    assert not read_rsp(single, read_matrix=False).matrix_loaded
    assert isinstance(read_rmf(single), RmfData)

    matrices[0].header['HDUCLAS3'] = 'REDIST'
    conflicting = tmp_path / 'conflicting.rsp'
    fits.HDUList([primary, bounds, matrices[0]]).writeto(conflicting)
    with pytest.raises(ValueError, match='conflicts'):
        read_rsp(conflicting)

    del matrices[0].header['HDUCLAS3']
    matrices[0].columns['MATRIX'].unit = None
    if 'TUNIT6' in matrices[0].header:
        del matrices[0].header['TUNIT6']
    legacy = tmp_path / 'legacy.rsp'
    fits.HDUList([primary, bounds, matrices[0]]).writeto(legacy)
    assert isinstance(readfits(legacy), RmfData)
    with pytest.raises(ValueError, match='not identified as a full response'):
        read_rsp(legacy)


def test_ogip_single_rsp_fold_roundtrip_and_sparse_validation(tmp_path):
    from dataclasses import replace

    from astropy import units as u

    from jinwu.ogip import RspData, read_rsp, write_rsp

    rsp = RspData(
        path=tmp_path,
        header={'HDUCLAS3': 'FULL'},
        meta=None,
        headers_dump=None,
        energ_lo=np.array([1., 2.]),
        energ_hi=np.array([2., 3.]),
        matrix=np.array([[0., 2.5, 0.], [0., 0., 20.]]),
        channel=np.array([1, 2, 3]),
        e_min=np.arange(1., 4.),
        e_max=np.arange(2., 5.),
        tlmin=1,
        det_chans=3,
    )
    roundtrip = read_rsp(write_rsp(rsp, tmp_path / 'response.rsp'))
    np.testing.assert_array_equal(roundtrip.dense_matrix, rsp.matrix)
    np.testing.assert_array_equal(
        roundtrip.fold([2, 3] * u.ph / (u.cm**2 * u.s)).to_value(u.ct / u.s),
        [0, 5, 60],
    )

    with pytest.raises(u.UnitConversionError):
        rsp.fold(np.ones(2) * u.ph / u.cm**2 / u.s / u.keV)
    with pytest.raises(ValueError, match='one value per incident-energy'):
        rsp.fold(np.ones(3) * u.ph / u.cm**2 / u.s)

    overlap = replace(rsp, n_grp=np.array([2, 1]), f_chan=np.array([[1, 2], [1, 0]]),
                      n_chan=np.array([[2, 1], [1, 0]]), matrix=np.ones((2, 3)))
    with pytest.raises(ValueError, match='overlapping or invalid channel group'):
        overlap.rebuild_dense()
    short = replace(rsp, n_grp=np.array([1, 1]), f_chan=np.array([1, 1]),
                    n_chan=np.array([2, 1]), matrix=np.array([1, 1]))
    with pytest.raises(ValueError, match='payload too short'):
        short.rebuild_dense()
