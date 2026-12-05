"""Regression contracts for scientific and data failures fixed before beta -> master."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from shutil import which
from threading import Event
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import QTable, Table

from jinwu.background.backprior import BackgroundSpectralPrior
from jinwu.core import fit
from jinwu.core.config import BATSurvey, GECAM, GBM, SwiftBATSurveyConfig, UpperLimitConfig, instrument
from jinwu.core.data import EventData, LightcurveData, PhaData, RmfData
from jinwu.core.io import read_evt, read_pha, read_rmf, write_evt, write_pha, write_rmf
from jinwu.core.ops import BayesianBlocksBinner, bayesian_blocks_exposure, rebin_pha, slice_pha
from jinwu.core.products import load_net_lightcurve
from jinwu.core.spectrum_prep import _stage_ancillary_file
from jinwu.core.time import Time
from jinwu.core.time import extract_time_interval
from jinwu.core.xselect import extract_image
from jinwu.core.xspec_session import xspec_session
from jinwu.gw.gracedb import normalize_superevent_id
from jinwu.gw.models import scalar_time
from jinwu.fermi.gbm.pipeline import _as_scalar_time
from jinwu.ftools.grouping_python import group_min_counts_python
from jinwu.fermi.gbm.subthreshold import GBMTargetedSearchConfig, GBMTargetedSearchInput, GBMTargetedSearchPipeline


@pytest.mark.parametrize("initial", [-0.1, 5.1])
def test_prepared_parameter_rejects_either_limit_before_assignment(initial):
    from jinwu.core.fit import _set_prepared_parameter_bounds

    original = [2.0, 0.01, -10.0, -9.0, 9.0, 10.0]
    parameter = SimpleNamespace(name="BreakE", values=original.copy())

    with pytest.raises(ValueError, match=r"BreakE.*\[0, 5\]"):
        _set_prepared_parameter_bounds(parameter, initial, 0.0, 5.0)

    assert parameter.values == original


def test_bxa_prior_rejects_limits_excluding_current_value():
    from jinwu.core.bxa_fit import _unify_soft_bounds

    original = [2.0, 0.01, -3.0, -2.0, 9.0, 10.0]
    parameter = SimpleNamespace(name="PhoIndex", values=original.copy())

    with pytest.raises(ValueError, match=r"PhoIndex.*\[3, 9\]"):
        _unify_soft_bounds(parameter, low=3.0)

    assert parameter.values == original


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
    assert instrument("WXT").spectrum.group_min_counts == 1
    assert instrument("FXT").spectrum.group_min_counts == 3


def test_slice_pha_keeps_ebounds_aligned_and_rebinnable():
    channels = np.arange(1, 7)
    pha = PhaData(path=Path("synthetic.pha"), header={}, meta=None, headers_dump=None,
                  channels=channels, counts=np.ones(6), exposure=10,
                  ebounds=(channels, channels.astype(float), channels.astype(float) + 1))
    selected = slice_pha(pha, ch_lo=3, ch_hi=4)
    np.testing.assert_array_equal(selected.ebounds[0], [3, 4])
    assert len(rebin_pha(selected, factor=2).counts) == 1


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


def test_rebin_pha_factor_arguments_are_explicit():
    channels = np.arange(1, 5)
    counts = np.array([1.0, 2.0, 3.0, 4.0])
    pha = PhaData(
        path=Path("grouped.pha"), channels=channels, counts=counts,
        stat_err=np.sqrt(counts), exposure=10.0,
        grouping=np.array([1, -1, 1, -1]), header={}, meta={},
        headers_dump={}, columns=("CHANNEL", "COUNTS"),
    )

    assert len(rebin_pha(pha).counts) == 2
    assert rebin_pha(pha, factor=1) is pha
    for factor in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            rebin_pha(pha, factor=factor)
    with pytest.raises(ValueError, match="互斥"):
        rebin_pha(pha, factor=2, min_counts=4)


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


def test_rebin_pha_min_counts_preserves_error_and_ebounds_aggregation():
    pha = _min_counts_pha()

    grouped = rebin_pha(pha, min_counts=5)

    np.testing.assert_array_equal(grouped.channels, [1, 3, 5, 6])
    np.testing.assert_allclose(grouped.counts, [5.0, 5.0, 1.0, 1.0])
    np.testing.assert_allclose(grouped.stat_err, [np.sqrt(1.0**2 + 2.0**2), np.sqrt(3.0**2 + 4.0**2), 5.0, 6.0])
    np.testing.assert_array_equal(grouped.quality, [1, 0, 3, 2])
    np.testing.assert_array_equal(grouped.ebounds[0], [1, 3, 5, 6])
    np.testing.assert_allclose(grouped.ebounds[1], [1.0, 3.0, 5.0, 6.0])
    np.testing.assert_allclose(grouped.ebounds[2], [3.0, 5.0, 6.0, 7.0])


_REAL_PHA_PATHS = (
    "local_private/ta_pipeline/validation/ta_ep260119a_20261017/wxt/obs000/spectra/t90/ep11900560514_wxtCMOS48_EP260119a_t90_full_src_spec.pha",
    "local_private/ta_pipeline/validation/ta_ep260119a_20261017/wxt/obs000/spectra/t90/ep11900560514_wxtCMOS48_EP260119a_t90_full_bkg_spec.pha",
    "local_private/docker_validation/fxt_input_fxtchain/fxt_a_06800001128_ff_01_po_src_3cc.pha",
    "local_private/docker_validation/fxt_input_fxtchain/fxt_a_06800001128_ff_01_po_bkg_3cc.pha",
    "local_private/gecam_analysis_20261104/spectral_core_validation_20261110/GRD17_high/source.pha",
    "local_private/gecam_analysis_20261104/spectral_core_validation_20261110/GRD17_high/background.pha",
)


@pytest.mark.real_data
@pytest.mark.parametrize("relative_path", _REAL_PHA_PATHS)
@pytest.mark.parametrize("min_counts", (1, 3, 5, 20, 100))
def test_rebin_pha_min_counts_matches_ftgrouppha_on_real_spectra(relative_path, min_counts):
    path = Path(__file__).resolve().parents[1] / relative_path
    if not path.is_file():
        pytest.skip(f"real PHA fixture unavailable: {relative_path}")
    pha = read_pha(path)

    expected = group_min_counts_python(pha, min_counts=min_counts)
    actual = rebin_pha(pha, min_counts=min_counts)

    np.testing.assert_array_equal(actual.channels, expected.channels)
    np.testing.assert_array_equal(actual.counts, expected.counts)
    np.testing.assert_array_equal(actual.quality, expected.quality)
    np.testing.assert_allclose(expected.stat_err, np.sqrt(expected.counts), rtol=0, atol=0)

    from jinwu.ftools.grppha import compute_grouping_by_min_counts, _group_flags_to_ids

    gid_arr = _group_flags_to_ids(compute_grouping_by_min_counts(pha.counts, min_counts))
    gids = np.unique(gid_arr[gid_arr > 0])
    if pha.stat_err is None:
        expected_error = np.sqrt(expected.counts)
    else:
        input_error = np.asarray(pha.stat_err, dtype=float)
        expected_error = np.asarray([
            np.sqrt(np.sum(input_error[gid_arr == gid] ** 2)) for gid in gids
        ])
    np.testing.assert_allclose(actual.stat_err, expected_error, rtol=0, atol=0)

    if pha.ebounds is None:
        assert expected.ebounds is None
        assert actual.ebounds is None
    else:
        assert expected.ebounds is pha.ebounds
        _eb_channels, e_lo, e_hi = pha.ebounds
        np.testing.assert_array_equal(actual.ebounds[0], expected.channels)
        np.testing.assert_allclose(actual.ebounds[1], [np.min(e_lo[gid_arr == gid]) for gid in gids], rtol=0, atol=0)
        np.testing.assert_allclose(actual.ebounds[2], [np.max(e_hi[gid_arr == gid]) for gid in gids], rtol=0, atol=0)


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


def test_background_prior_rejects_missing_observed_channels(tmp_path):
    prior = BackgroundSpectralPrior(a0=np.array([1., 1.]), b0=10.,
                                    area_ratio=.2, channels=np.array([1, 2]))
    spectrum = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="I", array=np.array([1])),
        fits.Column(name="COUNTS", format="J", array=np.array([5])),
    ], name="SPECTRUM")
    spectrum.header["EXPOSURE"] = 10.
    path = tmp_path / "partial.pha"
    fits.HDUList([fits.PrimaryHDU(), spectrum]).writeto(path)
    with pytest.raises(ValueError, match="missing prior channels"):
        prior.update_with_off_spectrum(str(path), use_ebounds=False, verbose=False)
    with pytest.raises(ValueError, match="missing prior channels"):
        prior.update_with_on_bg_spectrum(str(path), use_ebounds=False, verbose=False)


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
    from jinwu.core.fit import LightcurveFitter
    errors = np.array([0., 1., 1.])
    fitter = LightcurveFitter((np.arange(3.), np.array([0., 1., 2.]), errors))
    with pytest.raises(ValueError, match='positive measurement errors'):
        fitter.fit('linear')
    np.testing.assert_array_equal(errors, [0., 1., 1.])


def test_astropy_fit_reports_evaluation_limit_as_failure():
    from astropy.modeling import models
    from jinwu.core.fit import LightcurveFitter
    time = np.linspace(.1, 10., 40)
    values = 5 * np.exp(-time / 2.)
    fitter = LightcurveFitter((time, values, np.full(40, .1)))
    result = fitter.fit(models.Exponential1D, p0=[1., -20.], fitter_method='trf', maxiter=1)
    assert not result.success
    assert np.all(np.isnan(result.errors))


@pytest.mark.parametrize('delta', [1., 3., 2.706])
def test_xspec_error_delta_is_always_a_real_literal(delta):
    from jinwu.core.fit import _prepared_error_parameters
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


def test_simulation_removes_input_background_before_response_scaling(tmp_path, monkeypatch):
    from jinwu.lf import lcfake
    npz = tmp_path / 'onoff.npz'
    np.savez(npz, time=np.arange(4.), corrected_counts_src=np.full(4, 10.),
             corrected_counts_back=np.full(4, 20.))
    cfg = lcfake.XspecConfig('', '', None, 'powerlaw', (2., 1.), (.5, 4.), 1., None)
    monkeypatch.setattr(lcfake._K_FACTORY, 'get_K', lambda **kwargs: 1.)
    result = lcfake.build_fake_from_npz(str(npz), cfg, area_ratio=.5,
                                       add_poisson=False, background_rate=10., output_total_rate=True)
    np.testing.assert_array_equal(result.counts, np.full(4, 10))
    pair = lcfake.build_fake_on_off_from_npz(str(npz), cfg, alpha=.5,
                                           add_poisson=False, background_rate_on=10.)
    np.testing.assert_array_equal(pair.counts_on, np.full(4, 10))
    np.testing.assert_array_equal(pair.counts_off, np.full(4, 20))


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


def test_background_posterior_rejects_unphysical_inputs_and_samples_latent_rate():
    from jinwu.background.backprior import BackgroundCountsPosterior
    for args in [(-1, 1, .5), (1, 0, .5), (1, 1, 0), (np.nan, 1, .5)]:
        with pytest.raises(ValueError):
            BackgroundCountsPosterior(*args)
    posterior = BackgroundCountsPosterior(20., 10., .5)
    with pytest.raises(ValueError):
        posterior.update_with_off_counts(-1, 1)
    with pytest.raises(ValueError):
        posterior.update_with_on_bg_counts(1, 0)
    with pytest.raises(ValueError):
        posterior.sample_off(-1)
    draws = posterior.sample_rate_off(size=100000, rng=np.random.default_rng(741))
    assert np.mean(draws) == pytest.approx(2., abs=.01)
    assert np.var(draws) == pytest.approx(.2, abs=.005)


def test_stmag_is_not_silently_treated_as_vega():
    from jinwu.core.units import FilterInfo, Magnitude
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
    from jinwu.core.ogip import check_response_compatibility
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
    from jinwu.core.fit import _link_default_prepared_model_groups
    ref = SimpleNamespace(componentNames=['TBabs'], TBabs=SimpleNamespace(nH=SimpleNamespace(index=1, frozen=False)))
    second = SimpleNamespace(componentNames=['TBabs'], TBabs=SimpleNamespace(nH=SimpleNamespace(index=4, frozen=False)))
    _link_default_prepared_model_groups([ref, second])
    assert second.TBabs.nH.link is ref.TBabs.nH


@pytest.mark.parametrize('freeze', [False, True])
def test_galactic_absorption_freeze_honored_without_replacing_initial_value(freeze):
    from jinwu.core.fit import _configure_prepared_model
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
    from jinwu.core.datasets import netdata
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


@pytest.mark.parametrize('flux_failure', [False, True])
def test_bxa_flux_chain_restores_model_even_on_failure(flux_failure):
    from jinwu.core.bxa_fit import _create_flux_chain_at_best_fit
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
    from jinwu.core.data import EventData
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
    from jinwu.core.data import EventData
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
    from jinwu.core import heasoft_grouping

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
    from jinwu.core.config import fit_settings, get_fit_settings

    original = get_fit_settings()
    method = "chain" if original.method == "mle" else "mle"
    attempted = Event()

    def fit_in_other_thread():
        attempted.set()
        with xspec_session():
            return get_fit_settings()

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


def test_fakeit_k_cannot_clear_another_xspec_session(monkeypatch):
    from jinwu.lf import specfake

    started = Event()
    reset = Event()

    def clear():
        reset.set()
        raise RuntimeError("simulated XSPEC reset")

    monkeypatch.setattr(specfake, "_HAVE_XSPEC", True)
    monkeypatch.setattr(specfake, "xspec", SimpleNamespace(Xset=SimpleNamespace()), raising=False)
    monkeypatch.setattr(specfake, "AllData", SimpleNamespace(clear=clear), raising=False)
    config = specfake.KConfig(arf="a", rmf="r", background=None, model="powerlaw",
                              params=(2.0, 1.0), band=(0.5, 4.0), exposure=10.0,
                              back_exposure=None, xspec_abund="wilm", xspec_xsect="vern")

    def fakeit():
        started.set()
        with pytest.raises(RuntimeError, match="simulated XSPEC reset"):
            specfake.XspecSession().compute_K(config)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with xspec_session():
            following_fit = pool.submit(fakeit)
            assert started.wait(timeout=2)
            assert not reset.wait(timeout=0.1)
        following_fit.result(timeout=3)
    assert reset.is_set()


def test_core_aliases_resolve_to_single_domain_definitions():
    from jinwu.core import bxa_fit, fit, io, temporal_fit, timescale
    from jinwu.core.config import WXT
    from jinwu.core.data import PhaData
    from jinwu.core.products import render_observation_summary
    from jinwu.core.upperlimit import rapid_xmm_upper_limit
    from jinwu.ep import WXT as EPWXT
    from jinwu.ep.reporting import render_observation_summary as ep_summary
    from jinwu import ogip, spectral, timing
    from jinwu.statistics import rapid_xmm_upper_limit as count_limit
    from jinwu.timing import timescale as timing_module

    from jinwu.spectral import fit as spectral_module

    assert "LightcurveFitter" not in spectral_module.__all__
    assert fit.LightcurveFitter is timing.LightcurveFitter
    assert fit.fit_prepared is spectral.fit_prepared
    assert temporal_fit.fit_binned_lightcurve is timing.fit_binned_lightcurve
    assert timescale is timing_module
    assert bxa_fit.fit_prepared_bxa is spectral.fit_prepared_bxa
    assert io.read_pha is ogip.read_pha
    assert PhaData is ogip.PhaData
    assert rapid_xmm_upper_limit is count_limit
    assert render_observation_summary is ep_summary
    assert WXT is EPWXT


def test_old_upper_limit_config_pickle_resolves_derived_float():
    import pickle

    from jinwu.core.config import UpperLimitConfig

    # Protocol 0 GLOBAL is the module and class name saved by the 0.3.9 pickle.
    legacy_type = pickle.loads(b"cjinwu.core.config\n_DerivedAliasFloat\n.")
    config = UpperLimitConfig()
    assert type(config.upper_confidence_sigma) is legacy_type


def test_legacy_dispatch_patch_restores_canonical_operation():
    from unittest.mock import patch
    from jinwu.core import fit as legacy
    from jinwu.spectral import fit as canonical

    original = canonical.fit_prepared
    with patch.object(legacy, "fit_prepared") as replacement:
        assert canonical.fit_prepared is replacement
    assert canonical.fit_prepared is legacy.fit_prepared is original
