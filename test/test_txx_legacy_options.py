"""Regression tests for the txx() legacy keyword compatibility contract."""

from __future__ import annotations

from dataclasses import replace
import inspect

import numpy as np
import pytest

from jinwu.ogip.data import EventData
from jinwu.ogip.io import read_evt, read_lc, write_evt, write_lc
from jinwu.timing.timescale import txx, txx_iterbkg

T0, T1 = 0.0, 100.0
BACKSCAL_SRC, BACKSCAL_BKG = 0.05, 0.20

LEGACY_DEFAULTS = {
    'use_edge_bkg': False,
    'lbkg': None,
    'rbkg': None,
    'tpeak': None,
    'src_dist': 'poisson',
    'bkg_dist': 'poisson',
    'timebins': None,
    'small_bin_threshold': 4.0,
    'weak_peak_bins': (8.0, 16.0, 32.0),
    'weak_peak_weight': 0.2,
    'window_mode': 'auto',
    'density_quantile': 60.0,
}


def _event(times: np.ndarray, backscal: float) -> EventData:
    return EventData(
        path='<synthetic>', header={'BACKSCAL': backscal}, meta={},
        headers_dump=None, time=times, time_raw=times.copy(), time_rel=times.copy(),
        timezero=0.0, gti_start=np.asarray([T0]), gti_stop=np.asarray([T1]),
        columns=('TIME',),
    )


@pytest.fixture(scope='module')
def events(tmp_path_factory):
    rng = np.random.default_rng(7)
    src_times = np.sort(np.r_[rng.uniform(T0, T1, 150), rng.uniform(40.0, 60.0, 100)])
    bkg_times = np.sort(rng.uniform(T0, T1, 750))
    directory = tmp_path_factory.mktemp('duration-events')
    src = write_evt(_event(src_times, BACKSCAL_SRC), directory / 'source.evt')
    bkg = write_evt(_event(bkg_times, BACKSCAL_BKG), directory / 'background.evt')
    return read_evt(src), read_evt(bkg)


def test_legacy_options_are_not_in_signature():
    assert not set(LEGACY_DEFAULTS) & set(inspect.signature(txx).parameters)


def test_projection_preserves_counts_variance_and_local_nan():
    from jinwu.ogip.bins import _project_by_overlap, _require_finite_projection

    bins = (np.array([0.]), np.array([2.]))
    target = (np.array([0., 1.]), np.array([1., 2.]))
    np.testing.assert_array_equal(_project_by_overlap(*bins, np.array([8.]), *target), [4., 4.])
    np.testing.assert_array_equal(_project_by_overlap(*bins, np.array([4.]), *target, power=2), [1., 1.])

    source = (np.array([0., 1.]), np.array([1., 2.]), np.array([4., np.nan]))
    target = (np.array([0., 0.5, 2.]), np.array([1., 1.5, 3.]))
    projected = _project_by_overlap(*source, *target)
    np.testing.assert_array_equal(projected, [4., np.nan, 0.])
    np.testing.assert_array_equal(_project_by_overlap(*source, *target, power=2), projected)
    with pytest.raises(ValueError, match="background counts in target bin 1"):
        _require_finite_projection(projected, "background counts")
    empty = np.array([])
    np.testing.assert_array_equal(_project_by_overlap(empty, empty, empty, *target), np.zeros(3))
    narrow = (np.array([0.]), np.array([1e-13]))
    np.testing.assert_array_equal(_project_by_overlap(*narrow, np.array([8.]), *narrow), [8.])


def test_legacy_options_at_defaults_are_accepted(events):
    src, bkg = events
    result = txx(src, background=bkg, nmc=0, **LEGACY_DEFAULTS)
    assert np.isfinite(result['t90'])


@pytest.mark.parametrize(('compute', 'options'), [(txx, {'nmc': 0}), (txx_iterbkg, {'nsamples': 0})])
def test_event_fits_paths_match_loaded_objects(events, tmp_path, compute, options):
    paths = [write_evt(event, tmp_path / f'{role}.evt') for role, event in zip(('src', 'bkg'), events)]
    loaded = [read_evt(path) for path in paths]
    settings = {'alpha': BACKSCAL_SRC / BACKSCAL_BKG, 'evt_binsize': 5.0, **options}

    np.testing.assert_equal(compute(*paths, **settings), compute(*loaded, **settings))


def test_duration_grid_does_not_count_floating_roundoff_as_a_final_bin():
    from jinwu.timing.timescale import _duration_fixed_edges

    stop = np.nextafter(10.0, np.inf)
    np.testing.assert_array_equal(_duration_fixed_edges(0., stop, 1.), np.r_[np.arange(10.), stop])


def test_event_gti_uses_its_own_fits_timezero(events, tmp_path):
    from astropy.io import fits

    event = events[1]
    path = tmp_path / 'separate-gti-clock.evt'
    with fits.open(event.path) as hdus:
        gti = hdus['GTI']
        shift = 3210.25
        gti.header['TIMEZERO'] += shift
        gti.data['START'] -= shift
        gti.data['STOP'] -= shift
        hdus.writeto(path)
    shifted = read_evt(path)
    np.testing.assert_allclose(shifted.absolute_time, event.absolute_time, rtol=0, atol=1e-10)
    np.testing.assert_allclose(shifted.gti_start, event.gti_start, rtol=0, atol=1e-10)
    np.testing.assert_allclose(shifted.gti_stop, event.gti_stop, rtol=0, atol=1e-10)


@pytest.mark.parametrize('compute', [txx, txx_iterbkg])
def test_duration_rejects_lightcurve_without_event_provenance(events, tmp_path, compute):
    from jinwu.ogip.rebin import _rebin_events_to_lightcurve
    from jinwu.ogip.lightcurve import LightcurveData

    curve = _rebin_events_to_lightcurve(events[0], 5., lightcurve_cls=LightcurveData)
    path = write_lc(curve, tmp_path / 'lc-only.lc')
    with pytest.raises(ValueError, match='matching filtered EVT'):
        compute(path, background=events[1])


@pytest.mark.parametrize('compute', [txx, txx_iterbkg])
def test_duration_rejects_event_rows_from_different_file(events, compute):
    src, bkg = events
    fabricated = replace(src, time=src.time + 0.123456)
    with pytest.raises(ValueError, match='selected event rows do not match'):
        compute(fabricated, background=bkg)


def test_legacy_scalar_lightcurve_reader_keeps_grid(tmp_path):
    from astropy.io import fits

    rate = fits.BinTableHDU.from_columns([
        fits.Column(name='TIME', format='D', array=[0., 5.]),
        fits.Column(name='COUNTS', format='D', array=[3., 2.]),
    ], name='RATE')
    rate.header.update(TIMEZERO=100., TIMEDEL=5., TIMEPIXR=0.5)
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name='START', format='D', array=[97.5]),
        fits.Column(name='STOP', format='D', array=[107.5]),
    ], name='GTI')
    path = tmp_path / 'archive.lc'
    fits.HDUList([fits.PrimaryHDU(), rate, gti]).writeto(path)

    curve = read_lc(path)
    np.testing.assert_array_equal(curve.timezero + curve.bin_lo, [100., 105.])
    np.testing.assert_array_equal(curve.timezero + curve.bin_hi, [105., 110.])
    np.testing.assert_array_equal(curve.gti_start, [97.5])
    np.testing.assert_array_equal(curve.gti_stop, [107.5])


@pytest.mark.parametrize('native_rate', [False, True])
def test_whole_bin_rebin_preserves_legacy_clock_and_accumulated_exposure(tmp_path, native_rate):
    from astropy.io import fits

    met = 190944109.153
    curve = fits.BinTableHDU.from_columns([
        fits.Column(name='TIME', format='D', array=met + np.array([2.5, 7.5, 12.5, 17.5])),
        fits.Column(name='RATE' if native_rate else 'COUNTS', format='D',
                    array=np.array([2., 4., 6., 8.]) / (5. if native_rate else 1.)),
        fits.Column(name='ERROR', format='D', array=np.array([1., 2., 3., 4.]) / (5. if native_rate else 1.)),
        fits.Column(name='FRACEXP', format='D', array=np.ones(4)),
    ], name='RATE')
    curve.header.update(TIMEZERO=0., TIMEDEL=5., TIMEPIXR=.5)
    if native_rate:
        curve.header['CREATOR'] = 'extractor v6.37'
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name='START', format='D', array=[met]),
        fits.Column(name='STOP', format='D', array=[met + 20.]),
    ], name='GTI')
    path = tmp_path / 'legacy.lc'
    fits.HDUList([fits.PrimaryHDU(), curve, gti]).writeto(path)

    with pytest.warns(UserWarning, match='whole-bin') as recorded:
        rebinned = read_lc(path).rebin(7.5, backend='python')
    assert len(recorded) == 1
    np.testing.assert_array_equal(rebinned.counts, [2., 10., 8.])
    np.testing.assert_allclose(rebinned.counts_err, [1., np.sqrt(13), 4.])
    np.testing.assert_array_equal(rebinned.bin_exposure, [5., 10., 5.])
    np.testing.assert_allclose(rebinned.gti_start + rebinned.timezero, [met], rtol=0, atol=1e-8)
    np.testing.assert_allclose(rebinned.gti_stop + rebinned.timezero, [met + 20.], rtol=0, atol=1e-8)
    loaded = read_lc(rebinned.save(tmp_path / 'rebin.lc'))
    np.testing.assert_array_equal(loaded.bin_exposure, rebinned.bin_exposure)
    np.testing.assert_array_equal(loaded.counts, rebinned.counts)


@pytest.mark.parametrize('kwargs, message', [
    ({'lbkg': 0.0},
     'Legacy edge/peak/timebins options are unsupported; use plateau_intervals or burst_tstart/stop'),
    ({'src_dist': 'gaussian'},
     'Event durations require poisson distributions and window_mode="auto"'),
    ({'density_quantile': 70.0},
     'Legacy weak-peak/density tuning is unsupported by this event estimator'),
])
def test_legacy_nondefault_values_raise_same_errors(events, kwargs, message):
    src, bkg = events
    with pytest.raises(ValueError) as excinfo:
        txx(src, background=bkg, nmc=0, **kwargs)
    assert str(excinfo.value) == message


def test_unknown_keyword_still_raises_type_error(events):
    src, bkg = events
    with pytest.raises(TypeError) as excinfo:
        txx(src, background=bkg, nmc=0, bogus_option=1)
    assert str(excinfo.value) == 'txx() got unexpected keyword argument(s): bogus_option'
