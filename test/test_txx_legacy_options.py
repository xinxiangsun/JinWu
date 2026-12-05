"""Regression tests for the txx() legacy keyword compatibility contract."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from jinwu.ogip.data import EventData
from jinwu.timing.timescale import txx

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
def events():
    rng = np.random.default_rng(7)
    src_times = np.sort(np.r_[rng.uniform(T0, T1, 150), rng.uniform(40.0, 60.0, 100)])
    bkg_times = np.sort(rng.uniform(T0, T1, 750))
    return _event(src_times, BACKSCAL_SRC), _event(bkg_times, BACKSCAL_BKG)


def test_legacy_options_are_not_in_signature():
    assert not set(LEGACY_DEFAULTS) & set(inspect.signature(txx).parameters)


def test_project_background_counts_onto_source_grid():
    from jinwu.timing.timescale import _txx54_project_counts_to_src_grid

    projected = _txx54_project_counts_to_src_grid(
        src_left=np.array([0., 1., 2., 3.]),
        src_right=np.array([1., 2., 3., 4.]),
        bkg_left=np.array([-1., 1.]),
        bkg_right=np.array([1., 3.]),
        bkg_counts=np.array([4., 8.]),
    )
    np.testing.assert_array_equal(projected, [2., 4., 4., 0.])


def test_legacy_options_at_defaults_are_accepted(events):
    src, bkg = events
    result = txx(src, background=bkg, nmc=0, **LEGACY_DEFAULTS)
    assert np.isfinite(result['t90'])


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
