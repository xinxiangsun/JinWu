"""Regression checks for the sign, normalization, OFF covariance and lag diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from jinwu.timing import SpectralLagResult, spectral_lags


def _inputs():
    on = np.full((3, 32), 10)
    for i, peak in enumerate((16, 12, 18)):
        on[i, peak-1:peak+2] += [200, 500, 200]
    return dict(counts=on, off_counts=np.full_like(on, 50), alpha=0.2,
                time_edges=np.arange(33) * 250 * u.ms, bands=[[1, 2], [2, 3], [4, 6]] * u.keV,
                exposure=np.full(32, 0.25) * u.s, max_lag=2 * u.s, n_simulations=200, seed=45)


def test_lag_sign_reference_shared_draws_and_roundtrip(tmp_path):
    inputs = _inputs()
    result = spectral_lags(**inputs, reference=None)
    np.testing.assert_allclose(result.pairs["lag"], [1, -0.5, -1.5])
    assert np.all(result.pairs["status"] == "ok")
    assert result.pairs["lag"].unit == u.s
    # The same random realization of a given band is used across pairs.
    reversed_ref = spectral_lags(**inputs, reference=1)
    np.testing.assert_allclose(result.simulations["lag"][:, 0], -reversed_ref.simulations["lag"][:, 0])
    np.testing.assert_allclose(result.simulations["lag"][:, 2], reversed_ref.simulations["lag"][:, 1])
    result.write(tmp_path)
    loaded = SpectralLagResult.read(tmp_path)
    assert loaded.pairs.meta == result.pairs.meta
    np.testing.assert_array_equal(loaded.simulations["lag"], result.simulations["lag"])
    with pytest.raises(FileExistsError):
        result.write(tmp_path)


def test_linear_normalization_live_times_and_off_projection():
    inputs = _inputs()
    del inputs["alpha"]
    off = np.array([[90, 300], [200, 50], [120, 150]])
    live = np.linspace(0.17, 0.25, 32)
    x = np.linspace(0.1, 0.9, 32)
    weights = np.array([1-x, x]) * live / 5
    result = spectral_lags(**{**inputs, "off_counts": off, "exposure": live * u.s, "off_weights": weights})
    curves = (inputs["counts"] - off @ weights) / live
    for i, y in enumerate(curves[1:]):
        expected = np.correlate(curves[0], y, "full") / (np.linalg.norm(curves[0]) * np.linalg.norm(y))
        np.testing.assert_allclose(result.ccf["ccf"][:, i], expected[23:40], atol=1e-13)
    variance = inputs["counts"].sum(axis=1) + off @ (weights.sum(axis=1)**2)
    np.testing.assert_allclose(result.bands["noise"]**2, variance)


def test_lag_invalid_edges_ties_missing_exposure_and_low_counts():
    inputs = _inputs()
    limited = spectral_lags(**{**inputs, "max_lag": 1 * u.s})
    assert limited.pairs[0]["status"] == "edge_peak" and np.isnan(limited.pairs[0]["lag"])
    on = inputs["counts"]
    on[1] = 10
    on[1, [12, 20]] = 100
    on[2] = 10
    result = spectral_lags(**inputs)
    assert list(result.pairs["status"]) == ["tied_peak", "weak_signal"]
    assert np.isnan(result.pairs["lag"]).all()
    on[2] = 20
    assert spectral_lags(**inputs).pairs[1]["status"] == "flat"
    with pytest.raises(ValueError, match="disjoint"):
        spectral_lags(**{**inputs, "bands": [[1, 2], [1.5, 3], [4, 6]] * u.keV})
    with pytest.raises(ValueError, match="uniform"):
        spectral_lags(**{**inputs, "time_edges": np.r_[np.arange(32), 34] * u.s})
    with pytest.raises(u.UnitConversionError):
        spectral_lags(**{**inputs, "counts": on * u.ct / u.s})
    with pytest.raises(u.UnitConversionError):
        spectral_lags(**{**inputs, "counts": result.lightcurves["net_rate"].T})
    inputs["exposure"][3] = 0 * u.s
    with pytest.raises(ValueError, match="exposure"):
        spectral_lags(**inputs)


def test_bright_constant_sources_have_no_measurable_lag():
    rng = np.random.default_rng(0)
    on = rng.poisson(1020, (2, 256))
    off = rng.poisson(100, (2, 256))
    result = spectral_lags(
        on, time_edges=np.arange(257) * u.s, bands=[[1, 2], [2, 4]] * u.keV,
        alpha=.2, off_counts=off, exposure=np.ones(256) * u.s, max_lag=50 * u.s,
        n_simulations=300, seed=404,
    )
    assert result.pairs[0]["peak_ccf"] > .99
    assert result.pairs[0]["status"] == "no_variability"
    assert np.isnan(result.pairs[0]["lag"])


def test_count_windows_handles_timezero_and_refuses_a_partial_gti():
    from jinwu.timing.lag_events import count_windows

    events = SimpleNamespace(
        header={"TIMEUNIT": "s"}, timezero=99.0, absolute_time=np.array([100., 101., 102., 103.]),
        gti_start=np.array([1.]), gti_stop=np.array([4.]),
        raw_columns={"PI": np.array([50, 139, 399, 51])},
    )
    inputs = events, "PI", [(50, 139), (140, 399)], [[0, 1], [1, 2], [2, 3]], 100.
    np.testing.assert_array_equal(count_windows(*inputs), [[1, 1, 0], [0, 0, 1]])
    events.gti_start = np.array([1., 2.5])
    events.gti_stop = np.array([2.25, 4.])
    with pytest.raises(ValueError, match="GTI"):
        count_windows(*inputs)
