"""Regression coverage for daily temporal fits and their products."""

import json

import numpy as np
import pytest
from scipy.integrate import quad

from jinwu.ogip.data import LightcurveData
from jinwu.workflows.products import NetLightcurve, load_net_lightcurve, save_net_lightcurve
from jinwu.timing.temporal_fit import fit_binned_lightcurve
from jinwu.ep.daily_lightcurve import fit_daily_lightcurve


@pytest.mark.parametrize("model", ["powerlaw", "broken_powerlaw", "smoothly_broken_powerlaw"])
def test_fit_flux_recovers_bin_mean_and_excludes_limits(tmp_path, model):
    norm, early, late, break_s = 3e-11, 0.6, -2.4, 16.

    def flux(time):
        ratio = time / break_s
        if model == "powerlaw":
            return norm * ratio**early
        if model == "broken_powerlaw":
            return norm * ratio**(early if ratio < 1 else late)
        return norm * ratio**early / (1 + ratio**(early - late))

    edges = np.r_[0., np.geomspace(1., 80., 14)]
    meta = {
        "time_reference": "seconds_since_t0", "t0_utc": "2026-11-22T08:59:07.850",
        "flux_band_keV": [0.5, 4.0], "flux_frame": "observer", "flux_kind": "unabsorbed",
        "flux_unit": "erg cm^-2 s^-1", "instrument": "WXT",
    }
    rows = []
    means = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        points = [break_s] if start < break_s < stop else None
        mean = quad(flux, start, stop, points=points, epsabs=1e-18)[0] / (stop - start)
        means.append(mean)
        rows.append({
            **meta, "t_start": start, "t_stop": stop, "flux": mean,
            "error_minus": 0.10 * mean, "error_plus": 0.15 * mean, "is_upper_limit": False,
        })
    rows.append({**meta, "t_start": 100, "t_stop": 110, "flux": 2e-14, "is_upper_limit": True})
    source = tmp_path / "flux_rows.json"
    source.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "fit"
    result = fit_daily_lightcurve(source, output, model=model, observable="flux")

    assert result["status"] == "completed"
    assert result["excluded_bins"]["upper_limits"] == 1
    assert result["time_reference_utc"] == meta["t0_utc"]
    params = result["parameters"]
    if model == "powerlaw":
        assert params["index"]["value"] == pytest.approx(early, abs=1e-5)
        assert params["norm"]["value"] == pytest.approx(flux(params["reference_s"]["value"]), rel=1e-5)
    else:
        assert params["index1"]["value"] == pytest.approx(early, abs=1e-5)
        assert params["index2"]["value"] == pytest.approx(late, abs=1e-5)
        assert params["t_break"]["value"] == pytest.approx(break_s, rel=1e-5)
        assert params["norm"]["value"] == pytest.approx(norm, rel=1e-5)
    predictions = np.genfromtxt(output / "predictions.csv", delimiter=",", names=True)
    np.testing.assert_allclose(predictions["model_bin_mean"], means, rtol=1e-5, atol=0)
    np.testing.assert_allclose(predictions["sigma"], np.asarray(means) * 0.125, rtol=1e-8, atol=0)
    assert (output / "fit.png").stat().st_size > 0


def test_count_curve_rebases_time_and_keeps_signed_measurements(tmp_path):
    timezero, reference = 217500010., 217500000.
    time = np.arange(2.5, 32.5, 5.)
    width = np.full(len(time), 5.)
    rate = np.array([4., 3., -0.2, 1.2, 0.6, 0.1])
    err = np.array([0.7, 0.6, 0.5, 0.4, 0.3, 0.])
    counts = NetLightcurve(
        time, width, np.ones_like(time), rate + 1, err, np.ones_like(time),
        np.zeros_like(time), rate, err, 1.0, timezero,
    )
    source = save_net_lightcurve(counts, tmp_path / "count")["net_ecsv"]
    curve = load_net_lightcurve(source).as_lightcurve(reference_time=reference)
    assert isinstance(curve, LightcurveData)
    np.testing.assert_array_equal(curve.absolute_time, time + timezero)
    np.testing.assert_array_equal(curve.bin_exposure, width)
    np.testing.assert_array_equal(curve.rate, rate)
    np.testing.assert_array_equal(curve.rate_err, err)
    output = tmp_path / "fit"
    result = fit_daily_lightcurve(source, output, model="powerlaw", observable="count_rate",
                                   time_reference_ep_s=reference, time_min_s=15.)
    assert result["status"] == "requires_review"
    assert result["time_reference_ep_s"] == reference
    assert result["excluded_bins"]["outside_fit_window"] == 1
    assert result["excluded_bins"]["invalid_measurement_or_error"] == 1
    predictions = np.genfromtxt(output / "predictions.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(predictions["time_s"], [17.5, 22.5, 27.5, 32.5])
    assert predictions["value"][1] == pytest.approx(-0.2)


def test_empty_flux_records_insufficient_data(tmp_path):
    source = tmp_path / "flux_rows.json"
    source.write_text("[]\n", encoding="utf-8")
    output = tmp_path / "fit"
    result = fit_daily_lightcurve(source, output, model="powerlaw", observable="flux")
    assert result["status"] == "insufficient_data"
    assert result["fitted_bins"] == 0
    assert sorted(p.name for p in output.iterdir()) == ["fit.json"]


def test_core_fit_averages_over_supplied_gtis():
    start = np.array([1., 4., 10., 24.])
    stop = 2 * start
    good_stop = 1.25 * start
    value = 4 * np.log(good_stop / start) / (good_stop - start)
    bins = np.column_stack((start, stop, value, 0.05 * value, 0.05 * value, good_stop - start))
    gtis = np.column_stack((start, good_stop))

    fit = fit_binned_lightcurve(bins, model="powerlaw", gtis=gtis)
    assert fit.summary["status"] == "completed"
    assert fit.summary["partial_bins_assuming_uniform_exposure"] == 0
    assert fit.summary["parameters"]["index"]["value"] == pytest.approx(-1.)
    np.testing.assert_allclose(fit.predictions, value, rtol=1e-7)
    good = good_stop - start
    overlapping = np.concatenate((
        np.column_stack((start + 0.4 * good, good_stop)),
        np.column_stack((start, start + 0.75 * good)),
    ))
    fit = fit_binned_lightcurve(bins, model="powerlaw", gtis=overlapping)
    np.testing.assert_allclose(fit.predictions, value, rtol=1e-7)
    with pytest.raises(ValueError, match="Binned exposure disagrees"):
        fit_binned_lightcurve(bins, model="powerlaw", gtis=np.column_stack((start, stop)))
