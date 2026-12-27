"""Independent phase sums and regressions for selection-aware lag inference."""

import numpy as np
import pytest
from astropy import units as u
from jinwu.timing import calibrate_lags, mccf, spectral_lags
from jinwu.timing._lag_profile import PeakProfile, profile_regions


def _native(*, reference=0, spatial=False, weak=False):
    t = np.arange(83)
    live = 0.02 * (1 - (t % 7) / 20)
    pulses = np.exp(-0.5 * ((t - np.array([45, 36, 49])[:, None]) / 4.5) ** 2)
    raw = np.rint((500 + 5000 * pulses) * live).astype(int)
    options = dict(
        counts=raw,
        reference=reference,
        time_edges=np.arange(84) * 20 * u.ms,
        exposure=live * u.s,
        max_lag=300 * u.ms,
        n_simulations=100,
        seed=753,
        bands=[[1, 2], [2, 3], [3, 5]] * u.keV,
    )
    if weak:
        raw[2, :] = 0
    if spatial:
        return spectral_lags(
            **options, off_counts=np.rint(2000 * live[None, :] * np.ones_like(raw)), alpha=0.25
        )
    weights = np.stack((0.8 - t / 200, 0.2 + t / 200)) * live
    return spectral_lags(**options, off_counts=[[500, 500], [520, 450], [450, 550]], off_weights=weights)


@pytest.mark.parametrize("center", [False, True])
def test_phase_normalized_mccf_matches_direct_sum_at_noncommensurate_stride(center):
    raw = _native(reference=None)
    measured = mccf(raw, widths=[0.10, 0.06] * u.s, lag_step=40 * u.ms, subtract_mean=center)
    native = raw.lightcurves
    net = native["on"].value - native["expected_background"].value
    live = native["exposure"].value
    for j, row in enumerate(measured.scales):
        m = round(row["width"] / 0.02)
        rate = np.array(
            [net[i : i + m].sum(axis=0) / live[i : i + m].sum() for i in range(len(live) - m + 1)]
        )
        for r in range(m):
            phase = rate[r::m]
            if center:
                phase -= phase.mean(axis=0)
            phase /= np.linalg.norm(phase, axis=0)
        x, y = rate[:, row["reference"]], rate[:, row["band"]]
        ccf = np.correlate(x, y, "full") / m
        offsets = np.rint(measured.ccf["shift"].value / 0.02).astype(int)
        np.testing.assert_allclose(measured.ccf["ccf"][:, j], ccf[len(x) - 1 + offsets], atol=1e-13)
    # At 40 ms steps the last pair is almost at the search boundary (-260 ms).
    # Its uncentered 100 ms maximum lies on the edge and cannot be interpolated.
    np.testing.assert_array_equal(measured.pairs["n_valid"], [2, 2, 2 if center else 1])
    assert measured.scales[-1]["status"] == ("ok" if center else "edge_peak")
    assert measured.pairs[0]["lag"] > 0 > measured.pairs[1]["lag"]
    if not center:
        same = mccf(raw, widths=20 * u.ms, subtract_mean=False)
        np.testing.assert_allclose(same.ccf["ccf"], raw.ccf["ccf"], atol=2e-14)
        np.testing.assert_allclose(same.pairs["lag"], raw.pairs["lag"], atol=2e-14)


@pytest.mark.parametrize("spatial", [True, False])
def test_each_poisson_draw_reuses_raw_counts_for_all_pairs_and_windows(spatial):
    from jinwu.timing._lag_counts import NativeCounts
    from jinwu.timing.lag_mccf import _checked_inputs

    raw = _native(spatial=spatial)
    scan = mccf(raw, widths=[40, 80, 120] * u.ms)
    data = NativeCounts.from_result(raw)
    _, bgstream = np.random.SeedSequence(631).spawn(2)
    on_rng, off_rng = map(np.random.default_rng, bgstream.spawn(2))
    result = calibrate_lags(scan, smoothing=0.04 * u.s, n_simulations=199, seed=631, family_size=4)
    # Replay one entire null trial directly from the disjoint Poisson cells.
    on_mean = result.null_rate.value * data.live + data.project(result.off_mean.value)
    off = off_rng.poisson(result.off_mean.value)
    projected = data.alpha[:, None] * off if spatial else off @ data.weights
    trial = on_rng.poisson(on_mean) - projected
    grid, _ = _checked_inputs(scan)
    actual = result.simulations["null_loss"][0]
    expected = PeakProfile.fit(grid.curves(trial)).gain
    np.testing.assert_allclose(actual, expected.ravel(), atol=1e-14)
    for row in result.pairs:
        assert row["status"] == "ok"
        sel = result.scales["band"] == row["band"]
        assert np.count_nonzero(sel & result.scales["selected"]) == 1
        assert row["gain"] == max(result.scales["gain"][sel])
        winner = result.simulations["selected"].value[:, sel]
        np.testing.assert_array_equal(winner.sum(axis=1), 1)
        np.testing.assert_allclose(winner.mean(axis=0), result.scales["selection_fraction"][sel])
        assert row["p_fixed"] <= row["p_zero"] <= row["p_family"]
        assert row["span_low"] <= row["lag_span"] <= row["span_high"]
        null = result.simulations["null_loss"].value[:, sel].max(axis=1)
        assert row["p_null"] == (1 + (null >= row["gain"]).sum()) / 200
        assert row["p_family"] == min(1.0, 4 * max(row["p_profile"], row["p_null"]))
        parts = result.intervals
        sub = parts[(parts["band"] == row["band"]) & parts["selected"] & (parts["scope"] == "family")]
        assert len(sub) == row["family_parts"]
        assert not row["reject_zero"] == np.any((sub["low"] <= 0) & (sub["high"] >= 0))
        assert np.any((sub["low"] <= row["lag"]) & (sub["high"] >= row["lag"]))
    assert result.pairs.meta["family_size"] == 4
    assert result.pairs.meta["p_floor"] == 0.005


@pytest.mark.parametrize(("confidence", "factor"), [(0.68, 2), (0.90, 1), (0.95, 5), (0.99, 2)])
def test_exact_monte_carlo_rank_has_same_decision_as_interval(confidence, factor):
    from jinwu.timing.lag_calibration import _cutoff, _rank_limit, _tail

    reference = np.arange(199)
    cutoff = _cutoff(reference, confidence, factor)
    assert factor * _tail(reference, cutoff) > 1.0 - confidence
    p = factor * _tail(reference, cutoff + 0.5)
    assert p == pytest.approx(1.0 - confidence)
    assert 1 + np.count_nonzero(reference >= cutoff + 0.5) == _rank_limit(len(reference), confidence, factor)


def test_multiscale_span_uses_disconnected_components_and_distinct_widths():
    from jinwu.timing._lag_stability import _span_bounds

    outer = np.array([[-10.0, -4.0], [3.0, 10.0]])
    inner = np.array([[-1.0, 1.0]])
    assert _span_bounds([outer, inner]) == (2.0, 11.0)
    assert _span_bounds([outer, inner, np.array([[-8.0, -7.0]])]) == (6.0, 18.0)
    assert _span_bounds([outer, np.array([[1.0, 3.0]])]) == (0.0, 13.0)


def test_interpolated_loss_inversion_keeps_gaps_and_limited_components():
    scores = np.array([0.62, 0.1, 0.64, 0.20, 0.55, 0.77, 0.6, 0.1, 0.17])
    points = np.linspace(-4.0, 4.0, 2001)
    curve = PeakProfile.fit(np.broadcast_to(scores, (len(points), len(scores))))
    assert curve.loss(curve.lag).max() == 0
    for cutoff in [0.04, 0.20, 0.8, np.inf]:
        intervals = profile_regions(scores, curve.lag[0], 1.0, cutoff)
        covered = np.any([(lo <= points) & (points <= hi) for lo, hi in intervals], axis=0)
        np.testing.assert_array_equal(covered, curve.loss(points) <= cutoff)
        if cutoff == 0.20:
            assert len(intervals) == 3 and intervals[0, 0] == -4


def test_missing_band_and_invalid_search_fail_closed():
    raw = _native(weak=True)
    for widths in ([0.04, 0.04], [0.041], [0.02, 0.6], []):
        with pytest.raises(ValueError):
            mccf(raw, widths=widths * u.s)
    with pytest.raises(ValueError, match="lag_step"):
        mccf(raw, widths=0.08 * u.s, lag_step=0.01 * u.s)
    scan = mccf(raw, widths=[40, 80] * u.ms)
    calibration = calibrate_lags(scan, smoothing=50 * u.ms, n_simulations=100, family_size=15)
    weak = calibration.pairs[1]
    assert weak["status"] == "weak_signal" and weak["direction"] == "incomplete"
    assert np.ma.is_masked(weak["reject_zero"]) and np.isnan(weak["p_zero"])
    assert calibration.pairs.meta["resolution_limited"]
    assert calibration.pairs[0]["family_limited"]
    with pytest.raises(ValueError, match="null_rate"):
        calibrate_lags(scan, smoothing=50 * u.ms, null_rate=calibration.source_rate)
    scan.scales.reverse()
    with pytest.raises(ValueError, match="complete"):
        calibrate_lags(scan, smoothing=50 * u.ms)


def test_asymmetric_band_widths_can_have_a_shared_zero_lag_null():
    raw = _native(reference=None)
    scan = mccf(raw, widths=[40, 80, 120] * u.ms, subtract_mean=False)
    # Use the one-bin scan for the symmetric null so different fractional
    # live times do not skew the peaks of integrated asymmetric exposures.
    single = mccf(raw, widths=20 * u.ms)
    t = np.arange(83) - 41
    null = 5000 * np.exp(-0.5 * (t / np.array([4, 6, 9])[:, None]) ** 2) * u.ct / u.s
    kwargs = dict(
        source_rate=null,
        null_rate=null,
        off_mean=raw.bands["off_by_window"] * u.ct,
        n_simulations=199,
        seed=874,
    )
    result = calibrate_lags(single, **kwargs)
    assert np.all(result.pairs["scale_status"] == "single_width")
    np.testing.assert_allclose(result.scales["model_lag"], 0, atol=1.0e-13)
    assert np.all(result.pairs["p_zero"] == result.pairs["p_fixed"])
    assert np.all(result.pairs["p_family"] == result.pairs["p_null_family"])
    with pytest.raises(ValueError, match="either smoothing"):
        calibrate_lags(scan, smoothing=0.1 * u.s, **kwargs)
    with pytest.raises(ValueError, match="off_mean"):
        calibrate_lags(scan, source_rate=null, off_mean=null.value * u.ct)
    with pytest.raises(ValueError, match="family_size"):
        calibrate_lags(scan, family_size=2, **kwargs)


def test_diagnostics_filter_unselected_intervals_and_keep_weak_widths():
    from jinwu.plotting.lags import plot_lag_energy, plot_lag_stability
    from matplotlib import pyplot as plt

    scan = mccf(_native(weak=True), widths=[40, 80, 120] * u.ms)
    result = calibrate_lags(scan, smoothing=0.04 * u.s, n_simulations=199, seed=631)
    for data in (scan, result):
        ax = plot_lag_stability(data, band=2)
        assert len(ax.texts) == 3 and ax.get_xlim()[0] < 0.04 < 0.12 < ax.get_xlim()[1]
        plt.close(ax.figure)
        ax = plot_lag_energy(data)
        lines = [line.get_segments() for line in ax.collections if hasattr(line, "get_segments")]
        assert sum(map(len, lines)) == 1 + (result.pairs[0]["family_parts"] if data is result else 0)
        plt.close(ax.figure)
