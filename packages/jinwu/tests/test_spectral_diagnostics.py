"""Scientific invariants for adaptive grouping and Poisson diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest

from jinwu.instruments.config import FXT, GRM, WXT
from jinwu.integrations.xspec.results import _xspec_off_counts
from jinwu.ogip.binning import minimum_for_target_bins
from jinwu.ogip.validation import check_response_compatibility
from jinwu.spectral.predictive import posterior_predictive_counts
from jinwu.timing import hardness_curve, hardness_ratio


def test_target_bins_respect_counts_and_disjoint_runs():
    assert FXT().spectrum.group_target_bins == (50, 100)
    assert WXT().spectrum.group_target_bins == (20, 20)
    assert GRM().spectrum.group_target_bins is None
    assert minimum_for_target_bins([np.ones(150)], (50, 100)) == (2, 75)
    assert minimum_for_target_bins([np.ones(81)], (20, 20)) == (4, 20)
    assert minimum_for_target_bins([np.array([12, 0, 1])], (20, 20)) == (1, 2)
    assert minimum_for_target_bins([np.ones(3), np.ones(3)], (1, 1))[1] == 2


def test_channel_labels_are_checked_beyond_min_and_max():
    response = SimpleNamespace(tlmin=0, det_chans=4, channel=np.arange(4))
    for labels in ([0, 1, 1, 3], [0, 2, 1, 3], [0, 1.01, 2, 3]):
        assert not check_response_compatibility(SimpleNamespace(channels=labels), response).ok


def test_hardness_low_counts_includes_background_and_flags_empty_bins():
    # With one soft photon and negligible background, H/(H+S) is Beta(1,2).
    quantiles = 1 - 2 * np.sqrt(1 - np.array([0.5, 0.16, 0.84]))
    np.testing.assert_allclose(hardness_ratio(1, 0, 0, 0, alpha=1e-10), quantiles, atol=1e-9)
    m, lo, hi = hardness_ratio(1, 10, 2, 8, alpha=(0.4, 0.3))
    np.testing.assert_allclose(hardness_ratio(2, 8, 1, 10, alpha=(0.3, 0.4)), (-m, -hi, -lo))
    curve = hardness_curve([0, 1], [1, 2], [0, 0], [0, 1], [0, 0], [0, 1], exposure_s=[0, 1], alpha=0.2)
    assert np.isnan(curve["hr"]).all() and list(curve["status"]) == ["no_exposure", "empty_on"]
    with pytest.raises(ValueError, match="integer"):
        hardness_ratio(0.5, 0, 0, 1, alpha=0.1)


def test_predictive_recovers_raw_off_and_profiles_per_draw():
    spectrum = SimpleNamespace(exposure=100, areaScale=2, backScale=0.5, values=(0.04, 0.00))
    bg = SimpleNamespace(exposure=200, areaScale=3, backScale=2, values=(0.005, 0))
    off, alpha = _xspec_off_counts(spectrum, bg)
    np.testing.assert_array_equal(off, [6, 0])
    np.testing.assert_allclose(alpha, 1/12)
    signal = np.array([[1, 2], [3, 4]])
    result = posterior_predictive_counts(signal, [4, 0], off=off, alpha=alpha, rng=np.random.default_rng(21))
    a = result["arrays"]
    np.testing.assert_allclose(a["expected_on"], signal + alpha * a["expected_off"])
    assert a["expected_off"][0, 0] > a["expected_off"][1, 0]
    np.testing.assert_array_equal(a["expected_off"][:, 1], 0)
    assert result["summary"]["observed_off"] == 6
    with pytest.raises(ValueError, match="background"):
        posterior_predictive_counts(signal, [4, 0], off=off, alpha=alpha, known_background=0, rng=np.random.default_rng())
