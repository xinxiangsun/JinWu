"""Conditional flux and weak-signal likelihood checks."""
from dataclasses import replace

import astropy.units as u
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from jinwu.instruments import instrument
from jinwu.spectral.upperlimit import (
    CountTemplateModel, UpperLimitObservation, estimate_upper_limit, source_flux_likelihood,
)
from jinwu.statistics import GaussianNetRateObservation, FluxLikelihood, FluxRatioEvent, stack_flux_ratio
from jinwu.statistics.model_comparison import onoff_log_marginal_likelihood


def test_ratio_stack_propagates_draws_before_combining_events():
    grid = np.arange(9.)
    a = FluxLikelihood.gaussian(grid, -1., 1.)
    b = FluxLikelihood.gaussian(grid, 3., 2.)
    r = np.arange(5.)
    events = [FluxRatioEvent("X", a, [1., 2.], weights=[1, 3]), FluxRatioEvent("Y", b, 1.)]
    stack = stack_flux_ratio(events, r, dark_fraction=[0., .4, 1.])
    lx = .25*np.exp(-.5*(r+1)**2) + .75*np.exp(-.5*(2*r+1)**2)
    ly = np.exp(-.5*((r-3)/2)**2)
    for j, f in enumerate(stack.dark_fraction):
        expected = ((1-f)*lx + f*lx[0])*((1-f)*ly + f*ly[0])
        np.testing.assert_allclose(stack.loglike[0, j], np.log(expected))
    assert stack.upper_bound(9.) is None  # all-dark branch remains compatible
    # Two instruments measuring one event must share the very same X-ray draw.
    common = FluxLikelihood.combine(a, b)
    group = stack_flux_ratio([FluxRatioEvent("X", common, [1., 2.], weights=[1, 3])], r)
    expected = .25*np.exp(a.loglike[:5]+b.loglike[:5]) + .75*np.exp(a.loglike[::2]+b.loglike[::2])
    np.testing.assert_allclose(group.loglike.ravel(), np.log(expected))
    zero = stack_flux_ratio([FluxRatioEvent("Z", a, [0., 1.], weights=[.2,.8])], r)
    np.testing.assert_allclose(np.exp(zero.loglike.ravel()), .2*np.exp(a.loglike[0]) + .8*np.exp(a.loglike[:5]))


def test_lognormal_marginalization_and_upper_crossing():
    grid = np.r_[0., np.geomspace(1e-4, 500, 20001)]
    curve = FluxLikelihood.gaussian(grid, 2., .3)
    result = stack_flux_ratio([FluxRatioEvent("evt", curve, 1., x_sigma_dex=.1)],
                              [0., 1., 2., 5.], scatter_dex=.2)
    for i, r in enumerate(result.ratio[1:], 1):
        def integrand(z, r=r):
            flux = r*10**(np.hypot(.1, .2)*z)
            return norm.pdf(z)*np.exp(-.5*((flux-2.)/.3)**2)
        ref = quad(integrand, -10, 10, epsabs=1e-12)[0]
        assert np.exp(result.loglike[0, 0, i]) == pytest.approx(ref, rel=2e-6)
    fixed = stack_flux_ratio([FluxRatioEvent("evt", curve, 2.)], np.linspace(0, 2, 201))
    assert fixed.best_fit["ratio"] == pytest.approx(1.)
    assert fixed.upper_bound(4.) == pytest.approx(1.3, abs=1e-5)
    assert fixed.ts == pytest.approx((2/.3)**2, rel=1e-6)
    with pytest.raises(ValueError, match="Extend"):
        stack_flux_ratio([FluxRatioEvent("evt", curve, 1.)], [0., 2.], scatter_dex=1.)


def test_net_rate_covariance_units_and_non_detections():
    unit = u.ct / u.s
    cov = np.array([[2., -.5], [-.5, 1.]])
    data = np.array([-3., .5])
    model = np.array([.8, 1.])
    obs = GaussianNetRateObservation("net", data*unit, model*unit, covariance=cov*unit**2)
    trial = np.arange(5.)
    curve = FluxLikelihood.from_net_rate(trial * 1e-12*u.W/u.m**2, obs, flux_per_amplitude=1e-9)
    diff = data - trial[:, None]*model
    stat = ((diff @ np.linalg.inv(cov))*diff).sum(axis=1)
    np.testing.assert_allclose(curve.delta_stat, stat - stat.min(), atol=1e-13)
    assert curve.delta_stat[0] == 0
    with pytest.raises(u.UnitConversionError):
        FluxRatioEvent("evt", curve, 5*u.s)


def test_onoff_scan_roundtrip_and_profile_guard(tmp_path):
    cfg = instrument("WXT")
    cfg.upper_limit = replace(cfg.upper_limit, result_modes=("observed_upper_bound",))
    obs = UpperLimitObservation("aperture", source_counts=np.array([3, 0]),
        unit_source_counts=np.array([2., 1.]), background_counts=np.array([4, 1]), alpha=.1)
    kw = dict(instrument_config=cfg, model=CountTemplateModel("pl", flux_per_amplitude=1e-10),
              interval=(0., 10.))
    trial = np.linspace(0, 8, 201)
    with pytest.raises(ValueError, match="start at zero"):
        source_flux_likelihood(obs, trial[1:]*1e-10, **kw)
    marginal = source_flux_likelihood(obs, trial*1e-10, background_prior=(1., .5), **kw)
    for i in [0, 11, 75, 200]:
        expected = onoff_log_marginal_likelihood([3, 0], [4, 1], trial[i]*obs.unit_source_counts, .1,
                                                background_prior_shape=1., background_prior_rate=.5)
        assert marginal.loglike[i] == pytest.approx(expected)
    bound = estimate_upper_limit(obs, output_dir=tmp_path, plots=False, **kw)
    live, saved = FluxLikelihood.from_scan(bound), FluxLikelihood.from_scan(tmp_path)
    profile = source_flux_likelihood(obs, saved.flux, **kw)
    for curve in [live, saved]:
        np.testing.assert_allclose(curve.delta_stat, profile.delta_stat, atol=1e-12)
        assert curve.profile and not marginal.profile
    for name, curve in [("marginal", marginal), ("profile", profile), ("imported", saved)]:
        path = curve.write(tmp_path / f"{name}.ecsv")
        restored = FluxLikelihood.read(path)
        np.testing.assert_array_equal(restored.loglike, curve.loglike)
        np.testing.assert_array_equal(restored.flux.value, curve.flux.value)
        assert restored.flux.unit == curve.flux.unit and restored.profile == curve.profile
        assert restored.metadata == curve.metadata
        with pytest.raises(FileExistsError):
            curve.write(path)
    with pytest.raises(ValueError, match="marginal"):
        stack_flux_ratio([FluxRatioEvent("evt", saved, 1e-12)], [0, 1], scatter_dex=.1)
    with pytest.raises(TypeError, match="FluxLikelihood"):
        FluxRatioEvent("evt", bound.observed_upper_bound, 1e-11)
