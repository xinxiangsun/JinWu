"""Check band normalization, censor direction and afterglow model conventions."""
import astropy.units as u
from astropy.utils.masked import Masked
import numpy as np
import pytest
from scipy.special import log_ndtr

from jinwu.photometry import OpticalObservation
from jinwu.physics.optical import Bandpass, band_extinction, beta_ox, deredden, lyman_break_scan
from jinwu.physics.afterglow import (
    afterglow_peak, closure_relations, initial_lorentz_factor, smooth_peak_time,
)
from jinwu.timing import fit_binned_lightcurve


def test_photon_weighting_and_two_dust_frames():
    class LinearLaw:
        def extinguish(self, wave, *, Ebv=None, Av=None):
            mag = wave.to_value(u.um) * (Ebv if Av is None else Av)
            return 10**(-.4*mag)

    law = LinearLaw()
    wave = np.linspace(400., 700., 301)*u.nm
    band = Bandpass(Masked(wave, mask=False), np.ones(301))
    assert band.mean_fnu(np.ones(301)*u.mJy).to_value(u.uJy) == pytest.approx(1000.)
    expected_pivot = np.sqrt((700**2-400**2)/(2*np.log(700/400)))
    assert band.pivot.to_value(u.nm) == pytest.approx(expected_pivot, rel=1e-6)
    # beta=1 cancels the 1/lambda photon weight for a flat response.
    a = band_extinction(band, beta=1., mw_ebv=.2, host_av=.6, redshift=2.,
                        mw_law=law, host_law=law)
    rate = .4*np.log(10)*(.2+.6/3)
    transmission = (np.exp(-.4*rate)-np.exp(-.7*rate))/(.3*rate)
    assert a.value == pytest.approx(-2.5*np.log10(transmission), rel=1e-6)
    assert deredden(20*u.ABmag, a).value == pytest.approx(20-a.value)
    assert deredden(-5*u.uJy, a).value == pytest.approx(-5/transmission)
    with pytest.raises(ValueError, match="redshift"):
        band_extinction(band, host_av=.5)
    with pytest.raises(ValueError, match="missing"):
        Bandpass(Masked(wave, mask=wave.value < 500), band.throughput)


def test_dark_burst_limit_and_uncertainty_directions():
    kw = dict(optical=1.e14*u.Hz, xray=1.e18*u.Hz, beta_x=1.1)
    assert beta_ox(99., 1., optical_upper=True, **kw).jakobsson == "dark"
    result = beta_ox(110., 1., optical_upper=True, **kw)
    assert (result.limit, result.jakobsson, result.van_der_horst) == ("upper", "indeterminate", "dark")
    result = beta_ox(.2*u.mJy, 1*u.uJy, xray_upper=True, **kw)
    assert result.limit == "lower" and result.jakobsson == "not_dark"
    assert result.van_der_horst == "indeterminate"  # 0.575 < beta_X - 0.5
    assert beta_ox(.3*u.mJy, 1*u.uJy, xray_upper=True, **kw).van_der_horst == "not_dark"
    result = beta_ox(100., 1., optical_error=(1., 20.), xray_error=(.1, .2), **kw)
    np.testing.assert_allclose(result.beta_range, np.log10([99/1.2, 120/.9])/4)
    assert result.jakobsson == "indeterminate"
    with pytest.raises(ValueError, match="detection"):
        beta_ox(1., 2., optical_upper=True, xray_upper=True, **kw)


def test_observation_uses_calibration_and_galactic_correction_once():
    from dataclasses import replace

    obs = OpticalObservation.from_magnitude(magnitude=21., error=.2, time="2025-02-01",
        telescope="T", instrument="I", band="red", system="AB", source="example",
        galactic_extinction_status="uncorrected", galactic_extinction=.1, extinction_source="test")
    fx = .1*u.uJy
    result = beta_ox(obs, fx, optical=650*u.nm)
    corrected = replace(obs, magnitude=20.9, galactic_extinction_status="corrected")
    other = beta_ox(corrected, fx, optical=650*u.nm)
    np.testing.assert_allclose(result.beta_range, other.beta_range)
    with pytest.raises(ValueError, match="extinction_unavailable"):
        beta_ox(replace(obs, galactic_extinction_status="unknown"), fx, optical=650*u.nm)


def test_lyman_break_limit_likelihood_and_colors():
    bands = [Bandpass(np.linspace(w-200, w+200, 11), np.ones(11)) for w in (5000, 6000, 9000, 11000)]
    z = np.array([0., 3., 5., 6., 9.])
    result = lyman_break_scan(bands, [2, 2, 10, 10], [1]*4, z, beta=0.,
                               upper_limit=[True, True, False, False])
    assert result.meta["candidate"] and result.meta["n_blue_nondetections"] == 2
    assert result.meta["color_is_lower_limit"] == [True, True, False, False]
    assert result.meta["ab_colors"][0] == pytest.approx(-2.5*np.log10(.2))
    i = np.argmax(result["loglike"])
    assert result["loglike"][i] == pytest.approx(2*log_ndtr(2))
    assert result["fnu_1um"][i].value == pytest.approx(10.)
    # Signed forced photometry uses the Gaussian density, not another upper limit.
    r = lyman_break_scan(bands, [-1, 0, 10, 10], np.ones(4), z, beta=0.)
    assert max(r["loglike"]) == pytest.approx(-.5)
    clear = lyman_break_scan(bands, [5]*4, [1]*4, z, beta=0., igm=lambda wave, z: 1.)
    assert not clear.meta["candidate"]
    np.testing.assert_allclose(clear["delta_stat"], 0.)
    with pytest.raises(ValueError, match="positive measured"):
        lyman_break_scan(bands, [1]*4, [1]*4, z, upper_limit=True)


def test_afterglow_peak_uses_turnover_and_timing_bound_reverses():
    center = np.geomspace(10., 1000., 19)
    flux = 10/((center/100.)**-3 + (center/100.))
    bins = np.column_stack((center-.01, center+.01, flux, .01*flux, .01*flux, np.full(19,.02)))
    peak = afterglow_peak(bins)
    expected = 100*3**.25
    assert peak.time.value == pytest.approx(expected, rel=1e-5)
    assert peak.error > 0*u.s and peak.status == "measured"
    assert smooth_peak_time(.1*u.ks, 3, -1).value == pytest.approx(expected)
    assert afterglow_peak(bins[:3]).time is None
    with pytest.raises(ValueError, match="broken"):
        afterglow_peak(fit_binned_lightcurve(bins, model="powerlaw"))
    ism = initial_lorentz_factor([50, 100]*u.s, 1e53*u.erg, 1., density=1/u.cm**3, peak_limit="upper")
    wind = initial_lorentz_factor([50, 100], 1e53, 1., wind_a=3e35/u.cm, peak_limit="lower")
    assert ism.limit == "lower" and ism.value[1]/ism.value[0] == pytest.approx(2**(-3/8))
    assert wind.limit == "upper" and wind.value[1]/wind.value[0] == pytest.approx(2**(-1/4))
    with pytest.raises(ValueError, match="prompt"):
        initial_lorentz_factor(50., 1e53, 1., density=1., prompt_duration=80.)


def test_joint_closure_projection_and_boundary():
    r = closure_relations(1.15, 1.1, alpha_error=.12, beta_error=.1, covariance=.004)
    assert r[0]["medium"] == "ISM/wind" and r[0]["p"] == pytest.approx(2.2)
    assert r[0]["chi2"] < 1.e-20
    row = r[(r["medium"] == "ISM") & (r["regime"] == "nu_m < nu < nu_c")][0]
    assert row["chi2"] == pytest.approx((1.15-1.5*1.1)**2/(.12**2+2.25*.1**2-3*.004))
    fixed = r["status"] == "fixed_indices"
    assert np.all(r["p"].mask[fixed])
    r = closure_relations(.1, .15, alpha_error=.1, beta_error=.1)
    assert r["dof"].mask[r["status"] == "p_boundary"].all()
    with pytest.raises(ValueError, match="positive definite"):
        closure_relations(1., 1., alpha_error=.1, beta_error=.2, covariance=.03)
