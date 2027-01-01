"""Bandpass, joint-draw and dimensional checks for GRB energetics."""

import astropy.units as u
from astropy.cosmology import FlatLambdaCDM, Planck18
from astropy.io import fits
import numpy as np
import pytest

from jinwu.physics.energetics import (
    eiso, energetics, fluence_ratio, k_correction, liso, photon_to_fnu,
    restframe_duration, restframe_epeak, restframe_lightcurve,
)
from jinwu.spectral import BXAFitResult


def test_masked_posterior_and_upper_limit_flags_are_not_measurements():
    samples = np.ma.array([[1., 2e-6], [1., 2e-5]], mask=[[0, 0], [0, 1]])
    with pytest.raises(ValueError, match="Missing.*fluence"):
        energetics({"paramnames": ["photon_index", "fluence"], "samples": samples},
                   redshift=2, observer_band=(10., 1000.))
    with pytest.raises(ValueError, match="upper_limit"):
        restframe_lightcurve([1., 2.], [1., 2.], 1., (1., 4.), (2., 8.),
                             photon_index=2., upper_limit=np.ma.array([True, False], mask=[0, 1]))


def test_energy_integral_log_limit_and_partial_overlap():
    # At Gamma=2 the energy per log interval is constant. The shifted
    # target is 1–4 keV, half of which lies outside the 2–8 keV band.
    k, outside = k_correction(1, [2000, 8000]*u.eV, (2, 8), return_extrapolation=True,
                              photon_index=np.array([2., 2. + 1e-12]))
    np.testing.assert_allclose(k, 1., rtol=2e-12)
    np.testing.assert_allclose(outside, .5, rtol=2e-12)
    k, outside = k_correction([1, 3, 9], (1, 4), (2, 8), photon_index=1.,
                              return_extrapolation=True)
    np.testing.assert_allclose(k, [1, .5, .2])
    np.testing.assert_allclose(outside, [0, 1/3, 1])
    assert k_correction(1, (1, 4), (4, 6), photon_index=2, return_extrapolation=True)[1] == 0
    assert fluence_ratio((1, 4), (4, 16), photon_model=lambda e: e**-1) == pytest.approx(.25)
    assert fluence_ratio(1*u.J/u.m**2, 4000*u.erg/u.cm**2) == pytest.approx(.25)


@pytest.mark.parametrize("z,integrated,peak,s,f,energy,luminosity", [
    (.695, dict(photon_index=1.27, ecut=165/.73), dict(photon_index=.81, ecut=309/1.19),
     8.07, 4.12, 12.01, 9.6),
    (.9578, dict(alpha=-.73, beta=-2.18, epeak=271), dict(alpha=-.78, beta=-2.18, epeak=271),
     101.8, 6.11, 262.2, 30.9),
], ids=["GRB970228", "GRB970828"])
def test_konus_wind_catalog(z, integrated, peak, s, f, energy, luminosity):
    # Tsvetkova et al. (2017), arXiv:1710.08746, Tables 1, 3, 4 and §4.3.2.
    # Rounded BEST spectra and the peak flux on a rest-frame 64 ms timescale.
    bands = dict(redshift=z, observer_band=(10, 1e4), rest_band=(1, (1+z)*1e4),
                 cosmology=FlatLambdaCDM(H0=67.3, Om0=.315))
    ti = energetics(dict(fluence=s*1e-6, **integrated), **bands).samples
    pk = energetics(dict(peak_flux=f*1e-6, **peak), duration=1, **bands).samples
    assert ti["eiso"][0].to_value(u.erg) == pytest.approx(energy*1e51, rel=.001)
    assert pk["liso"][0].to_value(u.erg/u.s) == pytest.approx(luminosity*1e51, rel=.006)
    assert "eiso" not in pk.colnames and "liso" not in ti.colnames


def test_weighted_joint_rows_and_redshift(tmp_path):
    path = tmp_path / "weighted_post.txt"
    path.write_text("weight logl lg10Flux PhoIndex z\n1 -2 -9 1 2\n8 -1 -8 2 1\n1 -2 -7 3 3\n")
    r = energetics(path, observer_band=(1, 2), rest_band=(2, 4), duration=100*u.ms)
    import jinwu as jw
    direct = jw.energetics(
        redshift=[2., 1., 3.], log10_flux=[-9, -8, -7], photon_index=[1, 2, 3],
        weight=[1, 8, 1], observer_band=(1, 2), rest_band=(2, 4), duration=.1,
    )
    for key in r.samples.colnames:
        np.testing.assert_array_equal(direct.samples[key], r.samples[key])
    with pytest.raises(ValueError, match="Unknown measurement"):
        jw.energetics(observer_band=(1, 2), fluance=1)
    with pytest.raises(ValueError, match="fixed="):
        jw.energetics(path, observer_band=(1, 2), photon_index=1.)
    z = np.array([2., 1., 3.])
    area = 4*np.pi*Planck18.luminosity_distance(z).to_value(u.cm)**2
    expected = np.array([1e-9, 1e-8, 1e-7]) * [2/3, 1, 2] * area
    np.testing.assert_allclose(r.samples["luminosity"].value, expected)
    np.testing.assert_allclose(r.samples["eiso"].value, .1*expected/(1+z))
    np.testing.assert_allclose(r.summary()["eiso"].value, .05*expected[1])
    assert "liso" not in r.samples.colnames
    assert r.samples.meta["rest_band_keV"] == (2, 4)
    with pytest.raises(ValueError, match="equal_weighted_post"):
        energetics(tmp_path/"weighted_post_untransformed.txt", observer_band=(1, 2))


def test_bxa_loguniform_transformed_once_and_xspec_group_selection(tmp_path):
    # BXA writes physical values under log(...) names in CHAIN.
    bxa = BXAFitResult("powerlaw", paramnames=["PhoIndex", "log(norm)"],
                       posterior=[[2., -3.], [1., -4.]])
    path = tmp_path / "chain.fits"
    fits.BinTableHDU.from_columns([
        fits.Column(name=name, array=data, format="D")
        for name, data in [("PhoIndex__1", [2., 1.]), ("log(norm)__2", [1e-3, 1e-4]),
                           ("PhoIndex__3", [1., 3.]), ("FIT_STATISTIC", [6., 3.])]
    ], name="CHAIN").writeto(path)
    kw = dict(redshift=1, observer_band=(1, 2), rest_band=(2, 4))
    with pytest.raises(ValueError, match="Ambiguous"):
        energetics(path, **kw)
    selected = energetics(path, columns={"photon_index": "PhoIndex__1", "norm": "log(norm)__2"}, **kw)
    for result in (selected, energetics(bxa, **kw)):
        np.testing.assert_allclose(result.samples["target_flux"].value,
                                   np.array([1e-3*np.log(2), 1e-4])*u.keV.to(u.erg))


def test_peak_requires_a_maximum_and_cutoff_tail_is_resolved():
    result = energetics(dict(alpha=[-2., -1.5], beta=-2.3, e0=20., fluence=1e-6,
                             weight=[1, 3]), redshift=2., observer_band=(1, 20))
    assert result.samples.meta["peak_probability"] == .75
    assert np.isnan(result.summary()["epeak_rest"]).all()
    assert result.samples["epeak_rest"][1] == 30*u.keV
    assert np.isfinite(result.samples["eiso"]).all()
    with pytest.warns(UserWarning, match="below 1 keV"):
        low = energetics({"alpha__1": -1., "beta__2": -2.3, "tem__3": .2, "norm__4": 1.},
                         redshift=2., observer_band=(1, 20))
    assert low.samples.meta["columns"]["e0"] == "tem__3"
    assert low.samples["epeak_rest"][0].value == pytest.approx(.6)
    # Integral for Gamma=1, ecut=1 is exp(-lo) - exp(-hi).
    assert k_correction(0, (500, 5e6), (501, 5e6),
                        photon_index=1., ecut=1.) == pytest.approx(np.exp(-1), rel=1e-10)


def test_lightcurve_units_limits_and_redshift_factors():
    curve = restframe_lightcurve([-1, 4]*u.ks, [1e-9, 2e-9], 1, (1, 2), (2, 4),
                                 photon_index=[1., 2.], upper_limit=[False, True],
                                 flux_error=([1e-10, np.nan], [2e-10, np.nan]))
    np.testing.assert_allclose(curve["time_rest"].value, [-500, 2000])
    assert curve["upper_limit"].tolist() == [False, True]
    assert curve["luminosity"][0] == liso(1e-9, 1)
    np.testing.assert_allclose(curve["luminosity_error_minus"][0], .1*curve["luminosity"][0])
    np.testing.assert_allclose(curve["luminosity_error_plus"][0], .2*curve["luminosity"][0])
    assert np.isnan(curve["target_flux_error_plus"][1])
    assert restframe_epeak(.3*u.MeV, 1) == 600*u.keV
    assert eiso(2e-9, 1) == liso(1e-9, 1) * restframe_duration(2*u.s, 1)
    assert photon_to_fnu(1000*u.eV, 1).to_value(u.uJy) == pytest.approx(662.607015)
    with pytest.raises(u.UnitConversionError):
        eiso(1e-6*u.erg/u.cm**2/u.s, 1)
    with pytest.raises(ValueError, match="aligned"):
        energetics({"flux": [1., 2.], "gamma": [2., 1.]}, redshift=[1., 2., 3.],
                   observer_band=(1, 2))
    with pytest.raises(ValueError, match="weights"):
        energetics({"fluence": 1., "gamma": 2., "weight": [0., 0.]},
                   redshift=1., observer_band=(1, 2))
