"""Regressions for LF background, trigger and spectral simulation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from jinwu.core.xspec_session import xspec_session
from jinwu.lf import BackgroundSpectralPrior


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


class TestTriggerDeciderTarget:
    """Verify that decide() propagates the target parameter correctly."""

    def test_decide_respects_target(self):
        from jinwu.core.utils import BackgroundSimple, TriggerDecider

        bg = BackgroundSimple(area_ratio=1.0, t_off_ref=1.0, n_off_ref=1)
        # Single bin: n_on=15, n_off=1, alpha=1.0 → SNR ≈ 3.83
        time = np.array([0.0], dtype=float)
        counts = np.array([15.0], dtype=float)
        td = TriggerDecider(time, counts, dt=1.0, bg=bg)

        # With target=5, SNR 3.83 should NOT trigger
        result = td.decide(window=1.0, target=5.0)
        assert result["triggered"] is False

        # With default target=7, SNR 3.83 should NOT trigger either
        result7 = td.decide(window=1.0)
        assert result7["triggered"] is False

        # With target=3, SNR 3.83 SHOULD trigger
        result3 = td.decide(window=1.0, target=3.0)
        assert result3["triggered"] is True


def test_shared_data_namespace_serves_both_distributions():
    from importlib.resources import files

    data = files("jinwu.data")
    assert "MISSION" in data.joinpath("xselect.mdb").read_text().upper()
    for filename in ("EP_bkg_Particles_PerCM2_12umCMOS.fits", "EP_bkg_Xray_PerCM2_12umCMOS.fits"):
        with data.joinpath(filename).open("rb") as stream, fits.open(stream) as template:
            assert len(template["SPECTRUM"].data["COUNTS"]) > 0
