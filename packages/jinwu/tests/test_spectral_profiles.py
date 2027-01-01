"""Regression cases for response reuse, profile boundaries and count normalization."""

from dataclasses import replace

import astropy.units as u
from astropy.table import QTable
import numpy as np
import pytest

from jinwu import io
import jinwu as jw
from jinwu.ogip import PhaData, RspData
from jinwu.spectral import (
    ProfileScan, ScanSpectrum, UpperLimitObservation, prepare_ogip_spectrum, profile_scan,
)
from jinwu.statistics import profile_intervals


@pytest.fixture
def response(tmp_path):
    lo = np.array([1., 2., 4.])
    rsp = RspData(
        path=tmp_path, header={"HDUCLAS3": "FULL"}, meta=None, headers_dump=None,
        energ_lo=lo, energ_hi=2*lo, e_min=lo, e_max=2*lo,
        matrix=2*np.eye(3), channel=np.arange(1, 4), tlmin=1, det_chans=3,
    )
    return io.write_rsp(rsp, tmp_path / "response.rsp")


def test_grouped_prepared_and_modeled_background_share_one_amplitude(response, tmp_path, monkeypatch):
    # Integral of 4 E^-2 over [1,2], [2,4], [4,8] times 2 cm² and 10 s
    # is [40,20,10]. Add two background counts per channel.
    src = PhaData(
        path=tmp_path, header={}, meta=None, headers_dump=None, channels=np.arange(1, 4),
        counts=np.array([42., 22., 12.]), grouping=np.array([1, -1, 1]),
        exposure=10., backscal=1., columns=("CHANNEL", "COUNTS"),
    )
    off = replace(src, counts=np.full(3, 10.), exposure=25., backscal=2., grouping=None)
    prepared = prepare_ogip_spectrum(
        io.write_pha(src, tmp_path / "on.pha"), background=io.write_pha(off, tmp_path / "off.pha"),
        response=response, outdir=tmp_path / "prepared", instrument="a",
        energy_range=[1, 8]*u.keV, source_poisson=True, background_poisson=True,
    )
    pg = ScanSpectrum(UpperLimitObservation(
        "b", source_counts=[81, 41, 21], background_model=np.ones(3), background_sigma=np.ones(3),
        exposure_s=20, response_path=response,
    ), [1000, 8000]*u.eV, "poisson_gaussian_profile", matrix_includes_area=True)
    reads = []
    original = io.read_rmf

    def read(path, **kwargs):
        reads.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(io, "read_rmf", read)
    result = profile_scan([prepared, pg], grid={"photon_index": [1., 2., 3.]}, model="powerlaw")
    assert reads == [prepared.rmf, response]
    assert result.best_fit["photon_index"] == 2
    assert result.best_fit["norm"] == pytest.approx(4.)
    assert result.statistic[1] == pytest.approx(0., abs=1e-10)
    a, b = result.metadata["observations"]
    assert (a["channels"], a["selected_channels"], a["alpha_min"]) == (2, 3, .2)
    assert b["energy_band_keV"] == [1., 8.]
    assert result.boundary["photon_index"] == ()
    assert result.limits(delta_stat=1.) == result.limits("photon_index", delta_stat=1.)
    assert profile_scan([prepared, replace(pg, observation=replace(
        pg.observation, source_counts=[41, 21, 11],
    ))], grid=result.grid, model="powerlaw").statistic[1] > 0  # A free norm per detector would fit exactly.


def test_local_spectrum_links_overrides_and_refusal_of_bad_associations(response, tmp_path):
    from astropy.io import fits

    pha = PhaData(path=tmp_path, header={}, meta=None, headers_dump=None,
                  channels=np.arange(1, 4), counts=np.array([4., 3., 2.]),
                  exposure=10., backscal=1., columns=("CHANNEL", "COUNTS"))
    src = io.write_pha(pha, tmp_path / "src.pha")
    off = io.write_pha(replace(pha, counts=np.ones(3)), tmp_path / "off.pha")
    with fits.open(src, mode="update") as hdus:
        hdus["SPECTRUM"].header.update(INSTRUME="TEST", RESPFILE=response.name, BACKFILE=off.name)
    opts = dict(band=[1000, 8000]*u.eV, source_poisson=True, background_poisson=True)
    original = src.read_bytes()
    product = jw.spectrum(src, outdir=tmp_path / "ready", **opts)
    assert product.ready and product.instrument == "TEST" and product.energy_range_keV == (1., 8.)
    assert src.read_bytes() == original
    with pytest.raises(FileExistsError):
        jw.spectrum(src, outdir=tmp_path / "ready", **opts)
    with pytest.raises(ValueError, match="own background"):
        jw.spectrum(src, outdir=tmp_path / "other", background=src, **opts)
    for link in ("missing.pha", str(off), "../off.pha"):
        fits.setval(src, "BACKFILE", extname="SPECTRUM", value=link)
        with pytest.raises(ValueError, match="BACKFILE.*background="):
            jw.spectrum(src, outdir=tmp_path / "other", **opts)
        assert not (tmp_path / "other").exists()
    supplied = jw.spectrum(src, outdir=tmp_path / "other", background=off, **opts)
    values = dict(alpha=[-1.9, -1.], beta=np.array(-2.3), epeak=[1., 5., 10.]*u.keV)
    short = jw.scan(supplied, model="Band", **values)
    original = profile_scan(product, grid={"alpha": values["alpha"], "epeak": values["epeak"]},
                            fixed={"beta": -2.3})
    np.testing.assert_array_equal(short.statistic, original.statistic)
    np.testing.assert_array_equal(short.amplitude, original.amplitude)
    with pytest.raises(ValueError, match="array"):
        jw.scan(product, alpha=-1., beta=-2.3, epeak=100)
    with pytest.raises(ValueError, match="Unknown.*epak"):
        jw.scan(product, alpha=-1., beta=-2.3, epak=[1, 2])
    with pytest.raises(ValueError, match="model and model_name"):
        jw.fit_spectrum(product, model="powerlaw", model_name="grbm", outdir=tmp_path)


def test_band_scan_units_zero_signal_and_grid_integrity(response, tmp_path):
    obs = UpperLimitObservation("counts", [0, 1, 0]*u.ct, background_model=np.ones(3)*u.ct,
                                exposure_s=1000*u.ms, response_path=response)
    spectrum = ScanSpectrum(obs, (1, 8), "known_background", matrix_includes_area=True)
    grid = {"alpha": [-1.8, -1.], "Epeak": [100., 1000., 1e4]*u.eV}
    scan = profile_scan(spectrum, grid=grid, fixed={"beta": -2.3})
    assert scan.best_fit is None and np.all(scan.amplitude == 0)
    assert scan.limits(delta_stat=1.) == ((None, None),)
    assert scan.boundary["epeak"] == ("low", "high")
    assert scan.metadata["warnings"]
    assert scan.metadata["observations"][0]["exposure_s"] == 1
    path = scan.write(tmp_path / "grid.ecsv")
    other = ProfileScan.read(path)
    np.testing.assert_array_equal(other.grid["epeak"], [.1, 1., 10.])
    assert scan.metadata == other.metadata
    with pytest.raises(FileExistsError):
        scan.write(path)
    table = QTable.read(path)
    table[::-1].write(path, overwrite=True)
    with pytest.raises(ValueError, match="order"):
        ProfileScan.read(path)
    with pytest.raises(ValueError, match="alpha > -2"):
        profile_scan(spectrum, grid={**grid, "alpha": [-2., -1.]}, fixed={"beta": -2.3})
    with pytest.raises(ValueError, match="unique"):
        profile_scan([spectrum, spectrum], grid=grid, fixed={"beta": -2.3})
    with pytest.raises(ValueError, match="unit_source_counts"):
        replace(spectrum, observation=replace(obs, unit_source_counts=[1, 2, 3]))
    with pytest.raises(ValueError, match="integer counts"):
        replace(spectrum, observation=replace(obs, source_counts=[1.5, 0, 1]))
    with pytest.raises(u.UnitConversionError):
        replace(obs, source_counts=np.ones(3)*u.ct/u.s)
    with pytest.raises(ValueError, match="masked"):
        replace(obs, background_model=np.ma.array([1., 1., 1.], mask=[False, True, False]))


def test_conditional_intervals_have_local_reference_and_keep_disjoint_modes():
    axis = np.array([1., 2., 4., 8., 16.])
    surface = np.array([[0., 2., 0., 2., 0.], [9., 8., 7., 6., 5.]])
    scan = ProfileScan("grbm", {"alpha": np.array([-1.8, -1.]), "epeak": axis},
                       {"beta": -2.3}, surface, np.ones_like(surface), {})
    assert scan.limits(delta_stat=1.) == (
        (None, 1.5*u.keV), (3*u.keV, 6*u.keV), (12*u.keV, None),
    )
    assert scan.limits(at={"alpha": -1.}, delta_stat=1.) == ((8*u.keV, None),)
    table = scan.limits_by(delta_stat=1., log=True)
    assert len(table) == 4 and table["lower"].mask[0] and table["upper"].mask[-1]
    assert float(table["lower"][1].value) == pytest.approx(np.sqrt(8))
    assert table["delta_from_global"][-1] == 5.
    assert np.array_equal(scan.profile()["local_minimum"], [True, False, True, False, True])
    assert profile_intervals([1., 2., 3.], [np.inf, 0., 2.], 1.) == ((None, 2.5),)
    with pytest.raises(ValueError, match="sampled"):
        scan.profile(at={"alpha": -1.7})


def test_explicit_channel_exclusions_preserve_rejected_edges_and_provenance(response, tmp_path):
    channels = np.arange(1, 4)
    data = PhaData(
        path=tmp_path, header={}, meta=None, headers_dump=None, channels=channels,
        counts=np.array([10., 5., 4.]), quality=np.array([0, 0, 1]),
        exposure=1., backscal=1., columns=("CHANNEL", "COUNTS", "QUALITY"),
        ebounds=(channels, np.array([1., 2., 100.]), np.array([2., 4., 200.])),
    )
    path = io.write_pha(data, tmp_path / "input.pha")
    original = path.read_bytes()
    settings = dict(outdir=tmp_path / "stage", instrument="a", response=response,
                    energy_range=[1, 8]*u.keV, source_poisson=True)
    with pytest.raises(ValueError, match="EBOUNDS"):
        prepare_ogip_spectrum(path, **settings)
    good = io.write_pha(replace(data, quality=None), tmp_path / "usable.pha")
    with pytest.raises(ValueError, match="EBOUNDS"):
        prepare_ogip_spectrum(good, exclude_channels=[3], **settings)
    with pytest.raises(ValueError, match="present"):
        prepare_ogip_spectrum(path, exclude_channels=[4], **settings)
    with pytest.raises(ValueError, match="whole"):
        grouped = io.write_pha(replace(data, grouping=np.array([1, -1, 1])), tmp_path / "groups.pha")
        prepare_ogip_spectrum(grouped, exclude_channels=[2, 3], **settings)
    result = prepare_ogip_spectrum(path, exclude_channels={3: "overflow", 2: "bad error"}, **settings)
    output = io.read_pha(result.grouped_pha)
    np.testing.assert_array_equal(output.quality, [0, 5, 1])
    np.testing.assert_array_equal(output.counts, data.counts)
    assert "bad error" in str(output.header["HISTORY"])
    assert "overflow" in str(result.diagnostics)
    assert path.read_bytes() == original
