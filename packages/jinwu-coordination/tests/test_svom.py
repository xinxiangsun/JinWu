"""Offline AFST, GRM frame, wide-field projection and TLE regressions."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from jinwu.coordination import svom
from jinwu.localization import instrument_unions
from jinwu.time import Time

ROW = dict(zx_start_date="2025-10-14 11:00:16", zx_end_date="2025-10-14 15:54:34",
           obs_id_number="6429", ra="345.835635", dec="-0.210287", roll="104.925085")
TIME = "2025-10-14T11:33:23.373"


def test_as_flown_only(monkeypatch):
    def response(url, allow_proxy_dns):
        assert "radio=AFST" in url and "start_time=2025-10-14" in url and allow_proxy_dns
        return {"rows": [ROW], "total": 6}  # actual AFST total may count other records

    monkeypatch.setattr(svom, "_get_json", response)
    assert svom.svom_pointing(TIME, allow_proxy_dns=True).obs_id == "6429"
    # SOQT day selection must not round this up to 15 October.
    assert svom.svom_pointing("2025-10-14T23:59:59.99999Z", allow_proxy_dns=True) is None
    afst = {"rows": [ROW]}
    assert svom.svom_pointing(ROW["zx_start_date"], afst=afst)
    assert svom.svom_pointing(ROW["zx_end_date"], afst=afst) is None
    assert svom.svom_pointing("2025-10-14T11:00:15.9999", afst=afst) is None
    with pytest.raises(ValueError, match="overlapping"):
        svom.svom_pointing(TIME, afst={"rows": [ROW, ROW]})
    with pytest.raises(ValueError):
        svom.svom_pointing(TIME, afst={"rows": [dict(ROW, roll="nan")]})


def test_saa_uses_distinct_sstomp_polygons():
    assert svom.svom_saa(320*u.deg, 0*u.deg) == {"GRM": True, "ECLAIRs": False}
    assert svom.svom_saa(-40*u.deg, -20*u.deg) == {"GRM": True, "ECLAIRs": True}
    assert svom.svom_saa(90*u.deg, 0*u.deg) == {"GRM": False, "ECLAIRs": False}
    assert svom.svom_saa(-100*u.deg, -15*u.deg)["GRM"] is None
    with pytest.raises(ValueError, match="latitude"):
        svom.svom_saa(10*u.deg, 92*u.deg)


def test_grm_detector_numbering_and_roll_sign():
    # CNES SSTOMP, reference boresight above at 2025-10-14 11:33:23 UTC.
    # Its planned quaternion has a slightly different roll from the AFST.
    point = svom.svom_pointing(TIME, afst={"rows": [dict(ROW, roll="104.90039028")]})
    for alignment, ra, dec in [
        ("nominal", [316.663675, 354.370471, 8.039349], [-7.571575, 28.656679, -20.936369]),
        ("sstomp", [316.466653, 354.742472, 7.886987], [-7.175195, 28.496322, -21.166600]),
    ]:
        axes = point.grm_centers(alignment=alignment)
        assert list(axes) == ["GRD01", "GRD02", "GRD03"]
        assert np.all(SkyCoord(list(axes.values())).separation(SkyCoord(ra, dec, unit="deg")) < .002 * u.deg)
    with pytest.raises(ValueError):
        point.grm_centers(alignment="unknown")


@pytest.mark.parametrize("dec", [-.21, 84.0])
def test_eclairs_is_a_rotated_tangent_square(dec):
    pytest.importorskip("mocpy")
    p = svom.svom_pointing(TIME, afst={"rows": [dict(ROW, ra=359.98, dec=dec, roll=24)]})
    for fully_coded, half in [(False, 44.5), (True, 11.5)]:
        f = p.eclairs_footprint(fully_coded=fully_coded)
        mask = f.as_moc(9)
        area = 4 * np.arcsin(np.sin(np.deg2rad(half))**2)
        assert mask.sky_fraction * 4 * np.pi == pytest.approx(area, abs=.021)
        offsets = p.boresight.directional_offset_by(
            [-24, -24, 21, 66] * u.deg, [half - 1, half + 1, half + 2, half + 1] * u.deg
        )
        assert mask.contains_skycoords(offsets).tolist() == [True, False, True, False]
        assert not instrument_unions([f])


def test_sv_tle_direction_epoch_and_identity():
    pytest.importorskip("sgp4")
    # CelesTrak via SatChecker. Cross-checked using a separate Skyfield propagation.
    lines = dict(tle_line1="1 60089U 24116B   25287.26442824  .00002755  00000-0  31957-3 0  9990",
                 tle_line2="2 60089  28.9953 230.7908 0005320  50.8165 309.2900 14.82628491 71056")
    tle = {"data": [lines]}
    limb = svom.svom_earth(Time(TIME), tle=tle)
    track = svom.svom_ground_track(limb, half_window=2*u.s)
    lon, lat = limb.metadata["lon_deg"], limb.metadata["lat_deg"]
    for key, flag in svom.svom_saa(lon*u.deg, lat*u.deg).items():
        assert track[key].shape == (5, 4)
        np.testing.assert_allclose(track[key][2], [0, lon, lat, int(flag)], atol=1e-8)
    np.testing.assert_equal(track["GRM"][:, :3], track["ECLAIRs"][:, :3])
    assert not limb.is_coverage
    assert limb.center.separation(SkyCoord(128.958, -28.505, unit="deg")) < .012 * u.deg
    radii = limb.center.separation(limb.vertices).deg
    np.testing.assert_allclose([radii.min(), radii.max()], [65.584, 65.848], atol=.01)
    upper = svom.svom_earth(TIME, tle=tle, limb_height=100 * u.km)
    assert np.all(upper.center.separation(upper.vertices).deg > radii)
    with pytest.raises(ValueError, match="above"):
        svom.svom_earth(TIME, tle=tle, limb_height=1000 * u.km)
    assert svom.svom_earth(TIME, tle=tle, max_age=2 * u.h) is None
    assert svom.svom_earth(TIME, tle={"data": []}) is None
    with pytest.raises(ValueError, match="NORAD"):
        svom.svom_earth(TIME, tle={"data": [dict(lines, tle_line1=lines["tle_line1"].replace("60089", "60088"))]})


def test_svom_moc_conventions():
    pytest.importorskip("mocpy")
    pytest.importorskip("healpy")
    from jinwu.localization import SkyFootprint

    p = svom.svom_pointing(TIME, afst={"rows": [ROW]})
    assert set(p.masks(order=7)) == {"ECLAIRs_fov", "fully_coded_fov"}
    earth = SkyFootprint("SVOM", center=p.boresight, kind="occultation",
                         radius=20*u.deg, valid_at=p.time)
    m = p.masks(earth, order=8)
    assert m["fully_coded"].sky_fraction == 0
    assert 0 < m["ECLAIRs"].sky_fraction < m["ECLAIRs_fov"].sky_fraction
    assert m["GRM"] == m["GRD01"].union(m["GRD02"], m["GRD03"])
    assert m["GRM"].intersection(m["Earth"]).sky_fraction == 0
    later = svom.svom_pointing(p.time + 1*u.s, afst={"rows": [ROW]})
    with pytest.raises(ValueError, match="pointing time"):
        later.masks(earth)
