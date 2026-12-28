"""Checks of EP timing, physical pixel edges, occultation, and GW interoperability."""

import json
from dataclasses import replace
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from jinwu.ep import EPAttitude, EPTimeError
from jinwu.ep.wxt import WXTDetector, WXTGeometry
from jinwu.time import Time
from scipy.spatial.transform import Rotation


def _attitude(path, *, clock=(0.0, 1.0, 5.0, 6.0), zero=0.0, obs="01"):
    q = Rotation.from_euler("y", [[0], [90], [90], [0]], degrees=True).as_quat()
    q[1] *= -1
    tab = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", unit="s", array=clock),
            fits.Column(name="QPARAM", format="4D", array=q),
        ],
        name="ATTITUDE",
    )
    tab.header.update(TELESCOP="EP", OBS_ID=obs, TIMEZERO=zero, TIMESYS="TT")
    tab.writeto(path)
    return path


def _caldb(tmp_path):
    root = tmp_path / "data/ep/wxt"
    root.mkdir(parents=True)
    h = fits.Header(
        dict(
            TELESCOP="EP",
            INSTRUME="WXT",
            DETNAM="CMOS3",
            COE_X_A=0,
            COE_X_B=1,
            COE_X_C=0,
            COE_Y_A=0,
            COE_Y_B=0,
            COE_Y_C=1,
            DETXFLIP=1,
            DETYFLIP=1,
            DET_SCAL=1.0,
            DET_ROTD=0.0,
            DET_UNIT="mm",
            RAWXPIX1=1,
            RAWYPIX1=1,
            DETXPIX1=1,
            DETYPIX1=1,
            DET_XSCL=1.0,
            DET_YSCL=1.0,
            FOCALLEN=100.0,
            DET_XOFF=1.0,
            DET_YOFF=-1.0,
            RAW_XSIZ=16,
            RAW_YSIZ=16,
            DET_XSIZ=16,
            DET_YSIZ=16,
        )
    )
    for i in range(3):
        for j in range(3):
            h[f"ALIGNM{i + 1}{j + 1}"] = float(i == j)
    # The correction follows HEASoft array indices (RAW + 3)/4, not FITS pixel index - 1.
    z = np.zeros((2, 5, 5))
    z[0] = np.arange(5) / 4.0
    im = fits.ImageHDU(data=z, name="NONLINEAR")
    im.header.update(CRVAL1=1.0, CRVAL2=1.0, CDELT1=4.0, CDELT2=4.0, CRPIX1=1.0, CRPIX2=1.0, CORINRAW=True)
    path = root / "active.teldef"
    fits.HDUList([fits.PrimaryHDU(header=h), im]).writeto(path)
    cols = dict(
        TELESCOP="EP",
        INSTRUME="WXT",
        CAL_CNAM="TELDEF",
        DETNAM="CMOS3",
        CAL_DIR="data/ep/wxt",
        CAL_DEV="ONLINE",
    )
    table = fits.BinTableHDU.from_columns(
        [
            *(fits.Column(name=k, format="20A", array=[v] * 3) for k, v in cols.items()),
            fits.Column(name="CAL_QUAL", format="I", array=[0, 1, 0]),
            fits.Column(name="CAL_FILE", format="24A", array=[path.name, "bad.teldef", "future.teldef"]),
            fits.Column(name="REF_TIME", format="D", array=[58849.0, 58849.0, 70000.0]),
        ],
        name="CIF",
    )
    table.writeto(root / "caldb.indx")
    return path


def test_time_offsets_slerp_no_extrapolation_or_gap(tmp_path):
    path = _attitude(tmp_path / "ep.att", zero=10.0)
    att = EPAttitude.open(path, max_gap=2 * u.s)
    t = Time(10.5, format="ep")
    np.testing.assert_allclose(att.at(t).rotation.apply([0, 0, 1]), [2**-0.5, 0, 2**-0.5], atol=1e-9)
    np.testing.assert_allclose(att.at(Time(15, format="ep")).rotation.apply([0, 0, 1]), [1, 0, 0], atol=1e-9)
    for bad in (9.9, 12.0, 16.1):
        with pytest.raises(EPTimeError):
            att.at(Time(bad, format="ep"))
    with pytest.raises(ValueError, match="increasing"):
        EPAttitude.open(_attitude(tmp_path / "dup.att", clock=(0.0, 1.0, 1.0, 3.0)))
    with pytest.raises(TypeError, match="format='ep'"):
        att.at(10.5)
    with pytest.raises(ValueError, match="max_gap"):
        EPAttitude.open(path, max_gap=0 * u.s)


def test_cmos_transform_overlap_limb_and_intervals(tmp_path):
    pytest.importorskip("mocpy")
    from jinwu.coordination import coverage_at
    from jinwu.ep.wxt import wxt_teldefs

    att = EPAttitude.open(_attitude(tmp_path / "ep.att"))
    frame = att.at(Time(1, format="ep"))
    path = _caldb(tmp_path)
    with pytest.raises(FileNotFoundError, match="no usable TELDEF"):
        wxt_teldefs(tmp_path, time=frame.time)
    wxt = WXTGeometry.from_caldb(tmp_path, time=frame.time, cmos=[3])
    assert len(wxt) == 1 and wxt[3].teldef == path
    detector = wxt[3]
    assert detector.raw_to_det(1, 1) == pytest.approx((0.25, 2))
    assert detector.raw_to_det(16.5, 1) == pytest.approx((16.71875, 2))
    with pytest.raises(ValueError, match="pixel edges"):
        detector.raw_to_det(17, 1)
    source = SkyCoord(0, 0, unit="deg")
    assert detector.pointing(frame).separation(source).deg < 1e-8
    assert wxt.find_cmos(frame, source) == (3,)
    assert wxt.find_cmos(frame, SkyCoord(180, 0, unit="deg")) == ()
    assert len(wxt.transit_windows(att, source)) == 2
    # The two matching samples are separated by a gap and must not be joined.
    assert [(round(a.ep), round(b.ep)) for _, a, b in wxt.transit_windows(att, source)] == [(1, 1), (5, 5)]
    nominal = wxt.footprint(frame, order=9)
    assert nominal.moc.contains_skycoords(source)[0]
    with pytest.raises(ValueError, match="orbit"):
        wxt.footprint(frame, visible_only=True)
    clean = replace(frame, position=np.array([7000.0, 0, 0]) * u.km)
    hidden = replace(frame, position=-clean.position)
    half = replace(frame, position=np.array([-np.sqrt(7000**2 - 6378.137**2), 6378.137, 0]) * u.km)
    assert wxt.footprint(clean, order=9, visible_only=True).moc == nominal.moc
    assert wxt.footprint(hidden, order=9, visible_only=True).moc.sky_fraction == 0
    assert 0 < wxt.footprint(half, order=9, visible_only=True).moc.sky_fraction < nominal.moc.sky_fraction
    assert not wxt.find_cmos(hidden, source, visible_only=True)
    assert coverage_at([nominal], time=frame.time)["WXT"] == nominal.moc
    assert not coverage_at([nominal], time=frame.time + 0.01 * u.s)
    with fits.open(path, mode="update") as hdus:
        hdus[0].header["DETXFLIP"] = -1
    with pytest.raises(ValueError, match="unsupported"):
        WXTDetector.from_teldef(path)


def test_overlapping_cmos_keep_separate_ids_and_module_colors():
    import matplotlib.pyplot as plt
    from jinwu.ep.wxt import WXTField, plot_wxt_fields

    frame = {"earth": None, "sources": {"attitude": {"obs_id": "example"}}, "time_utc": "2024-09-30"}
    fields = []
    for n, ra in ((13, 359.4), (38, .6), (15, 350.0), (40, 10.0)):
        vertices = SkyCoord(ra + np.array([-4, 4, 4, -4]), [-4, -4, 4, 4], unit="deg")
        fields.append(WXTField(f"CMOS{n}", kind="wxt_geometry", vertices=vertices,
                               center=SkyCoord(ra, 0, unit="deg"), metadata={"cmos": n, "frame": frame}))
    fig, main = plot_wxt_fields(fields)
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 2
        zoom = fig.axes[1]
        assert {t.get_text() for t in main.texts} == {"13", "38", "15", "40"}
        assert {t.get_text() for t in zoom.texts} == {"13", "38"}
        lines = {line.get_gid(): line for line in main.lines if line.get_gid()}
        assert lines["wxt-cmos-13"].get_color() == lines["wxt-cmos-15"].get_color()
        assert lines["wxt-cmos-13"].get_color() != lines["wxt-cmos-38"].get_color()
        assert lines["wxt-cmos-13"].get_linestyle() != lines["wxt-cmos-38"].get_linestyle()
        assert not zoom.texts[0].get_bbox_patch().get_window_extent().overlaps(
            zoom.texts[1].get_bbox_patch().get_window_extent()
        )
    finally:
        plt.close(fig)


def test_wxt_layer_fingerprint_and_missing_epoch(tmp_path):
    pytest.importorskip("jinwu.gw")
    from jinwu.gw import GWConfig, GWPipeline, GWPipelineInput
    from jinwu.gw.layers import load_layers

    path = _attitude(tmp_path / "ep.att")
    teldef = _caldb(tmp_path)
    layer = tmp_path / "layers.json"
    layer.write_text(json.dumps([dict(kind="wxt_attitude", attitude=path.name, caldb=".", cmos=[3])]))
    src = tmp_path / "map.fits"
    image = fits.BinTableHDU.from_columns([fits.Column(name="PROB", format="D", array=np.ones(12) / 12)])
    image.header.update(NSIDE=1, ORDERING="NESTED")
    image.writeto(src)
    when = Time(1, format="ep")
    with pytest.raises(EPTimeError):
        load_layers(layer, at=Time(10, format="ep"))
    data = GWPipelineInput(
        "test",
        tmp_path,
        tmp_path / "out",
        skymap=src,
        time=when.utc.isot,
        layers=layer,
        offline=True,
        gbm_mode="none",
        formats=("png",),
    )

    def run(inputs):
        return GWPipeline(inputs, config=GWConfig(moc_order=8, max_moc_order=9)).run(
            until="crossmatch", resume=True
        )

    first = run(data)
    assert first.probabilities["WXT CMOS3"] == first.probabilities["EP"] > 0
    assert first.coverages[1].footprint.metadata["frame"]["live_exposure"] == "unknown"
    assert "layers/wxt/0/CMOS3" in first.provenance["inputs"]
    assert any("orbit unavailable" in msg for msg in first.warnings)
    with fits.open(teldef, mode="update") as hdus:
        hdus[0].header["FOCALLEN"] = 140.0
    second = run(data)
    assert second.provenance["run_id"] != first.provenance["run_id"]
    assert second.probabilities["EP"] < first.probabilities["EP"]
    expired = run(replace(data, at=Time(10, format="ep").utc.isot))
    assert expired.probabilities["WXT"] is expired.probabilities["EP"] is None
    assert any("outside" in msg for msg in expired.warnings)


def _write_auxiliary(root, obs, offset=0.0):
    folder = root / obs / "auxil"
    folder.mkdir(parents=True)
    _attitude(folder / f"ep{obs}.att", obs=obs, zero=offset)
    for ext, name in (("orb", "ORBIT"), ("mkf", "FILTER")):
        cols = [fits.Column(name="TIME", format="D", unit="s", array=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]
        if ext == "orb":
            cols.extend(
                fits.Column(name=k, format="D", unit="km", array=np.full(7, 7000 if k == "X" else 0))
                for k in "XYZ"
            )
        else:
            cols.append(fits.Column(name="SETTLED", format="J", array=np.full(7, 3)))
        tab = fits.BinTableHDU.from_columns(cols, name=name)
        tab.header.update(TELESCOP="EP", OBS_ID=obs, TIMESYS="TT", TIMEZERO=offset)
        tab.writeto(folder / f"ep{obs}.{ext}")
    return folder


def test_ep_saa_uses_sample_time_and_filters_invalid_mkf(tmp_path):
    from jinwu.ep.attitude import mkf_ground_track

    path = _attitude(tmp_path / "ep.att", clock=(0., 2., 4., 6.), zero=10.)
    mkf = tmp_path / "ep.mkf"
    hdu = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", unit="s", array=[0., 1., 5., 6.]),
        fits.Column(name="SAT_LON", format="D", unit="deg", array=[350., 351., 352., 353.]),
        fits.Column(name="SAT_LAT", format="D", unit="deg", array=[-24., -23., -22., -21.]),
        fits.Column(name="SAA", format="I", null=2, array=[1, 0, 2, 3]),
        fits.Column(name="ACS_SAA", format="I", array=[0, 1, 1, 0]),
    ], name="FILTER")
    hdu.header.update(TELESCOP="EP", OBS_ID="01", TIMESYS="TT", TIMEZERO=10.)
    hdu.writeto(mkf)
    att = EPAttitude.open(path, mkf=mkf)
    frame = att.at(Time(10.2, format="ep"))
    assert frame.saa is True and frame.flags["ACS_SAA"] == 0
    assert frame.sources["mkf"]["lon_deg"] == -10
    assert frame.sources["mkf"]["offset_s"] == pytest.approx(-.2)
    assert att.at(Time(11, format="ep")).saa is False
    for t in (13, 15, 16):
        assert att.at(Time(t, format="ep")).saa is None
    track = mkf_ground_track(mkf, Time(10, format="ep"))
    np.testing.assert_allclose(track[:, 0], [0, 1, 5, 6], atol=1e-8)
    np.testing.assert_equal(track[:, 3], [1, 0, np.nan, np.nan])


def test_telemetry_index_download_integrity_and_gap(tmp_path):
    from jinwu.ep import WXTDataUnavailable, fetch_wxt_auxiliary

    obs = "00000000001"
    archive = tmp_path / "l1"
    folder = _write_auxiliary(archive, obs)
    cache = tmp_path / "cache"
    when = Time(1, format="ep")
    ix = tmp_path / "obs.csv"
    ix.write_text(
        f"obs_id,t_min,t_max\n{obs},{when.utc.mjd},58850\n{obs},58849,58850\n00000000002,58849,{when.utc.mjd}\n"
    )
    result = fetch_wxt_auxiliary(when, cache, index=ix, archive=archive)
    assert result.obs_id == obs and result.provenance["candidates"] == [obs]
    assert result.provenance["flags"]["SETTLED"] == 3
    assert result.attitude.read_bytes() == (folder / f"ep{obs}.att").read_bytes()
    assert len(list(cache.rglob("*.att"))) == 1
    assert fetch_wxt_auxiliary(when, cache, offline=True).manifest == result.manifest
    with pytest.raises(WXTDataUnavailable, match="gap"):
        fetch_wxt_auxiliary(Time(3, format="ep"), cache, offline=True)
    with pytest.raises(ValueError, match="11-digit"):
        fetch_wxt_auxiliary(when, cache, obs_id="../bad")
    result.orbit.write_bytes(b"bad cache")
    with pytest.raises(WXTDataUnavailable, match="invalid cache"):
        fetch_wxt_auxiliary(when, cache, offline=True)
    fresh = fetch_wxt_auxiliary(when, cache, index=ix, archive=archive)
    assert result.orbit.read_bytes() == b"bad cache" and fresh.orbit != result.orbit
    assert fresh.provenance["sha256"] == result.provenance["sha256"]


def test_wrong_obsid_unavailable_or_ambiguous(tmp_path):
    from astropy.table import Table
    from jinwu.ep import WXTDataUnavailable, fetch_wxt_auxiliary

    cache, root = tmp_path / "cache", tmp_path / "archive"
    ids = ["00000000001", "00000000002"]
    dirs = [_write_auxiliary(root, i) for i in ids]
    candidates = Table(dict(obs_id=ids, t_min=[58849] * 2, t_max=[58850] * 2))
    t = Time(1, format="ep")

    class Catalogue:
        def get_observations(self, **kwargs):
            assert kwargs == dict(t_min=("<=", t.utc.mjd), t_max=(">", t.utc.mjd))
            return candidates

    with fits.open(dirs[0] / f"ep{ids[0]}.mkf", mode="update") as h:
        h[1].header["OBS_ID"] = "00000000003"
    got = fetch_wxt_auxiliary(t, cache, archive=root, client=Catalogue())
    assert got.obs_id == ids[1] and not list((cache / ids[0]).rglob("*.att"))
    with fits.open(dirs[0] / f"ep{ids[0]}.mkf", mode="update") as h:
        h[1].header["OBS_ID"] = ids[0]
    with pytest.raises(WXTDataUnavailable, match="overlapping"):
        fetch_wxt_auxiliary(t, cache, archive=root, client=Catalogue())
    assert fetch_wxt_auxiliary(t, cache, obs_id=ids[0], offline=True).obs_id == ids[0]
    with pytest.raises(WXTDataUnavailable, match="no candidate"):
        fetch_wxt_auxiliary(t, cache, index=candidates[:0], archive=root)


def test_gw_auto_discovery_and_offline_resume(tmp_path, monkeypatch):
    pytest.importorskip("jinwu.gw")
    from astropy.table import Table
    from jinwu.ep import observation, wxt
    from jinwu.gw import GWConfig, GWPipeline, GWPipelineInput

    obs = "00000000007"
    when = Time(1, format="ep").utc
    root, cache = tmp_path / "obs", tmp_path / "cache"
    _write_auxiliary(root, obs)
    _caldb(tmp_path)
    select = wxt.wxt_teldefs
    monkeypatch.setattr(wxt, "wxt_teldefs", lambda path, **kw: select(path, time=kw["time"], cmos=[3]))
    calls = []

    def lookup(time, **kw):
        calls.append(time.utc.isot)
        return Table(dict(obs_id=[obs] * 2, t_min=[58849] * 2, t_max=[58850] * 2))

    monkeypatch.setattr(observation, "query_pointings", lookup)
    sky = tmp_path / "map.fits"
    table = fits.BinTableHDU.from_columns([fits.Column(name="PROB", format="D", array=np.full(12, 1 / 12))])
    table.header.update(NSIDE=1, ORDERING="NESTED")
    table.writeto(sky)
    data = GWPipelineInput(
        "test",
        tmp_path,
        tmp_path / "result",
        skymap=sky,
        time=Time(0, format="ep").utc.isot,
        at=when.isot,
        ep_caldb=tmp_path,
        ep_cache=cache,
        ep_archive=root,
        gbm_mode="none",
        formats=("png",),
    )

    def run(job):
        return GWPipeline(job, config=GWConfig(moc_order=7, max_moc_order=8)).run(
            until="crossmatch", resume=True
        )

    result = run(data)
    assert calls == [when.isot]
    assert result.provenance["ep"]["obs_id"] == obs
    assert result.probabilities["EP"] > 0
    assert result.probabilities["GBM_and_WXT"] is None
    assert run(data).provenance["run_id"] == result.provenance["run_id"]
    saved = run(replace(data, offline=True))
    assert saved.probabilities == result.probabilities and len(calls) == 2
    unknown = run(replace(data, offline=True, at=Time(3, format="ep").utc.isot))
    assert unknown.probabilities["WXT"] is None and "gap" in unknown.provenance["ep"]["reason"]
    assert len(calls) == 2
    notice = tmp_path / "retraction.json"
    notice.write_text(json.dumps(dict(superevent_id="S240101xyz", event=None, alert_type="RETRACTION")))
    assert run(replace(data, notice=notice, skymap=None)).event.status == "retracted"
    assert len(calls) == 2
