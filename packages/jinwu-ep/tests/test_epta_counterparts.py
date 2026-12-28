"""Specific regressions for sky-only duty, catalog associations and survey limits."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from jinwu.ep.epta import TApipeline, run_lightcurves, run_sky
from jinwu.ep.reporting import load_ta_report
from jinwu.localization.catalogs import query_simbad
from jinwu.localization.counterparts import DISTANCES, ERASS, GAIA, PS1, ROSAT, rank_counterparts
from jinwu.localization.lightcurves import query_atlas
from jinwu.reporting import render_ta_report

CENTER = SkyCoord(0, 2, unit="deg")
GID = 2895821367925658112


def test_simbad_retries_truncated_table_with_same_cone(monkeypatch):
    requests = pytest.importorskip("requests")
    calls = []
    raw = BytesIO()
    Table(dict(main_id=["A"], ra=[0.], dec=[2.], otype=["*"], V=[14.])).write(raw, format="votable")

    def get(client, url, *, params, timeout):
        assert not client.trust_env
        calls.append((url, params["QUERY"]))
        body = (b'<VOTABLE version="1.3"><RESOURCE><INFO name="QUERY_STATUS" value="OVERFLOW"/>'
                b'</RESOURCE></VOTABLE>') if len(calls) == 1 else raw.getvalue()
        return SimpleNamespace(content=body, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "get", get)
    t = query_simbad(CENTER, 3*u.arcmin)
    assert t["main_id"].tolist() == ["A"] and t.meta["query_radius_arcsec"] == 180
    assert len(calls) == 2 and calls[1][0] != calls[0][0] and calls[0][1] == calls[1][1]
    assert "mesDistance" in calls[0][1] and "allfluxes" in calls[0][1]


def test_gaia_identifier_proper_motion_and_ambiguous_neighbors():
    simbad = Table(dict(main_id=["star", "star", "other"], ra=[359.999]*2+[0.001], dec=[2.]*3,
                        otype=["*", "*", "G"], ids=[f"Gaia DR3 {GID}"]*2+[""],
                        dist=[8., 9., np.nan], unit=["pc"]*3, bibcode=["A", "B", ""], V=[11., 11., 13.]))
    gaia = Table(dict(Source=[GID, GID+1, GID+2], RA_ICRS=[0., .001, .00101], DE_ICRS=[2.]*3,
                      Plx=[100., -2., .2], e_Plx=[.1, .1, .2], RUWE=[1., 1., 1.],
                      pmRA=[225., 0., 0.], pmDE=[0.]*3, Gmag=[10., 11., 12.], PSS=[.998]*3))
    distance = Table(dict(Source=[GID+1, GID], rgeo=[800., 10.], b_rgeo=[700., 9.], B_rgeo=[900., 11.]))
    t = rank_counterparts({"SIMBAD": simbad, GAIA: gaia, DISTANCES: distance}, CENTER, 6*u.arcsec,
                          time_utc="2026-01-01T00:00:00")
    assert len(t) == 4
    star, other = t[:2]
    assert star["source_id"] == "star" and star["gaia_id"] == str(GID)
    assert star["distances"] == "8.0 pc A | 9.0 pc B" and star["simbad_Vmag"] == 11.
    assert star["separation_arcsec"] == pytest.approx(2.25, abs=.001)
    assert star["gaia_match"] == "identifier" and star["rgeo_pc"] == 10. and not star["distance_review"]
    assert other["gaia_match"] == "ambiguous" and np.ma.is_masked(other["parallax_mas"])
    assert t[2]["distance_review"] and t[2]["parallax_mas"] < 0
    optical = dict(catalog="Reported", source_id="transient", classification="Reported candidate",
                   ra_deg=.0006, dec_deg=2.)
    t = rank_counterparts({GAIA: gaia[:1]}, CENTER, 10*u.arcsec, extra=[optical],
                          time_utc="2026-01-01T00:00:00")
    assert len(t) == 1 and t["gaia_match"][0] == "position"
    assert t["ra_deg"][0] == optical["ra_deg"]


def test_counterpart_only_revision_reuses_sky_and_preserves_xray_measurements(tmp_path, monkeypatch):
    import jinwu.ep.daily_service as service

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [40., 40.]
    wcs.wcs.crval = [0., 2.]
    wcs.wcs.cdelt = [-1/3600, 1/3600]
    image = tmp_path / "field.fits"
    fits.writeto(image, np.eye(80), wcs.to_header())
    tables = {
        "SIMBAD": Table(dict(main_id=["near", "known</script>"], ra=[0., .002], dec=[2., 2.],
                             otype=["*", "Sy1"], V=[12., 18.])),
        ROSAT: Table(dict(RAJ2000=[.002], DEJ2000=[2.], **{"2RXS": ["R1"]}, CRate=[.04], e_CRate=[.01],
                          Sflag=[0], ExpTime=[100.])),
        ERASS: Table(dict(RA_ICRS=[.002], DE_ICRS=[2.], IAUName=["E1"], MJD=[59000.],
                          MLFlux1=[1.e-15]*u.W/u.m**2, e_MLFlux1=[1.e-16]*u.W/u.m**2,
                          E_MLFlux1=[3.e-16]*u.W/u.m**2)),
        PS1: Table(dict(RAJ2000=[.002, .0001], DEJ2000=[2., 2.], objID=[GID, GID+1], rmag=[17., 11.])),
    }
    files = {}
    for i, (key, table) in enumerate(tables.items()):
        files[key] = tmp_path / f"catalog_{i}.ecsv"
        table.write(files[key])
    sky = dict(mode="counterpart", catalogs=list(files), catalog_files=files, online=False, image_fits=image,
               rosat_image_fits=image, lightcurves={}, localizations=[
                   dict(kind="wxt_ground", ra_deg=.001, dec_deg=2., radius_arcsec=25),
                   dict(kind="fxt_ground", ra_deg=0., dec_deg=2., radius_arcsec=10)])
    root = tmp_path / "analysis"
    ta = TApipeline.for_target(name="test", ra_deg=.001, dec_deg=2., sky=sky, output=root)
    report = ta.run(cloud=False)
    result = report["sky"]
    assert report["status"] == "completed"
    assert set(result["figures"]) == {"counterparts", "rosat"}
    assert result["counterpart_search"]["count"] == 2
    top = result["counterpart_search"]["top"][0]
    assert top["source_id"] == "known</script>" and top["shared_xray"] and top["ps1_id"] == str(GID)
    assert top["rosat_rate"] == .04 and top["simbad_Vmag"] == 18.
    assert "known</script>" not in Path(result["aladin"]).read_text()
    assert "多重匹配" in report["summary_zh"] and "宿主" not in report["summary_zh"]
    points = Table.read(result["lightcurves"]["xray_table"])
    np.testing.assert_allclose([points[k][0] for k in ("flux", "error_minus", "error_plus")],
                               [1e-12, 1e-13, 3e-13], rtol=1.e-10, atol=0.)
    monkeypatch.setattr(service, "run_config", lambda *a, **kw: pytest.fail("unexpected EP reanalysis"))
    revised = TApipeline.open(root).update(sky={"lightcurves": {"target": "C2"}})
    assert revised["sky"]["lightcurves"]["status"] == "empty"
    assert revised["sky"]["lightcurves"]["services"]["eRASS1"]["upper_limits"] == 0
    assert load_ta_report(report["report"])["summary_zh"] == report["summary_zh"]
    assert len(ta.history()) == 2
    # The same explicit tolerance must govern both ranking and the light curve.
    patch = {"erass_match_arcsec": 8., "lightcurves": {"target": "near"}}
    wider = ta.update(sky=patch)["sky"]
    assert patch["lightcurves"] == {"target": "near"}
    assert wider["counterpart_search"]["top"][0]["source_id"] == "near"
    assert wider["counterpart_search"]["top"][0]["erass_id"] == "E1"
    assert wider["lightcurves"]["services"]["eRASS1"]["rows"] == 1


def test_moving_star_uses_same_erass_cone_for_ranking_and_photometry(tmp_path):
    gaia = Table(dict(Source=[GID], RA_ICRS=[0.], DE_ICRS=[2.], pmRA=[0.], pmDE=[1000.]))
    # The two X-ray sources are separated by more than the 5 arcsec tolerance.
    past, now = 2. + 4/3600, 2. + 10/3600
    erass = Table(dict(IAUName=["past", "other"], RA_ICRS=[0., 0.], DE_ICRS=[past, now],
                       MJD=[58900., 58900.], MLFlux1=[2e-13, 1e-12], s_MLFlux1=[1e-14, 1e-14]))
    files = {GAIA: tmp_path / "gaia.ecsv", ERASS: tmp_path / "erass.ecsv"}
    gaia.write(files[GAIA])
    erass.write(files[ERASS])
    config = dict(mode="counterpart", catalogs=list(files), catalog_files=files,
                  localizations=[dict(kind="fxt", ra_deg=0., dec_deg=now)],
                  trigger_time_utc="2026-01-01", lightcurves={"target": str(GID)})
    result = run_sky(config, tmp_path, online=False)
    star = next(c for c in result["counterpart_search"]["top"] if c["source_id"] == str(GID))
    curves = result["lightcurves"]
    assert star["erass_id"] == "past"
    assert Table.read(curves["xray_table"])["source_id"].tolist() == [star["erass_id"]]
    assert curves["request"]["center_deg"][1] == pytest.approx(now)
    assert curves["request"]["erass_center_deg"][1] == pytest.approx(past)


def test_hiligt_replay_preserves_empty_response_and_checks_label(tmp_path, monkeypatch):
    import jinwu.localization.lightcurves as surveys

    empty = SimpleNamespace(json=lambda: [{"_status": "NoDataFound"}])
    monkeypatch.setattr(surveys, "_direct_get", lambda *a, **kw: empty)
    for online in (True, False):
        result = run_lightcurves(CENTER, tmp_path, hiligt="RosatSurvey", erass1=False, online=online)
        assert result["services"]["RosatSurvey"]["status"] == "no_data"
    raw = tmp_path / "wrong.json"
    raw.write_text(json.dumps([dict(_status="NoDataFound", _label="Other", _ra=0., _dec=2.)]))
    result = run_lightcurves(CENTER, tmp_path, hiligt_files={"RosatSurvey": raw}, online=False)
    assert result["services"]["RosatSurvey"]["status"] == "failed"


def test_atlas_job_survives_timeout_without_reposting_or_leaking_token(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    queue = "https://fallingstar-data.com/forcedphot/queue/123/"
    calls = []
    replies = iter([dict(url=queue), dict(finishtimestamp=None),
                    dict(finishtimestamp="2026-01-03", result_url="/forcedphot/static/results/123.txt")])

    def send(client, method, url, **kw):
        assert not client.trust_env and client.headers["Authorization"] == "Token test-secret"
        assert not kw["allow_redirects"]
        calls.append(method)
        if url.endswith(".txt"):
            return SimpleNamespace(status_code=200, content=(
                b"###MJD uJy duJy F err Obs RA Dec\n60000 -9 3 o 0 01a10 0 2\n60001 4 0 c 0 02a11 0 2\n"
            ))
        return SimpleNamespace(status_code=201 if method == "POST" else 200, json=lambda: next(replies))

    monkeypatch.setattr(requests.Session, "request", send)
    kwargs = dict(mjd_min=59999., mjd_max=60002., token="test-secret", output=tmp_path, wait_seconds=0.)
    with pytest.raises(TimeoutError):
        query_atlas(CENTER, **kwargs)
    assert "test-secret" not in (tmp_path / "job.json").read_text()
    table = query_atlas(CENTER, **kwargs)
    assert table["usable"].tolist() == [True, False] and table["uJy"][0] == -9.
    assert table["camera"][0] == "01a"
    assert len(query_atlas(CENTER, **kwargs)) == 2
    assert calls == ["POST", "GET", "GET", "GET"]


def test_limit_and_unusable_ep_fit_never_become_detections(tmp_path):
    raw = tmp_path / "rass.json"
    raw.write_text(json.dumps([dict(_status="Ok", _ra=0., _dec=2., _start_date="1991-02-01",
                                    _end_date="1991-02-02", _instrum="PSPC", _mission="ROSAT-Survey",
                                    _obsid="00003", _elow=.2, _ehigh=2., _ul_flux=1e-13,
                                    _ulsig="2", _model=[3e20, "plaw", 2], _exptime=80.)]))
    row = dict(instrument="FXT", obsid="00000123456", segment="bin", t0_utc="2026-01-03",
               t_start=10., t_center=20., t_stop=30., time_unit="s", flux_frame="observer",
               flux_kind="unabsorbed", flux_unit="erg cm^-2 s^-1", flux_band_keV=[.5, 4.],
               flux=dict(value=1.e10, status="error_unavailable", source_status="failed"))
    result = run_lightcurves(CENTER, tmp_path / "result", hiligt_files={"RosatSurvey": raw}, online=False,
                             xray_rows=[row, dict(row, flux=None, source_status="T100_calibration_support")])
    x = Table.read(result["xray_table"])
    assert result["status"] == "partial"
    assert x["upper_limit"].tolist() == [True, False] and x["usable"].tolist() == [True, False]
    assert x[0]["limit_sigma"] == 2 and np.isnan(x[0]["error_plus"])
    assert x["emin_keV"].tolist() == [.2, .5] and x["source_id"][0] == "00003"


def test_atlas_reference_warning_respects_selected_exposures(tmp_path):
    raw = tmp_path / "photometry.txt"
    raw.write_text("###MJD uJy duJy F err Obs RA Dec\n"
                   "61391.7 -4 3 o 0 01a11 0 2\n61391.9 7 3 o 0 04a12 0 2\n")
    result = run_lightcurves(CENTER, tmp_path, atlas_file=raw, online=False)
    atlas = result["services"]["ATLAS"]
    table = Table.read(atlas["table"])
    assert table.meta["reference_changes"] == atlas["reference_changes"]
    assert atlas["reference_changes"][0]["utc"] == "2026-12-17T19:45:00"
    summary = render_ta_report({"sky": {"lightcurves": result}})
    assert "基线跳变" in summary and "暂无可报告" not in summary
    assert table["uJy"].tolist() == [-4., 7.]
    after = run_lightcurves(CENTER, tmp_path, atlas_file=raw, mjd_min=61391.88, online=False)
    assert after["services"]["ATLAS"]["reference_changes"] == []
