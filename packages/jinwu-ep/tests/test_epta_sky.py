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
from PIL import Image

from jinwu.ep.epta.sky import run_sky
from jinwu.localization.catalogs import match_desi_dr11
from jinwu.localization.host import HostGalaxyFinder


def _image(path, center, width=400):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [(width + 1) / 2] * 2
    wcs.wcs.crval = [center.ra.deg, center.dec.deg]
    wcs.wcs.cdelt = [-1.2 / 3600, 1.2 / 3600]
    fits.writeto(path, np.sin(np.arange(width**2)).reshape(width, width), wcs.to_header())


def test_local_finding_chart_uses_all_error_circles(tmp_path):
    center = SkyCoord(0.001, 2, unit="deg")
    positions = center.directional_offset_by(270*u.deg, [5, 15, 200]*u.arcsec)
    ned = Table({"RA": positions.ra.deg, "DEC": positions.dec.deg, "Type": ["G", "*", "G"],
                 "Object Name": ["near", "star", "outside"]})
    ned["RA"].unit = ned["DEC"].unit = u.UnrecognizedUnit("degrees")
    ned.write(tmp_path / "ned.ecsv")
    _image(tmp_path / "survey.fits", center)
    circles = [{"kind": kind, "ra_deg": center.ra.deg, "dec_deg": center.dec.deg}
               for kind in ("wxt_ground", "fxt_beidou", "fxt_ground")]
    config = {"localizations": circles, "catalogs": ["NED"], "catalog_files": {"NED": "ned.ecsv"},
              "image_fits": "survey.fits"}
    result = run_sky(config, tmp_path / "sky", base=tmp_path)
    assert result["status"] == "completed"
    assert [circle["radius_arcsec"] for circle in result["localizations"]] == [180, 20, 10]
    assert all(circle["confidence"] is None for circle in result["localizations"])
    table = Table.read(result["candidates"])
    assert table["source_id"].tolist() == ["near", "star", "near", "star", "near"]
    np.testing.assert_allclose(table["separation_arcsec"], [5, 15, 5, 15, 5], atol=1e-7)
    assert table["host_candidate"].tolist() == [True, False, True, False, True]
    assert table["stellar_candidate"].tolist() == [False, True, False, True, False]
    for figure, expected in (("host_candidates", "near"), ("nearby_stars", "star")):
        assert [item["source_id"] for item in result["figures"][figure]["markers"]] == [expected]
        with Image.open(result["figures"][figure]["path"]) as image:
            assert image.format == "PNG"
            assert image.width > 2 * image.height  # overview and FXT zoom
    circles[-1].update(radius_arcsec=18, confidence=0.9, source="test location")
    override = run_sky(config, tmp_path / "sky", base=tmp_path)
    assert override["localizations"][-1]["radius_source"] == "provided"
    assert override["localizations"][-1]["confidence"] == 0.9
    assert len(Table.read(override["candidates"])) == 6
    from jinwu.reporting import render_ta_report

    assert "NED star" not in render_ta_report({"sky": result})
    text = render_ta_report({"sky": override})
    assert text.count("NED star") == 1 and "15.0 角秒" in text
    assert "恒星耀发" not in text and "误差圈内" not in text


def test_failed_catalog_retried_without_querying_success_again(tmp_path, monkeypatch):
    center = SkyCoord(7, -35, unit="deg")
    _image(tmp_path / "survey.fits", center, width=40)
    calls = []

    def query(coord, radius, catalog, **_):
        calls.append(catalog)
        assert radius.to_value(u.arcsec) == 180
        if catalog == "VII/291/gladep" and calls.count(catalog) == 1:
            raise TimeoutError("service offline")
        return Table()

    monkeypatch.setattr("jinwu.localization.catalogs.query_catalog", query)
    config = {"localizations": [{"kind": "wxt_ground", "ra_deg": 7, "dec_deg": -35}],
              "catalogs": ["NED", "VII/291/gladep", "II/349/ps1"], "image_fits": "survey.fits"}
    first = run_sky(config, tmp_path / "sky", base=tmp_path)
    assert first["status"] == "partial"
    assert first["image_status"] == "partial_coverage"
    assert first["catalogs"]["NED"]["status"] == "empty"
    assert first["catalogs"]["VII/291/gladep"]["status"] == "failed"
    assert first["catalogs"]["II/349/ps1"]["status"] == "outside_nominal_coverage"
    assert Path(first["figure"]).is_file()
    second = run_sky(config, tmp_path / "sky", base=tmp_path)
    assert second["catalogs"]["VII/291/gladep"]["status"] == "empty"
    assert calls == ["NED", "VII/291/gladep", "VII/291/gladep"]


def test_vizier_http_success_can_carry_a_service_error(monkeypatch):
    vizier = pytest.importorskip("astroquery.vizier")

    class Response:
        url = "https://example.test/viz-bin/votable"
        content = b"""<?xml version="1.0"?>
        <VOTABLE version="1.3">
          <INFO name="QUERY_STATUS" value="ERROR">database unavailable</INFO>
          <RESOURCE/>
        </VOTABLE>"""

        def raise_for_status(self):
            pass

    monkeypatch.setattr(vizier.VizierClass, "query_region_async", lambda *args, **kwargs: Response())
    with pytest.raises(RuntimeError, match="database unavailable"):
        HostGalaxyFinder.query_catalog(SkyCoord(7, 1, unit="deg"), 3*u.arcmin, "VII/291/gladep")


def test_dr11_without_cds_keeps_ids_morphology_and_redshift_sources(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    center = SkyCoord(0, 2, unit="deg")
    pos = center.directional_offset_by(270 * u.deg, [1, 2, 3, 4, 5, 6, 11] * u.arcsec)
    first_id = 48423160378299357
    ids = np.arange(first_id, first_id + 7, dtype=np.int64)
    raw = Table(dict(ls_id_dr11=ids, ra=pos.ra.deg, dec=pos.dec.deg,
                     brick_primary=[1, 1, 1, 1, 1, 0, 1], type=["PSF", "SER", "REX", "PSF", "DUP", "EXP", "DEV"],
                     fitbits=[8192, 0, 0, 4224, 128, 0, 0], flux_r=[-1., 10, 1, 1, 0, 1, 2],
                     flux_ivar_r=[1., 4, 0, 1, 0, 1, 2], z_spec=[-99., -99, .03, -99, -99, -99, -99],
                     z_phot_mean_i=[.6] * 7, z_phot_std_i=[.1] * 7, survey=["", "", "DESI", "", "", "", ""]))
    payload = BytesIO()
    raw.write(payload, format="votable")
    _image(tmp_path / "base.fits", center, width=40)
    data, header = fits.getdata(tmp_path / "base.fits", header=True)
    header.update(VERSION="DR11", BANDS="grz")
    cube = BytesIO()
    fits.writeto(cube, np.stack([data] * 3), header)
    calls = []

    def get(url, *, params, timeout):
        calls.append(url)
        if url == "https://datalab.noirlab.edu/tap/sync":
            assert "LEFT JOIN ls_dr11.photo_z AS p ON t.ls_id_dr11=p.ls_id_dr11" in params["QUERY"]
            body = payload.getvalue()
        else:
            assert url == "https://www.legacysurvey.org/viewer/fits-cutout"
            assert params["layer"] == "ls-dr11" and params["bands"] == "grz"
            body = cube.getvalue()
        return SimpleNamespace(content=body, url=url, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **kw: get(*a, **kw))
    config = {"catalogs": ["ls-dr11"], "localizations": [{"kind": "fxt_ground", "ra_deg": 0, "dec_deg": 2}],
              "counterparts": [{"name": "optical", "ra_deg": pos[1].ra.deg, "dec_deg": pos[1].dec.deg}]}
    result = run_sky(config, tmp_path)
    assert result["status"] == "completed" and result["survey"] == "ls-dr11"
    matches = Table.read(result["candidates"])
    assert list(matches["source_id"]) == list(ids[:5].astype(str))
    assert matches["host_candidate"].tolist() == [False, True, True, False, False]
    assert matches["stellar_candidate"].tolist() == [False, False, False, True, False]
    assert "ITERATIVE" in matches["evidence"][0] and np.isnan(matches["redshift"][0])
    assert matches["redshift_field"][1:3].tolist() == ["Z_PHOT_MEAN_I", "Z_SPEC"]
    assert matches["redshift_survey"][2] == "DESI"
    np.testing.assert_allclose(matches["redshift"][1:3], [.6, .03])
    np.testing.assert_allclose(matches["counterpart_separation_arcsec"], [1, 0, 1, 2, 3], atol=1e-7)
    np.testing.assert_allclose(matches["rmag"][:3], [np.nan, 20, np.nan])
    assert matches["e_rmag"][1] == pytest.approx(2.5 / np.log(10) / 20)
    assert run_sky(config, tmp_path)["status"] == "completed"
    assert len(calls) == 2


def test_dr11_local_units_are_converted_without_relabeling_input():
    center = SkyCoord(10, 20, unit="deg")
    table = Table({"RA": [center.ra.rad] * u.rad, "DEC": [center.dec.rad] * u.rad,
                   "TYPE": ["EXP"], "LS_ID_DR11": [48423160378299357],
                   "SHAPE_R": [500] * u.mas, "FLUX_R": [1e-8] * u.mgy, "FLUX_IVAR_R": [4.]})
    table["FLUX_IVAR_R"].unit = u.UnrecognizedUnit("nanomaggies^(-2)")
    result = match_desi_dr11(table, center, 1 * u.arcsec)
    np.testing.assert_allclose([result[key][0] for key in ("RA", "DEC", "SHAPE_R", "rmag")], [10, 20, .5, 20])
    assert table["RA"].unit == u.rad and result["RA"].unit == u.deg
    assert result["FLUX_IVAR_R"].unit == u.nmgy**-2
    table["FLUX_R"].unit = u.Jy
    with pytest.raises(u.UnitConversionError):
        match_desi_dr11(table, center, 1 * u.arcsec)


def test_dr11_tap_overflow_uses_viewer_and_propagates_viewer_errors(monkeypatch):
    requests = pytest.importorskip("requests")
    center = SkyCoord(0, 1, unit="deg")
    catalog = BytesIO()
    Table({"ls_id_dr11": [48423160378299357], "ra": [359.999], "dec": [1.],
           "type": ["EXP"]}).write(catalog, format="fits")
    viewer = iter([catalog.getvalue(), b"No catalog sources in layer and RA,Dec box", b"Gateway error"])

    def get(url, *, params, timeout):
        if url.endswith("/tap/sync"):
            body = b'<VOTABLE><RESOURCE><INFO name="QUERY_STATUS" value="OVERFLOW"/></RESOURCE></VOTABLE>'
        else:
            assert url.endswith("/ls-dr11/cat.fits") and params["ralo"] > params["rahi"]
            body = next(viewer)
        return SimpleNamespace(content=body, url=url, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **kw: get(*a, **kw))
    table = HostGalaxyFinder.query_catalog(center, 10 * u.arcsec, "ls-dr11")
    assert table.meta["service"] == "Legacy Viewer" and not table.meta["photo_z_available"]
    assert "OVERFLOW" in table.meta["fallback_reason"]
    assert table["classification"][0] == "Galaxy" and np.isnan(table["redshift"][0])
    assert len(HostGalaxyFinder.query_catalog(center, 10 * u.arcsec, "ls-dr11")) == 0
    with pytest.raises(RuntimeError, match="Legacy Viewer failed"):
        HostGalaxyFinder.query_catalog(center, 10 * u.arcsec, "ls-dr11")


def test_missing_localization_and_invalid_confidence(tmp_path):
    assert run_sky({}, tmp_path)["status"] == "missing_localization"
    assert run_sky({"enabled": False}, tmp_path)["status"] == "disabled"
    config = {"localizations": [{"kind": "fxt_ground", "ra_deg": 7, "dec_deg": 2, "confidence": 90}]}
    with pytest.raises(ValueError, match="confidence must be a fraction"):
        run_sky(config, tmp_path)


def test_ps1_classification_uses_published_flag_values():
    rows = Table({"f_objID": [0x4, 0x20, 0x800, 0x1000, 0x800000, 0x1000000],
                  "Qual": [0, 0, 0, 0, 0, 0]})
    classes = [HostGalaxyFinder._classify_ps1_source(row)[0] for row in rows]
    assert classes == ["Galaxy", "Unknown", "Star", "Unknown", "Galaxy", "Unknown"]



def test_charts_cap_markers_without_dropping_catalog_rows(tmp_path):
    center = SkyCoord(17, 2, unit="deg")
    distances = np.arange(12, 0, -1)
    positions = center.directional_offset_by(np.linspace(0, 315, len(distances))*u.deg, distances*u.arcsec)
    Table({"RA": positions.ra.deg, "DEC": positions.dec.deg, "Type": ["G", "*"] * 6,
           "Object Name": [str(i) for i in distances]}).write(tmp_path / "ned.ecsv")
    _image(tmp_path / "survey.fits", center)
    result = run_sky({"image_fits": "survey.fits", "catalogs": ["NED"],
                      "catalog_files": {"NED": "ned.ecsv"},
                      "localizations": [{"kind": "wxt_ground", "ra_deg": 17, "dec_deg": 2}]},
                     tmp_path / "sky", base=tmp_path)
    assert len(Table.read(result["candidates"])) == 12
    hosts = result["figures"]["host_candidates"]["markers"]
    stars = result["figures"]["nearby_stars"]["markers"]
    assert [row["source_id"] for row in hosts] == ["2", "4", "6", "8", "10"]
    assert [row["source_id"] for row in stars] == ["1", "3", "5", "7", "9"]


@pytest.mark.parametrize("selected_index", [0, 1, 2])
def test_survey_priority_with_rgb_and_grayscale_fallback(tmp_path, monkeypatch, selected_index):
    requests = pytest.importorskip("requests")
    center = SkyCoord(17, 2, unit="deg")
    image = tmp_path / "survey.fits"
    _image(image, center)
    calls = []
    surveys = ["CDS/P/PanSTARRS/DR1/color-i-r-g", "CDS/P/SDSS9/color", "CDS/P/DSS2/red"]

    def cutout(url, *, params, timeout):
        survey = params["hips"]
        calls.append(survey)
        if survey == surveys[0] and selected_index > 0:
            raise requests.Timeout("Pan-STARRS unavailable")
        with fits.open(image) as hdus:
            gray = hdus[0].data
            if survey != surveys[2]:
                plane = ((gray + 1) * 120).astype(np.uint8)
                alpha = np.full(plane.shape, 255 if selected_index < 2 else 0, dtype=np.uint8)
                hdus[0].data = np.stack([plane, plane // 2, 255 - plane, alpha])
            payload = BytesIO()
            hdus.writeto(payload)
        return SimpleNamespace(content=payload.getvalue(), url=url, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **kw: cutout(*a, **kw))
    config = {"catalogs": [], "localizations": [{"kind": "wxt_ground", "ra_deg": 17, "dec_deg": 2}]}
    result = run_sky(config, tmp_path / "sky")
    assert result["status"] == "completed"
    assert result["survey"] == surveys[selected_index]
    assert calls == surveys[:selected_index+1]
    assert len(result["image_query"]["attempts"]) == len(calls)
    assert fits.getdata(result["image_fits"]).ndim == (2 if selected_index == 2 else 3)
    assert all(Path(item["path"]).is_file() for item in result["figures"].values())


def test_counterpart_falls_back_for_blank_cube_and_partial_fxt_coverage(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    center = SkyCoord(45, 2, unit="deg")
    _image(tmp_path / "optical.fits", center)
    gray, header = fits.getdata(tmp_path / "optical.fits", header=True)
    called = []

    def get(client, url, *, params, timeout):
        assert not client.trust_env
        survey = params.get("hips", params.get("layer"))
        called.append(survey)
        payload = BytesIO()
        hd = header.copy()
        if survey == "ls-dr11":
            hd.update(VERSION="DR11", BANDS="grz")
            cube = np.zeros((3, *gray.shape), dtype="f4")
        else:
            plane = ((gray + 1) * 110).astype(np.uint8)
            alpha = np.full(gray.shape, 255, dtype=np.uint8)
            if "PanSTARRS" in survey:
                # Broad field contains stars, but a hole covers the small FXT circle.
                alpha[186:214, 186:214] = 0
            cube = np.stack([plane, plane, plane, alpha])
        fits.writeto(payload, cube, hd)
        return SimpleNamespace(content=payload.getvalue(), url=url, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "get", get)
    cfg = {"mode": "counterpart", "catalogs": [], "survey": "ls-dr11", "rosat": False,
           "localizations": [dict(kind=k, ra_deg=45., dec_deg=2.) for k in ("wxt", "fxt")]}
    report = run_sky(cfg, tmp_path)
    assert [r["radius_arcsec"] for r in report["localizations"]] == [180, 10]
    assert report["survey"] == called[-1] == "CDS/P/SDSS9/color"
    assert [r["status"] for r in report["image_query"]["attempts"]] == ["no_coverage", "partial_coverage", "completed"]
    assert report["image_query"]["circle_sample_fractions"] == [1., 1.]
    assert '"png": "iVBOR' in Path(report["aladin"]).read_text()
    strict = run_sky(dict(cfg, fallback=False), tmp_path)
    assert strict["image_status"] == "no_coverage" and "image_fits" not in strict
