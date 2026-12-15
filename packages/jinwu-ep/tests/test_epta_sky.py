from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from PIL import Image

from jinwu.ep.epta.sky import run_sky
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
    Table({"RA": positions.ra.deg, "DEC": positions.dec.deg, "Type": ["G", "*", "G"],
           "Object Name": ["near", "star", "outside"]}).write(tmp_path / "ned.ecsv")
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

    monkeypatch.setattr(HostGalaxyFinder, "query_catalog", query)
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
    from io import BytesIO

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
        from types import SimpleNamespace
        return SimpleNamespace(content=payload.getvalue(), url=url, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", cutout)
    config = {"catalogs": [], "localizations": [{"kind": "wxt_ground", "ra_deg": 17, "dec_deg": 2}]}
    result = run_sky(config, tmp_path / "sky")
    assert result["status"] == "completed"
    assert result["survey"] == surveys[selected_index]
    assert calls == surveys[:selected_index+1]
    assert len(result["image_query"]["attempts"]) == len(calls)
    assert fits.getdata(result["image_fits"]).ndim == (2 if selected_index == 2 else 3)
    assert all(Path(item["path"]).is_file() for item in result["figures"].values())
