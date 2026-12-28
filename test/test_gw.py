from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from jinwu.fermi.gbm import estimate_gbm_orbit_period, find_gbm_poshist
from jinwu.gw.alert import read_notice, skymap_from_notice
from jinwu.gw.layers import footprint_from_circle
from jinwu.gw.pipeline import GWPipelineInput, run_gw_pipeline
from jinwu.gw.skymap import credible_region_stats, load_skymap, probability_in_footprint


def _flat_map(path: Path, *, ordering: str = "RING") -> bytes:
    probability = np.arange(1, 13, dtype=float)
    probability /= probability.sum()
    columns = fits.ColDefs([fits.Column(name="PROB", format="D", array=probability)])
    table = fits.BinTableHDU.from_columns(columns)
    table.header["NSIDE"] = 1
    table.header["ORDERING"] = ordering
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    return path.read_bytes()


def test_flat_healpix_probability_and_credible_region(tmp_path: Path):
    path = tmp_path / "map.fits"
    _flat_map(path)
    skymap = load_skymap(path)
    assert skymap.total_probability == pytest.approx(1.0)
    stats = credible_region_stats(skymap, 0.5)
    assert stats["probability"] >= 0.5
    assert stats["area_deg2"] > 0
    circle = footprint_from_circle("EP", ra_deg=0, dec_deg=0, radius=90, max_depth=3)
    probability = probability_in_footprint(skymap, circle)
    assert 0.0 < probability < 1.0


def test_credible_region_stats_describes_the_same_region_as_its_moc(tmp_path: Path):
    path = tmp_path / "map.fits"
    _flat_map(path)
    skymap = load_skymap(path)
    stats = credible_region_stats(skymap, 0.5)
    moc_probability = float(stats["moc"].probability_in_multiordermap(skymap.table))
    assert stats["probability"] == pytest.approx(moc_probability, abs=1e-12)


@pytest.mark.parametrize("ra_deg,dec_deg", [(0.0, 0.0), (1.0, 0.0), (0.0, 75.0)])
def test_circle_footprint_uses_a_spherical_cap_not_an_inscribed_polygon(ra_deg: float, dec_deg: float):
    radius_deg = 30.0
    footprint = footprint_from_circle(
        "WXT", ra_deg=ra_deg, dec_deg=dec_deg, radius=radius_deg, kind="footprint", max_depth=13,
    )
    expected = (1.0 - np.cos(np.deg2rad(radius_deg))) / 2.0
    assert footprint.moc.sky_fraction == pytest.approx(expected, abs=1e-4)


def test_notice_embedded_base64_map(tmp_path: Path):
    map_path = tmp_path / "embedded.fits"
    raw = _flat_map(map_path)
    notice_path = tmp_path / "notice.json"
    notice_path.write_text(
        json.dumps({
            "superevent_id": "SLOCAL",
            "alert_type": "INITIAL",
            "time_created": "2024-01-01T00:00:01Z",
            "event": {"time": "2024-01-01T00:00:00Z", "skymap": base64.b64encode(raw).decode()},
        }),
        encoding="utf-8",
    )
    event, payload = read_notice(notice_path)
    resolved, provenance = skymap_from_notice(event, payload, tmp_path / "resolved")
    assert resolved is not None and resolved.is_file()
    assert provenance["embedded"] is True


def test_pipeline_writes_static_report_without_gbm(tmp_path: Path):
    map_path = tmp_path / "map.fits"
    _flat_map(map_path)
    output = tmp_path / "result"
    result = run_gw_pipeline(
        GWPipelineInput(
            target_id="local",
            root=output,
            output_root=output,
            skymap=map_path,
            time="2024-01-01T00:00:00Z",
            gbm_mode="none",
        )
    )
    assert result.event.superevent_id == "local"
    assert result.spectral_analysis == "not_run"
    assert Path(result.output_paths["coverage_json"]).is_file()
    assert Path(result.output_paths["allsky_png"]).is_file()
    assert Path(result.output_paths["allsky_pdf"]).is_file()
    assert result.provenance["sha256"]
    assert "credible_regions" in result.to_dict()
    assert Path(result.output_paths["gbm_png"]).is_file()


def test_gbm_poshist_policy_and_period(tmp_path: Path):
    positions = np.column_stack([
        np.full(4, 6.9e6), np.zeros(4), np.zeros(4)
    ])
    columns = fits.ColDefs([
        fits.Column(name="POS_X", format="D", array=positions[:, 0]),
        fits.Column(name="POS_Y", format="D", array=positions[:, 1]),
        fits.Column(name="POS_Z", format="D", array=positions[:, 2]),
    ])
    path = tmp_path / "poshist.fit"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns)]).writeto(path)
    period = estimate_gbm_orbit_period([path])
    assert period.to_value("s") > 5000
    selection = find_gbm_poshist("2024-01-01T00:00:00Z", tmp_path, mode="none", download=False)
    assert selection.status == "unknown"
    assert selection.reason == "disabled"


def test_reverse_matches_and_time_offsets(tmp_path):
    import astropy.units as u
    from astropy.table import Table
    from jinwu.gw import match_catalog, search_counterparts
    from jinwu.time import Time

    path = tmp_path / "sky.fits"
    _flat_map(path)
    time = Time("2025-01-11T01:20:24", scale="utc")
    catalog = Table(
        dict(
            superevent_id=["S1", "S2", "S3"],
            gps_time=time.gps + np.array([-2.0, 1.0, 3.0]),
            far=[0.1, 0.2, 0.3],
        )
    )
    targets = Table(
        dict(
            name=["first", "missing"],
            ra=[120.0, 1.0],
            dec=[20.0, 2.0],
            T0_GCN=[time.isot, "2025-01-12T01:20:24"],
            T100=["2025-01-11T01:20:26", "2025-01-12T01:20:34"],
        )
    )
    matches = match_catalog(targets, catalog=catalog, window=(-2 * u.s, "T100"), maps={"S1": path})
    assert list(matches["dt_s"]) == [-2.0, 1.0]
    assert matches.meta["unmatched"] == ["missing"]
    assert 0 < matches["searched_prob"][0] <= 1
    assert list(matches["map_status"]) == ["available", "missing"]
    assert len(search_counterparts(time=time, ra=120, dec=20, catalog=catalog, window=[3, 4] * u.s)) == 1


def test_gw_exposure_union_and_flags(tmp_path):
    import astropy.units as u
    from jinwu.coordination import ExposureField, coverage_history
    from jinwu.gw import GWObservation
    from jinwu.time import Time

    path = tmp_path / "sky.fits"
    _flat_map(path)
    sky = load_skymap(path)
    t = Time("2025-01-11T01:20:24", scale="utc")
    field = ExposureField(
        footprint_from_circle("WXT", ra_deg=45, dec_deg=20, radius=10, kind="footprint"),
        ((t - 1 * u.s, t), (t + 2 * u.s, t + 3 * u.s)),
    )
    table, _ = coverage_history(sky, [field, field], time=t)
    assert not table["in_gti"][0]
    assert table["gti_s"][0] == pytest.approx(2)
    assert table["new_probability"][1] == 0
    flags = GWObservation(t, ("H1",)).check([-2, 2] * u.s, fetch=lambda *args: [(t.gps - 10, t.gps + 1)])
    a, b = flags["H1_DATA"][0]
    assert (b - a).sec == pytest.approx(3)


def test_gw_conditional_constraints(tmp_path):
    from dataclasses import replace

    import astropy.units as u
    from jinwu.coordination import detection_probability, limit_map
    from jinwu.instruments.config import instrument
    from jinwu.spectral.upperlimit import CountTemplateModel, UpperLimitObservation
    from jinwu.statistics import fraction_upper_limit, time_slide_test

    path = tmp_path / "sky.fits"
    _flat_map(path)
    sky = load_skymap(path)
    cell = sky.uniq[0]
    efficiency, mass = detection_probability(sky, {cell: [True, False]})
    assert efficiency == pytest.approx(mass / 2)
    assert fraction_upper_limit([1]) == pytest.approx(1 - np.sqrt(0.1))
    assert time_slide_test(lambda s: [-abs(s.value)], [-1, 1] * u.s)[0] == pytest.approx(1 / 3)
    cfg = instrument("FXT")
    cfg.upper_limit = replace(
        cfg.upper_limit,
        result_modes=("observed_upper_bound",),
        background_likelihood="known_background",
        observed_method="rapid_xmm",
    )
    obs = UpperLimitObservation(
        name="A",
        source_counts=np.array([0]),
        background_model=np.array([1.0]),
        unit_source_counts=np.array([1.0]),
    )
    limits = limit_map(
        sky,
        {cell: obs},
        instrument_config=cfg,
        model=CountTemplateModel("fixed", flux_per_amplitude=1e-12),
        interval=(0, 10),
        energy_band=(0.5, 4),
    )
    assert limits["flux_ul"][0] == pytest.approx(-np.log1p(-limits["confidence"][0]) * 1e-12, abs=1e-18)


def test_history_alias_retraction_and_gbm_guard(tmp_path):
    from types import SimpleNamespace

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from jinwu.gw import GraceDBNotice, event_history, search_gbm

    raw = _flat_map(tmp_path / "test.fits")
    payload = dict(
        superevent_id="S250111cg",
        time_created="2025-01-11T01:07:00",
        alert_type="INITIAL",
        event=dict(
            time="2025-01-11T01:06:32.9", skymap=base64.b64encode(raw).decode(), properties={"HasNS": 0.5}
        ),
    )
    withdrawn = dict(payload, event=None, alert_type="RETRACTION", time_created="2025-01-11T01:09:00")
    files = [("initial.json", payload), ("initial.json,0", payload), ("retraction.json,0", withdrawn)]
    client = SimpleNamespace(
        notices=lambda sid: [
            GraceDBNotice(f"{sid}-{name}", "source", data, json.dumps(data).encode()) for name, data in files
        ]
    )
    candidate = SkyCoord(11*u.deg, 34*u.deg, distance=98*u.Mpc)
    history = event_history("S250111cg", client=client, cache=tmp_path, position=candidate)
    assert len(history) == 2
    assert 0 <= history[0].metadata["searched_prob"] <= 1
    assert history[0].metadata["properties"]["HasNS"] == 0.5
    assert history[-1].skymap_source is None
    with pytest.raises(ValueError, match="active"):
        search_gbm(history[-1], root=tmp_path, template_root=tmp_path, output_root=tmp_path / "search")


def test_gw_public_aliases_and_report_products(tmp_path):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from jinwu import gw, localization
    from jinwu.coordination import ExposureField
    from jinwu.time import Time
    from mocpy import MOC

    for name in (
        "SkyFootprint",
        "Localization",
        "CoverageResult",
        "credible_region",
        "probability_in_footprint",
        "refined_probability",
        "footprint_from_polygon",
    ):
        assert getattr(gw, name) is getattr(localization, name)
    path = tmp_path / "map.fits"
    _flat_map(path)
    sky = load_skymap(path)
    assert isinstance(sky, localization.SkyMapData)
    t = Time("2025-01-01")
    fp = gw.SkyFootprint("A", center=SkyCoord(20, 17, unit="deg"), radius=20 * u.deg)
    out = tmp_path / "report"
    tab = gw.write_followup(sky, [ExposureField(fp, ((t, t + 20 * u.s),))], time=t, output=out)
    saved = Table.read(out / "coverage.ecsv")
    assert saved.meta["fixed_fields_at_trigger"]["A"] == pytest.approx(tab["cumulative"][0])
    remaining = MOC.from_fits(out / "remaining90.fits")
    assert remaining == gw.credible_region(sky).difference(fp.as_moc())
    assert {p.stem for p in out.glob("*.png")} == {"timeline", "cumulative", "sky"}
    assert not list(out.glob("*.pdf"))
    event = gw.GWEvent("S1", t, skymap_source=str(path))
    assert "DRAFT" in gw.circular_draft(event, saved)


def test_ir1_brief_separates_gw_and_external_maps_and_handles_retraction(tmp_path, monkeypatch):
    from jinwu.gw import alert, event_summary, inspect_notice

    path = tmp_path / "notice.json"
    payload = dict(
        superevent_id="MS181101ab",
        alert_type="EARLYWARNING",
        time_created="2018-11-01T22:34:20Z",
        urls={"skymap": "https://example.org/sky", "combined_skymap": "https://example.org/joint"},
        event=dict(
            time="2018-11-01T22:34:42Z",
            significant=False,
            properties={"HasNS": 0.8},
            search="MDC",
            classification={"BNS": 0.1, "Terrestrial": 0.9},
        ),
        external_coinc=dict(observatory="Fermi", search="GRB", combined_skymap="do not read this"),
    )
    path.write_text(json.dumps(payload))
    calls = []

    def fetch(url, *args, **kwargs):
        calls.append(url)
        return tmp_path / "local", {"source": url}

    monkeypatch.setattr(alert, "fetch_skymap_url", fetch)
    e, sky = inspect_notice(notice=path)
    assert sky is None
    assert not calls and e.is_test and e.metadata["has_combined_skymap"]
    brief = event_summary(e)
    assert "演练" in brief and "Fermi" in brief and "HasNS" in brief
    assert "do not read this" not in json.dumps(e.to_dict())
    alert.skymap_from_notice(e, payload, tmp_path)
    assert calls == ["https://example.org/sky"]
    payload["superevent_id"] = "S181101ab"
    payload["event"]["search"] = "AllSky"
    path.write_text(json.dumps(payload))
    assert "低显著性" in event_summary(inspect_notice(notice=path)[0])
    payload["event"]["skymap"] = base64.b64encode(_flat_map(tmp_path / "gw.fits")).decode()
    path.write_text(json.dumps(payload))
    pointing = dict(instrument="A", kind="circle", ra_deg=10, dec_deg=20, radius_deg=7, source="test")
    fields = tmp_path / "layers.json"
    fields.write_text(json.dumps([
        dict(pointing, time=payload["event"]["time"]),
        dict(pointing, time=payload["event"]["time"], name="same mask"),
        dict(pointing, time=payload["event"]["time"], instrument="B", kind="localization"),
        dict(pointing, instrument="untimed"),
    ]))
    event, sky = inspect_notice(notice=path, fields=fields)
    assert set(event.metadata["instantaneous_geometry"]) == {"A"}
    assert event.metadata["instantaneous_geometry"]["A"] == pytest.approx(
        probability_in_footprint(sky, footprint_from_circle("A", ra_deg=10, dec_deg=20, radius=7, max_depth=11))
    )
    payload.update(event=None, alert_type="RETRACTION")
    path.write_text(json.dumps(payload))
    withdrawn, sky = inspect_notice(notice=path)
    assert sky is None
    assert "已撤回" in event_summary(withdrawn)
    assert alert.skymap_from_notice(withdrawn, payload, tmp_path)[0] is None
    assert len(calls) == 1


def test_pipeline_resume_preserves_layer_roles_and_skips_repeated_reads(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from jinwu.gw import pipeline
    from jinwu.settings import ExecutionConfig

    path = tmp_path / "map.fits"
    _flat_map(path)
    layer = tmp_path / "fields.json"
    common = dict(ra_deg=30, dec_deg=5, radius_deg=10, instrument="A", time="2025-01-01T01:02:03Z")
    layer.write_text(
        json.dumps(
            [
                dict(common, name="fov", source="pointing"),
                dict(common, name="candidate", kind="localization", source="catalog"),
                dict(common, name="suggested"),
            ]
        )
    )
    inputs = GWPipelineInput(
        target_id="test",
        skymap=path,
        time="2025-01-01T01:02:03Z",
        root=tmp_path,
        layers=layer,
        gbm_mode="none",
        formats=("png",),
    )
    cfg = pipeline.GWConfig(execution=ExecutionConfig(workspace=tmp_path / "out"))
    for name in ("load_layers", "load_skymap"):
        monkeypatch.setattr(pipeline, name, Mock(wraps=getattr(pipeline, name)))
    fresh = pipeline.GWPipeline(inputs, config=cfg).run(until="crossmatch", resume=False)
    assert pipeline.load_layers.call_count == pipeline.load_skymap.call_count == 1
    resumed = pipeline.GWPipeline(inputs, config=cfg).run(until="crossmatch", resume=True)
    assert [c.status for c in fresh.coverages] == ["unknown", "provided", "localization", "display_only"]
    assert [r.to_dict() for r in resumed.coverages] == [r.to_dict() for r in fresh.coverages]
    assert fresh.probabilities == resumed.probabilities


def test_mixed_density_sort_and_threshold_crossing(tmp_path):
    # At order 0 cell 4 has mass 4/10, but each order 1 cell has density
    # three times higher and mass 3/10. They straddle the 50% threshold.
    path = tmp_path / "mixed.fits"
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="UNIQ", format="K", array=[21, 4, 20]),
        fits.Column(name="PROBDENSITY", format="D", unit="sr-1", array=[3., 1., 3.]),
    ])
    table.writeto(path)
    sky = load_skymap(path)
    np.testing.assert_allclose(sky.raw_table["PROBDENSITY"], [3, 1, 3])
    assert sky.raw_total_probability == pytest.approx(10 * np.pi / 12)
    half = credible_region_stats(sky, .5)
    assert half["probability"] == pytest.approx(.6)
    assert half["area_deg2"] == pytest.approx(np.pi / 6 * (180 / np.pi)**2)
    assert probability_in_footprint(sky, half["moc"]) == pytest.approx(.6)
    first = credible_region_stats(sky, .25)["moc"]
    assert first.contains_skycoords(sky.skycoord).tolist() == [False, False, True]
    table.data["UNIQ"] = [16, 4, 20]  # 16 is a child of 4
    table.writeto(path, overwrite=True)
    with pytest.raises(ValueError, match="overlapping"):
        load_skymap(path)


def test_ring_and_nested_same_sky_and_polar_ra_wrap(tmp_path):
    import astropy_healpix as ah
    from astropy.coordinates import SkyCoord
    from jinwu.gw.layers import footprint_from_polygon, integrate_layers

    pixels = ah.HEALPix(nside=8, order="nested", frame="icrs")
    nested = np.zeros(12 * 64)
    peaks = SkyCoord([359, 2, 120, 180], [0, 0, 89, -35], unit="deg")
    nested[pixels.skycoord_to_healpix(peaks)] = [1., 4., 3., 2.]
    ring = nested[pixels.ring_to_nested(np.arange(nested.size))]
    maps = []
    for ordering, data in (("NESTED", nested), ("RING", ring)):
        hdu = fits.BinTableHDU.from_columns([fits.Column(name="PROB", format="D", array=data)])
        hdu.header.update(ORDERING=ordering, NSIDE=8)
        path = tmp_path / f"{ordering}.fits"
        hdu.writeto(path)
        maps.append(load_skymap(path))
    seam = footprint_from_polygon("seam", ra_deg=[346, 14, 14, 346], dec_deg=[-12, -12, 12, 12])
    pole = footprint_from_circle("pole", ra_deg=0, dec_deg=90, radius=14, kind="circle")
    for sky in maps:
        masks, totals, _ = integrate_layers(sky, [seam, pole], order_start=7, order_max=9)
        assert totals["SEAM"].value == pytest.approx(.5)
        assert totals["POLE"].value == pytest.approx(.3)
        assert probability_in_footprint(sky, masks["SEAM"].complement()) == pytest.approx(.5)
    assert credible_region_stats(maps[0], .5)["moc"] == credible_region_stats(maps[1], .5)["moc"]


def test_wxt_edges_cross_mollweide_seam_without_spanning_sky():
    """A physical chip edge can cross the seam or run through an exact 180° vertex."""
    import ligo.skymap.plot  # noqa: F401
    import matplotlib.pyplot as plt
    from astropy.coordinates import SkyCoord
    from jinwu.gw import SkyFootprint
    from jinwu.gw.plot import _sky_grid, _wxt_overlay
    from jinwu.plotting.plotstyle import get_style

    fig = plt.figure()
    try:
        ax = fig.add_subplot(projection="astro degrees mollweide", center=SkyCoord(0, 0, unit="deg"))
        fields = []
        for n, ra in enumerate((0, 180), start=1):
            corners = SkyCoord(np.array([-4, 0, 4, 4, -4]) + ra, [20, 20, 20, 28, 28], unit="deg")
            fields.append(SkyFootprint(f"CMOS{n}", vertices=corners, kind="wxt_geometry",
                                       metadata={"instrument": "WXT", "cmos": n}))
        _wxt_overlay(ax, _sky_grid(ax), fields, get_style()["palette"], {})
        assert [line.get_gid() for line in ax.lines] == ["wxt-cmos-1", "wxt-cmos-2"]
        for i, line in enumerate(ax.lines):
            x, y = line.get_data()
            assert np.isnan(x).sum() == 2 * i
            assert np.nanmax(np.abs(np.diff(x))) < np.ptp(ax.get_xlim()) / 20
            good = np.isfinite(x)
            drawn = ax.wcs.pixel_to_world(x[good], y[good])
            for vertex in fields[i].vertices:
                assert vertex.separation(drawn).arcsec.min() < 1e-5
    finally:
        plt.close(fig)


def test_layer_roles_native_precision_and_unconverged_joint_masks(tmp_path):
    import astropy.units as u
    from jinwu.gw import GWConfig, GWPipeline
    from mocpy import MOC

    path = tmp_path / "test.fits"
    _flat_map(path)
    t0 = "2025-01-01T01:02:03Z"
    layer = dict(ra_deg=8, dec_deg=-5, radius_deg=21, time=t0, source="example")
    moc = MOC.from_cone(lon=10*u.deg, lat=0*u.deg, radius=1*u.deg, max_depth=12)
    moc.save(tmp_path / "native.fits", format="fits")
    layers = tmp_path / "fields.json"
    layers.write_text(json.dumps([
        dict(layer, instrument="WXT", name="A"),
        dict(layer, instrument="WXT", name="B"),
        dict(layer, instrument="EP", name="no time", time=None),
        dict(layer, instrument="WXT", name="end", time=None, start_time="2024-01-01", stop_time=t0),
        dict(layer, name="GBM", instrument="GBM", error_radius_deg=5, confidence=.9),
        dict(layer, name="X", kind="planned"),
        dict(name="axis", instrument="WXT", kind="pointing", ra=359., dec=22., time=t0, source="test"),
        dict(name="old axis", kind="pointing", ra=5., dec=2., time="2024-01-01", source="AFST"),
        dict(layer, name="old boundary", kind="display_only", time="2024-01-01"),
        dict(name="localization", instrument="WXT", skymap=path.name, source="GBM map", time=t0),
        dict(name="native", instrument="FXT", moc="native.fits", time=t0, source="test"),
    ]))
    job = GWPipelineInput("local", tmp_path, tmp_path / "out", skymap=path, time=t0,
                          layers=layers, gbm_mode="none")
    result = GWPipeline(job, config=GWConfig(moc_order=6, max_moc_order=7, probability_tolerance=1e-15)).run(
        until="crossmatch")
    p = result.probabilities
    assert p["GBM"] is None and p["GBM_and_EP"] is None
    assert p["WXT"] == p["A"] == p["B"] == p["EP"]
    assert {"end", "no time", "localization", "X", "axis"}.isdisjoint(p)
    assert next(c for c in result.coverages if c.instrument == "axis").status == "display_only"
    assert {c.instrument for c in result.coverages if c.status == "inactive"} == {"end", "old axis", "old boundary"}
    assert result.moc_refinement["field:A"]["geometry_method"] in {"mocpy_from_cone", "adaptive_healpix"}
    assert len(result.localizations) == 2
    assert result.moc_refinement["FXT"]["order"] == 12
    assert result.moc_refinement["FXT"]["converged"] is None
    assert not result.moc_refinement["WXT"]["converged"]
    assert len(result.moc_refinement["WXT"]["history"]) == 2
    assert any("WXT" in note for note in result.warnings)
