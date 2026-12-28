"""Python single-event API and version-safe incremental updates, without a listener."""

import base64
import json
import shutil
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from jinwu.gw import GW, GWConfig, GWPipeline, GraceDBNotice, probability_in_footprint
from jinwu.gw.gracedb import notice_order, ordered_notices
from jinwu.utils.provenance import sha256_file
from mocpy import MOC

TIME = "2025-10-14T11:33:23.373"
SID = "S251014cn"
AFST = {"rows": [dict(zx_start_date="2025-10-14 11:00:16", zx_end_date="2025-10-14 15:54:34",
                      obs_id_number="6429", ra="345.835635", dec="-0.210287", roll="104.925085")]}
TLE = {"data": [dict(
    tle_line1="1 60089U 24116B   25287.26442824  .00002755  00000-0  31957-3 0  9990",
    tle_line2="2 60089  28.9953 230.7908 0005320  50.8165 309.2900 14.82628491 71056",
)]}


@pytest.fixture
def inputs(tmp_path):
    # Uniform local posterior. Use the real instrument inputs with a small integration order.
    path = tmp_path / "sky.fits"
    data = fits.BinTableHDU.from_columns([fits.Column(name="PROB", format="D", array=np.full(12, 1 / 12))])
    data.header.update(NSIDE=1, ORDERING="NESTED")
    data.writeto(path)
    alert = tmp_path / "notice.json"
    alert.write_text(json.dumps(dict(
        superevent_id=SID, alert_type="PRELIMINARY", time_created="2025-10-14T11:33:48Z",
        event=dict(time=TIME, skymap=base64.b64encode(path.read_bytes()).decode()),
    )))
    return dict(notice=alert, output=tmp_path / "report", offline=True,
                config=GWConfig(moc_order=5, max_moc_order=7))


def test_three_value_sort_api_keeps_filename_local_revisions():
    created, stage, seq = notice_order(TIME, "UPDATE", None)
    assert created.utc.isot == TIME and stage == 3 and seq == -1
    _, _, seq = notice_order(TIME, "UPDATE", "A.json,13")
    assert seq == 13
    def record(name, kind="UPDATE"):
        return GraceDBNotice(name, "local", dict(time_created=TIME, alert_type=kind), b"{}")
    batch = [record("B.json,1"), record("A.json,10"), record("A.json,2"), record("A.json"),
             record("A.json,3", "RETRACTION")]
    assert [item.filename for item in ordered_notices(batch)] == [
        "A.json,2", "A.json,10", "B.json,1", "A.json,3",
    ]


def test_no_implicit_queries_and_path_independent_reuse(inputs, tmp_path, monkeypatch):
    from jinwu.gw import pipeline
    from jinwu.coordination import svom

    def fail(*args, **kw):
        pytest.fail("unexpected data request or recomputation")

    monkeypatch.setattr(svom, "_get_json", fail)
    monkeypatch.setattr("jinwu.fermi.gbm.find_gbm_poshist", fail)
    gw = GW(**inputs)
    with pytest.raises(RuntimeError, match="update"):
        gw.summary()
    with pytest.raises(ValueError, match="instrument"):
        gw.update(["mistyped"])
    first = gw.update([])
    assert first.changed and not first.reused and first.current_run_id == first.run_id
    assert gw.gbm.status == gw.wxt.status == gw.grm.status == "not_requested"
    assert gw.event.superevent_id == SID and gw.credible_region().sky_fraction >= 0.9
    assert GW(**dict(inputs, layers=tmp_path / "no-telemetry.json")).update([]).reused
    assert gw.plot().is_file() and not any(k.startswith("gbm_") for k in first.output_paths)
    assert "PRELIMINARY" in gw.summary()
    event_dir = inputs["output"] / SID
    files = (event_dir / "current.json", event_dir / "runs_history.json", gw.plot())
    before = [(f.stat().st_mtime_ns, sha256_file(f)) for f in files]
    clone = tmp_path / "notice-duplicate.json"
    shutil.copyfile(inputs["notice"], clone)
    monkeypatch.setattr(pipeline, "plot_allsky", fail)
    second = GW(**dict(inputs, notice=clone)).update([])
    assert not second.changed and second.reused and second.run_id == first.run_id
    assert before == [(f.stat().st_mtime_ns, sha256_file(f)) for f in files]
    clone.write_text(json.dumps(json.loads(clone.read_bytes()), sort_keys=True, indent=4))
    equivalent = GW(**dict(inputs, notice=clone)).update([])
    assert equivalent.run_id == first.run_id and equivalent.reused and not equivalent.changed
    assert equivalent.event.metadata["sha256"] == first.provenance["notice_sha256"]
    assert len(list((event_dir / "runs").iterdir())) == 1


def test_svom_joint_geometry_and_missing_state(inputs, monkeypatch):
    pytest.importorskip("sgp4")
    from jinwu.coordination import svom
    from jinwu.gw import pipeline
    monkeypatch.setattr(svom, "_get_json", lambda *_: pytest.fail("network access"))
    job = GW(**inputs, svom_afst=AFST, svom_tle=TLE)
    res = job.update()
    assert res.provenance["svom"]["obs_id"] == "6429"
    assert len(job.grm.pointings) == 3
    assert job.grm.status == job.eclairs.status == "modeled"
    assert not job.grm.footprint.is_coverage and not job.eclairs.footprint.is_coverage
    assert job.gbm.status == job.wxt.status == "unknown"
    assert job.coverage() is None and job.coverage("GBM", "GRM") is None
    joint = job.eclairs.footprint.moc.intersection(job.grm.footprint.moc)
    assert job.coverage("eclairs", "grm") == pytest.approx(probability_in_footprint(job.skymap, joint))
    assert job.coverage("GRM", "ECLAIRs") == job.coverage("ECLAIRS", "GRM")
    assert job.area("GRM", "ECLAIRs").to_value(u.sr) == pytest.approx(joint.sky_fraction * 4 * np.pi)
    assert job.area() is None
    assert res.probabilities["ECLAIRs_fov"] >= job.coverage("ECLAIRs") > 0
    assert res.probabilities["ECLAIRs_fully_coded"] < job.coverage("ECLAIRs")
    table = Table.read(res.output_paths["coverage_ecsv"])
    assert set(job.saa) == {"WXT", "GBM", "GRM", "ECLAIRs"}
    assert job.gbm.in_saa is job.wxt.in_saa is None
    assert job.eclairs.saa_basis == job.grm.saa_basis == "modeled"
    assert table.meta["saa"] == job.saa
    assert np.ma.is_masked(table["in_saa"][list(table["instrument"]).index("WXT")])
    assert Path(res.output_paths["earthmap_png"]).is_file()
    assert table.meta["svom"]["effective_exposure"] is None
    assert table["area_deg2"].unit == u.deg**2
    assert set(res.provenance["inputs"]) >= {"svom-afst.json", "svom-tle.json", "svom.json"}
    for row in table:
        name = row["instrument"]
        value = res.probabilities[name]
        if value is None:
            assert np.ma.is_masked(row["probability"]) and np.ma.is_masked(row["area_deg2"])
            continue
        mask = MOC.from_fits(job.plot().parent / row["mask"])
        assert row["status"] == "modeled" and row["moc_order"] == res.moc_refinement[name]["order"]
        assert value == pytest.approx(row["probability"], abs=1e-12)
        assert res.area_deg2[name] == pytest.approx(row["area_deg2"], abs=1e-12)
        assert value == pytest.approx(probability_in_footprint(job.skymap, mask), abs=1e-12)
    monkeypatch.setattr(pipeline, "plot_allsky", lambda *a, **k: pytest.fail("repeated plot"))
    assert job.update(["eclairs", "WXT", "grm", "GBM"]).reused
    assert job.grm.pointings["GRD01"].ra.deg == pytest.approx(316.666218)
    assert job.coverage("GRM") == res.probabilities["GRM"]
    reader = GW(SID, output=inputs["output"])
    current = reader.load()
    assert current.reused and not current.changed and current.run_id == res.run_id
    assert reader.coverage("GRM") == job.coverage("GRM") and reader.summary() == job.summary()
    assert reader.grm.pointings.keys() == job.grm.pointings.keys()
    assert reader.saa == job.saa
    import matplotlib.pyplot as plt
    fig, axis = reader.earthmap()
    assert len([t for t in axis.texts if t.get_text() == "SVOM"]) == 1
    assert reader.wxt.in_saa is None
    plt.close(fig)
    assert reader.area("ECLAIRs") == job.area("ECLAIRs")
    assert reader.reweight(reader.skymap) == current.probabilities
    assert reader.reweight(current.skymap_source)["GBM"] is None
    assert reader.plot() == job.plot() and reader.credible_region() == job.credible_region()
    reader.plot().write_bytes(b"damaged")
    with pytest.raises(ValueError, match="validation"):
        reader.load()


def test_ep_edge_is_optional_and_independent_of_status(inputs, tmp_path):
    import matplotlib.pyplot as plt
    from jinwu.ep import saaline
    from jinwu.gw import GWEvent, GWRunResult, saa_status

    path = tmp_path / "edge.csv"
    path.write_text("300,-20\n320,0\n340,-10\n")
    line = saaline(path).to_value(u.deg)
    np.testing.assert_allclose(line, [[-60, -20], [-40, 0], [-20, -10]])
    assert saaline(path, at="2015-09-14T09:50:45") is None
    info = dict(display_time_utc=TIME, ep=dict(flags={"ACS_SAA": 1}, mkf_sample=dict(sample_utc=TIME)))
    result = GWRunResult(GWEvent(SID, TIME), None, {}, (), {"WXT": None}, provenance=info)
    assert saa_status(result)["WXT"]["in_saa"] is None
    gw = GW(**inputs, edge=path)
    first = gw.update("WXT")
    edge = gw.saa["WXT"]["edge"]
    assert not edge["closed"] and gw.wxt.in_saa is None and gw.wxt.probability is None
    assert str(path) not in Path(first.output_paths["coverage_json"]).read_text()
    path.write_text("-40,0\n-20,-10\n")
    assert gw.update().run_id != first.run_id
    reader = GW(SID, output=inputs["output"])
    reader.load(first.run_id)
    for kwargs, expected in (({}, line), ({"edge": path}, line[1:])):
        fig, ax = reader.earthmap(**kwargs)
        try:
            artist, = ax.lines
            np.testing.assert_allclose(artist.get_xydata(), expected)
            assert not ax.patches and reader.saa["WXT"]["edge"] == edge
        finally:
            plt.close(fig)
    assert GW(**inputs).update("WXT").provenance["saa"]["WXT"]["edge"] is None
    for bad in ("0,0\n1,91", "0,0\n1,nan", "0,1\n1,2\n0,1", "10,20", "0,0,0\n1,1,1"):
        path.write_text(bad)
        with pytest.raises(ValueError):
            saaline(path)


def test_late_orbit_then_gap_and_retraction(inputs, tmp_path, monkeypatch):
    pytest.importorskip("sgp4")
    from jinwu.gw import pipeline

    tle = tmp_path / "tle.json"
    tle.write_text('{"data":[]}')
    gw = GW(**inputs, svom_afst=AFST, svom_tle=tle)
    first = gw.update(["GRM", "ECLAIRs"])
    assert first.changed and gw.coverage() is None
    assert gw.grm.pointings and gw.grm.footprint is None
    assert first.probabilities["ECLAIRs_fov"] > 0
    with pytest.raises(ValueError, match="instrument"):
        gw.coverage("WXT")
    tle.write_text(json.dumps(TLE))
    with monkeypatch.context() as m:
        m.setattr(GWPipeline, "_integrate_fields", lambda *_: pytest.fail("unchanged inputs"))
        measured = gw.update()
    assert measured.provenance["geometry_reused_from"] == first.run_id
    assert measured.changed and measured.run_id != first.run_id
    assert gw.coverage() > 0
    folder = inputs["output"] / SID
    pointer = folder / "current.json"
    stamp = pointer.stat().st_mtime_ns
    tle.write_text('{"data":[]}')
    incomplete = gw.update()
    assert incomplete.reused and not incomplete.changed and incomplete.run_id == first.run_id
    assert incomplete.current_run_id == measured.run_id and pointer.stat().st_mtime_ns == stamp
    assert gw.coverage() is None and "未替换" in gw.summary()
    # A new alert must supersede the previous one, despite less complete telemetry.
    file = inputs["notice"]
    raw = file.read_bytes()
    update = dict(json.loads(raw), time_created="2025-10-15T00:00:00Z", alert_type="UPDATE")
    file.write_text(json.dumps(update))
    latest = gw.update()
    assert latest.changed and latest.current_run_id == latest.run_id
    assert gw.coverage() is None
    # Superseded notices with missing or unreachable maps must not trigger a download.
    obsolete = json.loads(raw)
    obsolete["event"]["skymap"] = "https://example.org/no-longer-present.fits"
    file.write_text(json.dumps(obsolete))
    with monkeypatch.context() as m:
        m.setattr(pipeline, "skymap_from_notice", lambda *a, **kw: pytest.fail("obsolete sky map"))
        late = gw.update(["GBM"])
    assert late.skipped_older and not late.changed and late.current_run_id == latest.run_id
    assert gw.instruments == ("GRM", "ECLAIRs")
    assert "旧公告" in gw.summary()
    file.write_text(json.dumps(dict(update, time_created="2025-10-16T00:00:00Z",
                                    alert_type="RETRACTION", event=None)))
    monkeypatch.setattr("jinwu.gw._svom.resolve_svom", lambda *_: pytest.fail("retracted"))
    monkeypatch.setattr(pipeline, "plot_allsky", lambda *a, **k: pytest.fail("retracted"))
    withdrawn = gw.update(["GRM", "ECLAIRs"])
    assert withdrawn.changed and withdrawn.current_run_id is None and not pointer.exists()
    assert gw.plot() is None and gw.skymap is None and gw.credible_region() is None
    assert gw.grm.status == "not_run" and gw.coverage() is None
    retracted = folder / "RETRACTED.json"
    stamp = retracted.stat().st_mtime_ns
    assert not gw.update().changed and retracted.stat().st_mtime_ns == stamp
    file.write_bytes(raw)
    assert not gw.update().changed and not pointer.exists()
    reader = GW(SID, output=inputs["output"])
    assert reader.load().event.status == "retracted" and reader.plot() is None
    pinned = reader.load(measured.run_id)
    assert pinned.current_run_id is None and not pinned.changed and reader.coverage() > 0
    assert not pointer.exists() and reader.plot().is_file()
    assert reader.load().event.status == "retracted" and reader.skymap is None
    assert reader.saa == {}


def test_instrument_subset_and_no_attitude(inputs, tmp_path, monkeypatch):
    pytest.importorskip("sgp4")
    from jinwu.coordination import svom
    monkeypatch.setattr(svom.SVOMPointing, "grm_centers", lambda *a, **kw: pytest.fail("GRM disabled"))
    gw = GW(**inputs, svom_afst=AFST, svom_tle=TLE)
    r = gw.update("eclairs")
    assert gw.gbm.status == gw.grm.status == "not_requested"
    assert "GRM" not in r.probabilities and gw.coverage() > 0
    gap = gw.update(at="2025-10-14T10:00:00Z")
    assert gap.probabilities["SVOM_unblocked"] > 0
    assert gw.eclairs.status == "unknown" and not gw.eclairs.pointings
    assert gw.eclairs.saa_basis == "modeled" and gw.eclairs.in_saa is not None
    assert gw.coverage() is None and "ECLAIRs_fov" not in gap.probabilities
    assert r.run_id != gap.run_id


def test_plan_is_time_scoped_and_separate_from_observed_coverage(inputs, tmp_path):
    from astropy_healpix import HEALPix
    from jinwu.ep import read_wxt_plan

    path = tmp_path / "latest.json"
    hp = HEALPix(nside=64, order="nested")
    ra, dec = hp.healpix_to_lonlat([0, 20, 0])
    record = dict(start_date_UTC=TIME, end_date_UTC="2025-10-14T12:00:00",
                  WXT_fov=np.column_stack([ra.deg, dec.deg]).tolist())
    path.write_text(json.dumps([record]))
    field, = read_wxt_plan(path, at=TIME)
    assert not field.is_coverage and field.metadata["pixels"] == 2
    assert not read_wxt_plan(path, at=record["end_date_UTC"])
    gw = GW(**inputs, ep_plan=path)
    first = gw.update("WXT")
    plan = first.provenance["ep_plan"]
    assert plan["status"] == "planned" and plan["probability"] == pytest.approx(2 / (12 * 64**2))
    assert gw.coverage() is None and gw.wxt.in_saa is None and not gw.wxt.pointings
    assert first.probabilities["GBM_and_WXT"] is None and "WXT_plan" in first.provenance["masks"]
    assert "WXT_plan" not in first.probabilities
    original = gw.plot().parent / "inputs/wxt-plan.json"
    assert first.reused is False and sha256_file(original) == plan["sha256"]
    assert gw.update().reused
    record["WXT_fov"] = record["WXT_fov"][:1]
    path.write_text(json.dumps([record]))
    assert gw.plot(ep="auto") and gw.result.run_id != first.run_id
    assert gw.result.provenance["ep_plan"]["probability"] == pytest.approx(plan["probability"] / 2)
    assert sha256_file(original) == plan["sha256"]
    without = GW(**inputs, ep="auto").update("WXT")
    assert without.provenance["ep_plan"]["status"] == "unknown"
    assert not without.changed and without.current_run_id == gw.result.run_id
    gw.plot(ep="planned", at=record["end_date_UTC"])
    assert gw.result.provenance["ep_plan"]["status"] == "unknown"
    assert "WXT_plan" not in gw.result.provenance["masks"]
    record["WXT_fov"] = [[1., 0.]]
    path.write_text(json.dumps([record]))
    with pytest.raises(ValueError, match="centres"):
        read_wxt_plan(path)


def test_detector_display_does_not_change_a_run(inputs, tmp_path, monkeypatch):
    from jinwu.fermi.detectors import gbm_detector_names
    from jinwu.gw import plot

    assert len(gbm_detector_names(True)) == 14
    assert len(gbm_detector_names("NaI")) == 12
    assert gbm_detector_names("b1,n0,BGO,n0") == ("n0", "b0", "b1")
    assert gbm_detector_names(False) == ()
    with pytest.raises(ValueError, match="detector"):
        gbm_detector_names("nZ")
    gw = GW(**inputs)
    report = gw.update("GBM")
    sky = gw.plot()
    before = sha256_file(sky)
    monkeypatch.setattr(gw, "update", lambda *a, **kw: pytest.fail("display requested data"))
    selected = []
    monkeypatch.setattr(plot, "plot_allsky", lambda *a, **kw: selected.extend(kw["gbm_detectors"]))
    assert gw.plot(gbm_detectors=["na", "BGO"]).parent.name == report.run_id
    assert selected == ["na", "b0", "b1"]
    with pytest.raises(ValueError, match="archive"):
        gw.plot(gbm_detectors=False, output=sky)
    assert sha256_file(sky) == before and gw.result is report


def test_one_event_validation(tmp_path):
    reader = GW(SID, output=tmp_path)
    with pytest.raises(FileNotFoundError):
        reader.load()
    assert not (tmp_path / SID).exists()
    with pytest.raises(ValueError, match="run ID"):
        reader.load("../outside")
    with pytest.raises(ValueError, match="one event"):
        GW()
    with pytest.raises(ValueError, match="one event"):
        GW(SID, notice=tmp_path/"ignored-notice.json")
    with pytest.raises(ValueError, match="time"):
        GW(skymap="sky.fits")
