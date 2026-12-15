from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from jinwu.ep import daily_observation, daily_service
from jinwu.ep.epta import TApipeline
from jinwu.ep.epta.flux_density import save_flux_density
from jinwu.ep.epta.timeline import prepare_duty_observation
from jinwu.instruments import Catalog, Manifest, SpectrumBundle
from jinwu.photometry import OpticalObservation
from jinwu.utils.provenance import write_json


def test_notebook_updates_keep_history_and_do_not_refit_optical_only(tmp_path, monkeypatch):
    calls = []
    waiting = set()

    def compute(config, *, output, optical=(), duty, **kwargs):
        batches = [obsid for batch in duty["batches"] for obsid in batch["obsids"]]
        calls.append((batches, config["target"].get("redshift")))
        return SimpleNamespace(observation={
            "status": "waiting_for_input" if set(batches) & waiting else "completed",
            "target": config["target"], "report": str(output / "observation_result.json"),
            "flux_density": save_flux_density(output, config["target"], {}, optical),
        })

    monkeypatch.setattr(daily_service, "run_config", compute)
    workdir = tmp_path / "event"
    options = dict(name="EPtest", ra_deg=1.0, dec_deg=2.0, output=workdir,
                   wxt_obsids="12345678900", trigger_time_utc="2026-01-01T00:00:00")
    ta = TApipeline.for_target(**options)
    first = ta.run()
    waiting.add("12345678901")
    archive = tmp_path / "later"
    archive.mkdir()
    second = ta.update(fxt_obsids="12345678901", fxt_data_root=archive)
    assert second["status"] == "waiting_for_input"
    assert ta.latest == first
    ta = TApipeline.open(workdir)
    waiting.clear()
    assert ta.run(resume=True)["revision"] == 2

    photometry = OpticalObservation.from_magnitude(
        time="2026-01-01T00:05:00", telescope="TEST",
        instrument="C", band="r", magnitude=20 * u.mag, system="AB", source="GCN test",
    )
    third = ta.update(optical=photometry)
    assert len(calls) == 3
    assert "TEST r = 20" in third["summary_zh"]
    assert Path(third["products"]["summary_zh"]).parent.name == "0003"
    assert TApipeline.open(workdir).latest["summary_zh"] == third["summary_zh"]
    assert Table.read(third["flux_density"]["table"])["time_s"][0] == pytest.approx(300)
    assert ta.update(redshift=1.0, redshift_source="Spectrum test")["revision"] == 4
    assert calls[-1] == (["12345678901"], 1.0)
    assert ta.update(optical=photometry) == third
    assert TApipeline.for_target(**options).run() == first
    assert ta.latest["revision"] == 4
    assert len(ta.history()) == 4
    assert Path(first["flux_density"]["table"]).is_file()
    ta.update(redshift=2.0, redshift_source="Spectrum test")
    reverted = ta.update(redshift=1.0, redshift_source="Spectrum test", force_revision=True)
    assert reverted["revision"] == 6 and ta.latest["target"]["redshift"] == 1.0


def test_failed_update_can_resume_from_another_kernel(tmp_path, monkeypatch):
    fail = False

    def compute(config, *, output, **kwargs):
        if fail:
            raise RuntimeError("temporary failure")
        return SimpleNamespace(observation={"target": config["target"], "status": "completed"})

    monkeypatch.setattr(daily_service, "run_config", compute)
    ta = TApipeline.for_target(name="EPtest", ra_deg=1, dec_deg=2, output=tmp_path, wxt_obsids="12345678900")
    ta.run()
    fail = True
    with pytest.raises(RuntimeError, match="temporary failure"):
        ta.update(fxt_obsids="12345678901")
    assert ta.history()[-1]["status"] == "failed"
    assert ta.latest["status"] == "completed"
    fail = False
    assert TApipeline.open(tmp_path).run(resume=True)["revision"] == 2
    (tmp_path / "revisions" / "0002" / "observation_result.json").unlink()
    with pytest.raises(FileNotFoundError, match="Completed EPTA revision 2 is missing its report"):
        TApipeline.open(tmp_path).run(resume=True)


def test_optical_update_can_resume_when_previous_xray_products_were_pending(tmp_path, monkeypatch):
    ready = False

    def compute(config, *, output, optical=(), **kwargs):
        return SimpleNamespace(observation={
            "target": config["target"],
            "status": "completed" if ready else "waiting_for_input",
            "flux_density": save_flux_density(output, config["target"], {}, optical),
        })

    monkeypatch.setattr(daily_service, "run_config", compute)
    ta = TApipeline.for_target(name="EPtest", ra_deg=1, dec_deg=2, output=tmp_path,
                               wxt_obsids="12345678900", trigger_time_utc="2026-01-01T00:00:00")
    assert ta.run()["status"] == "waiting_for_input"
    optical = OpticalObservation.from_fnu(time="2026-01-01T00:05:00", band="r", fnu=1 * u.uJy,
                                          telescope="TEST", instrument="C", source="GCN test")
    assert ta.update(optical=optical)["status"] == "waiting_for_input"
    ready = True
    resumed = TApipeline.open(tmp_path).run(resume=True)
    assert resumed["revision"] == 2 and resumed["status"] == "completed"
    assert resumed["flux_density"]["available_rows"] == 1


def test_fxt_revision_recovers_missing_legacy_path_and_preserves_acquisition_identity(tmp_path, monkeypatch):
    calls = []
    obsid, legacy_obsid = "12345678901", "12345678902"
    invalid_root = tmp_path / "typo"
    archive = tmp_path / "archive"
    archive.mkdir()
    legacy_batch = {"obsids": [legacy_obsid], "root": None, "job_id": None}
    invalid_batch = {"obsids": [obsid], "root": str(invalid_root), "job_id": None}

    def acquire(config, target, base, output, **kwargs):
        observation = config["observation"]
        if "fxt_obsids" not in observation:
            return dict(config=config, target=target, pending=[], larry=None)
        calls.append((observation["fxt_obsids"], target["ra_deg"], target["dec_deg"], output))
        if observation["fxt_obsids"] == [obsid]:
            assert observation["fxt_data_root"] == str(archive)
            config = {**config, "fxt": {"root": archive}}
        return dict(config=config, target=target, pending=[], larry=None)

    def scan(root, instrument):
        spectrum = SpectrumBundle(None, None, None, None, "FXTA", obsid)
        return Catalog(root, [Manifest(root, "EP", "FXT", "test", bundles=[spectrum])])

    def compute(config, *, output, duty, **kwargs):
        if output != duty["root"]:
            prepared = prepare_duty_observation(config, config["target"], tmp_path, output, duty)
            assert not prepared["pending"]
            assert [item.obsid for item in prepared["fxt_catalog"].bundles] == [obsid]
        return SimpleNamespace(observation={"target": config["target"], "status": "completed"})

    monkeypatch.setattr(daily_observation, "_fxt_products", lambda *args: {})
    monkeypatch.setattr(daily_observation, "_scan", scan)
    monkeypatch.setattr(daily_observation, "prepare_observation", acquire)
    monkeypatch.setattr(daily_service, "run_config", compute)
    root = tmp_path / "duty"
    ta = TApipeline.for_target(name="EPtest", ra_deg=1, dec_deg=2, output=root, wxt_obsids="12345678900")
    ta.run()
    with pytest.raises(FileNotFoundError, match="Expected an FXT data directory"):
        ta.update(fxt_obsids=obsid, fxt_data_root=invalid_root)
    assert len(ta.history()) == 1
    state_path = root / ".epta" / "timeline.json"
    state = json.loads(state_path.read_text())
    first = state["revisions"][0]
    state["revisions"].append({**first, "revision": 2, "directory": "revisions/0002", "status": "failed",
                               "batches": [legacy_batch, invalid_batch]})
    write_json(state_path, state)

    ta.update(fxt_obsids=obsid, fxt_data_root=archive, extraction_position=SkyCoord(3, 4, unit="deg"))
    legacy_key = hashlib.sha256(json.dumps(legacy_batch, sort_keys=True).encode()).hexdigest()[:20]
    assert calls[0] == ([legacy_obsid], 1, 2, root / ".epta" / "acquisitions" / legacy_key)
    assert calls[1][:3] == ([obsid], 3, 4)
    first_calls = list(calls)
    calls.clear()
    ta.update(redshift=1, redshift_source="Spectrum test")
    assert calls == first_calls


def test_optical_without_counterpart_stays_unassigned(tmp_path, monkeypatch):
    def compute(config, *, output, optical=(), **kwargs):
        return SimpleNamespace(observation={
            "target": config["target"], "status": "completed",
            "flux_density": save_flux_density(output, config["target"], {}, optical),
        })

    monkeypatch.setattr(daily_service, "run_config", compute)
    ta = TApipeline.for_target(name="EPtest", ra_deg=1, dec_deg=2, output=tmp_path,
                               wxt_obsids="12345678900", trigger_time_utc="2026-01-01T00:00:00")
    ta.run()
    photometry = [OpticalObservation.from_fnu(time="2026-01-01T00:05:00", band="r", fnu=1 * u.uJy,
                                              telescope="TEST", instrument="C", source="GCN test",
                                              counterpart_id=label)
                  for label in (None, "A", "B")]
    result = ta.update(optical=photometry, counterpart=SkyCoord(1, 2, unit="deg"),
                       counterpart_id="A", counterpart_source="GCN test")
    table = Table.read(result["flux_density"]["table"])
    assert len(table) == 2
    assert list(table["counterpart_id"].compressed()) == ["A"]
