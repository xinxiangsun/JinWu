"""Version-retention and retraction semantics of the GW report workspace.

规范：警报更新保留版本；撤回警报生成撤回状态，不继续把旧图作为当前结果。
Two notice versions of the same event run into one workspace: every run appends
a history entry and ``current.json`` follows the latest active alert; a
retraction removes the pointer and writes ``RETRACTED.json`` while keeping all
history entries.

Run in the ``hea`` environment::

    conda run -n hea python -m pytest test/test_gw_pipeline_archive.py -q -p no:cacheprovider
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from jinwu.gw.pipeline import GWPipelineInput, run_gw_pipeline


def _notice(tmp_path: Path, name: str, *, time_created: str, alert_type: str = "INITIAL") -> Path:
    npix = 12
    probability = np.full(npix, 1.0 / npix)
    columns = fits.ColDefs([fits.Column(name="PROB", format="D", array=probability)])
    table = fits.BinTableHDU.from_columns(columns)
    table.header["NSIDE"] = 1
    table.header["ORDERING"] = "RING"
    fits_path = tmp_path / f"{name}.fits"
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(fits_path, overwrite=True)
    notice = {
        "superevent_id": "S240101abc",
        "alert_type": alert_type,
        "time_created": time_created,
        "event": None if alert_type == "RETRACTION" else {
            "time": "2024-01-01T00:00:00Z",
            "skymap": base64.b64encode(fits_path.read_bytes()).decode(),
        },
    }
    notice_path = tmp_path / f"{name}.json"
    notice_path.write_text(json.dumps(notice), encoding="utf-8")
    return notice_path


def _run(output: Path, notice: Path) -> object:
    return run_gw_pipeline(
        GWPipelineInput(
            target_id="S240101abc",
            root=output,
            output_root=output,
            notice=notice,
            gbm_mode="none",
        )
    )


def test_alert_versions_are_retained_and_current_follows_latest(tmp_path: Path):
    output = tmp_path / "workspace"
    notice_v1 = _notice(tmp_path, "v1", time_created="2024-01-01T01:00:00Z")
    notice_v2 = _notice(tmp_path, "v2", time_created="2024-01-01T02:00:00Z")

    _run(output, notice_v1)
    event_root = output / "S240101abc"
    pointer = json.loads((event_root / "current.json").read_text(encoding="utf-8"))
    assert pointer["notice_version"] == "2024-01-01T01:00:00Z"

    _run(output, notice_v2)
    history = json.loads((event_root / "runs_history.json").read_text(encoding="utf-8"))
    assert [entry["notice_version"] for entry in history] == [
        "2024-01-01T01:00:00Z",
        "2024-01-01T02:00:00Z",
    ]
    pointer = json.loads((event_root / "current.json").read_text(encoding="utf-8"))
    assert pointer["notice_version"] == "2024-01-01T02:00:00Z"
    runs = sorted((event_root / "runs").iterdir())
    assert len(runs) == 2
    assert all((run / "coverage.json").is_file() for run in runs)


def test_revised_footprint_at_same_path_keeps_both_reports(tmp_path):
    import astropy.units as u
    from mocpy import MOC

    notice = _notice(tmp_path, "v1", time_created="2024-01-01T01:00:00Z")
    layers = tmp_path / "layers.json"
    layers.write_text(json.dumps([dict(name="field", moc="field.fits", source="observation", time="2024-01-01T00:00:00Z")]))
    job = GWPipelineInput(
        target_id="S240101abc", root=tmp_path, output_root=tmp_path / "workspace",
        notice=notice, layers=layers, gbm_mode="none", formats=("png",),
    )
    reports = []
    for radius in (10, 30):
        moc = MOC.from_cone(lon=30*u.deg, lat=10*u.deg, radius=radius*u.deg, max_depth=6)
        moc.save(tmp_path / "field.fits", format="fits", overwrite=True)
        report = run_gw_pipeline(job)
        reports.append(Path(report.output_paths["coverage_json"]))
    first, second = (json.loads(path.read_text()) for path in reports)
    assert first["provenance"]["layers_fingerprint"] != second["provenance"]["layers_fingerprint"]
    assert first["probabilities"]["field"] < second["probabilities"]["field"]


def test_retraction_removes_current_pointer_but_keeps_history(tmp_path: Path):
    output = tmp_path / "workspace"
    notice_active = _notice(tmp_path, "active", time_created="2024-01-01T01:00:00Z")
    notice_retracted = _notice(
        tmp_path,
        "retracted",
        time_created="2024-01-01T03:00:00Z",
        alert_type="RETRACTION",
    )

    _run(output, notice_active)
    event_root = output / "S240101abc"
    assert (event_root / "current.json").is_file()

    result = _run(output, notice_retracted)
    assert result.event.status == "retracted"
    assert not (event_root / "current.json").exists()
    retraction = json.loads((event_root / "RETRACTED.json").read_text(encoding="utf-8"))
    assert retraction["alert_type"] == "RETRACTION"
    history = json.loads((event_root / "runs_history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[-1]["status"] == "retracted"

    # A shift worker can replay the first GCN after a later withdrawal.
    _run(output, notice_active)
    assert not (event_root / "current.json").exists()
    assert json.loads((event_root / "RETRACTED.json").read_text()) == retraction


def test_resume_rechecks_inputs_and_never_rewrites_completed_reports(tmp_path, monkeypatch):
    from jinwu.gw import GWPipeline, pipeline
    from jinwu.utils.provenance import sha256_file

    v1 = _notice(tmp_path, "first", time_created="2024-01-01T00:01:00")
    v2 = _notice(tmp_path, "second", time_created="2024-01-01T00:02:00")
    publications = iter([v1, v1, v2, v2, v2])
    calls = []

    def resolve(sid, workspace, **kwargs):
        path = next(publications)
        event, payload = pipeline.read_notice(path)
        sky, source = pipeline.skymap_from_notice(event, payload, workspace)
        calls.append(path)
        return event, sky, dict(source, notice_path=str(path), notice_sha256=sha256_file(path))

    monkeypatch.setattr(pipeline, "fetch_superevent", resolve)
    monkeypatch.setattr(GWPipeline, "_stage_plot", lambda self: pipeline.StageResult())
    job = GWPipelineInput("S240101abc", tmp_path, tmp_path / "out", event="S240101abc", gbm_mode="none")
    pipe = GWPipeline(job)

    def run():
        return Path(pipe.run(resume=True).output_paths["coverage_json"])

    first = run()
    snapshot = (first.stat().st_mtime_ns, sha256_file(first))
    assert first == run()
    second = run()
    assert second != first
    original = GWPipeline.stage_code_dependencies
    extra = tmp_path / "implementation.py"
    extra.write_text("# changed geometry")

    def deps(self, stage):
        return original(self, stage) + ((extra,) if stage.name == "gbm_coverage" else ())

    monkeypatch.setattr(GWPipeline, "stage_code_dependencies", deps)
    third = run()
    assert third not in {first, second}
    third.write_text("damaged")
    repaired = run()
    assert repaired != third and third.read_text() == "damaged"
    assert (first.stat().st_mtime_ns, sha256_file(first)) == snapshot
    assert calls == [v1, v1, v2, v2, v2]


def test_local_notice_never_replaced_by_different_online_revision(tmp_path, monkeypatch):
    import pytest
    from jinwu.gw import pipeline

    path = tmp_path / "notice.json"
    path.write_text(json.dumps(dict(superevent_id="S240101abc", alert_type="INITIAL",
                                    time_created="2024-01-01T01:00:00", event=dict(time="2024-01-01T00:00:00"))))
    monkeypatch.setattr(pipeline, "fetch_superevent", lambda *a, **k: pytest.fail("unrequested revision"))
    with pytest.raises(FileNotFoundError, match="--skymap"):
        _run(tmp_path / "out", path)


def test_partial_resume_between_gbm_and_crossmatch(tmp_path, monkeypatch):
    from jinwu.gw import GWPipeline

    notice = _notice(tmp_path, "first", time_created="2024-01-01T01:00:00")
    layers = tmp_path / "fields.json"
    layers.write_text(json.dumps([dict(instrument="WXT", radius_deg=15, ra_deg=42, dec_deg=-40,
                                       source="simulation", time="2024-01-01T00:00:00")]))
    inputs = GWPipelineInput("S240101abc", tmp_path, tmp_path / "out", notice=notice, gbm_mode="none",
                             layers=layers, formats=("png",))
    partial = GWPipeline(inputs).run(until="gbm_coverage", resume=True)
    monkeypatch.setattr(GWPipeline, "_stage_gbm_coverage", lambda self: (_ for _ in ()).throw(AssertionError()))
    resumed = GWPipeline(inputs).run(until="crossmatch", resume=True)
    assert resumed.coverages[0].to_dict() == partial.coverages[0].to_dict()
    assert resumed.probabilities["EP"] > 0

    complete = GWPipeline(inputs).run(resume=True)
    from astropy.table import Table

    table = Table.read(complete.output_paths["coverage_ecsv"])
    assert table[table["instrument"] == "EP"]["convergence"][0] == "converged"
    assert complete.probabilities == resumed.probabilities
