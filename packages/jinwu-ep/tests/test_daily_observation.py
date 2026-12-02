"""Regression checks for resumable observation job orchestration."""

from collections import Counter
from pathlib import Path
import json
from types import SimpleNamespace

import pytest
from eptools import WXTSource

from jinwu.ep import daily_remote


@pytest.fixture
def wxt_job(monkeypatch):
    job_id = "c37b3eb8-a67c-49fc-8b47-0d5a04465947"
    submitted = None
    phase = SimpleNamespace(state="running", disconnect=False)
    calls = Counter()

    class Job:
        def status(self):
            return {"job_id": self.job_id, "state": phase.state}

        def download(self, destination):
            calls["download"] += 1
            provenance = Path(destination) / "artifacts" / "provenance"
            provenance.mkdir(parents=True, exist_ok=True)
            (provenance / "request.json").write_text(
                json.dumps({"pipeline": "wxt", "job_id": self.job_id, "source": submitted}),
                encoding="utf-8",
            )

    job = Job()
    job.job_id = job_id

    class Client:
        @staticmethod
        def submit(request, **options):
            nonlocal submitted
            assert isinstance(request, WXTSource)
            submitted = request.to_dict()
            assert submitted["observations"][0]["obs_id"] == "01709322835"
            assert submitted["observations"][0]["cmos_id"] == "1"
            calls["submit"] += 1
            if phase.disconnect:
                raise OSError("Disconnected after launch")
            return job

        @staticmethod
        def attach(identifier, pipeline):
            assert (identifier, pipeline) == (job_id, "wxt")
            calls["attach"] += 1
            return job

    monkeypatch.setattr(daily_remote, "_client", lambda *args, **kwargs: Client())
    return phase, calls, job_id


def _connect(output, *, submit=False, job_id=None):
    return daily_remote.observation_job(
        {"observation": {}},
        {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0, "trigger_time_utc": "2026-11-22T08:59:00"},
        output, "wxt", ("01709322835",), {"01709322835": "CMOS1"},
        job_id=job_id, submit_missing=submit, wait=False, ssh_password=False,
    )


def test_review_and_completion_reattach_to_one_job(tmp_path, wxt_job):
    phase, calls, job_id = wxt_job
    assert _connect(tmp_path, submit=True)[1]["state"] == "running"
    phase.state = "needs_review"
    assert _connect(tmp_path)[1]["job_id"] == job_id
    phase.state = "completed"
    downloaded, status, declared = _connect(tmp_path, submit=True)
    assert status is None
    assert declared == ("01709322835",)
    assert downloaded.is_dir()

    # Completed products are reused offline even if submission is still opted in.
    assert _connect(tmp_path, submit=True)[0] == downloaded
    assert calls == {"submit": 1, "attach": 2, "download": 2}


def test_disconnected_launch_requires_explicit_job_id(tmp_path, wxt_job):
    phase, calls, job_id = wxt_job
    phase.disconnect = True
    with pytest.raises(OSError, match="Disconnected"):
        _connect(tmp_path, submit=True)
    with pytest.raises(RuntimeError, match="did not record a job ID"):
        _connect(tmp_path, submit=True)
    phase.state = "completed"
    assert _connect(tmp_path, job_id=job_id)[0].is_dir()
    assert calls["submit"] == 1


def test_observe_and_cli_share_analysis_request(tmp_path, capsys):
    from jinwu.ep import observe
    from jinwu.ep.daily import main

    archive = tmp_path / "empty-archive"
    archive.mkdir()
    api = observe(
        "01709322835", instrument="wxt", ra_deg=1, dec_deg=2, cmos=1,
        data_root=archive, output=tmp_path / "api", spectral_models="powerlaw_fixed_gal", cloud=False,
        lightcurve_model="broken_powerlaw", observable="flux",
    )
    assert api["status"] == "waiting_for_input"
    assert api["pending"][0]["state"] == "missing_local_products"
    assert not capsys.readouterr().out
    assert json.loads((tmp_path / "api" / "observation_result.json").read_text()) == api

    code = main([
        "observe", "--instrument", "wxt", "--obsid", "01709322835", "--ra", "1", "--dec", "2",
        "--cmos", "1", "--data-root", str(archive), "--output", str(tmp_path / "cli"),
        "--spectral-model", "powerlaw_fixed_gal", "--lightcurve-model", "broken_powerlaw",
        "--observable", "flux", "--no-cloud",
    ])
    assert code == 1
    cli_path = tmp_path / "cli" / "observation_result.json"
    cli = json.loads(cli_path.read_text())
    assert str(cli_path) in capsys.readouterr().out
    assert {key: value for key, value in cli.items() if key != "report"} == {
        key: value for key, value in api.items() if key != "report"
    }


def test_tapipeline_submits_and_attaches_to_the_same_job(tmp_path, wxt_job):
    from jinwu.ep import TApipeline, TAPipeline

    phase, calls, job_id = wxt_job
    config = {
        "target": {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0,
                   "trigger_time_utc": "2026-11-22T08:59:00"},
        "observation": {
            "wxt_obsids": ["01709322835"],
            "wxt_cmos": {"01709322835": 1},
            "cloud": True,
        },
    }
    assert TAPipeline is TApipeline
    pipeline = TApipeline(config, output=tmp_path)
    local_only = pipeline.run(cloud=False, wait=False)
    assert local_only["pending"][0]["state"] == "missing_local_products"
    assert not calls
    first = pipeline.run(resume=True, wait=False)
    assert first["pending"][0]["job_id"] == job_id
    assert "cloud" not in first["request"]["observation"]
    phase.state = "needs_review"
    local_only = pipeline.run(cloud=False, resume=True, wait=False)
    assert local_only["pending"][0]["state"] == "missing_local_products"
    assert local_only["pending"][0]["job_id"] == job_id
    assert calls == {"submit": 1}
    review = pipeline.run(cloud=True, resume=True, wait=False)
    assert review["status"] == "waiting_for_input"
    assert review["pending"][0]["state"] == "needs_review"
    assert review["pending"][0]["job_id"] == job_id
    assert calls == {"submit": 1, "attach": 1, "download": 1}



@pytest.mark.parametrize("pipeline", ["wxt", "fxt"])
def test_remote_dry_run_builds_upstream_request(tmp_path, monkeypatch, capsys, pipeline):
    from jinwu.ep.daily import main

    config = tmp_path / "remote.toml"
    config.write_text("""
[target]
name = "Target"
ra_deg = 1.0
dec_deg = 2.0
trigger_time_utc = "2026-11-22T08:59:00"

[remote.wxt]
obs_id = "01709322835"
cmos_id = "1"

[remote.wxt.options]
review_regions = true

[remote.fxt.options]
review_pileup = "always"
""")

    def unexpected_connection(*args, **kwargs):
        pytest.fail("dry-run must not create a remote client")

    monkeypatch.setattr(daily_remote, "_client", unexpected_connection)
    assert main(["submit", str(config), "--pipeline", pipeline, "--dry-run"]) == 0
    request = json.loads(capsys.readouterr().out)
    assert request["pipeline"] == pipeline
    assert request["source"]["name"] == "Target"
    assert request["source"]["ra"] == 1.0
    assert request["source"]["dec"] == 2.0
    assert request["source"]["t0"] == "2026-11-22T08:59:00"
    if pipeline == "wxt":
        assert request["source"]["observations"][0]["obs_id"] == "01709322835"
        assert request["submit_kwargs"] == {"review_regions": True}
    else:
        assert request["submit_kwargs"] == {"review_pileup": "always"}



def test_cli_cloud_overrides_config_and_preserves_recorded_job(tmp_path, wxt_job):
    from jinwu.ep.daily import main

    phase, calls, job_id = wxt_job
    config = tmp_path / "observation.toml"
    config.write_text("""
[target]
name = "Target"
ra_deg = 1.0
dec_deg = 2.0
trigger_time_utc = "2026-11-22T08:59:00"
output = "results"

[observation]
wxt_obsids = ["01709322835"]
wxt_cmos = {"01709322835" = 1}
cloud = false
""")
    args = ["run", str(config), "--no-wait"]
    assert main([*args, "--cloud"]) == 1
    assert calls == {"submit": 1}
    phase.state = "needs_review"
    assert main([*args, "--resume", "--no-cloud"]) == 1
    assert calls == {"submit": 1}
    assert main([*args, "--resume", "--submit-missing"]) == 1
    report = json.loads((tmp_path / "results" / "observation_result.json").read_text())
    assert report["pending"][0]["state"] == "needs_review"
    assert report["pending"][0]["job_id"] == job_id
    assert calls == {"submit": 1, "attach": 1, "download": 1}
