"""Regression checks for resumable observation job orchestration."""

from collections import Counter
import json
from types import SimpleNamespace

import pytest

from jinwu.ep import daily_remote


@pytest.fixture
def wxt_job(monkeypatch):
    job_id = "c37b3eb8-a67c-49fc-8b47-0d5a04465947"
    source = {"name": "Target", "ra": 1.0, "dec": 2.0,
              "observations": [{"obs_id": "01709322835", "cmos_id": "1"}]}
    phase = SimpleNamespace(state="running", disconnect=False)
    calls = Counter()

    class Job:
        def status(self):
            return {"job_id": self.job_id, "state": phase.state}

        def download(self, destination):
            from pathlib import Path

            calls["download"] += 1
            provenance = Path(destination) / "artifacts" / "provenance"
            provenance.mkdir(parents=True, exist_ok=True)
            (provenance / "request.json").write_text(
                json.dumps({"pipeline": "wxt", "job_id": self.job_id, "source": source}),
                encoding="utf-8",
            )

    job = Job()
    job.job_id = job_id

    class Client:
        @staticmethod
        def submit(request, **options):
            calls["submit"] += 1
            if phase.disconnect:
                raise OSError("Disconnected after launch")
            return job

        @staticmethod
        def attach(identifier, pipeline):
            assert (identifier, pipeline) == (job_id, "wxt")
            calls["attach"] += 1
            return job

    monkeypatch.setattr(daily_remote, "_eptools", lambda: (Client, None))
    monkeypatch.setattr(daily_remote, "_client", lambda *args, **kwargs: Client())
    monkeypatch.setattr(daily_remote, "_remote_request", lambda *args: (
        SimpleNamespace(to_dict=lambda: source), {},
    ))
    return phase, calls, job_id


def _connect(output, *, submit=False, job_id=None):
    return daily_remote._observation_job(
        {"observation": {}}, {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0},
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
        data_root=archive, output=tmp_path / "api", spectral_models="powerlaw_fixed_gal",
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
        "--observable", "flux",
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
        "target": {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0},
        "observation": {
            "wxt_obsids": ["01709322835"],
            "wxt_cmos": {"01709322835": 1},
        },
    }
    assert TAPipeline is TApipeline
    pipeline = TApipeline(config, output=tmp_path)
    local_only = pipeline.run(wait=False)
    assert local_only["pending"][0]["state"] == "missing_local_products"
    assert not calls
    first = pipeline.run(resume=True, submit_missing=True, wait=False)
    assert first["pending"][0]["job_id"] == job_id
    phase.state = "needs_review"
    review = pipeline.run(resume=True, submit_missing=True, wait=False)
    assert review["status"] == "waiting_for_input"
    assert review["pending"][0]["state"] == "needs_review"
    assert review["pending"][0]["job_id"] == job_id
    assert calls == {"submit": 1, "attach": 1, "download": 1}
