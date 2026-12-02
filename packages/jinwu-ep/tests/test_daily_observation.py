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
