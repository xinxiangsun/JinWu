"""Regression checks for resumable observation job orchestration."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from eptools import EPPipelineClient, WXTSource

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
            assert submitted["observations"][0]["obs_id"] == "00000000001"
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


def _connect(output, *, submit=False, job_id=None, **options):
    return daily_remote.observation_job(
        {"observation": {}},
        {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0, "trigger_time_utc": "2025-01-01T00:00:00"},
        output, "wxt", ("00000000001",), {"00000000001": "CMOS1"},
        job_id=job_id, submit_missing=submit, wait=False, ssh_password=False,
        **options,
    )


def test_review_and_completion_reattach_to_one_job(tmp_path, wxt_job):
    phase, calls, job_id = wxt_job
    assert _connect(tmp_path, submit=True)[1]["state"] == "running"
    phase.state = "needs_review"
    assert _connect(tmp_path)[1]["job_id"] == job_id
    phase.state = "completed"
    downloaded, status, declared = _connect(tmp_path, submit=True)
    assert status is None
    assert declared == ("00000000001",)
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


def test_remote_config_uses_upstream_defaults_without_connecting(monkeypatch):
    from jinwu.ep import RemoteConfig

    for key in ("EPTAT_WXT_HOST", "EPTAT_FXT_HOST"):
        monkeypatch.delenv(key, raising=False)
    assert RemoteConfig.load().hosts == EPPipelineClient().hosts


def test_remote_profile_reconnects_and_downloads_with_eptools(tmp_path, monkeypatch):
    from jinwu.ep import HostProfile, RemoteConfig, observe
    from jinwu.ep.daily import main

    job_id = "c37b3eb8-a67c-49fc-8b47-0d5a04465947"
    key = tmp_path / "keys" / "wxt"
    settings = {
        "hosts": {"wxt": {"alias": "test-wxt", "hostname": "wxt.example.org", "port": 2222,
                          "username": "test-user", "key_filename": "keys/wxt",
                          "password": "test-fixture-password"}},
        "remote_job_roots": {"wxt": "/srv/test-jobs/wxt"},
    }
    config_path = tmp_path / "connection.json"
    config_path.write_text(json.dumps(settings))
    monkeypatch.setenv("EPTAT_WXT_HOST", "unused-wxt")
    monkeypatch.setenv("EPTAT_FXT_HOST", "fallback-fxt")
    profile_config = RemoteConfig.from_hosts(
        wxt=HostProfile(alias="test-wxt", hostname="wxt.example.org", port=2222,
                        username="test-user", key_filename=str(key), password="test-fixture-password"),
        wxt_job_root="/srv/test-jobs/wxt",
    )
    assert profile_config == RemoteConfig.load(config_path)

    source = EPPipelineClient.parameters(
        "wxt", name="Target", ra=1.0, dec=2.0, t0="2025-01-01T00:00:00",
        obs_id="00000000001", cmos_id="1",
    )
    request = json.dumps({"job_id": job_id, "pipeline": "wxt", "source": source.to_dict()}).encode()
    relative = "artifacts/provenance/request.json"
    manifest = {"files": [{"path": relative, "sha256": sha256(request).hexdigest()}]}
    remote_dir = f"/srv/test-jobs/wxt/test-user/{job_id}"
    calls = Counter()
    phase = "running"

    class Transport:
        @staticmethod
        def username():
            return "test-user"

        @staticmethod
        def exists(path):
            return path in {f"{remote_dir}/{name}" for name in ("request.json", "status.json", "manifest.json")}

        @staticmethod
        def get_json(path):
            if path == f"{remote_dir}/manifest.json":
                return manifest
            assert path == f"{remote_dir}/status.json"
            return {"job_id": job_id, "state": phase}

        @staticmethod
        def get_file(path, destination):
            assert path == f"{remote_dir}/{relative}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(request)
            calls["download"] += 1

    @contextmanager
    def transport(client, alias):
        assert alias == "test-wxt"
        profile = client.hosts["wxt"]
        assert (profile.hostname, profile.port, profile.username) == ("wxt.example.org", 2222, "test-user")
        assert Path(profile.key_filename) == key
        assert profile.password == "test-fixture-password"
        assert client.hosts["fxt"].alias == "fallback-fxt"
        calls["transport"] += 1
        yield Transport()

    monkeypatch.setattr(EPPipelineClient, "_transport", transport)
    output = tmp_path / "observation"
    running = observe(
        "00000000001", instrument="wxt", ra_deg=1, dec_deg=2, cmos=1, name="Target",
        trigger_time_utc="2025-01-01T00:00:00", output=output, job_id=job_id,
        cloud=True, wait=False, remote_config=profile_config,
    )
    assert running["pending"][0]["state"] == "running"
    output /= ".observation"
    assert calls == {"transport": 2}
    state = (output / "wxt.json").read_text()
    assert "key_filename" not in state
    assert "test-fixture-password" not in state

    changed = {**settings, "remote_job_roots": {"wxt": "/srv/other-jobs/wxt"}}
    with pytest.raises(ValueError, match="remote connection differs"):
        _connect(output, remote_config=changed)
    assert _connect(output, local_only=True, remote_config=changed)[1]["job_id"] == job_id
    assert calls == {"transport": 2}

    phase = "completed"
    destination, status, declared = _connect(output, remote_config=config_path)
    assert (status, declared) == (None, ("00000000001",))
    assert (destination / relative).read_bytes() == request
    assert main(["download", "wxt", job_id, "--remote-config", str(config_path), "--output", str(destination)]) == 0
    assert calls == {"transport": 7, "download": 1}
    assert _connect(output, local_only=True, remote_config=changed)[0] == destination
    assert calls == {"transport": 7, "download": 1}

    (destination / relative).unlink()
    cached, status, _ = _connect(output, local_only=True, remote_config=changed)
    assert cached is None
    assert status["state"] == "missing_local_products" and status["job_id"] == job_id
    assert calls == {"transport": 7, "download": 1}
    assert _connect(output, remote_config=config_path)[0] == destination
    assert (destination / relative).read_bytes() == request
    assert calls == {"transport": 10, "download": 2}


def test_observe_and_cli_share_analysis_request(tmp_path, capsys):
    from jinwu.ep import observe
    from jinwu.ep.daily import main

    archive = tmp_path / "empty-archive"
    archive.mkdir()
    remote_config = tmp_path / "unused-connection.json"
    api = observe(
        "00000000001", instrument="wxt", ra_deg=1, dec_deg=2, cmos=1,
        data_root=archive, output=tmp_path / "api", spectral_models="powerlaw_fixed_gal", cloud=False,
        lightcurve_model="broken_powerlaw", observable="flux", remote_config=remote_config,
    )
    assert api["status"] == "waiting_for_input"
    assert api["pending"][0]["state"] == "missing_local_products"
    assert not capsys.readouterr().out
    assert json.loads((tmp_path / "api" / "observation_result.json").read_text()) == api

    code = main([
        "observe", "--instrument", "wxt", "--obsid", "00000000001", "--ra", "1", "--dec", "2",
        "--cmos", "1", "--data-root", str(archive), "--output", str(tmp_path / "cli"),
        "--spectral-model", "powerlaw_fixed_gal", "--lightcurve-model", "broken_powerlaw",
        "--observable", "flux", "--no-cloud", "--remote-config", str(remote_config),
    ])
    assert code == 1
    cli_path = tmp_path / "cli" / "observation_result.json"
    cli = json.loads(cli_path.read_text())
    assert str(cli_path) in capsys.readouterr().out
    assert {key: value for key, value in cli.items() if key != "report"} == {
        key: value for key, value in api.items() if key != "report"
    }


def test_tapipeline_accepts_named_target_settings(tmp_path):
    from jinwu.ep import TApipeline

    root = tmp_path / "empty-archive"
    root.mkdir()
    obsid = "00000000001"
    pipeline = TApipeline.for_target(
        name="EPexample", ra_deg=1.0, dec_deg=2.0, output=tmp_path / "analysis",
        wxt_obsids=obsid, fxt_obsids=(obsid,), wxt_cmos=1, data_root=root,
        lightcurve_model="powerlaw", joint_flux_fit=True, group_min=2,
        wxt_spectrum={"group_min_counts": 1, "channel_rule": "contained"},
        fxt_spectrum={"group_channel_range": "fit", "channel_rule": "overlap"},
    )
    result = pipeline.run(cloud=False)
    assert result["status"] == "waiting_for_input"
    assert result["request"]["observation"]["wxt_cmos"] == {obsid: "1"}
    observation = result["request"]["observation"]
    assert observation["wxt_spectrum"]["channel_rule"] == "contained"
    assert observation["fxt_spectrum"]["channel_rule"] == "overlap"
    assert result["request"]["lightcurve"]["observable"] == "flux"
    assert {item["pipeline"] for item in result["pending"]} == {"wxt", "fxt"}


def test_observation_spectra_apply_instrument_overrides_and_preserve_presets():
    from jinwu.ep.daily_common import observation_spectrum
    from jinwu.instruments.config import FXT, WXT

    request = {"group_min": 5, "wxt_spectrum": {"group_min_counts": 2},
               "fxt_spectrum": {"channel_rule": "overlap", "group_channel_range": [39, 924]}}
    wxt, fxt = WXT(), FXT()
    w = observation_spectrum(request, wxt)
    f = observation_spectrum(request, fxt)
    assert (w.group_min_counts, w.channel_rule, w.group_channel_range) == (2, "contained", "fit")
    assert (f.group_min_counts, f.channel_rule, f.group_channel_range) == (5, "overlap", (39, 924))
    assert wxt.spectrum == WXT.default_spectrum and fxt.spectrum == FXT.default_spectrum
    with pytest.raises(ValueError, match="Unknown observation.wxt_spectrum"):
        observation_spectrum({"wxt_spectrum": {"channel_rules": "typo"}}, wxt)


def test_named_analysis_resumes_through_event_file_with_configured_output(tmp_path):
    from jinwu.utils.provenance import jsonable
    from jinwu.ep import TApipeline
    from jinwu.ep.daily import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "output"
    obsid = "00000000001"
    pipeline = TApipeline.for_target(
        name="EPexample", ra_deg=1, dec_deg=2, output=output, data_root=inputs,
        wxt_obsids=obsid, lightcurve_model="powerlaw",
    )
    first = pipeline.run(cloud=False)
    event = tmp_path / "event.json"
    config = jsonable(pipeline.input)
    config["target"]["output"] = "output"
    config["observation"]["data_root"] = "inputs"
    event.write_text(json.dumps(config))
    assert main(["run", str(event), "--no-cloud", "--resume"]) == 1  # waiting for products
    assert json.loads((output / "observation_result.json").read_text()) == first
    config["target"]["ra_deg"] = 3
    event.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        main(["run", str(event), "--no-cloud", "--resume"])
    assert json.loads((output / "observation_result.json").read_text()) == first


def test_product_stage_preserves_failed_attempt_and_checks_cache(tmp_path, monkeypatch):
    from jinwu.ep import daily_state

    source = tmp_path / "input.pha"
    source.write_bytes(b"initial")
    destination = tmp_path / "wxt_events"
    attempts = []
    monkeypatch.setattr(daily_state, "collect_runtime_environment", dict)

    def run(directory):
        attempts.append(directory)
        directory.mkdir()
        report = directory / "event_result.json"
        status = "partial" if len(attempts) <= 2 else "requires_review"
        report.write_text(json.dumps({"status": status}))
        if len(attempts) == 1:
            raise RuntimeError("interrupted after report write")
        (directory / "source.pha").write_bytes(source.read_bytes())

    def execute():
        return daily_state.run_product_stage(
            destination, inputs=[source], code=[], settings={}, report_name="event_result.json", operation=run,
        )

    with daily_state.observation_lock(tmp_path):
        with pytest.raises(RuntimeError, match="interrupted"):
            execute()
        partial = execute()
        assert partial.parent == tmp_path / "wxt_events-2"
        completed = execute()
        assert completed.parent == tmp_path / "wxt_events-3"
        assert (destination / "event_result.json").exists()
        assert execute() == completed
        (completed.parent / "source.pha").unlink()
        repaired = execute()
        assert repaired.parent == tmp_path / "wxt_events-4"
        source.write_bytes(b"changed")
        assert execute().parent == tmp_path / "wxt_events-5"


def test_public_wxt_pipeline_factory_constructs_pointing_pipeline(tmp_path):
    from jinwu.instruments.config import WXT
    from jinwu.workflows.pipeline import pipeline
    from jinwu.ep.wxt import WXTPointingInput, WXTPointingPipeline

    inputs = WXTPointingInput(target_id="EPexample", root=tmp_path, ra_deg=1, dec_deg=2,
                             output_root=tmp_path / "out")
    assert isinstance(pipeline(WXT(), inputs), WXTPointingPipeline)


def test_tapipeline_submits_and_attaches_to_the_same_job(tmp_path, wxt_job):
    from jinwu.ep import TApipeline, TAPipeline

    phase, calls, job_id = wxt_job
    config = {
        "target": {"name": "Target", "ra_deg": 1.0, "dec_deg": 2.0,
                   "trigger_time_utc": "2025-01-01T00:00:00"},
        "observation": {
            "wxt_obsids": ["00000000001"],
            "wxt_cmos": {"00000000001": 1},
            "cloud": True,
        },
    }
    assert TAPipeline is TApipeline
    pipeline = TApipeline(config, output=tmp_path)
    local_only = pipeline.run(cloud=False, wait=False)
    assert local_only["pending"][0]["state"] == "missing_local_products"
    assert not calls
    remote_config = {"hosts": {"wxt": {"alias": "test-wxt", "password": "test-runtime-password"}}}
    first = pipeline.run(resume=True, wait=False, remote_config=remote_config)
    assert first["pending"][0]["job_id"] == job_id
    assert "cloud" not in first["request"]["observation"]
    assert "test-wxt" not in json.dumps(first["request"])
    assert "test-runtime-password" not in (tmp_path / ".observation" / "wxt.json").read_text()
    phase.state = "needs_review"
    local_only = pipeline.run(cloud=False, resume=True, wait=False)
    assert local_only["pending"][0]["state"] == "missing_local_products"
    assert local_only["pending"][0]["job_id"] == job_id
    assert calls == {"submit": 1}
    review = pipeline.run(cloud=True, resume=True, wait=False, remote_config=remote_config)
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
trigger_time_utc = "2025-01-01T00:00:00"

[remote.wxt]
obs_id = "00000000001"
cmos_id = "1"

[remote.wxt.options]
review_regions = true

[remote.fxt.options]
review_pileup = "always"
""")

    def unexpected_connection(*args, **kwargs):
        pytest.fail("dry-run must not create a remote client")

    monkeypatch.setattr(daily_remote, "_client", unexpected_connection)
    connection = tmp_path / "connection.json"
    connection.write_text(json.dumps({"hosts": {pipeline: "test-ssh"}}))
    assert main(["submit", str(config), "--pipeline", pipeline, "--dry-run",
                 "--remote-config", str(connection)]) == 0
    request = json.loads(capsys.readouterr().out)
    assert request["pipeline"] == pipeline
    assert request["source"]["name"] == "Target"
    assert request["source"]["ra"] == 1.0
    assert request["source"]["dec"] == 2.0
    assert request["source"]["t0"] == "2025-01-01T00:00:00"
    if pipeline == "wxt":
        assert request["source"]["observations"][0]["obs_id"] == "00000000001"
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
trigger_time_utc = "2025-01-01T00:00:00"
output = "results"

[observation]
wxt_obsids = ["00000000001"]
wxt_cmos = {"00000000001" = 1}
cloud = false
""")
    connection = tmp_path / "connection.json"
    connection.write_text(json.dumps({"hosts": {"wxt": {"hostname": "wxt.example.org"}}}))
    args = ["run", str(config), "--no-wait", "--remote-config", str(connection)]
    assert main([*args, "--cloud"]) == 1
    assert calls == {"submit": 1}
    phase.state = "needs_review"
    assert main([*args, "--resume", "--no-cloud"]) == 1
    assert calls == {"submit": 1}
    assert main([*args, "--resume", "--submit-missing"]) == 1
    report = json.loads((tmp_path / "results" / "observation_result.json").read_text())
    assert report["pending"][0]["state"] == "needs_review"
    assert report["pending"][0]["job_id"] == job_id
    state = json.loads((tmp_path / "results" / ".observation" / "wxt.json").read_text())
    assert state["connection"]["hostname"] == "wxt.example.org"
    assert calls == {"submit": 1, "attach": 1, "download": 1}


def test_standard_entry_and_ta_have_distinct_default_products(tmp_path):
    from jinwu.ep import EPPipeline, TApipeline as legacy_ta
    from jinwu.ep.epta import TApipeline
    from jinwu.instruments.config import FXT, WXT

    archive = tmp_path / "empty-archive"
    archive.mkdir()
    target = dict(name="EPtest", ra_deg=1, dec_deg=2, data_root=archive, wxt_obsids="00000000001")
    standards = EPPipeline.for_target(**target, output=tmp_path / "standard").run()
    assert standards.status == "waiting_for_input"
    saved = json.loads(standards.report.read_text())
    assert saved["pending"][0]["state"] == "missing_local_products"
    assert "instrument_fits" not in saved
    assert not (standards.report.parent / "sky").exists()

    report = TApipeline.for_target(**target, output=tmp_path / "analysis",
                                   reference_model="bknpower_nh0").run(cloud=False)
    for instrument in (WXT(), FXT()):
        plan = report["request"]["instrument_fits"][instrument.name]
        assert plan["models"] == list(instrument.fitting.candidate_keys)
    assert report["request"]["instrument_fits"]["WXT"]["reference_model"] == "bknpower_nh0"
    assert report["request"]["instrument_fits"]["FXT"]["reference_model"] == "powerlaw_nh0"
    assert report["sky"]["status"] == "missing_localization"
    assert legacy_ta is TApipeline
