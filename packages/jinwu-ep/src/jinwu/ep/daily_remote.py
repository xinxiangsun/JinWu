"""Daily command adapters for the eptools remote job lifecycle."""

from __future__ import annotations

import json
import os
from getpass import getpass
from pathlib import Path
from uuid import UUID


_PIPELINES = ("wxt", "fxt")


def _eptools():
    try:
        from eptools import EPPipelineClient, HostProfile
    except ImportError as exc:
        raise RuntimeError("Install the remote client with pip install 'jinwu-ep[remote]'") from exc
    return EPPipelineClient, HostProfile


def _hosts():
    return {kind: os.environ.get(f"EPTAT_{kind.upper()}_HOST", default)
             for kind, default in zip(_PIPELINES, ("epserver", "server"))}


def _client(args, pipeline, *, submitting=False):
    client_class, host_class = _eptools()
    hosts = _hosts()
    if args.ssh_password:
        alias = hosts[pipeline]
        hosts[pipeline] = host_class(alias=alias, password=getpass(f"SSH password ({alias}): "))
    credentials = {}
    if submitting and pipeline == "fxt":
        credentials["ep_username"] = os.environ.get("EPTAT_EP_USERNAME") or input("EP data-center username: ").strip()
        credentials["ep_password"] = os.environ.get("EPTAT_EP_PASSWORD") or getpass("EP data-center password: ")
    if args.local_root is not None:
        credentials["local_root"] = str(args.local_root)
    return client_class(hosts=hosts, **credentials)


def _remote_request(client_class, pipeline, fields, target):
    fields = dict(fields)
    aliases = (("ra", "dec", "T0_GCN") if pipeline == "wxt"
               else ("best_ra", "best_dec", "T0"))
    shared = {
        "name": ("name",), "ra_deg": ("ra", aliases[0]), "dec_deg": ("dec", aliases[1]),
        "trigger_time_utc": ("t0", aliases[2]), "redshift": ("redshift", "z"),
    }
    for key, names in shared.items():
        if key in target and all(name not in fields for name in names):
            fields[names[0]] = target[key]
    options = fields.pop("options", {})
    allowed_options = {"review_regions", "clobber"} if pipeline == "wxt" else {"review_pileup"}
    if invalid := options.keys() - (allowed_options | {"options"}):
        raise ValueError(f"Unsupported {pipeline} submission keywords: {', '.join(sorted(invalid))}")
    if pipeline == "fxt" and options.get("review_pileup", "if_bright") not in {"if_bright", "always", "never"}:
        raise ValueError("review_pileup must be if_bright, always, or never")
    return client_class.parameters(pipeline, **fields), options


def _submit(args):
    from .daily import _load_config

    client_class, _ = _eptools()
    config = _load_config(args.config)
    remote, target = config.get("remote", {}), config.get("target", {})
    unknown = remote.keys() - set(_PIPELINES)
    if unknown:
        raise ValueError(f"Unknown remote pipelines: {', '.join(sorted(unknown))}")
    selected = (args.pipeline,) if args.pipeline else tuple(remote)
    if not selected or any(pipeline not in remote for pipeline in selected):
        raise ValueError("Declare the selected [remote.wxt] or [remote.fxt] table in the event file")
    requests = []
    for pipeline in selected:
        request, options = _remote_request(client_class, pipeline, remote[pipeline], target)
        requests.append((pipeline, request, options))
    for pipeline, source, options in requests:
        if args.dry_run:
            print(json.dumps({"pipeline": pipeline, "source": source.to_dict(), "submit_kwargs": options}, indent=2))
        else:
            job = _client(args, pipeline, submitting=True).submit(source, **options)
            print(f"{job.pipeline} {job.job_id}", flush=True)
    return 0


def _job_command(args):
    client = _client(args, args.pipeline)
    job = client.attach(args.job_id, args.pipeline)
    if args.command == "status":
        print(json.dumps(job.status(), indent=2))
    elif args.command == "download":
        # The attach/default path is keyed by UUID, so interrupted downloads can resume.
        print(job.download(destination=str(args.output) if args.output else None))
    elif args.command == "resume":
        job.resume(review_file=str(args.review_file) if args.review_file else None)
        print(f"{job.pipeline} {job.job_id}")
    elif args.command == "captcha":
        job.provide_captcha(getpass("Captcha: "))
        print(f"{job.pipeline} {job.job_id}")
    return 0


def _register_remote_parsers(subparsers):
    submit = subparsers.add_parser("submit", help="Submit WXT or FXT work via eptools")
    submit.add_argument("config", type=Path, help="Event TOML with [remote.wxt] and/or [remote.fxt]")
    submit.add_argument("--pipeline", choices=_PIPELINES)
    submit.add_argument("--dry-run", action="store_true", help="Validate and print the request without connecting")
    submit.set_defaults(handler=_submit)
    descriptions = {
        "status": "Read the current state of a remote job",
        "download": "Download and check files listed in the job manifest",
        "resume": "Resume a remote job after review",
        "captcha": "Enter a remote job's data-center captcha",
    }
    for command, description in descriptions.items():
        parser = subparsers.add_parser(command, help=description)
        parser.add_argument("pipeline", choices=_PIPELINES)
        parser.add_argument("job_id", help="Job UUID printed by submit")
        parser.set_defaults(handler=_job_command)
        if command == "download":
            parser.add_argument("--output", type=Path)
        elif command == "resume":
            parser.add_argument("--review-file", type=Path)
    for command in ("submit", *descriptions):
        parser = subparsers.choices[command]
        parser.add_argument("--ssh-password", action="store_true", help="Prompt for the selected SSH host password")
        parser.add_argument("--local-root", type=Path, help="Override the default eptools result root")


def _job_uuid(value):
    try:
        identifier = str(UUID(value))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError("Observation job ID must be a UUID") from exc
    if identifier != value:
        raise ValueError("Use the full canonical UUID printed by eptools")
    return identifier


def _verify_source(source, target, pipeline, obsids, detectors):
    from .daily_observation import _cmos, _same_coordinates

    if source.get("name") != target["name"] or not _same_coordinates(source, target):
        raise ValueError(f"{pipeline.upper()} eptools request target/coordinates differ from the observation input")
    if target.get("trigger_time_utc") and source.get("t0"):
        from jinwu.core.time import Time

        expected = Time(target["trigger_time_utc"], scale="utc")
        actual = Time(source["t0"], scale="utc")
        if abs((expected - actual).to_value("s")) > 1e-6:
            raise ValueError(f"{pipeline.upper()} eptools request trigger time differs from the observation input")
    if pipeline == "fxt":
        return ()
    entries = source.get("observations", ())
    declared = tuple(sorted({item["obs_id"] for item in entries}))
    if set(declared) != set(obsids):
        raise ValueError(f"WXT eptools request observation IDs differ: {declared} vs {obsids}")
    for obsid, expected in detectors.items():
        available = {_cmos(item["cmos_id"]) for item in entries if item["obs_id"] == obsid}
        if expected not in available:
            raise ValueError(f"WXT eptools request does not include {obsid}/{expected}")
    return declared


def _verified_request(destination, target, pipeline, job_id, obsids, detectors):
    path = destination / "artifacts" / "provenance" / "request.json"
    request = json.loads(path.read_text(encoding="utf-8"))
    if request.get("job_id") != job_id or request.get("pipeline") != pipeline:
        raise ValueError(f"Downloaded eptools provenance does not match {pipeline} job {job_id}")
    return _verify_source(request["source"], target, pipeline, obsids, detectors)


def _observation_job(config, target, state_root, pipeline, obsids, detectors, *, job_id,
                     submit_missing, wait, ssh_password):
    """Attach/submit once, persist identity, and return verified local results or pause details."""
    import fcntl
    from types import SimpleNamespace
    from jinwu.core.products import write_json

    if job_id is not None:
        job_id = _job_uuid(job_id)
    state_root.mkdir(parents=True, exist_ok=True)
    state_file = state_root / f"{pipeline}.json"
    identity = {"target": target["name"], "ra_deg": float(target["ra_deg"]), "dec_deg": float(target["dec_deg"]),
                "trigger_time_utc": target.get("trigger_time_utc"), "obsids": list(obsids),
                "detectors": detectors if pipeline == "wxt" else {}}
    args = SimpleNamespace(ssh_password=ssh_password, local_root=state_root / "downloads")

    with (state_root / f"{pipeline}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
        old_job_id = state.get("job_id")
        if state:
            if identity != state.get("identity"):
                raise ValueError(f"{pipeline.upper()} observation settings differ from {state_file}. Use a new output.")
            if old_job_id and job_id and job_id != old_job_id:
                raise ValueError(f"{pipeline.upper()} output already tracks job {old_job_id}. Use a new output.")
            job_id = old_job_id or job_id
        host = _hosts()[pipeline]
        if state.get("downloaded"):
            job_id = _job_uuid(job_id)
            destination = state_root / "downloads" / pipeline / job_id
            return destination, None, _verified_request(destination, target, pipeline, job_id, obsids, detectors)
        if state and not job_id:
            raise RuntimeError(
                f"Previous {pipeline.upper()} submission did not record a job ID. "
                "Check the remote job list and set [observation.jobs] to that UUID before continuing."
            )
        if job_id and state.get("host", host) != host:
            raise ValueError(f"{pipeline.upper()} job {job_id} uses SSH alias {state['host']!r}; current alias is {host!r}")
        if job_id:
            job = _client(args, pipeline).attach(job_id, pipeline)
        else:
            if not submit_missing:
                raise ValueError(f"{pipeline.upper()} remote submission requires explicit opt-in")
            client_class, _ = _eptools()
            fields = dict(config.get("remote", {}).get(pipeline, {}))
            nh = config["observation"].get("galactic_nh_1e22")
            if nh is not None and not ({"nh_galactic", "nH_Galactic"} & fields.keys()):
                fields["nh_galactic"] = nh
            if pipeline == "wxt" and not ({"observations", "obs_id", "cmos_id"} & fields.keys()):
                if detectors.keys() != set(obsids):
                    raise ValueError("Remote WXT submission requires a CMOS number for each WXT observation")
                fields.update(obs_id=list(obsids), cmos_id=[detectors[obsid][4:] for obsid in obsids])
            source, options = _remote_request(client_class, pipeline, fields, target)
            _verify_source(source.to_dict(), target, pipeline, obsids, detectors)
            client = _client(args, pipeline, submitting=True)
            # The upstream client returns its generated UUID after launch. In
            # that gap a crash must never make a retry submit a second job.
            write_json(state_file, {"identity": identity, "host": host, "state": "submission_intent"})
            job = client.submit(source, **options)
            job_id = _job_uuid(job.job_id)
        state = {"identity": identity, "host": host, "job_id": job_id}
        write_json(state_file, state)
        print(f"{pipeline.upper()} eptools job {job_id}", flush=True)
        status = job.wait() if wait else job.status()
        if status.get("job_id", job_id) != job_id:
            raise ValueError(f"Remote status does not match {pipeline} job {job_id}")
        phase = status["state"]
        destination = state_root / "downloads" / pipeline / job_id
        result = {**status, "pipeline": pipeline, "job_id": job_id}
        if phase in {"completed", "needs_review", "awaiting_captcha", "failed"}:
            try:
                job.download(destination=str(destination))
            except RuntimeError as exc:
                if phase not in {"needs_review", "failed"} or str(exc) != "Result manifest is not available yet":
                    raise
                result["download_status"] = str(exc)
            else:
                result["download"] = str(destination)
        if phase == "completed":
            declared = _verified_request(destination, target, pipeline, job_id, obsids, detectors)
            write_json(state_file, {**state, "state": phase, "downloaded": True})
            return destination, None, declared
        write_json(state_file, {**state, "status": result})
        return None, result, ()
