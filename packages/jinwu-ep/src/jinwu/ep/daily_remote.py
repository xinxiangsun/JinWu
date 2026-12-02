"""Daily command adapters for the eptools remote job lifecycle."""

from __future__ import annotations

import json
import os
from getpass import getpass
from pathlib import Path


_PIPELINES = ("wxt", "fxt")


def _eptools():
    try:
        from eptools import EPPipelineClient, HostProfile
    except ImportError as exc:
        raise RuntimeError("Install the remote client with pip install 'jinwu-ep[remote]'") from exc
    return EPPipelineClient, HostProfile


def _client(args, pipeline, *, submitting=False):
    client_class, host_class = _eptools()
    hosts = {kind: os.environ.get(f"EPTAT_{kind.upper()}_HOST", default)
             for kind, default in zip(_PIPELINES, ("epserver", "server"))}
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
        fields = dict(remote[pipeline])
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
        requests.append((pipeline, client_class.parameters(pipeline, **fields), options))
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
