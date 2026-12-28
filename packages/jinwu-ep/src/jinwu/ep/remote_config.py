"""Resolve machine-specific eptools settings independently of an EP event."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from getpass import getuser
from pathlib import Path
from typing import Any

from eptools import EPPipelineClient, HostProfile
from eptools.client import DEFAULT_REMOTE_JOB_ROOTS, _validate_remote_roots
from eptools.transport import SSHTransport


PIPELINES = ("wxt", "fxt")


@dataclass(frozen=True)
class RemoteConfig:
    """Reusable WXT and FXT SSH connection profiles and remote job roots.

    Use :meth:`from_hosts` to pass named profiles, or :meth:`load` for existing
    configuration files. Pass the result through ``remote_config``.
    """

    hosts: dict[str, HostProfile]
    job_roots: dict[str, str]

    @classmethod
    def from_hosts(
        cls, *, wxt: HostProfile | str | None = None, fxt: HostProfile | str | None = None,
        wxt_job_root: str | None = None, fxt_job_root: str | None = None,
    ) -> RemoteConfig:
        """Use named WXT/FXT hosts and optional absolute remote job roots.

        Each host is an SSH alias or a HostProfile. Relative private key paths
        resolve from the current working directory.
        """
        hosts = {}
        for kind, host in (("wxt", wxt), ("fxt", fxt)):
            if isinstance(host, HostProfile):
                hosts[kind] = {key: value for key, value in asdict(host).items() if value is not None}
            elif host is not None:
                hosts[kind] = host
        roots = {kind: root for kind, root in (("wxt", wxt_job_root), ("fxt", fxt_job_root))
                 if root is not None}
        return cls.load({"hosts": hosts, "remote_job_roots": roots})

    @classmethod
    def load(cls, config: Mapping[str, Any] | str | Path | None = None) -> RemoteConfig:
        """Read connection settings locally without opening an SSH connection.

        Unspecified settings use the environment aliases and eptools job roots.
        Relative private key paths resolve beside the JSON file or from the
        working directory for a mapping.
        """
        hosts, roots = _read_settings(config)
        return cls(hosts, roots)


RemoteConfigInput = RemoteConfig | Mapping[str, Any] | str | Path


@dataclass(frozen=True)
class RemoteConnection:
    hosts: dict[str, HostProfile]
    job_roots: dict[str, str]
    pipeline: str

    @property
    def profile(self) -> HostProfile:
        return self.hosts[self.pipeline]

    @property
    def identity(self) -> dict[str, str | int]:
        profile = self.profile
        return {"hostname": profile.hostname, "port": profile.port, "username": profile.username,
                "job_root": self.job_roots[self.pipeline]}


def _table(value, name, allowed):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if unknown := value.keys() - set(allowed):
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(map(str, unknown)))}")
    return dict(value)


def _read_settings(config):
    path = Path(config).expanduser().resolve() if isinstance(config, (str, Path)) else None
    if path is not None:
        config = json.loads(path.read_text(encoding="utf-8"))
    elif config is None:
        config = {}
    config = _table(config, "remote config", ("hosts", "remote_job_roots"))
    overrides = _table(config.get("hosts", {}), "remote config hosts", PIPELINES)
    roots = _table(config.get("remote_job_roots", {}), "remote_job_roots", PIPELINES)
    if any(not isinstance(root, str) or not root.strip() for root in roots.values()):
        raise ValueError("remote_job_roots values must be nonempty POSIX path strings")
    roots = _validate_remote_roots("remote_job_roots", DEFAULT_REMOTE_JOB_ROOTS | roots)

    hosts = {}
    defaults = EPPipelineClient().hosts
    for pipeline in PIPELINES:
        fields = overrides.get(pipeline, {})
        if isinstance(fields, str):
            fields = {"alias": fields}
        name = f"hosts.{pipeline}"
        fields = _table(fields, name, ("alias", "hostname", "port", "username", "key_filename", "password"))
        for key, value in fields.items():
            if key == "port":
                if type(value) is not int or not 1 <= value <= 65535:
                    raise ValueError(f"{name}.port must be an integer in [1, 65535]")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name}.{key} must be a nonempty string")
        if "key_filename" in fields:
            base = path.parent if path is not None else Path.cwd()
            fields["key_filename"] = str((base / Path(fields["key_filename"]).expanduser()).resolve())
        fields.setdefault("alias", os.environ.get(f"EPTAT_{pipeline.upper()}_HOST", defaults[pipeline].alias))
        hosts[pipeline] = HostProfile(**fields)
    return hosts, roots


def resolve_remote_connection(config: RemoteConfigInput | None, pipeline: str) -> RemoteConnection:
    """Apply eptools' SSH-config fallbacks and pin the selected connection fields."""
    settings = config if isinstance(config, RemoteConfig) else RemoteConfig.load(config)
    hosts = settings.hosts
    profile = hosts[pipeline]
    fields = SSHTransport(profile)._connection_fields()
    selected = replace(
        profile, hostname=fields["hostname"], port=fields["port"],
        username=fields["username"] if fields["username"] is not None else getuser(),
        key_filename=fields["key_filename"],
    )
    # An eptools client looks up transports by alias. This client operates
    # on one instrument, so a shared alias must select its profile every time.
    hosts = {kind: selected if host.alias == profile.alias else host for kind, host in hosts.items()}
    return RemoteConnection(hosts, settings.job_roots, pipeline)
