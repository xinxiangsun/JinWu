"""Compatibility Python entry for source-driven EP analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .remote_config import RemoteConfigInput
from .ta import TApipeline

__all__ = ["analyze_transient"]


def analyze_transient(
    config: Mapping[str, Any] | str | Path,
    *,
    output: str | Path | None = None,
    resume: bool = False,
    cloud: bool | None = None,
    submit_missing: bool | None = None,
    wait: bool = True,
    ssh_password: bool = False,
    remote_config: RemoteConfigInput | None = None,
) -> dict[str, Any]:
    """Run the EP source workflow through TApipeline."""
    return TApipeline(config, output=output).run(
        resume=resume, cloud=cloud, submit_missing=submit_missing, wait=wait, ssh_password=ssh_password,
        remote_config=remote_config,
    )
