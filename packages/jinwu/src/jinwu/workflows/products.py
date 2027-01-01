"""Mission-independent pipeline artifacts, light curves, flux curves, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Mapping

from jinwu._exports import _lazy_exports
from jinwu.utils.provenance import sha256_file


# Keep the original product imports available to instrument packages.
_EXPORTS = {
    "FluxPoint": "jinwu.workflows.flux",
    "FluxCurveResult": "jinwu.workflows.flux",
    "plot_flux_points": "jinwu.workflows.flux",
    "NetLightcurve": "jinwu.workflows.lightcurve",
    "build_net_lightcurve": "jinwu.workflows.lightcurve",
    "save_net_lightcurve": "jinwu.workflows.lightcurve",
    "load_net_lightcurve": "jinwu.workflows.lightcurve",
    "plot_net_lightcurve": "jinwu.workflows.lightcurve",
    "flux_point_from_fit": "jinwu.workflows.flux",
    "build_flux_curve": "jinwu.workflows.flux",
    "build_quicklook_flux_curve": "jinwu.workflows.flux",
    "save_flux_curve": "jinwu.workflows.flux",
}
__all__ = [
    "ExternalRunArtifacts", "collect_xselect_artifacts",
    "build_artifact_index", "collect_runtime_environment",
] + list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)


@dataclass(frozen=True, slots=True)
class ExternalRunArtifacts:
    """Files and execution metadata produced by one external command."""

    products: dict[str, Path]
    command_file: Path | None
    log_file: Path | None
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    checksums: dict[str, str] = field(default_factory=dict)

    def outputs(self, prefix: str = "") -> dict[str, str]:
        stem = f"{prefix}_" if prefix else ""
        outputs = {f"{stem}{key}": str(value) for key, value in self.products.items()}
        if self.command_file is not None:
            outputs[f"{stem}xco"] = str(self.command_file)
        if self.log_file is not None:
            outputs[f"{stem}log"] = str(self.log_file)
        return outputs


def collect_xselect_artifacts(result: Any) -> ExternalRunArtifacts:
    """Collect all products and replay files from an XSelectRunResult."""

    selected = result.outputs.selected()
    products = {str(key): Path(value) for key, value in selected.items()}
    command_file = Path(result.outputs.command_file)
    log_file = Path(result.outputs.log_file)
    files = list(products.values()) + [command_file, log_file]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing XSELECT artifacts: {', '.join(map(str, missing))}")
    checksums = {path.name: sha256_file(path) for path in files}
    return ExternalRunArtifacts(
        products=products,
        command_file=command_file,
        log_file=log_file,
        command=tuple(getattr(result, "commands", ())),
        cwd=command_file.parent,
        checksums=checksums,
    )


def build_artifact_index(
    stage_outputs: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, Any], ...]:
    """Build a checksum index for every existing file exposed by pipeline stages."""

    artifacts = []
    seen: set[Path] = set()
    for stage, outputs in stage_outputs.items():
        for role, value in outputs.items():
            path = Path(value).expanduser().resolve()
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            artifacts.append(
                {
                    "stage": str(stage),
                    "role": str(role),
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return tuple(artifacts)


def collect_runtime_environment() -> dict[str, Any]:
    """Collect software and external-ecosystem versions without requiring them."""

    try:
        from importlib.metadata import version

        jinwu_version = version("jinwu")
    except Exception:
        jinwu_version = None
    environment: dict[str, Any] = {
        "jinwu_version": jinwu_version,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "HEADAS": os.environ.get("HEADAS"),
        "CALDB": os.environ.get("CALDB"),
        "CALDBCONFIG": os.environ.get("CALDBCONFIG"),
        "heasoft_version": os.environ.get("HEADAS_VERSION"),
        "xspec_version": None,
    }
    ftversion = shutil.which("ftversion")
    if ftversion is not None:
        try:
            completed = subprocess.run(
                [ftversion], capture_output=True, text=True, timeout=10, check=False
            )
            version_text = (completed.stdout or completed.stderr).strip()
            if completed.returncode == 0 and version_text:
                environment["heasoft_version"] = version_text
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import xspec

        environment["xspec_version"] = getattr(xspec.Xset, "version", None)
    except Exception:
        pass
    return environment
