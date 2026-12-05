"""Resumable product attempts for the EP daily source workflow."""

from contextlib import contextmanager
import fcntl
import json
from jinwu.workflows import pipeline as pipeline_module
from jinwu.workflows.products import collect_runtime_environment
from jinwu.utils.provenance import jsonable, sha256_file, write_json


@contextmanager
def observation_lock(output):
    """Serialize writers to one daily workspace without locking other events."""
    state = output / ".observation"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "analysis.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _file_hashes(root):
    return {path.relative_to(root).as_posix(): sha256_file(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def _report_completed(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(report, dict) and report.get("status") not in ("partial", "failed")


def run_product_stage(destination, *, inputs, code, settings, report_name, operation):
    """Reuse a verified stage or run a new attempt, keeping older paths intact.

    The observation lock must be held. A manifest is written only after the
    operation returns and its report does not describe a partial or failed
    execution. Scientific review flags may accompany completed products.
    """
    manifest = destination.parent / ".observation" / f"{destination.name}-stage.json"
    # Base releases preceding the domain split already declare the defining files.
    if hasattr(pipeline_module, "code_dependency_files"):
        code = pipeline_module.code_dependency_files(code)
    signature = {
        "inputs": {str(path): sha256_file(path) for path in inputs},
        "code": {str(path): sha256_file(path) for path in code},
        "settings": settings,
        "environment": collect_runtime_environment(),
    }
    # Normalize values the same way as the saved manifest, including tuples.
    signature = jsonable(signature)
    try:
        saved = json.loads(manifest.read_text()) if manifest.is_file() else {}
    except (UnicodeError, json.JSONDecodeError):
        saved = {}
    if isinstance(saved, dict) and saved.get("signature") == signature:
        name = saved.get("directory", "")
        prefix, _, number = str(name).rpartition("-")
        if name == destination.name or (prefix == destination.name and number.isascii() and number.isdecimal()):
            attempt = destination.with_name(name)
            report = attempt / report_name
            try:
                if (not attempt.is_symlink() and _report_completed(report)
                        and _file_hashes(attempt) == saved.get("outputs")):
                    return report
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass

    attempt = destination
    number = 2
    while attempt.exists() or attempt.is_symlink():
        attempt = destination.with_name(f"{destination.name}-{number}")
        number += 1
    operation(attempt)
    report = attempt / report_name
    if _report_completed(report):
        write_json(manifest, {"signature": signature, "directory": attempt.name, "outputs": _file_hashes(attempt)})
    return report
