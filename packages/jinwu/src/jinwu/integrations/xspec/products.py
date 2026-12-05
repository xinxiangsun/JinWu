"""Persist the active XSPEC session and its fit products."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from jinwu.utils.provenance import write_json
from jinwu.integrations.xspec.session import xspec_session


@dataclass(frozen=True, slots=True)
class FitProductSet:
    """Replayable files for one spectral fit."""

    result_json: Path
    report_txt: Path
    xspec_log: Path
    xcm: Path
    plots: tuple[Path, ...]
    replay_cwd: Path


@xspec_session()
def save_xspec_session(
    xspec: Any,
    *,
    output_dir: str | Path,
    label: str,
    result: Mapping[str, Any],
    report_txt: str | Path,
    transcript: str,
    plots: Sequence[str | Path],
    input_paths: Sequence[str | Path] = (),
) -> FitProductSet:
    """Persist a replayable XSPEC command file and structured fit products."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    xcm = output / f"{label}_fit.xcm"
    save = getattr(getattr(xspec, "Xset", None), "save", None)
    if callable(save):
        if xcm.exists():
            xcm.unlink()
        save(str(xcm), info="a")
        text = xcm.read_text(encoding="utf-8", errors="replace")
        # Xset.save writes ``cd`` relative to the process cwd.  Normalize each
        # directory transition so the XCM can be restored from any cwd.
        virtual_cwd = Path.cwd().resolve()
        normalized_lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("cd "):
                target_text = stripped[3:].strip().strip('"')
                target = Path(target_text).expanduser()
                if not target.is_absolute():
                    target = virtual_cwd / target
                virtual_cwd = target.resolve()
                line = f"cd {virtual_cwd}"
            normalized_lines.append(line)
        settings = result.get("xspec_settings") or {}
        error_command = settings.get("error_command")
        if error_command:
            normalized_lines.extend(
                [
                    "",
                    "# Jinwu profile-error provenance",
                    f"# {settings.get('profile_error_label', 'single-parameter profile interval')}",
                    f"# error {error_command}",
                ]
            )
        xcm.write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")
    else:
        xcm.write_text("# XSPEC Xset.save unavailable in this backend\n", encoding="utf-8")
    log = output / f"{label}_fit.log"
    settings = result.get("xspec_settings") or {}
    error_command = settings.get("error_command")
    log_lines = []
    if error_command:
        log_lines.extend(
            [
                "[jinwu_profile_error]",
                f"label: {settings.get('profile_error_label', 'single-parameter profile interval')}",
                f"command: error {error_command}",
                "",
            ]
        )
    log_lines.append(transcript.rstrip())
    log.write_text("\n".join(log_lines).rstrip() + "\n", encoding="utf-8")
    result_json = output / f"{label}_fit.json"
    write_json(result_json, result)
    return FitProductSet(
        result_json=result_json,
        report_txt=Path(report_txt),
        xspec_log=log,
        xcm=xcm,
        plots=tuple(Path(path) for path in plots),
        replay_cwd=output,
    )
