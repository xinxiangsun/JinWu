"""Run HEASoft tasks and XSELECT scripts with isolated working files."""
from __future__ import annotations

from dataclasses import dataclass as _dataclass
import os as _os
from pathlib import Path as _Path
import shlex as _shlex
import shutil as _shutil
import subprocess as _subprocess
import tempfile as _tempfile
from typing import Iterable as _Iterable, Mapping as _Mapping, Sequence


@_dataclass(frozen=True)
class CommandResult:
    """Result returned by a HEASoft/FTOOLS command invocation."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    cwd: str | None = None
    log_path: str | None = None
    script_path: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def _candidate_headas_dirs() -> list[_Path]:
    candidates: list[_Path] = []
    env_headas = _os.environ.get("HEADAS")
    if env_headas:
        candidates.append(_Path(env_headas))
    conda_prefix = _os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(_Path(conda_prefix) / "heasoft")
    # Fallback: check common conda environments for a 'hea' HEASoft install
    for _home_base in (_Path.home(), _Path("/home/xinxiang")):
        _hea_candidate = _home_base / "miniconda3" / "envs" / "hea" / "heasoft"
        if (_hea_candidate / "bin").exists():
            candidates.append(_hea_candidate)
            break
    return candidates


def _resolve_headas(headas: str | _Path | None = None) -> _Path:
    if headas is not None:
        path = _Path(headas).expanduser().resolve()
        if not (path / "bin").exists():
            raise FileNotFoundError(f"HEADAS bin directory not found: {path / 'bin'}")
        return path
    for candidate in _candidate_headas_dirs():
        candidate = candidate.expanduser()
        if (candidate / "bin").exists():
            return candidate.resolve()
    raise FileNotFoundError("Cannot locate HEASoft HEADAS. Set HEADAS or pass headas=...")


def _prepend_env_path(value: str | None, entry: _Path) -> str:
    parts = [] if not value else value.split(_os.pathsep)
    entry_s = str(entry)
    return _os.pathsep.join([entry_s] + [p for p in parts if p != entry_s])


def _safe_headas_dir(path: str | _Path | None, prefix: str) -> _Path:
    base = _Path(_tempfile.gettempdir()) / prefix if path is None else _Path(path).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def ensure_headas_env(
    *,
    headas: str | _Path | None = None,
    env: _Mapping[str, str] | None = None,
    home: str | _Path | None = None,
    pfiles: str | _Path | None = None,
    override_runtime_paths: bool = False,
) -> dict[str, str]:
    """Return an environment dictionary suitable for HEASoft commands.

    The function does not source ``headas-init.sh``. Instead it sets the
    stable runtime variables exported by the Conda ``heainit.sh`` wrapper,
    including the Perl task runtime used by ``batsurvey``.  This keeps
    non-interactive/sandboxed runs from failing because the user's real HOME
    or PFILES directory is not writable.

    ``override_runtime_paths`` rebinds every HEADAS-derived variable to the
    selected installation.  Keep the default when ``env`` contains deliberate
    runtime overrides; use it when inheriting a process environment that may
    already point at another HEASoft tree.
    """

    out = dict(_os.environ if env is None else env)
    headas_path = _resolve_headas(headas)
    headas_bin = headas_path / "bin"
    headas_python = headas_path / "lib" / "python"
    syspfiles = headas_path / "syspfiles"

    out["HEADAS"] = str(headas_path)
    # ``headas-init.sh`` supplies these paths before any of the Perl-driver
    # tasks can run.  In particular, ``batsurvey`` exits immediately when
    # LHEAPERL is missing even though the executable itself is on PATH.  Fill
    # them from the selected HEADAS tree only when the caller has not already
    # supplied an explicit value.
    headas_lib = headas_path / "lib"
    conda_prefix = headas_path.parent
    perl_executable = conda_prefix / "bin" / "perl"
    environment_defaults = {
        "LHEASOFT": str(headas_path),
        "FTOOLS": str(headas_path),
        "XANADU": str(headas_path),
        "XANBIN": str(headas_path),
        "LHEA_DATA": str(headas_path / "refdata"),
        "LHEA_HELP": str(headas_path / "help"),
        "XRDEFAULTS": str(headas_path / "xrdefaults"),
        "PERL5LIB": str(headas_lib / "perl"),
        "PERLLIB": str(headas_lib / "perl"),
        "PGPLOT_DIR": str(headas_lib),
        "PGPLOT_FONT": str(headas_lib / "grfont.dat"),
        "PGPLOT_RGB": str(headas_lib / "rgb.txt"),
        "POW_LIBRARY": str(headas_lib / "pow"),
        "TCLRL_LIBDIR": str(headas_lib),
    }
    if perl_executable.is_file():
        environment_defaults["LHEAPERL"] = str(perl_executable)
    for name, value in environment_defaults.items():
        # Empty variables are what ``headas-init.sh`` leaves for some
        # installations (notably LHEAPERL before the wrapper is sourced),
        # but they are not usable runtime values.  Preserve a non-empty
        # caller override by default; stage-local callers can explicitly
        # rebind inherited paths to the selected installation.
        if override_runtime_paths or not out.get(name):
            out[name] = value
    out["HEADASNOQUERY"] = "1"
    out["PATH"] = _prepend_env_path(out.get("PATH"), headas_bin)
    if headas_python.exists():
        out["PYTHONPATH"] = _prepend_env_path(out.get("PYTHONPATH"), headas_python)

    pfiles_dir = _safe_headas_dir(pfiles, "headas_pfiles")
    out["PFILES"] = f"{pfiles_dir}{_os.pathsep}{syspfiles}" if syspfiles.exists() else str(pfiles_dir)
    out["HOME"] = str(_safe_headas_dir(home, "headas_home"))
    return out

def find_headas_task(task: str, *, headas: str | _Path | None = None, env: _Mapping[str, str] | None = None) -> str:
    """Resolve a HEASoft task executable path using a prepared environment."""

    task_env = ensure_headas_env(headas=headas, env=env)
    found = _shutil.which(task, path=task_env.get("PATH"))
    if found is None:
        raise FileNotFoundError(f"HEASoft task not found in PATH: {task}")
    return found


def _normalize_headas_command(command: str | Sequence[str]) -> list[str]:
    if isinstance(command, str):
        return _shlex.split(command)
    return [str(part) for part in command]


def _write_command_log(path: str | _Path, *, command: Sequence[str], stdout: str, stderr: str, returncode: int) -> str:
    log_path = _Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        "$ " + " ".join(_shlex.quote(x) for x in command),
        f"returncode={returncode}",
        "\n[stdout]",
        stdout or "",
        "\n[stderr]",
        stderr or "",
    ]
    log_path.write_text("\n".join(content), encoding="utf-8")
    return str(log_path)


def run_command(
    command: str | Sequence[str],
    *,
    cwd: str | _Path | None = None,
    env: _Mapping[str, str] | None = None,
    headas: str | _Path | None = None,
    input_text: str | None = None,
    log_path: str | _Path | None = None,
    check: bool = False,
) -> CommandResult:
    """Run a non-interactive HEASoft/FTOOLS command."""

    cmd = _normalize_headas_command(command)
    cmd_env = ensure_headas_env(headas=headas, env=env)
    proc = _subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=True,
        cwd=None if cwd is None else str(cwd),
        env=cmd_env,
    )
    written_log = None
    if log_path is not None:
        written_log = _write_command_log(log_path, command=cmd, stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
    result = CommandResult(
        command=tuple(cmd),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        cwd=None if cwd is None else str(cwd),
        log_path=written_log,
    )
    if check and not result.ok:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}\n{result.stderr or result.stdout}")
    return result


def _xselect_script_text(commands: str | _Iterable[str], *, append_exit: bool = True) -> str:
    if isinstance(commands, str):
        lines = [line.rstrip() for line in commands.splitlines()]
    else:
        lines = [str(line).rstrip() for line in commands]
    if append_exit:
        stripped = [line.strip().lower() for line in lines if line.strip()]
        if not stripped or stripped[-1] not in {"exit", "quit"}:
            lines.extend(["exit", "no"])
    return "\n".join(lines) + "\n"


def run_xselect_script(
    commands: str | _Iterable[str],
    *,
    cwd: str | _Path | None = None,
    env: _Mapping[str, str] | None = None,
    headas: str | _Path | None = None,
    script_path: str | _Path | None = None,
    log_path: str | _Path | None = None,
    append_exit: bool = True,
    check: bool = False,
) -> CommandResult:
    """Run official HEASoft ``xselect`` with commands supplied via stdin."""

    cmd_env = ensure_headas_env(headas=headas, env=env)
    xselect_exe = find_headas_task("xselect", env=cmd_env)
    script = _xselect_script_text(commands, append_exit=append_exit)

    written_script = None
    if script_path is not None:
        spath = _Path(script_path)
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(script, encoding="utf-8")
        written_script = str(spath)

    proc = _subprocess.run(
        [xselect_exe],
        input=script,
        text=True,
        capture_output=True,
        cwd=None if cwd is None else str(cwd),
        env=cmd_env,
    )
    written_log = None
    if log_path is not None:
        written_log = _write_command_log(log_path, command=[xselect_exe], stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
        with _Path(written_log).open("a", encoding="utf-8") as f:
            f.write("\n\n[xselect script]\n")
            f.write(script)
    result = CommandResult(
        command=(xselect_exe,),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        cwd=None if cwd is None else str(cwd),
        log_path=written_log,
        script_path=written_script,
    )
    if check and not result.ok:
        raise RuntimeError(f"xselect failed ({result.returncode})\n{result.stderr or result.stdout}")
    return result


__all__ = [
    "CommandResult",
    "ensure_headas_env",
    "find_headas_task",
    "run_command",
    "run_xselect_script",
]
