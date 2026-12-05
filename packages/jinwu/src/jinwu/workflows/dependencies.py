"""Resolve implementation files for the pipeline cache."""
from pathlib import Path
from collections.abc import Iterable

_PACKAGE = Path(__file__).resolve().parents[1]

_MOVED = {
    "core/bxa_fit.py": "spectral/bxa_fit.py",
    "core/fit.py": "spectral/fit.py",
    "core/spectrum_prep.py": "spectral/spectrum_prep.py",
    "core/temporal_fit.py": "timing/temporal_fit.py",
    "core/xspec_session.py": "integrations/xspec/session.py",
}

_SHARED = {
    "spectral/bxa_fit.py": ('integrations/xspec/prepare.py', 'integrations/xspec/results.py', 'integrations/xspec/session.py', 'spectral/model_comparison.py'),
    "spectral/fit.py": ('integrations/xspec/fit.py', 'integrations/xspec/prepare.py', 'integrations/xspec/results.py', 'integrations/xspec/session.py', 'spectral/model_comparison.py'),
    "spectral/spectrum_prep.py": ('instruments/base.py', 'instruments/ep.py'),
    "timing/temporal_fit.py": ('timing/fit.py',),
    "spectral/upperlimit.py": ('integrations/xspec/fit.py', 'integrations/xspec/session.py'),
}


def code_dependency_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Expand legacy and current source paths without importing optional backends."""
    files: dict[Path, None] = {}

    def include(path: Path) -> None:
        if path in files:
            return
        files[path] = None
        if path.is_relative_to(_PACKAGE):
            relative = path.relative_to(_PACKAGE).as_posix()
            if relative in _MOVED:
                include(_PACKAGE / _MOVED[relative])
            for source in _SHARED.get(relative, ()):
                include(_PACKAGE / source)

    for path in paths:
        include(Path(path).resolve())
    return tuple(files)
