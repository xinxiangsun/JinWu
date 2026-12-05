"""Implementation files behind the core module paths used by pipeline caches."""

from collections.abc import Iterable
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]

# Older plugins name core/*.py. Newer ones may resolve the same modules
# through inspect and see the defining files directly.
_MOVED = {
    "core/base.py": "ogip/base.py",
    "core/bxa_fit.py": "spectral/bxa_fit.py",
    "core/data.py": "ogip/data.py",
    "core/datasets.py": "ogip/datasets.py",
    "core/fit.py": "spectral/fit.py",
    "core/grouping.py": "ogip/grouping.py",
    "core/io.py": "ogip/io.py",
    "core/model_comparison.py": "statistics/model_comparison.py",
    "core/ogip.py": "ogip/validation.py",
    "core/plot.py": "plotting/plot.py",
    "core/plotpanel.py": "plotting/plotpanel.py",
    "core/plotstyle.py": "plotting/plotstyle.py",
    "core/rebin_rs.py": "timing/rebin_rs.py",
    "core/significance.py": "statistics/significance.py",
    "core/spectrum_prep.py": "spectral/spectrum_prep.py",
    "core/temporal_fit.py": "timing/temporal_fit.py",
    "core/timescale.py": "timing/timescale.py",
    "core/transient.py": "plotting/transient.py",
    "core/upperlimit.py": "spectral/upperlimit.py",
    "core/xselect.py": "integrations/xselect.py",
    "core/xspec_session.py": "integrations/xspec/session.py",
}

_SHARED = {
    "core/fit.py": ('timing/fit.py',),
    "spectral/bxa_fit.py": ('integrations/xspec/prepare.py', 'integrations/xspec/results.py', 'integrations/xspec/products.py', 'integrations/xspec/session.py', 'spectral/model_comparison.py'),
    "ogip/datasets.py": ('timing/binning.py',),
    "spectral/fit.py": ('integrations/xspec/fit.py', 'spectral/model_comparison.py'),
    "integrations/xspec/fit.py": ('integrations/xspec/prepare.py', 'integrations/xspec/results.py', 'integrations/xspec/products.py', 'integrations/xspec/session.py'),
    "core/ops.py": ('timing/binning.py', 'timing/timescale.py', 'ogip/operations.py', 'integrations/commands.py'),
    "core/products.py": ('integrations/xspec/products.py',),
    "timing/rebin_rs.py": ('timing/binning.py',),
    "spectral/spectrum_prep.py": ('ogip/grouping.py', 'instruments/base.py', 'instruments/ep.py'),
    "timing/temporal_fit.py": ('timing/fit.py',),
    "timing/timescale.py": ('timing/binning.py',),
    "spectral/upperlimit.py": ('statistics/upperlimit.py', 'integrations/xspec/fit.py', 'integrations/xspec/session.py'),
    "timing/binning.py": ('ogip/bins.py',),
    "ogip/data.py": ('ogip/bins.py',),
    "core/utils.py": ('integrations/nhtot.py', 'physics/basic.py', 'timing/trigger.py', 'statistics/significance.py'),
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
