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
    "core/docker.py": "integrations/docker.py",
    "core/fit.py": "spectral/fit.py",
    "core/galactic.py": "spectral/galactic.py",
    "physics/galactic.py": "spectral/galactic.py",
    "core/gti.py": "gti.py",
    "core/time.py": "time.py",
    "core/units.py": "photometry.py",
    "core/grouping.py": "ogip/grouping.py",
    "core/heasoft.py": "integrations/heasoft.py",
    "core/heasoft_grouping.py": "integrations/heasoft_grouping.py",
    "core/host.py": "localization/host.py",
    "core/io.py": "ogip/io.py",
    "core/model_comparison.py": "statistics/model_comparison.py",
    "core/ogip.py": "ogip/validation.py",
    "core/pipeline.py": "workflows/pipeline.py",
    "core/plot.py": "plotting/plot.py",
    "core/plotpanel.py": "plotting/plotpanel.py",
    "core/plotstyle.py": "plotting/plotstyle.py",
    "core/products.py": "workflows/products.py",
    "core/provenance.py": "utils/provenance.py",
    "core/settings.py": "settings.py",
    "core/rebin_rs.py": "timing/rebin_rs.py",
    "core/significance.py": "statistics/significance.py",
    "core/skymap.py": "localization/skymap.py",
    "core/source_analysis.py": "workflows/source_analysis.py",
    "core/spectrum_prep.py": "spectral/spectrum_prep.py",
    "core/temporal_fit.py": "timing/temporal_fit.py",
    "core/timescale.py": "timing/timescale.py",
    "core/transient.py": "plotting/transient.py",
    "core/upperlimit.py": "spectral/upperlimit.py",
    "core/xselect.py": "integrations/xselect.py",
    "core/xspec_session.py": "integrations/xspec/session.py",
}

_SHARED = {
    "core/fit.py": ("timing/fit.py",),
    "spectral/bxa_fit.py": (
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
        "spectral/model_comparison.py",
        "core/settings.py",
    ),
    "core/config.py": (
        "core/settings.py",
        "instruments/config.py",
    ),
    "ogip/datasets.py": (
        "timing/binning.py",
    ),
    "spectral/fit.py": (
        "integrations/xspec/fit.py",
        "spectral/model_comparison.py",
        "core/settings.py",
    ),
    "integrations/xspec/fit.py": (
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
    ),
    "integrations/heasoft_grouping.py": (
        "ogip/grouping.py",
        "integrations/heasoft.py",
    ),
    "core/ops.py": (
        "timing/binning.py",
        "timing/timescale.py",
        "ogip/operations.py",
        "integrations/commands.py",
    ),
    "workflows/pipeline.py": (
        "core/provenance.py",
    ),
    "core/products.py": (
        "instruments/ep_reports.py",
        "integrations/xspec/products.py",
    ),
    "workflows/products.py": (
        "core/provenance.py",
        "spectral/parameters.py",
    ),
    "timing/rebin_rs.py": (
        "timing/binning.py",
    ),
    "workflows/source_analysis.py": (
        "core/provenance.py",
    ),
    "spectral/spectrum_prep.py": (
        "ogip/grouping.py",
        "instruments/base.py",
        "instruments/ep.py",
        "integrations/heasoft_grouping.py",
        "integrations/heasoft.py",
    ),
    "timing/temporal_fit.py": (
        "gti.py",
        "timing/fit.py",
    ),
    "timing/timescale.py": (
        "timing/binning.py",
    ),
    "spectral/upperlimit.py": (
        "statistics/upperlimit.py",
        "integrations/xspec/fit.py",
        "integrations/xspec/session.py",
    ),
    "timing/binning.py": ("ogip/bins.py", "gti.py", "time.py", "ftools/xselect_mdb.py"),
    "core/gti.py": ("ogip/operations.py",),
    "ogip/operations.py": ("gti.py",),
    "integrations/xselect.py": ("ftools/fextract.py", "ogip/operations.py", "ftools/xselect_mdb.py"),
    "ftools/xselect_mdb.py": ("ftools/xselect.mdb",),
    "ftools/fextract.py": ("ogip/operations.py",),
    "timing/fit.py": ("plotting/plotstyle.py",),
    "plotting/plot.py": ("plotting/plotstyle.py",),
    "ogip/data.py": ("ogip/bins.py", "time.py"),
    "ogip/io.py": ("time.py",),
    "ogip/base.py": ("time.py",),
    "spectral/galactic.py": ("integrations/nhtot.py",),
    "core/utils.py": (
        "utils/compression.py",
        "timing/binning.py",
        "integrations/nhtot.py",
        "physics/basic.py",
        "statistics/significance.py",
    ),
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
