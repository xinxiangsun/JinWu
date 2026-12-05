"""Expand source dependencies for pipeline cache fingerprints."""

from collections.abc import Iterable
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]

_SHARED = {
    "spectral/bxa_fit.py": (
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
        "spectral/model_comparison.py",
        "settings.py",
    ),
    "instruments/config.py": ("settings.py",),
    "ogip/datasets.py": (
        "timing/binning.py",
    ),
    "spectral/fit.py": (
        "integrations/xspec/fit.py",
        "spectral/model_comparison.py",
        "settings.py",
    ),
    "integrations/xspec/fit.py": (
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
        "plotting/plot.py",
    ),
    "integrations/heasoft_grouping.py": (
        "ogip/grouping.py",
        "integrations/heasoft.py",
    ),
    "workflows/pipeline.py": (
        "utils/provenance.py",
    ),
    "instruments/ep_reports.py": ("spectral/parameters.py",),
    "integrations/xspec/products.py": ("utils/provenance.py", "integrations/xspec/session.py"),
    "workflows/products.py": (
        "utils/provenance.py",
        "spectral/parameters.py",
    ),
    "timing/rebin_rs.py": (
        "timing/binning.py",
    ),
    "workflows/source_analysis.py": (
        "utils/provenance.py",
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
        "utils/provenance.py",
    ),
    "timing/binning.py": ("ogip/bins.py", "gti.py", "time.py", "ftools/xselect_mdb.py"),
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
    "ftools/grppha_hsp.py": ("ogip/io.py",),
}


def code_dependency_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Expand canonical source paths without importing optional backends."""
    files: dict[Path, None] = {}

    def include(path: Path) -> None:
        if path in files:
            return
        files[path] = None
        if path.is_relative_to(_PACKAGE):
            relative = path.relative_to(_PACKAGE).as_posix()
            for source in _SHARED.get(relative, ()):
                include(_PACKAGE / source)

    for path in paths:
        include(Path(path).resolve())
    return tuple(files)
