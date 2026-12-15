"""Expand source dependencies for pipeline cache fingerprints."""

from collections.abc import Iterable
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]

_SHARED = {
    "spectral/bxa_fit.py": (
        "reporting/spectral.py",
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
        "spectral/model_comparison.py",
        "settings.py",
    ),
    "instruments/config.py": ("settings.py",),
    "instruments/base.py": ("instruments/config.py",),
    "ogip/datasets.py": ("ogip/bins.py",),
    "spectral/fit.py": (
        "reporting/spectral.py",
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
    "instruments/ep_reports.py": ("reporting/ep.py",),
    "reporting/ep.py": ("reporting/ta.py", "reporting/timing.py", "time.py"),
    "reporting/timing.py": ("reporting/values.py",),
    "reporting/ta.py": ("reporting/spectral.py", "photometry.py"),
    "reporting/spectral.py": ("reporting/xspec.py", "spectral/model_comparison.py", "spectral/parameters.py"),
    "reporting/xspec.py": ("reporting/values.py",),
    "integrations/xspec/results.py": ("spectral/parameters.py", "reporting/xspec.py"),
    "integrations/xspec/products.py": ("utils/provenance.py", "integrations/xspec/session.py"),
    "workflows/products.py": (
        "utils/provenance.py",
        "spectral/parameters.py",
    ),
    "timing/rebin_rs.py": (
        "ogip/bins.py",
    ),
    "workflows/source_analysis.py": (
        "utils/provenance.py",
    ),
    "spectral/spectrum_prep.py": (
        "io/__init__.py",
        "ogip/grouping.py",
        "ogip/validation.py",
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
        "io/events.py", "io/fits.py", "io/lightcurve.py",
        "ogip/bins.py", "ogip/rebin.py", "timing/blocks.py",
    ),
    "spectral/upperlimit.py": (
        "reporting/spectral.py",
        "statistics/upperlimit.py",
        "integrations/xspec/fit.py",
        "integrations/xspec/session.py",
        "utils/provenance.py",
    ),
    "timing/binning.py": (
        "ogip/bins.py", "ogip/data.py", "ogip/lightcurve.py", "ogip/rebin.py",
        "ogip/xselect.py", "timing/blocks.py",
    ),
    "ogip/bins.py": ("ogip/base.py", "gti.py", "time.py", "ftools/xselect_mdb.py"),
    "integrations/xselect.py": (
        "integrations/libxselect.py", "ogip/events.py", "ogip/selection.py",
        "io/api.py", "io/events.py", "io/spectrum.py",
    ),
    "integrations/libxselect.py": ("ftools/xselect_mdb.py",),
    "ftools/xselect_mdb.py": ("ftools/xselect.mdb",),
    "ftools/fextract.py": ("ogip/events.py", "ogip/extract.py"),
    "ftools/ftselect.py": ("io/events.py",),
    "ftools/region.py": ("io/events.py", "ogip/selection.py"),
    "timing/fit.py": ("plotting/plotstyle.py", "reporting/timing.py"),
    "plotting/plotstyle.py": ("reporting/values.py",),
    "plotting/plot.py": ("plotting/libogip.py", "plotting/plotstyle.py"),
    "plotting/libogip.py": ("plotting/plotstyle.py",),
    "ogip/data.py": ("ogip/events.py", "ogip/lightcurve.py", "ogip/response.py", "ogip/spectrum.py"),
    "ogip/events.py": (
        "io/events.py", "io/lightcurve.py", "io/product.py", "ogip/bins.py", "ogip/extract.py",
        "ogip/lightcurve.py", "ogip/response.py", "ogip/selection.py", "ogip/spectrum.py",
        "ogip/xselect.py", "timing/duration.py",
    ),
    "ogip/xselect.py": (
        "ftools/ftselect.py", "ftools/region.py", "ftools/xselect_mdb.py", "io/events.py",
        "ogip/lightcurve.py", "ogip/selection.py", "ogip/spectrum.py",
    ),
    "timing/duration.py": ("plotting/libogip.py", "timing/timescale.py", "reporting/timing.py"),
    "ogip/extract.py": (
        "integrations/commands.py", "integrations/libxselect.py",
        "io/events.py", "io/lightcurve.py", "io/product.py", "io/spectrum.py",
        "ogip/lightcurve.py", "ogip/selection.py", "ogip/spectrum.py", "ogip/xselect.py",
    ),
    "ogip/rebin.py": (
        "integrations/commands.py", "integrations/libxselect.py", "io/events.py", "io/lightcurve.py",
        "ogip/bins.py", "ogip/selection.py",
    ),
    "ogip/lightcurve.py": ("io/lightcurve.py", "ogip/bins.py", "ogip/rebin.py", "ogip/validation.py"),
    "ogip/spectrum.py": (
        "integrations/heasoft_grouping.py", "io/product.py", "io/spectrum.py", "ogip/validation.py",
    ),
    "ogip/response.py": ("ftools/ftrbnrmf.py", "ogip/base.py", "ogip/validation.py"),
    "ogip/selection.py": ("gti.py", "ogip/base.py", "time.py"),
    "io/__init__.py": (
        "io/api.py", "io/events.py", "io/fits.py", "io/lightcurve.py", "io/product.py",
        "io/response.py", "io/spectrum.py",
    ),
    "io/api.py": (
        "io/events.py", "io/fits.py", "io/lightcurve.py", "io/response.py", "io/spectrum.py",
        "ogip/events.py", "ogip/lightcurve.py", "ogip/response.py", "ogip/spectrum.py",
    ),
    "io/events.py": ("io/fits.py",),
    "io/fits.py": ("ogip/base.py", "ogip/validation.py", "time.py"),
    "io/lightcurve.py": ("io/fits.py", "io/product.py"),
    "io/product.py": ("integrations/libxselect.py", "io/fits.py"),
    "io/response.py": ("io/fits.py", "ogip/response.py"),
    "io/spectrum.py": ("io/fits.py", "io/product.py"),
    "ogip/io/__init__.py": ("io/__init__.py",),
    "ogip/base.py": ("time.py",),
    "spectral/galactic.py": ("integrations/nhtot.py",),
    "ftools/grppha_hsp.py": ("io/api.py",),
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
