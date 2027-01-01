"""Expand source dependencies for pipeline cache fingerprints."""

import ast
from collections.abc import Iterable, Mapping
from functools import lru_cache
from hashlib import sha256
from types import MappingProxyType
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]

_SHARED = {
    "spectral/bxa_fit.py": (
        "integrations/xspec/predictive.py", "plotting/predictive.py", "spectral/spectrum_prep.py",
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
    "ogip/grouping.py": ("ogip/channels.py", "ogip/binning.py"),
    "integrations/xspec/prepare.py": ("ogip/channels.py", "spectral/parameters.py"),
    "spectral/fit.py": (
        "spectral/parameters.py",
        "reporting/spectral.py",
        "integrations/xspec/fit.py",
        "spectral/model_comparison.py",
        "settings.py",
    ),
    "integrations/xspec/fit.py": (
        "spectral/spectrum_prep.py",
        "integrations/xspec/prepare.py",
        "integrations/xspec/results.py",
        "integrations/xspec/products.py",
        "integrations/xspec/session.py",
        "plotting/plot.py",
    ),
    "integrations/heasoft_grouping.py": (
        "ogip/grouping.py", "ogip/channels.py",
        "integrations/heasoft.py",
    ),
    "workflows/pipeline.py": (
        "utils/provenance.py",
    ),
    "instruments/ep_reports.py": ("reporting/ep.py",),
    "reporting/ep.py": ("reporting/ta.py", "reporting/timing.py", "time.py"),
    "reporting/timing.py": ("reporting/values.py",),
    "reporting/ta.py": ("reporting/spectral.py", "photometry.py"),
    "reporting/spectral.py": ("reporting/values.py", "spectral/model_comparison.py", "spectral/parameters.py"),
    "reporting/xspec.py": ("reporting/values.py", "spectral/parameters.py"),
    "integrations/xspec/results.py": ("spectral/parameters.py", "reporting/xspec.py", "statistics/model_comparison.py"),
    "integrations/xspec/predictive.py": ("spectral/predictive.py", "integrations/xspec/results.py"),
    "spectral/predictive.py": ("statistics/_counts.py",),
    "plotting/predictive.py": ("plotting/plotstyle.py",),
    "integrations/xspec/products.py": ("utils/provenance.py", "integrations/xspec/session.py"),
    "workflows/products.py": ("utils/provenance.py", "workflows/lightcurve.py"),
    "workflows/lightcurve.py": (
        "io/fits.py", "ogip/lightcurve.py", "plotting/plotstyle.py", "timing/fit.py", "timing/morphology.py",
    ),
    "timing/morphology.py": ("utils/_units.py",),
    "reporting/tables.py": ("timing/fit.py", "timing/temporal_fit.py", "reporting/values.py", "utils/provenance.py"),
    "workflows/flux.py": (
        "utils/provenance.py",
        "spectral/parameters.py",
        "plotting/plotstyle.py",
    ),
    "timing/rebin_rs.py": (
        "ogip/bins.py",
    ),
    "workflows/source_analysis.py": (
        "utils/provenance.py", "workflows/joint_gti.py", "spectral/prepared.py",
    ),
    "workflows/joint_gti.py": ("gti.py", "io/gti.py", "spectral/parameters.py"),
    "io/gti.py": ("io/fits.py", "time.py"),
    "spectral/prepared.py": ("ogip/channels.py", "utils/_units.py"),
    "spectral/spectrum_prep.py": (
        "spectral/prepared.py",
        "spectral/parameters.py",
        "utils/_units.py",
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
        "timing/duration_inputs.py", "timing/duration_quantiles.py", "statistics/significance.py",
    ),
    "timing/duration_inputs.py": (
        "io/events.py", "io/fits.py", "io/lightcurve.py", "ogip/bins.py", "ogip/rebin.py",
    ),
    "timing/iterative.py": (
        "timing/duration_inputs.py", "timing/duration_quantiles.py", "timing/blocks.py",
    ),
    "spectral/upperlimit.py": (
        "spectral/chain_limits.py", "spectral/count_models.py", "spectral/limit_results.py",
        "spectral/likelihood.py", "spectral/sensitivity.py", "statistics/count_profile.py",
    ),
    "spectral/likelihood.py": (
        "spectral/count_data.py", "spectral/count_models.py", "spectral/limit_results.py",
        "spectral/parameters.py",
        "statistics/stacking.py", "statistics/model_comparison.py", "instruments/config.py",
    ),
    "spectral/count_data.py": (
        "spectral/prepared.py", "statistics/count_profile.py", "utils/provenance.py",
    ),
    "spectral/profiles.py": (
        "spectral/scan_inputs.py", "spectral/shapes.py", "statistics/profiles.py",
        "plotting/profiles.py",
    ),
    "spectral/shapes.py": ("utils/_units.py",),
    "spectral/scan_inputs.py": ("spectral/folding.py", "spectral/count_data.py"),
    "plotting/profiles.py": ("plotting/plotstyle.py",),
    "integrations/xspec/absorption.py": ("integrations/xspec/session.py", "utils/_units.py"),
    "spectral/count_models.py": ("spectral/folding.py", "integrations/xspec/session.py"),
    "spectral/folding.py": (
        "io/__init__.py", "ogip/channels.py", "spectral/parameters.py", "spectral/prepared.py",
        "utils/_units.py",
    ),
    "spectral/chain_limits.py": ("spectral/_posterior.py", "integrations/xspec/fit.py"),
    "spectral/limit_results.py": (
        "reporting/spectral.py", "statistics/count_profile.py", "utils/provenance.py",
        "plotting/plotstyle.py",
    ),
    "spectral/sensitivity.py": (
        "spectral/count_models.py", "spectral/limit_results.py", "statistics/count_profile.py",
        "settings.py",
    ),
    "statistics/stacking.py": ("statistics/profiles.py", "statistics/upperlimit.py", "utils/provenance.py"),
    "statistics/count_profile.py": ("statistics/upperlimit.py", "statistics/_counts.py"),
    "statistics/model_comparison.py": ("statistics/_counts.py",),
    "timing/_lag_counts.py": ("statistics/_counts.py",),
    "timing/binning.py": (
        "ogip/bins.py", "ogip/data.py", "ogip/lightcurve.py", "ogip/rebin.py",
        "ogip/xselect.py", "timing/blocks.py",
    ),
    "timing/hardness.py": ("statistics/model_comparison.py", "gti.py"),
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
    "timing/duration.py": (
        "plotting/libogip.py", "timing/timescale.py", "timing/iterative.py", "reporting/timing.py",
    ),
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
    "io/spectrum.py": ("io/fits.py", "io/product.py", "ogip/channels.py"),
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


@lru_cache(maxsize=8)
def stage_source_hashes(
    source: bytes, class_name: str, stages: tuple[str, ...],
) -> tuple[str, Mapping[str, str]]:
    """Hash direct stage handlers separately from all shared module bytes.

    Cache by source content, so an edit is visible even with identical size
    and mtime. Ambiguous or nonstandard dispatch keeps whole-file tracking.
    """
    classes = [node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == class_name]
    names = {f"_stage_{name}": name for name in stages}
    lines = source.splitlines(keepends=True)
    hashes = {}
    if len(classes) == 1:
        for node in classes[0].body:
            if not isinstance(node, ast.FunctionDef) or node.name not in names:
                continue
            name = names[node.name]
            if name in hashes or node.end_lineno is None:
                break
            start = (node.decorator_list[0] if node.decorator_list else node).lineno - 1
            hashes[name] = sha256(b"".join(lines[start:node.end_lineno])).hexdigest()
            # Keep the location relative to shared code, independent of body length.
            lines[start:node.end_lineno] = [b""] * (node.end_lineno - start)
            lines[start] = node.name.encode() + b"\n"
        else:
            if hashes.keys() == set(stages):
                return sha256(b"".join(lines)).hexdigest(), MappingProxyType(hashes)
    return sha256(source).hexdigest(), MappingProxyType({})
