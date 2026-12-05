"""Convert a trusted JinWu 0.3 pickle into a new file with current class paths."""
from __future__ import annotations

import argparse
from importlib import import_module
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

# Keep compatibility local to this offline command. Python imports elsewhere use
# the installed domain modules and never register synthetic modules in sys.modules.
_OWNERS = {
    "jinwu.core.time": ("time",),
    "jinwu.core.settings": ("settings",),
    "jinwu.core.config": ("settings", "instruments.config"),
    "jinwu.core.base": ("ogip.base",),
    "jinwu.core.data": ("ogip.data",),
    "jinwu.core.datasets": ("ogip.datasets",),
    "jinwu.core.ogip": ("ogip.validation",),
    "jinwu.core.io": ("ogip.io",),
    "jinwu.core.gti": ("gti", "ogip.operations"),
    "jinwu.core.units": ("photometry",),
    "jinwu.core.instruments": ("instruments.base", "instruments.ep"),
    "jinwu.core.ops": ("timing.binning", "timing.timescale", "ogip.operations", "integrations.commands"),
    "jinwu.core.timescale": ("timing.timescale",),
    "jinwu.core.fit": (
        "timing.fit", "spectral.fit", "spectral.model_comparison",
        "integrations.xspec.fit", "integrations.xspec.results",
    ),
    "jinwu.core.bxa_fit": ("spectral.bxa_fit",),
    "jinwu.core.spectrum_prep": ("spectral.spectrum_prep",),
    "jinwu.core.pipeline": ("workflows.pipeline",),
    "jinwu.core.products": (
        "workflows.products", "integrations.xspec.products", "utils.provenance", "instruments.ep_reports",
    ),
    "jinwu.core.source_analysis": ("workflows.source_analysis",),
    "jinwu.core.upperlimit": ("statistics.upperlimit", "spectral.upperlimit"),
    "jinwu.core.temporal_fit": ("timing.temporal_fit",),
    "jinwu.core.plotpanel": ("plotting.plotpanel",),
    "jinwu.core.galactic": ("spectral.galactic",),
    "jinwu.physics.galactic": ("spectral.galactic",),
    "jinwu.core.docker": ("integrations.docker",),
    "jinwu.core.lf": ("lf.detectability",),
    "jinwu.core.redshift": ("lf.redshift", "lf.legacy_redshift"),
    "jinwu.core.grouping": ("ogip.grouping",),
    "jinwu.core.heasoft": ("integrations.heasoft",),
    "jinwu.core.heasoft_grouping": ("integrations.heasoft_grouping",),
    "jinwu.core.host": ("localization.host",),
    "jinwu.core.model_comparison": ("statistics.model_comparison",),
    "jinwu.core.plot": ("plotting.plot",),
    "jinwu.core.plotstyle": ("plotting.plotstyle",),
    "jinwu.core.provenance": ("utils.provenance",),
    "jinwu.core.rebin_rs": ("timing.rebin_rs",),
    "jinwu.core.significance": ("statistics.significance",),
    "jinwu.core.skymap": ("localization.skymap",),
    "jinwu.core.transient": ("plotting.transient",),
    "jinwu.core.xselect": ("integrations.xselect",),
    "jinwu.core.xspec_session": ("integrations.xspec.session",),
    "jinwu.core.utils": (
        "physics.basic", "statistics.significance", "utils.compression", "timing.binning",
        "integrations.nhtot", "plotting.plotstyle", "integrations.xspec.results",
    ),
    "jinwu.background": ("lf.backprior",),
    "jinwu.background.backprior": ("lf.backprior",),
    "jinwu.lightcurve": ("lf.lcfake", "lf.trigger"),
    "jinwu.lightcurve.lcfake": ("lf.lcfake",),
    "jinwu.lightcurve.trigger": ("lf.trigger",),
    "jinwu.lightcurve.duration": ("lf.trigger", "statistics.significance"),
    "jinwu.timing.trigger": ("lf.trigger",),
    "jinwu.spectrum": ("lf.specfake",),
    "jinwu.spectrum.specfake": ("lf.specfake",),
}


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "jinwu.core.utils":
            if name == "generate_download_url":
                return super().find_class("jinwu.fermi.gbm.urls", name)
            if name in {"BackgroundSimple", "LightcurveSNREvaluator", "TriggerDecider"}:
                return super().find_class("jinwu.lf.trigger", name)
        owners = _OWNERS.get(module)
        if owners is None:
            return super().find_class(module, name)
        for owner in owners:
            canonical = import_module(f"jinwu.{owner}")
            if hasattr(canonical, name):
                return getattr(canonical, name)
        raise pickle.UnpicklingError(f"Unknown historical JinWu object: {module}.{name}")


def convert_pickle(source: Path, destination: Path) -> None:
    """Write one trusted pickle under current class paths. Require a new destination."""
    if destination.exists():
        raise FileExistsError(destination)
    with source.open("rb") as stream:
        obj = _LegacyUnpickler(stream).load()
        if stream.read(1):
            raise ValueError("Expected one pickle object without trailing data")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        tmp = Path(output.name)
    try:
        with tmp.open("wb") as stream:
            pickle.dump(obj, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.link(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert_pickle(args.source, args.destination)
