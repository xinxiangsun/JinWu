"""Track the source modules used by continuous and prepared GBM analyses."""

from pathlib import Path

from jinwu.workflows.pipeline import module_source_path

_GBM = Path(__file__).resolve().parent
_RESPONSE = ("response_selection", "intervals", "product_times", "../detectors")
_FIT = ("fitting", "ogip", "response_selection")


def gbm_stage_sources(stage: str, *, prepared: bool = False) -> tuple[Path, ...]:
    """Return stage-specific code files without importing GDT, PyXspec or plotting backends."""
    from jinwu import time

    if prepared:
        modules = {
            "prepare": (*_RESPONSE, "ogip"),
            "response": _RESPONSE,
            "fit": _FIT,
        }
    else:
        modules = {
            "preflight": (),
            "coverage": ("coverage", "archive", "intervals", "../detectors"),
            "detectors": ("coverage", "../detectors"),
            "download": ("archive", "intervals", "../layout", "../detectors"),
            "windows": ("intervals",),
            "lightcurve": ("lightcurves", "tte", "intervals"),
            "spectra": ("extraction", "background", "intervals", "ogip", "tte"),
            "response": (*_RESPONSE, "response_generation", "response", "archive"),
            "fit": _FIT,
            "report": ("report", "fitting"),
        }
    files = [(_GBM / f"{name}.py").resolve() for name in ("products", *modules[stage])]
    if stage in {"prepare", "coverage", "download", "response"}:
        files.append(module_source_path(time))
    if stage in {"coverage", "download"}:
        from jinwu.utils import http, provenance
        files.extend((_GBM / "urls.py", module_source_path(http), module_source_path(provenance)))
    if stage in {"lightcurve", "spectra", "response", "fit"}:
        from jinwu.ogip.channels import energy_channel_mask

        files.append(module_source_path(energy_channel_mask))
    if stage == "fit":
        from jinwu import io
        from jinwu.spectral import upperlimit

        files.extend((module_source_path(io), module_source_path(upperlimit)))
    if stage == "lightcurve":
        from jinwu.plotting import plotstyle

        files.append(module_source_path(plotstyle))
    return tuple(files)
