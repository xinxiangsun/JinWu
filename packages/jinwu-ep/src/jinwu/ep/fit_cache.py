"""Stage-level reuse of immutable EP grouped spectra and candidate fits."""

from __future__ import annotations

from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from jinwu.integrations.xspec.fit import fit_prepared
from jinwu.spectral.spectrum_prep import PreparedSpectrum, prepare_spectra
from jinwu.utils.provenance import jsonable, write_json
from jinwu.workflows.pipeline import module_source_path

from .daily_state import run_product_stage

_PHA_PATHS = ("source_pha", "grouped_pha", "background_pha", "arf", "rmf", "rsp")


def prepared_spectrum(record):
    """Rehydrate a grouped spectrum with the paths used by the fit bindings."""
    fields = dict(record)
    for key in _PHA_PATHS:
        if fields.get(key) is not None:
            fields[key] = Path(fields[key])
    for key in ("energy_range_keV", "group_channel_range", "group_target_bins", "manual_channel_range"):
        if fields.get(key) is not None:
            fields[key] = tuple(fields[key])
    return PreparedSpectrum(**fields)


def prepare_wxt_cached(catalog, config, destination, *, group_min=None):
    """Prepare this WXT PHA once and verify the result before reusing it."""
    bundle, = catalog.bundles
    files = [entry.path for role in _PHA_PATHS if (entry := getattr(bundle, role, None)) is not None]

    def operation(attempt):
        result = prepare_spectra(catalog, outdir=attempt, config=config, group_min=group_min)
        if not result.spectra or not result.spectra[0].ready:
            detail = "; ".join(result.diagnostics) or "unknown preparation failure"
            raise RuntimeError(f"Unable to prepare WXT spectrum: {detail}")
        write_json(attempt / "prepared.json", result.spectra[0])

    report = run_product_stage(
        destination, inputs=files, code=(Path(__file__), module_source_path(prepare_spectra)),
        settings={"spectrum": config.spectrum if config else bundle.spectrum_config, "group_min": group_min,
                  "preset_group_min": config.group_min_counts if config else None,
                  "band_keV": config.energy_range_keV if config else None,
                  "timeout": config.execution.command_timeout_s if config else None},
        report_name="prepared.json", operation=operation,
    )
    return prepared_spectrum(json.loads(report.read_text()))


def _fit_candidate(cache_root, prepared, *, outdir, **options):
    """Reuse the XSPEC transaction when its effective spectrum and settings agree."""
    # A zero host column leaves its redshift inactive.
    # APEC emission and absorption are explicitly fixed at zero by fit_prepared.
    expression = options["model_name"].lower().replace("(", "*").replace(")", "*").replace("+", "*")
    names = {name.strip() for name in expression.split("*")}
    redshifted = {name for name in names if name.startswith("z")}
    if not redshifted or (redshifted == {"ztbabs"} and options["intrinsic_nh_mode"] == "zero"):
        options["redshift"] = 0.0
    if hasattr(prepared, "spectra"):
        spectra = tuple(prepared.spectra)
    else:
        spectra = (prepared,) if isinstance(prepared, PreparedSpectrum) else tuple(prepared)
    paths = list(dict.fromkeys(
        Path(path) for spec in spectra for role in _PHA_PATHS if (path := getattr(spec, role, None)) is not None
    ))
    identity = {
        "spectra": [
            {key: getattr(spec, key, None) for key in (*_PHA_PATHS, "energy_range_keV", "group_channel_range", "channel_rule")}
            for spec in spectra
        ],
        "options": options,
    }
    if "apec" in names:
        # XSPEC can use an explicit AtomDB override set by the notebook or its startup.
        import xspec
        from jinwu.integrations.xspec.session import xspec_session

        with xspec_session():
            apx = options.get("apec_root") or xspec.Xset.getModelString("APECROOT")
        files = {}
        if apx:
            for kind in ("line", "coco"):
                path = Path(f"{apx}_{kind}.fits").expanduser()
                if path.is_file():
                    stat = path.stat()
                    files[str(path.resolve())] = (stat.st_size, stat.st_mtime_ns)
        identity["atomdb"] = {"root": str(apx or ""), "files": files}
    key = sha256(json.dumps(jsonable(identity), sort_keys=True).encode()).hexdigest()[:24]

    def operation(destination):
        raw = fit_prepared(prepared, outdir=destination, **options)
        write_json(destination / "candidate.json", raw)

    result_path = run_product_stage(
        cache_root / key, inputs=paths, code=(Path(__file__), module_source_path(fit_prepared)),
        settings=identity, report_name="candidate.json", operation=operation,
    )
    result = json.loads(result_path.read_text())
    if original := result.get("fit_products", {}).get("result_json"):
        # Comparison updates its own metrics and summary alongside other models.
        # The cached XSPEC replay and raw fit report are immutable.
        result["fit_products"]["result_json"] = str(Path(outdir) / Path(original).name)
    return result


def candidate_fitter(cache_root):
    """Build the optional fitter used by EPTA comparisons."""
    return partial(_fit_candidate, Path(cache_root))
