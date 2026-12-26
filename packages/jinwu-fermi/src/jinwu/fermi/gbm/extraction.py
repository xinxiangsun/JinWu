"""Detector PHA and background extraction from continuous TTE data."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from jinwu.instruments.config import GBM, GBMAnalysisConfig
from jinwu.ogip.channels import ChannelRule
from jinwu.workflows.pipeline import PipelineStatus, StageResult

from .background import (
    GBMBackgroundSummary, _ensure_gdt_polynomial_basis, _select_polynomial_background,
    integrate_background_interval,
)
from .intervals import _validate_intervals
from .ogip import _find_ogip_table
from .products import write_product
from .tte import tte_channel_range

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GBMSpectralProducts:
    """One detector's OGIP products generated from continuous TTE data."""

    detector: str
    source_pha: Path
    background_bak: Path
    source_ranges_met: tuple[tuple[float, float], ...]
    energy_range_keV: tuple[float, float]
    background: GBMBackgroundSummary
    background_variants: Mapping[int, Path] = field(default_factory=dict)


def _write_gbm_spectrum(product, path: Path, *, poisson_errs: bool) -> None:
    """Write count spectra with the same channel and error conventions on GDT 2.1 and 2.2."""
    from inspect import signature

    if "poisson_errs" in signature(product.write).parameters:
        product.write(path.parent, filename=path.name, poisson_errs=poisson_errs, overwrite=True)
        return

    # Before 2.2.3 the BAK writer only supported rates. Reuse GDT's integer
    # PHA count encoding and carry the fitted uncertainties in counts.
    from astropy.io import fits
    from gdt.core.pha import Pha

    spectrum = Pha._spectrum_table(product)
    if not poisson_errs:
        error = fits.Column(name="STAT_ERR", format="E", unit="count", array=product.data.count_uncertainty)
        spectrum = fits.BinTableHDU.from_columns(
            [spectrum.columns["CHANNEL"], spectrum.columns["COUNTS"], error], header=spectrum.header,
        )
    spectrum.header.remove("POISERR", ignore_missing=True)
    spectrum.header.update(HDUCLAS3="COUNT", POISSERR=poisson_errs, TELESCOP="GLAST", INSTRUME="GBM")
    if product.trigtime is None:
        # GDT 2.1 otherwise tries to annotate nonexistent TZERO columns.
        gti = fits.BinTableHDU.from_columns([
            fits.Column(name="START", format="D", unit="s", array=product.gti.low_edges()),
            fits.Column(name="STOP", format="D", unit="s", array=product.gti.high_edges()),
        ], header=product.headers["GTI"])
    else:
        gti = product._gti_table()
    primary = fits.PrimaryHDU(header=product.headers["PRIMARY"])
    fits.HDUList([primary, spectrum, product._ebounds_table(), gti]).writeto(path, overwrite=True, checksum=True)


def extract_gbm_spectral_products(
    tte_paths: Sequence[str | Path],
    *,
    detector: str,
    source_ranges_met: Sequence[tuple[float, float]],
    background_ranges_met: Sequence[tuple[float, float]],
    energy_range_keV: tuple[float, float],
    output_dir: str | Path,
    background_bin_s: float = 4.0,
    channel_rule: ChannelRule = GBM.default_spectrum.channel_rule,
) -> GBMSpectralProducts:
    """Create one OGIP PHA/BAK pair from TTE with local polynomial background.

    This function intentionally handles one detector and one continuous source
    segment.  Callers that have disjoint GBM coverage must call it per segment
    and retain separate responses, rather than silently bridging a gap.
    Bin all native channels before selecting the analysis band, retaining
    coincident events and their dead time. Source exposure uses the requested
    interval; background bins retain their event-based time origin.
    """
    ranges = tuple(_validate_intervals(source_ranges_met))
    background_ranges = tuple(_validate_intervals(background_ranges_met))
    if not ranges:
        raise ValueError("source_ranges_met must contain at least one interval")
    if len(ranges) != 1:
        raise ValueError("extract one continuous GBM coverage segment at a time")
    if not background_ranges:
        raise ValueError("background_ranges_met must contain at least one interval")
    e_min, e_max = (float(value) for value in energy_range_keV)
    if not 0.0 < e_min < e_max:
        raise ValueError("energy_range_keV must be a positive increasing pair")
    if float(background_bin_s) <= 0:
        raise ValueError("background_bin_s must be positive")
    # Continuous GBM MET is of order 1e8 s.  Normalize the polynomial basis
    # before fitting so order-1/2 normal matrices are well conditioned; this
    # is an in-process compatibility patch and never edits the installed GDT
    # package.
    _ensure_gdt_polynomial_basis()
    paths = [Path(path).expanduser().resolve() for path in tte_paths]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("all TTE paths must exist before spectrum extraction")
    from gdt.core.binning.unbinned import bin_by_edges, bin_by_time
    from gdt.missions.fermi.gbm.tte import GbmTte

    ttes = [GbmTte.open(path) for path in paths]
    tte = ttes[0] if len(ttes) == 1 else GbmTte.merge(ttes, force_unique=False)
    first, last = tte_channel_range(tte.ebounds, (e_min, e_max), rule=channel_rule)
    outdir = Path(output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    # PhotonList.to_pha/slice_time/slice_energy merge by TIME alone. Binning
    # first preserves all event rows and includes out-of-band dead time.
    source_pha = tte.to_phaii(bin_by_edges, np.asarray(ranges[0])).to_pha(
        channel_range=(first, last)
    )
    source_name = f"gbm_{detector}_source.pha"
    _write_gbm_spectrum(source_pha, outdir / source_name, poisson_errs=True)
    fit_start = min(start for start, _ in background_ranges)
    fit_stop = max(stop for _, stop in background_ranges)
    grid = tte.data.channel_slice(first, last).time_slice(
        fit_start, fit_stop
    ).time_range
    if grid is None or grid[1] <= grid[0]:
        raise ValueError("background fitting requires events at distinct times in the analysis band")
    phaii = tte.to_phaii(
        bin_by_time,
        float(background_bin_s),
        tstart=grid[0],
        tstop=grid[1],
    ).slice_energy((tte.ebounds.low_edges()[first], tte.ebounds.high_edges()[last]))
    fitter, summary = _select_polynomial_background(
        phaii,
        background_ranges,
        background_bin_s=float(background_bin_s),
    )
    bak = integrate_background_interval(fitter, ranges[0])
    background_name = f"gbm_{detector}_background.bak"
    _write_gbm_spectrum(bak, outdir / background_name, poisson_errs=False)
    background_variants: dict[int, Path] = {}
    # Materialize only models that passed the residual gate and were within
    # one standard error of the best predictive score.  The fit stage will
    # run the same response-aware profile for each available variant and
    # retain the most conservative upper bound.
    for order, candidate_fitter in summary.candidate_fitters.items():
        if int(order) == int(summary.polynomial_order):
            continue
        variant = integrate_background_interval(candidate_fitter, ranges[0])
        variant_name = f"gbm_{detector}_background_order{int(order)}.bak"
        _write_gbm_spectrum(variant, outdir / variant_name, poisson_errs=False)
        background_variants[int(order)] = outdir / variant_name
    return GBMSpectralProducts(
        detector=str(detector).lower(),
        source_pha=outdir / source_name,
        background_bak=outdir / background_name,
        source_ranges_met=ranges,
        energy_range_keV=(e_min, e_max),
        background=summary,
        background_variants=background_variants,
    )


def write_spectra(
    context: Mapping[str, StageResult], *, workspace: Path, analysis: GBMAnalysisConfig,
    channel_rule: ChannelRule,
) -> StageResult:
    """Extract each detector spectrum and retain fitted background diagnostics."""
    _ensure_gdt_polynomial_basis()
    windows_data = context["windows"].data
    seg = tuple(windows_data["segment_met"])
    selection = context["detectors"].data
    tte_by_det = context["download"].data["tte"]
    spectra_dir = workspace / "spectra"
    spectra_dir.mkdir(parents=True, exist_ok=True)
    from astropy.io import fits

    per_detector: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []
    for det in tuple(selection["all_detectors"]):
        kind = "nai" if det in selection["nai"] else "bgo"
        band = analysis.nai_band_keV if kind == "nai" else analysis.bgo_band_keV
        windows = [
            tuple(window)
            for window in windows_data["per_detector"][det]["background_windows_met"]
        ]
        try:
            products = extract_gbm_spectral_products(
                tte_by_det[det],
                detector=det,
                source_ranges_met=[seg],
                background_ranges_met=windows,
                energy_range_keV=band,
                output_dir=spectra_dir, channel_rule=channel_rule,
            )
            with fits.open(products.source_pha, memmap=False) as hdul:
                pha_hdu = _find_ogip_table(
                    hdul,
                    required_columns={"COUNTS"},
                    preferred_names=("SPECTRUM", "PHA"),
                )
                pha_names = {
                    str(name).upper(): name
                    for name in (pha_hdu.data.names or ())
                }
                counts_total = float(
                    np.sum(np.asarray(pha_hdu.data[pha_names["COUNTS"]], dtype=float))
                )
        except Exception as exc:
            warnings_list.append(
                f"det_{det}:spectrum_failed:{type(exc).__name__}:{exc}"
            )
            logger.warning("detector %s spectrum extraction failed: %s", det, exc)
            continue
        # Zero source counts are a valid Poisson non-detection. Preserve the
        # PHA/BAK pair so the response-aware upper-limit stage can use it;
        # attach a review flag instead of discarding the detector.
        if counts_total <= 0.0:
            warnings_list.append(f"det_{det}:zero_source_counts")
            logger.warning("detector %s: zero source counts; retaining for upper limit", det)
        per_detector[det] = {
            "kind": kind,
            "band_keV": list(band), "channel_rule": channel_rule,
            "pha": str(products.source_pha),
            "bak": str(products.background_bak),
            "background": {
                "polynomial_order": products.background.polynomial_order,
                "aicc": products.background.aicc,
                "bin_size_s": products.background.bin_size_s,
                "n_parameters": products.background.n_parameters,
                "n_observations": products.background.n_observations,
                "model_selection": products.background.model_selection,
                "residual_validation": products.background.residual_validation,
                "candidate_scores": dict(products.background.candidate_scores),
                "candidate_standard_errors": dict(
                    products.background.candidate_standard_errors
                ),
                "qualified_orders": list(products.background.qualified_orders),
            },
            "background_variants": {
                str(order): str(path)
                for order, path in products.background_variants.items()
            },
            "source_counts_total": counts_total,
            "zero_source_counts": bool(counts_total <= 0.0),
        }
    # Only a complete extraction failure prevents the response/fitting
    # stages. An all-zero but structurally valid PHA remains useful for a
    # non-detection upper bound and carries its warning in the manifest.
    if not per_detector:
        return StageResult(
            PipelineStatus.NEEDS_REVIEW,
            data={"warnings": tuple(warnings_list)},
            message="no detector produced a valid source/background spectrum",
        )
    payload = {"segment_met": list(seg), "per_detector": per_detector, "warnings": tuple(warnings_list)}
    out = write_product(workspace / "spectra.json", payload)
    return StageResult(outputs={"spectra": str(out), "spectra_dir": str(spectra_dir)}, data=payload)
