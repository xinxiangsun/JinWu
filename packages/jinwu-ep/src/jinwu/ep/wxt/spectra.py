"""WXT OGIP product checks, ON/OFF counts and time-resolved spectra."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from astropy.io import fits
import numpy as np

from jinwu.instruments import DataFile, Manifest, SpectrumBundle
from jinwu.instruments.config import InstrumentConfig
from jinwu.statistics.significance import li_ma_snr
from jinwu.workflows.pipeline import StageResult

from .observation import WXTObservationFiles


@dataclass(frozen=True, slots=True)
class TimeResolvedSegment:
    index: int
    start: float
    stop: float
    n_on: float
    n_off: float
    alpha: float
    net_counts: float
    significance: float
    fit_eligible: bool = True
    original_intervals: tuple[tuple[float, float], ...] = ()
    original_counts: tuple[tuple[int, int], ...] = ()


def _fits_extension(hdul: fits.HDUList, preferred: str):
    try:
        return hdul[preferred]
    except KeyError:
        return hdul[1]


def _write_event_scaling(path: Path, backscal: float, exposure_sum: float) -> None:
    with fits.open(path, mode="update", memmap=False) as hdul:
        event_hdu = _fits_extension(hdul, "EVENTS")
        for header in (hdul[0].header, event_hdu.header):
            header["BACKSCAL"] = (float(backscal), "Jinwu source/background scale proxy")
            header["JWEXPSUM"] = (float(exposure_sum), "Exposure-map sum in extraction region")
            header["JWBKSMTH"] = ("EXPMAP_RATIO", "Jinwu BACKSCAL metadata method")
            header.add_history("Jinwu event BACKSCAL is ratio metadata, not an OGIP PHA area.")
        hdul.flush()


def _pha_values(path: Path) -> tuple[float, float]:
    with fits.open(path, memmap=False) as hdul:
        header = _fits_extension(hdul, "SPECTRUM").header
        exposure = float(header.get("EXPOSURE", 0.0))
        backscal = float(header.get("BACKSCAL", 0.0))
    if not np.isfinite([exposure, backscal]).all() or exposure <= 0 or backscal <= 0:
        raise ValueError(f"PHA has invalid EXPOSURE/BACKSCAL: {path}")
    return exposure, backscal


def _set_pha_backscal(path: Path, value: float) -> None:
    with fits.open(path, mode="update", memmap=False) as hdul:
        header = _fits_extension(hdul, "SPECTRUM").header
        header["BACKSCAL"] = (float(value), "Exposure-map matched background scaling")
        header.add_history("Jinwu adjusted BACKSCAL from source/background exposure-map ratio.")
        hdul.flush()


def _finalize_pha_pair(
    source: Path,
    background: Path,
    *,
    alpha: float,
    rmf: Path,
    arf: Path,
    alpha_rtol: float,
    exposure_rtol: float,
) -> tuple[Path, Path, Path, Path]:
    src_exp, src_backscal = _pha_values(source)
    bkg_exp, _ = _pha_values(background)
    if not np.isclose(src_exp, bkg_exp, rtol=exposure_rtol, atol=1e-6):
        raise ValueError(
            f"Source/background PHA exposures differ: {src_exp} vs {bkg_exp}"
        )
    _set_pha_backscal(background, src_backscal / alpha)

    staged_rmf = source.parent / rmf.name
    staged_arf = source.parent / arf.name
    for original, staged in ((rmf, staged_rmf), (arf, staged_arf)):
        if original.resolve() != staged.resolve():
            shutil.copy2(original, staged)
    with fits.open(source, mode="update", memmap=False) as hdul:
        header = _fits_extension(hdul, "SPECTRUM").header
        header["BACKFILE"] = background.name
        header["RESPFILE"] = staged_rmf.name
        header["ANCRFILE"] = staged_arf.name
        hdul.flush()

    src_exp, src_backscal = _pha_values(source)
    bkg_exp, bkg_backscal = _pha_values(background)
    alpha_counts = (src_exp / bkg_exp) * (src_backscal / bkg_backscal)
    if not np.isclose(alpha_counts, alpha, rtol=alpha_rtol, atol=0.0):
        raise ValueError(f"PHA alpha mismatch: expected {alpha}, reconstructed {alpha_counts}")
    for path in (source, background, staged_rmf, staged_arf):
        with fits.open(path, memmap=False):
            pass
    return source, background, staged_rmf, staged_arf


def _pha_total_counts(
    path: Path, pi_range: tuple[int, int] | None = None, *, native: bool = False,
) -> int:
    with fits.open(path, memmap=False) as hdul:
        spectrum = _fits_extension(hdul, "SPECTRUM")
        data = spectrum.data
        if data is None or "COUNTS" not in data.names:
            raise ValueError(f"PHA lacks COUNTS: {path}")
        if native:
            header = spectrum.header
            if (not header.get("POISSERR") or str(header.get("HDUCLAS2", "")).upper() == "NET"
                    or header.get("AREASCAL", 1) != 1 or {"BACKSCAL", "AREASCAL"}.intersection(data.names)):
                raise ValueError(f"Native ON/OFF test requires raw Poisson counts with scalar scaling: {path}")
            if pi_range is None or str(header.get("CHANTYPE", "")).upper() != "PI":
                raise ValueError(f"Native ON/OFF test requires a defined PI selection: {path}")
        counts = np.asarray(data["COUNTS"])
        if pi_range is not None:
            if "CHANNEL" not in data.names:
                raise ValueError(f"PHA lacks CHANNEL for band count check: {path}")
            channels = np.asarray(data["CHANNEL"], dtype=int)
            lo, hi = pi_range
            selected = (channels >= lo) & (channels <= hi)
            if native and (not np.array_equal(channels[selected], np.arange(lo, hi + 1))
                           or ("QUALITY" in data.names and np.any(data["QUALITY"][selected] != 0))):
                raise ValueError(f"Missing or bad PI channels in the counting band: {path}")
            counts = counts[selected]
        if (not counts.size or not np.isfinite(counts).all()
                or (counts < 0).any() or (counts != np.rint(counts)).any()):
            raise ValueError(f"Expected raw nonnegative integer counts in {path}")
        return int(counts.sum())


def _count_statistics(n_on: float, n_off: float, alpha: float) -> dict[str, float]:
    """Local signed Li & Ma (1983, Eq. 17) significance for one ON/OFF pair."""
    return {"n_on": n_on, "n_off": n_off, "alpha": alpha, "net_counts": n_on - alpha * n_off,
            "significance": li_ma_snr(n_on, n_off, alpha, signed=True)}


def _event_interval_count(path: Path, start: float, stop: float) -> int:
    times = _event_times(path)
    return int(np.count_nonzero((times >= start) & (times <= stop)))


def _validate_ogip_bundle(
    source: Path,
    background: Path,
    rmf: Path,
    arf: Path,
    *,
    fit_energy_range_keV: tuple[float, float],
) -> dict[str, Any]:
    with fits.open(source, memmap=False) as src_hdul:
        src_hdu = _fits_extension(src_hdul, "SPECTRUM")
        src_data = src_hdu.data
        if src_data is None or "CHANNEL" not in src_data.names:
            raise ValueError(f"Source PHA lacks CHANNEL: {source}")
        channels = np.asarray(src_data["CHANNEL"], dtype=int)
        header = src_hdu.header
        for keyword, expected in (
            ("BACKFILE", background.name),
            ("RESPFILE", rmf.name),
            ("ANCRFILE", arf.name),
        ):
            if str(header.get(keyword, "")).strip() != expected:
                raise ValueError(f"{source.name} has invalid {keyword}: {header.get(keyword)!r}")

    from jinwu.io import read_arf, read_pha, read_rmf
    from jinwu.ogip.validation import check_response_compatibility

    response = read_rmf(rmf)
    area = read_arf(arf)
    result = check_response_compatibility(read_pha(source), response, arf=area)
    if not result.ok:
        raise ValueError(f"Incompatible WXT response: {result.errors()}")
    if not (np.array_equal(channels, response.channel)
            and np.array_equal(channels, fits.getdata(background, "SPECTRUM")["CHANNEL"])):
        raise ValueError("WXT ON/OFF PHA and RMF EBOUNDS must have identical CHANNEL grids")
    arf_bounds = (float(area.energ_lo[0]), float(area.energ_hi[-1]))
    fit_lo, fit_hi = fit_energy_range_keV
    if arf_bounds[0] > fit_lo or arf_bounds[1] < fit_hi:
        raise ValueError(f"ARF range {arf_bounds} does not cover fit range {fit_energy_range_keV}")
    return {
        "pha_channels": int(channels.size), "rmf_channel_check": True,
        "arf_rmf_incident_bins": len(area.energ_lo), "arf_energy_range_keV": arf_bounds,
    }


def event_pi_ranges(rmf: Path, extraction) -> dict[str, tuple[int, int]]:
    """Resolve inclusive WXT PI limits from RMF EBOUNDS at stored precision."""
    from jinwu.ogip.channels import channel_mask_for_band

    ranges = {}
    with fits.open(rmf) as response:
        ebounds = response["EBOUNDS"]
        for name, band in extraction.bands.items():
            selected = channel_mask_for_band(ebounds, band.energy_range_keV, rule=extraction.channel_rule)
            channels = ebounds.data["CHANNEL"][selected]
            limits = int(channels[0]), int(channels[-1])
            if band.pi_range is not None and tuple(band.pi_range) != limits:
                raise ValueError(f"WXT {name}: configured PI {band.pi_range} disagrees with EBOUNDS {limits}")
            ranges[name] = limits
    if {"soft", "hard"} <= ranges.keys():
        lo, stop = ranges["soft"]
        start, hi = ranges["hard"]
        if stop + 1 != start or (lo, hi) != ranges["full"]:
            raise ValueError("WXT soft and hard PI ranges must partition the full band without gaps or overlaps")
    return ranges


def _event_times(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        data = _fits_extension(hdul, "EVENTS").data
        if data is None or "TIME" not in data.names:
            raise ValueError(f"Event file lacks TIME: {path}")
        return np.asarray(data["TIME"], dtype=float)


def _count_interval(times: np.ndarray, start: float, stop: float, *, final: bool = False) -> int:
    side = "right" if final else "left"
    left = int(np.searchsorted(times, start, side="left"))
    right = int(np.searchsorted(times, stop, side=side))
    return max(right - left, 0)


def merge_bayesian_blocks_for_spectra(
    edges: Sequence[float], source_times: Sequence[float], background_times: Sequence[float],
    *, alpha: float, t_start: float, t_stop: float, minimum_net_counts: float,
    minimum_significance: float, minimum_source_counts: int | None = None,
    strict_thresholds: bool = False,
    valid_intervals: Sequence[tuple[float, float]] | None = None,
) -> list[TimeResolvedSegment]:
    """Merge adjacent blocks without crossing GTIs; retain inadequate intervals.

    With ``minimum_source_counts`` supplied, the count gate uses raw source
    photons. Strict gates use ``>`` for both counts and signed Li & Ma Eq. 17
    significance. A weak remainder joins its preceding segment and the result
    is checked again, merging backwards if needed. Original intervals/counts
    remain attached; a whole live interval still failing is ``fit_eligible=False``.
    The legacy net-count/inclusive contract is retained when the new options
    are omitted. Reference: Li & Ma (1983), ApJ 272, 317, Eq. 17.
    """
    if not np.isfinite([alpha, t_start, t_stop]).all() or alpha <= 0 or t_stop <= t_start:
        raise ValueError("Positive alpha and finite increasing time bounds are required")
    src = np.sort(np.asarray(source_times, dtype=float))
    bkg = np.sort(np.asarray(background_times, dtype=float))
    boundaries = np.asarray(edges, dtype=float)
    boundaries = boundaries[np.isfinite(boundaries)]
    intervals = valid_intervals if valid_intervals is not None else [(t_start, t_stop)]
    result = []
    for live_start, live_stop in intervals:
        lo, hi = max(t_start, float(live_start)), min(t_stop, float(live_stop))
        if hi <= lo:
            continue
        clipped = np.unique(np.r_[lo, boundaries[(boundaries > lo) & (boundaries < hi)], hi])
        groups = []
        pending = []

        def make_segment(parts):
            n_on = float(sum(item[2] for item in parts))
            n_off = float(sum(item[3] for item in parts))
            statistics = _count_statistics(n_on, n_off, alpha)
            snr = statistics["significance"]
            count = n_on if minimum_source_counts is not None else statistics["net_counts"]
            threshold = minimum_source_counts if minimum_source_counts is not None else minimum_net_counts
            eligible = (count > threshold and snr > minimum_significance) if strict_thresholds else (
                count >= threshold and snr >= minimum_significance)
            return TimeResolvedSegment(index=0, start=parts[0][0], stop=parts[-1][1],
                **statistics,
                fit_eligible=bool(eligible), original_intervals=tuple((x[0],x[1]) for x in parts),
                original_counts=tuple((x[2],x[3]) for x in parts))

        for index, (left, right) in enumerate(zip(clipped[:-1], clipped[1:])):
            final = index == len(clipped)-2
            pending.append((float(left), float(right),
                _count_interval(src, left, right, final=final),
                _count_interval(bkg, left, right, final=final)))
            if make_segment(pending).fit_eligible:
                groups.append(pending)
                pending = []
        if pending:
            if groups:
                pending = groups.pop() + pending
                while groups and not make_segment(pending).fit_eligible:
                    pending = groups.pop() + pending
            groups.append(pending)
        for parts in groups:
            segment = make_segment(parts)
            if minimum_source_counts is None and not strict_thresholds and not segment.fit_eligible:
                continue
            segment = replace(segment, index=len(result))
            result.append(segment)
    return result


def build_wxt_spectrum_manifest(
    *,
    source: Path,
    background: Path,
    arf: Path,
    rmf: Path,
    obsid: str | None,
    detector: str,
    source_id: str,
    layout: str,
    provenance: str,
    datafile_detector: str | None = None,
) -> Manifest:
    """Build the single-bundle WXT manifest shared by pipeline and TA prep."""
    identities = dict(obsid=obsid, detector=datafile_detector, source_id=source_id)
    files = [
        DataFile(Path(source), "source_pha", provenance, "EP", "WXT", **identities),
        DataFile(Path(background), "background_pha", provenance, "EP", "WXT", **identities),
        DataFile(Path(arf), "arf", provenance, "EP", "WXT", **identities),
        DataFile(Path(rmf), "rmf", provenance, "EP", "WXT", **identities),
    ]
    bundle = SpectrumBundle(
        *files, module=None, obsid=obsid, detector=detector, source_id=source_id,
    )
    return Manifest(
        root=Path(source).parent, mission="EP", instrument="WXT", layout=layout,
        obsid=obsid, detector=detector, files=files, bundles=[bundle],
    )


def native_spectrum(files: WXTObservationFiles, config: InstrumentConfig) -> StageResult:
    """Register and validate the source spectrum delivered in the input directory.

    This product is intentionally not rewritten: its background scaling and
    response links belong to the upstream WXT pipeline and must remain
    distinguishable from Jinwu's T100/T90 re-extractions.
    """
    source = files.pipeline_source_pha
    background = files.pipeline_background_pha
    if source is None or background is None:
        return StageResult(data={"status": "missing_inputs", "reason":
            "No complete native source/background PHA bundle; use event re-extraction when available"})
    source_exp, source_backscal = _pha_values(source)
    background_exp, background_backscal = _pha_values(background)
    alpha_counts = (source_exp / background_exp) * (source_backscal / background_backscal)
    if not np.isfinite(alpha_counts) or alpha_counts <= 0.0:
        raise ValueError(f"Input pipeline PHA has invalid reconstructed alpha: {alpha_counts}")
    response_checks = _validate_ogip_bundle(
        source,
        background,
        files.rmf,
        files.arf,
        fit_energy_range_keV=(
            config.spectrum.fit_energy_range_keV or config.energy_range_keV
        ),
    )
    with fits.open(source, memmap=False) as hdul:
        gti = hdul["GTI"].data if "GTI" in hdul else None
        start = float(np.min(gti["START"])) if gti is not None and len(gti) else None
        stop = float(np.max(gti["STOP"])) if gti is not None and len(gti) else None
    # Native spectra have their own BACKSCAL and exposure. Never apply
    # the re-extracted events' area ratio to these products.
    pi_range = event_pi_ranges(files.rmf, config.extraction)["full"]
    try:
        count_checks = _count_statistics(
            _pha_total_counts(source, pi_range, native=True),
            _pha_total_counts(background, pi_range, native=True), alpha_counts,
        )
    except ValueError as exc:
        count_checks = {"significance": None, "reason": str(exc)}
    return StageResult(
        outputs={
            "source_pha": str(source),
            "background_pha": str(background),
            "rmf": str(files.rmf),
            "arf": str(files.arf),
        },
        data={
            "time_basis": "input_pipeline_native_gti",
            "source_exposure": source_exp,
            "background_exposure": background_exp,
            "alpha_counts": alpha_counts,
            "count_checks": count_checks,
            "response_checks": response_checks,
            "start_met": start,
            "stop_met": stop,
        },
    )


def finalize_intervals(
    context: Mapping[str, StageResult], *, config: InstrumentConfig,
) -> StageResult:
    """Check T100/T90 event counts and responses against the finalized PHA pairs."""
    alpha = float(context["exposure_arm_qc"].data["alpha"])
    source_events = Path(context["final_events"].outputs["source_event"])
    background_events = Path(context["final_events"].outputs["background_event"])
    output: dict[str, str] = {}
    products: dict[str, Any] = {}
    for label in ("t100", "t90"):
        stage = context[f"{label}_spectra"]
        source, background, rmf, arf = (
            Path(stage.outputs[key])
            for key in ("source_pha", "background_pha", "rmf", "arf")
        )
        start = float(stage.data["start"])
        stop = float(stage.data["stop"])
        count_checks = {
            "source_event_counts": _event_interval_count(source_events, start, stop),
            "source_pha_counts": _pha_total_counts(
                source, context["final_events"].data["pi_ranges"]["full"]
            ),
            "background_event_counts": _event_interval_count(background_events, start, stop),
            "background_pha_counts": _pha_total_counts(
                background, context["final_events"].data["pi_ranges"]["full"]
            ),
        }
        if count_checks["source_event_counts"] != count_checks["source_pha_counts"]:
            raise ValueError(f"{label} source event/PHA count mismatch: {count_checks}")
        if count_checks["background_event_counts"] != count_checks["background_pha_counts"]:
            raise ValueError(f"{label} background event/PHA count mismatch: {count_checks}")
        count_checks.update(_count_statistics(
            count_checks["source_event_counts"], count_checks["background_event_counts"], alpha
        ))
        response_checks = _validate_ogip_bundle(
            source,
            background,
            rmf,
            arf,
            fit_energy_range_keV=(
                config.spectrum.fit_energy_range_keV or config.energy_range_keV
            ),
        )
        output.update(
            {
                f"{label}_source_pha": str(source),
                f"{label}_background_pha": str(background),
                f"{label}_rmf": str(rmf),
                f"{label}_arf": str(arf),
            }
        )
        products[label] = {
            "start": start,
            "stop": stop,
            "count_checks": count_checks,
            "response_checks": response_checks,
        }
    output.update(
        {
            "source_pha": output["t90_source_pha"],
            "background_pha": output["t90_background_pha"],
            "rmf": output["t90_rmf"],
            "arf": output["t90_arf"],
        }
    )
    return StageResult(
        outputs=output,
        data={
            "alpha": alpha,
            "products": products,
            "count_checks": products["t90"]["count_checks"],
            "response_checks": products["t90"]["response_checks"],
        },
    )
