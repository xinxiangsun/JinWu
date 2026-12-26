"""Generate detector responses with the official generator or gbm_drm_gen."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

from jinwu.instruments.config import GBMAnalysisConfig

from .archive import _detector_of
from .product_times import _CLOCK_TOLERANCE_S, _response_windows, require_response_coverage
from .products import GBMPipelineInput

logger = logging.getLogger(__name__)


def _generate_responses_official(
    download_data: Mapping[str, Any],
    inputs: GBMPipelineInput,
    seg: tuple[float, float],
    detectors: tuple[str, ...],
    workdir: Path,
    analysis: GBMAnalysisConfig,
) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    """Verify official DRMs and retry an incomplete envelope once on a wider grid.

    The source and background windows never change. An internal gap is not
    repaired by extending the request and fails the same check as a supplied RSP2.
    """
    raw = _run_official(download_data, inputs, seg, detectors, workdir, analysis)
    windows = {det: _response_windows(path, det)[0] for det, path in raw.items()}
    initial = windows
    request = seg
    if all(bounds and bounds[0][0] < seg[1] and bounds[-1][1] > seg[0] for bounds in windows.values()):
        left = max(bounds[0][0] - seg[0] for bounds in windows.values())
        right = max(seg[1] - bounds[-1][1] for bounds in windows.values())
        if max(left, right) > _CLOCK_TOLERANCE_S:
            # Account for the measured shortfall plus a margin for time-grid alignment.
            margin = analysis.rsp2_delta_time_s
            request = (seg[0] - max(0.0, left) - margin, seg[1] + max(0.0, right) + margin)
            extended = workdir / "extended"
            extended.mkdir(exist_ok=True)
            raw = _run_official(download_data, inputs, request, detectors, extended, analysis)
            windows = {det: _response_windows(path, det)[0] for det, path in raw.items()}

    provenance = {}
    for det, bounds in windows.items():
        try:
            require_response_coverage((seg,), bounds)
        except ValueError as exc:
            raise ValueError(f"{det}: {exc}") from exc
        provenance[det] = {
            "response_windows_met": bounds,
            "generator_interval_met": request,
            "initial_response_windows_met": initial[det],
        }
    return raw, provenance


def _run_official(
    download_data: Mapping[str, Any],
    inputs: GBMPipelineInput,
    seg: tuple[float, float],
    detectors: tuple[str, ...],
    workdir: Path,
    analysis: GBMAnalysisConfig,
) -> dict[str, Path]:
    """Run the official generator once and map detectors to RSP files."""
    from .response import generate_gbm_response

    cspec_paths: list[Path] = []
    for det in detectors:
        paths = [Path(path) for path in download_data["cspec"][det]]
        if not paths:
            raise FileNotFoundError(f"no CSPEC files for detector {det}")
        cspec_paths.extend(paths)
    poshist_path = download_data.get("poshist_path")
    if not poshist_path:
        raise FileNotFoundError("no poshist recorded for response generation")
    # FIX(H16): deduplicate CSPEC paths to avoid redundant symlinks
    for path in set(cspec_paths):
        link = workdir / Path(path).name
        if not link.exists():
            link.symlink_to(Path(path).resolve())
    link = workdir / Path(poshist_path).name
    if not link.exists():
        link.symlink_to(Path(poshist_path).resolve())
    # A previously failed attempt may have left responses behind; the
    # wrapper tracks new outputs by directory diff, so start clean.
    for stale in workdir.glob("*.rsp*"):
        stale.unlink()
    generate_gbm_response(
        ra_deg=inputs.ra_deg,
        dec_deg=inputs.dec_deg,
        start_met=seg[0],
        stop_met=seg[1],
        detectors=list(detectors),
        workdir=workdir,
        executable=analysis.response_generator_executable,
        timeout_s=analysis.response_timeout_s,
    )
    mapping: dict[str, Path] = {}
    for path in sorted(workdir.glob("*.rsp*")):
        detector = _detector_of(path.name.replace(".gz", ""))
        if detector:
            mapping.setdefault(detector, path)
    missing = [det for det in detectors if det not in mapping]
    if missing:
        raise RuntimeError(f"response generator produced no RSP for {missing}")
    return {det: mapping[det] for det in detectors}


def _tte_covering(paths: Sequence[str], met: float) -> Path:
    """The TTE file whose time range contains ``met``."""
    from gdt.missions.fermi.gbm.tte import GbmTte

    for path in paths:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tte = GbmTte.open(str(path))
        lo, hi = float(tte.time_range[0]), float(tte.time_range[1])
        if lo <= met <= hi:
            return Path(path)
    raise RuntimeError(f"no TTE file covers MET {met:.1f}: {[str(path) for path in paths]}")


def _generate_responses_drm_gen(
    download_data: Mapping[str, Any],
    inputs: GBMPipelineInput,
    seg: tuple[float, float],
    detectors: tuple[str, ...],
    workdir: Path,
) -> dict[str, Path]:
    """Pure-Python responses from ``gbm_drm_gen`` at the segment midpoint."""
    from gbm_drm_gen import DRMGenTTE

    poshist_path = download_data.get("poshist_path")
    if not poshist_path:
        raise FileNotFoundError("no poshist recorded for response generation")
    mid = 0.5 * (seg[0] + seg[1])
    mapping: dict[str, Path] = {}
    for det in detectors:
        try:
            tte_file = _tte_covering(download_data["tte"][det], mid)
            cspec_paths = download_data["cspec"][det]
            if not cspec_paths:
                raise FileNotFoundError(f"no CSPEC files for detector {det}")
            generator = DRMGenTTE(
                tte_file=str(tte_file),
                poshist=str(poshist_path),
                cspecfile=str(cspec_paths[0]),
                time=mid,
                mat_type=0,
            )
            out = workdir / f"glg_rsp_{det}_jinwu.rsp"
            generator.to_fits(
                inputs.ra_deg,
                inputs.dec_deg,
                str(out),
                overwrite=True,
            )
            if not out.is_file():
                raise RuntimeError(f"gbm_drm_gen did not write {out}")
            mapping[det] = out
        except Exception as exc:
            # One detector's response failure should remain recoverable;
            # the response stage will retain other detectors and report
            # this detector in ``failed_detectors``.
            logger.warning(
                "GBM response generation failed for %s: %s: %s",
                det,
                type(exc).__name__,
                exc,
            )
    return mapping
