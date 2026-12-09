"""Resumable normal-pointing pipeline for Einstein Probe WXT products."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Mapping, Self, Sequence, cast

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS
import astropy.units as u
from jinwu.ftools.xselect_mdb import xselect_mdb_environment
from jinwu.instruments.config import InstrumentConfig
from jinwu.instruments.ep import resolve_wxt_response
from jinwu.spectral.galactic import resolve_galactic_absorption
from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle, WXTScanner, scan
from jinwu.time import mission_time_format, time_from_mission_seconds
from jinwu.integrations.xspec.session import xspec_session
from ..constants import EP_FLUX_BAND_KEV
from ..fit_kwargs import model_fit_options
from jinwu.workflows.pipeline import (
    InstrumentPipeline,
    PipelineInput,
    PipelineStage,
    PipelineStatus,
    StageResult,
    module_source_path,
    register_pipeline,
)
from ...statistics.significance import li_ma_snr
from jinwu.workflows.products import (
    FluxCurveResult,
    build_flux_curve,
    build_artifact_index,
    build_net_lightcurve,
    build_quicklook_flux_curve,
    collect_xselect_artifacts,
    collect_runtime_environment,
    load_net_lightcurve,
    plot_net_lightcurve,
    save_flux_curve,
    save_net_lightcurve,
)
from jinwu.instruments.ep_reports import render_observation_summary, render_wechat_fit_messages
from jinwu.integrations.xselect import (
    XSelectRunResult,
    build_effective_ds9_region,
    extract_products_with_xselect,
)
from ...utils.provenance import safe_filename_token, sha256_file, write_json

# 落盘/哈希/文件名统一复用溯源工具
# （支持 dataclass/Enum/np 类型、NaN→None、原子写入）。
_json_dump = write_json

logger = logging.getLogger(__name__)
_file_hash = sha256_file
_safe_filename_token = safe_filename_token

__all__ = [
    "BackgroundScalingResult",
    "ExposureMeasure",
    "TimeResolvedSegment",
    "WXTObservationFiles",
    "WXTPointingInput",
    "WXTPointingPipeline",
    "WXTPointingResult",
    "measure_region_exposure",
    "merge_bayesian_blocks_for_spectra",
]


Extractor = Callable[..., XSelectRunResult]


@dataclass(frozen=True, slots=True, kw_only=True)
class WXTPointingInput(PipelineInput):
    """Inputs that identify one normal-pointing WXT source analysis."""

    ra_deg: float
    dec_deg: float
    source_id: str | None = None
    obsid: str | None = None
    detector: str | None = None
    source_region: Path | str | None = None
    background_region: Path | str | None = None
    response_compatible: bool = False
    auto_approve_regions: bool = False
    trigger_time_utc: str | None = None
    redshift: float = 0.0
    confirmed_cosmic_ray_frames: tuple[int, ...] = ()
    cosmic_ray_frame_count_threshold: int = 5
    time_range_met: tuple[float, float] | None = None

    @property
    def target_name(self) -> str:
        """Name of the astronomical target."""
        return self.target_id

    @property
    def source_label(self) -> str | None:
        """Label of a source in the observation products, such as ``s1``."""
        return self.source_id


@dataclass(frozen=True, slots=True)
class WXTObservationFiles:
    cleaned_event: Path | None
    exposure_map: Path | None
    rmf: Path
    arf: Path
    obsid: str
    detector: str
    source_id: str | None
    exposure_correction: Path | None = None
    image: Path | None = None
    arm_region: Path | None = None
    gti: Path | None = None
    source_region: Path | None = None
    background_region: Path | None = None
    source_catalog: Path | None = None
    pipeline_source_pha: Path | None = None
    pipeline_background_pha: Path | None = None
    unfiltered_event: Path | None = None

    @property
    def source_label(self) -> str | None:
        """Label linking these files to a source in this observation."""
        return self.source_id


@dataclass(frozen=True, slots=True)
class ExposureMeasure:
    exposure_sum: float
    geometric_area_pixels: float
    valid_area_pixels: float
    coverage_fraction: float
    zero_exposure_fraction: float
    nan_fraction: float
    requested_area_pixels: float | None = None
    in_map_fraction: float = 1.0
    skipped_degenerate_exclusions: int = 0


@dataclass(frozen=True, slots=True)
class BackgroundScalingResult:
    alpha: float
    source: ExposureMeasure
    background: ExposureMeasure
    background_before_arm: ExposureMeasure
    arm_excluded_exposure: float
    source_exposure_product: str
    source_exposure_path: str
    source_exposure_sha256: str
    background_exposure_product: str
    background_exposure_path: str
    background_exposure_sha256: str
    background_fallback_warning: str | None = None
    method: str = "exposure_map_ratio"

    @property
    def exposure_product(self) -> str:
        """Compatibility view of the source/background exposure products."""
        return (
            "exp"
            if self.background_exposure_product == "exp"
            else f"{self.source_exposure_product}/{self.background_exposure_product}"
        )

    @property
    def exposure_path(self) -> str:
        """Legacy single-map path, mapped to the background scaling product."""
        return self.background_exposure_path

    @property
    def exposure_sha256(self) -> str:
        """Legacy single-map checksum, mapped to the background product."""
        return self.background_exposure_sha256

    @property
    def fallback_warning(self) -> str | None:
        """Legacy alias for the background exposure fallback warning."""
        return self.background_fallback_warning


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


@dataclass(slots=True)
class WXTPointingResult:
    workspace: Path
    status: str
    files: WXTObservationFiles | None = None
    alpha: float | None = None
    duration: dict[str, Any] | None = None
    t90_source_pha: Path | None = None
    t90_background_pha: Path | None = None
    segments: list[TimeResolvedSegment] = field(default_factory=list)
    report: Path | None = None
    summary: Path | None = None
    plot_groups: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    flux_rows: list[dict[str, Any]] = field(default_factory=list)
    cosmic_ray_qc: dict[str, Any] = field(default_factory=dict)
    spectrum_bins: list[dict[str, Any]] = field(default_factory=list)

    standard_products: dict[str, str] = field(default_factory=dict)
    fit_summary: Path | None = None

    def summary_text(self) -> str:
        """Return the copy-ready Chinese announcement, when available."""

        if self.summary is None or not self.summary.is_file():
            return f"WXT pipeline status={self.status}; workspace={self.workspace}"
        return self.summary.read_text(encoding="utf-8").strip()

    def display(self, *, print_summary: bool = True) -> None:
        """Display diagnostics, then print the copy-ready announcement last."""

        try:
            from IPython.display import Image, SVG, display
        except ImportError:
            # 无 IPython 时保持与富显示相同的输出契约：先图表（【标题】头）、
            # 后快报文本（测试 test_result_display_prints_wechat_summary_after_plots
            # 依赖该顺序与格式，任何环境都不得改变）
            for title, paths in self.plot_groups.items():
                existing = [path for path in paths if path.is_file()]
                if not existing:
                    continue
                print(f"\n【{title}】")
                print(", ".join(map(str, existing)))
            if print_summary:
                print(f"\n{self.summary_text()}")
            return
        for title, paths in self.plot_groups.items():
            existing = [path for path in paths if path.is_file()]
            if not existing:
                continue
            print(f"\n【{title}】")
            for path in existing:
                if path.suffix.lower() == ".svg":
                    display(SVG(filename=str(path)))
                else:
                    display(Image(filename=str(path)))
        if print_summary:
            print(f"\n{self.summary_text()}")


def _safe_token(value: str) -> str:
    token = _safe_filename_token(value)
    if not token or token == "unnamed":
        raise ValueError("target_id must contain a filename-safe character")
    return token


def _candidate_id(obsid: str, detector: str, source_label: str | None) -> str:
    detector_numbers = "".join(re.findall(r"\d+", detector))
    detector_token = detector_numbers or _safe_token(detector).lower()
    return f"ep{obsid}wxt{detector_token}{source_label or ''}".lower()


def _single_file(
    manifest: Manifest,
    role: str,
    *,
    required: bool,
    source_label: str | None = None,
) -> Path | None:
    candidates = manifest.by_role(role)
    if role == "exposure":
        processed = [item for item in candidates if "rawinstr" not in item.path.name.lower()]
        if processed:
            candidates = processed
    if role == "gti":
        pointed = [item for item in candidates if "po_clgti" in item.path.name.lower()]
        if pointed:
            candidates = pointed
    if role == "source_region" and source_label is not None:
        canonical_suffix = f"{source_label.lower()}.reg"
        canonical = [item for item in candidates if item.path.name.lower().endswith(canonical_suffix)]
        if canonical:
            candidates = canonical
    if source_label is not None:
        exact = [item for item in candidates if item.source_label == source_label]
        if exact:
            candidates = exact
        else:
            candidates = [item for item in candidates if item.source_label is None]
    if len(candidates) > 1:
        # WXT work directories often contain copied fit products below the
        # official L2/L3 root. Prefer the shallowest canonical product, while
        # preserving an ambiguity error for multiple peers at the same depth.
        depths = {
            item.path: len(item.path.relative_to(manifest.root).parts)
            for item in candidates
        }
        minimum_depth = min(depths.values())
        shallow = [item for item in candidates if depths[item.path] == minimum_depth]
        if len(shallow) == 1:
            candidates = shallow
        else:
            hashes = {_file_hash(item.path) for item in shallow}
            if len(hashes) == 1:
                candidates = [sorted(shallow, key=lambda item: item.path.name)[0]]
            else:
                names = ", ".join(str(item.path.relative_to(manifest.root)) for item in shallow)
                raise ValueError(f"Ambiguous WXT {role}: {names}")
    if not candidates:
        if required:
            raise ValueError(f"WXT directory is missing required role: {role}")
        return None
    return candidates[0].path.resolve()


def _choose_manifest(
    catalog: Catalog, input_data: WXTPointingInput, config: InstrumentConfig | None = None,
) -> Manifest:
    candidates = [manifest for manifest in catalog.manifests if manifest.instrument.upper() == "WXT"]
    available = candidates
    if config is not None:
        scanner = WXTScanner.for_config(config)
        candidates = [
            manifest for manifest in candidates
            if (scanner.detector is None or (manifest.detector or "").upper() == scanner.detector)
            and (scanner.detector_pattern is None
                 or scanner.detector_pattern.fullmatch(manifest.detector or "") is not None)
        ]
    if input_data.obsid is not None:
        candidates = [manifest for manifest in candidates if manifest.obsid == input_data.obsid]
    if input_data.detector is not None:
        detector = input_data.detector.upper()
        candidates = [
            manifest for manifest in candidates if (manifest.detector or "").upper() == detector
        ]
    if len(candidates) != 1:
        labels = ", ".join(
            f"{item.obsid}/{item.detector}" for item in (candidates or available)
        ) or "none"
        raise ValueError(
            "WXT input must resolve to exactly one observation/detector manifest; "
            f"candidates: {labels}"
        )
    return candidates[0]


def _restrict_scanned_manifest(manifest: Manifest) -> Manifest:
    """Keep only products of the selected pointing, including shared files."""
    detector = manifest.detector
    if not manifest.obsid or not detector:
        raise ValueError("WXT manifest lacks obsid or detector identity")
    files = [
        item for item in manifest.files
        if item.instrument.upper() == "WXT"
        and item.obsid in {None, manifest.obsid}
        and (item.detector is None or item.detector.upper() == detector.upper())
    ]
    paths = {item.path for item in files}
    bundles = [
        bundle for bundle in manifest.bundles
        if all(item is None or item.path in paths for item in (
            bundle.source_pha, bundle.background_pha, bundle.arf, bundle.rmf, bundle.rsp,
        ))
    ]
    return replace(manifest, files=files, bundles=bundles)


def _resolve_source_label(manifest: Manifest, requested: str | None) -> str | None:
    source_labels = sorted(
        {
            item.source_label
            for item in manifest.files
            if item.source_label is not None
            and item.role in {"arf", "source_region", "background_region", "source_pha"}
        }
    )
    if requested is not None:
        normalized = requested.lower()
        if source_labels and normalized not in {item.lower() for item in source_labels}:
            raise ValueError(
                f"WXT source label {requested!r} not found; available: {', '.join(source_labels)}"
            )
        return next((item for item in source_labels if item.lower() == normalized), requested)
    if len(source_labels) > 1:
        raise ValueError(f"WXT directory has multiple sources; choose one of: {', '.join(source_labels)}")
    return source_labels[0] if source_labels else None


def discover_wxt_files(
    input_data: WXTPointingInput, *,
    config: InstrumentConfig | None = None, catalog: Catalog | None = None,
) -> WXTObservationFiles:
    """Resolve one pointing source using a supplied catalog or a directory scan."""
    data_root = input_data.resolved_root()
    supplied = catalog is not None
    if catalog is None:
        catalog = scan(data_root, mode="wxt") if config is None else scan(data_root, config=config)
    else:
        if catalog.root.expanduser().resolve() != data_root:
            raise ValueError("WXT input root must match the supplied catalog root")
        other = sorted({item.instrument for item in catalog.manifests if item.instrument.upper() != "WXT"})
        if other:
            raise ValueError(f"WXT catalog contains other instruments: {', '.join(other)}")
    manifest = _choose_manifest(catalog, input_data, config if supplied else None)
    if supplied:
        manifest = _restrict_scanned_manifest(manifest)
    source_label = _resolve_source_label(manifest, input_data.source_label)

    # 只有 slew（`*_sl_uf.evt`）事件产品、没有指向观测事件时，给出
    # 明确的语义化报错，而不是下游 "missing required role: arf"。
    event_names = [item.path.name.lower() for item in manifest.files]
    has_pointing_event = any(
        name.endswith(("po_cl.evt", "po_uf.evt")) for name in event_names
    )
    has_slew_event = any(name.endswith("sl_uf.evt") for name in event_names)
    if has_slew_event and not has_pointing_event:
        slew_names = ", ".join(
            item.path.name for item in manifest.files
            if item.path.name.lower().endswith("sl_uf.evt")
        )
        raise ValueError(
            "WXT pointing pipeline does not support slew observations "
            f"(found slew event product(s): {slew_names}); "
            "provide a nominal-pointing (po_cl/po_uf) observation instead"
        )

    bundle = next(
        (item for item in manifest.bundles if item.source_label == source_label and item.ready),
        None,
    )
    arf = resolve_wxt_response(manifest, "arf", source_id=source_label)
    rmf = resolve_wxt_response(manifest, "rmf", source_id=source_label)

    cleaned_event = _single_file(manifest, "cleaned_event", required=False)
    exposure = _single_file(manifest, "exposure", required=False)
    if not manifest.obsid or not manifest.detector:
        raise ValueError("WXT manifest lacks obsid or detector identity")

    return WXTObservationFiles(
        cleaned_event=cleaned_event,
        exposure_map=exposure,
        exposure_correction=_single_file(manifest, "exposure_correction", required=False),
        image=_single_file(manifest, "image", required=False),
        arm_region=_single_file(manifest, "arm_region", required=False),
        rmf=rmf,
        arf=arf,
        gti=_single_file(manifest, "gti", required=False),
        source_region=_single_file(
            manifest, "source_region", required=False, source_label=source_label
        ),
        background_region=_single_file(
            manifest, "background_region", required=False, source_label=source_label
        ),
        source_catalog=_single_file(manifest, "source_catalog", required=False),
        pipeline_source_pha=(
            bundle.source_pha.path.resolve() if bundle and bundle.source_pha else None
        ),
        pipeline_background_pha=(
            bundle.background_pha.path.resolve() if bundle and bundle.background_pha else None
        ),
        unfiltered_event=next((item.path.resolve() for item in manifest.files
                              if item.path.name.lower().endswith("po_uf.evt")), None),
        obsid=manifest.obsid,
        detector=manifest.detector,
        source_id=source_label,
    )


@dataclass(frozen=True, slots=True)
class _MaskStamp:
    """A finite region mask with its zero-based image bounding box."""

    data: np.ndarray
    ixmin: int
    ixmax: int
    iymin: int
    iymax: int


@dataclass(frozen=True, slots=True)
class _CombinedMaskGeometry:
    mask: np.ndarray
    requested_area_pixels: float
    in_map_area_pixels: float
    skipped_degenerate_exclusions: int = 0


def _pixel_region(region, wcs: WCS):
    if hasattr(region, "to_pixel"):
        return region.to_pixel(wcs)
    elif hasattr(region, "to_mask"):
        return region
    else:  # pragma: no cover - guarded by the regions parser
        raise TypeError(f"Unsupported region object: {type(region).__name__}")


def _region_mask_object(pixel_region, mode: str):
    try:
        return pixel_region.to_mask(mode=mode)
    except NotImplementedError:
        return pixel_region.to_mask(mode="subpixels", subpixels=8)


def _stamp_from_mask(region_mask) -> _MaskStamp:
    bbox = region_mask.bbox
    return _MaskStamp(
        data=np.clip(np.asarray(region_mask.data, dtype=float), 0.0, 1.0),
        ixmin=int(bbox.ixmin),
        ixmax=int(bbox.ixmax),
        iymin=int(bbox.iymin),
        iymax=int(bbox.iymax),
    )


def _paint_stamp(canvas: np.ndarray, stamp: _MaskStamp, *, x0: int, y0: int) -> None:
    y_start = stamp.iymin - y0
    y_stop = stamp.iymax - y0
    x_start = stamp.ixmin - x0
    x_stop = stamp.ixmax - x0
    canvas[y_start:y_stop, x_start:x_stop] = np.maximum(
        canvas[y_start:y_stop, x_start:x_stop], stamp.data
    )


def _annulus_stamp(pixel_region, mode: str) -> _MaskStamp:
    try:
        from regions import CirclePixelRegion
    except ImportError as exc:  # pragma: no cover - depends on optional runtime env
        raise ImportError(
            "WXT region/exposure processing requires the 'regions' package"
        ) from exc

    outer = _stamp_from_mask(
        _region_mask_object(
            CirclePixelRegion(pixel_region.center, pixel_region.outer_radius), mode
        )
    )
    inner = _stamp_from_mask(
        _region_mask_object(
            CirclePixelRegion(pixel_region.center, pixel_region.inner_radius), mode
        )
    )
    ixmin = min(outer.ixmin, inner.ixmin)
    ixmax = max(outer.ixmax, inner.ixmax)
    iymin = min(outer.iymin, inner.iymin)
    iymax = max(outer.iymax, inner.iymax)
    data = np.zeros((iymax - iymin, ixmax - ixmin), dtype=float)
    _paint_stamp(data, outer, x0=ixmin, y0=iymin)
    inner_data = np.zeros_like(data)
    _paint_stamp(inner_data, inner, x0=ixmin, y0=iymin)
    return _MaskStamp(
        data=np.clip(data - inner_data, 0.0, 1.0),
        ixmin=ixmin,
        ixmax=ixmax,
        iymin=iymin,
        iymax=iymax,
    )


def _region_stamp(region, wcs: WCS, mode: str) -> _MaskStamp:
    pixel_region = _pixel_region(region, wcs)
    if hasattr(pixel_region, "inner_radius") and hasattr(pixel_region, "outer_radius"):
        return _annulus_stamp(pixel_region, mode)
    return _stamp_from_mask(_region_mask_object(pixel_region, mode))


def _is_zero_area_polygon(region, wcs: WCS) -> bool:
    """Return whether polygon vertices are collinear in map pixels."""
    pixel_region = _pixel_region(region, wcs)
    vertices = getattr(pixel_region, "vertices", None)
    if vertices is None:
        return False
    x = np.asarray(vertices.x, dtype=float)
    y = np.asarray(vertices.y, dtype=float)
    if (
        x.size < 3
        or y.size != x.size
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        return True
    points = np.column_stack((x, y))
    scale = max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
    return np.linalg.matrix_rank(points - points[0], tol=1e-12 * scale) < 2


def _combined_region_geometry(
    region_paths: Sequence[Path],
    wcs: WCS,
    header: fits.Header,
    shape: tuple[int, int],
    *,
    mode: str,
) -> _CombinedMaskGeometry:
    try:
        from regions import Regions
    except ImportError as exc:  # pragma: no cover - depends on optional runtime env
        raise ImportError(
            "WXT region/exposure processing requires the 'regions' package"
        ) from exc

    stamped_regions: list[tuple[_MaskStamp, bool]] = []
    n_include = 0
    skipped_degenerate_exclusions = 0
    for path_index, path in enumerate(region_paths):
        text = path.read_text(encoding="utf-8", errors="replace")
        significant = [
            line.strip().lower()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        frames = {"physical", "image", "fk5", "icrs", "galactic", "ecliptic", "fk4"}
        frame_values = {line.split(";", 1)[0].strip() for line in significant} & frames
        has_frame = bool(frame_values)
        physical = (not has_frame) or ("physical" in frame_values)
        if physical:
            text = _physical_region_to_image(text, header)
            if not has_frame:
                text = "image\n" + text
            else:
                text = re.sub(r"(?im)^\s*physical\s*$", "image", text)
        for region in Regions.parse(text, format="ds9"):
            is_include = path_index == 0 and bool(region.meta.get("include", True))
            if _is_zero_area_polygon(region, wcs):
                if is_include:
                    raise ValueError(
                        f"DS9 inclusion polygon has zero geometric area: {path}"
                    )
                skipped_degenerate_exclusions += 1
                continue
            try:
                stamp = _region_stamp(region, wcs, mode)
            except ZeroDivisionError as exc:
                if not _is_zero_area_polygon(region, wcs):
                    raise
                if is_include:
                    raise ValueError(
                        f"DS9 inclusion polygon has zero geometric area: {path}"
                    ) from exc
                skipped_degenerate_exclusions += 1
                continue
            stamped_regions.append((stamp, is_include))
            n_include += int(is_include)
    if n_include == 0:
        raise ValueError("Effective extraction region contains no inclusion shape")

    ixmin = min(stamp.ixmin for stamp, _ in stamped_regions)
    ixmax = max(stamp.ixmax for stamp, _ in stamped_regions)
    iymin = min(stamp.iymin for stamp, _ in stamped_regions)
    iymax = max(stamp.iymax for stamp, _ in stamped_regions)
    canvas_shape = (iymax - iymin, ixmax - ixmin)
    if canvas_shape[0] <= 0 or canvas_shape[1] <= 0:
        raise ValueError("Effective extraction region has invalid geometric bounds")
    if canvas_shape[0] * canvas_shape[1] > 16_000_000:
        raise ValueError(
            "Effective extraction region spans an unreasonably large pixel canvas"
        )

    include = np.zeros(canvas_shape, dtype=float)
    exclude = np.zeros(canvas_shape, dtype=float)
    for stamp, is_include in stamped_regions:
        target = include if is_include else exclude
        _paint_stamp(target, stamp, x0=ixmin, y0=iymin)
    effective = include * (1.0 - exclude)
    requested_area = float(effective.sum())
    if requested_area <= 0.0:
        raise ValueError("Effective extraction region has zero geometric area")

    in_x0 = max(ixmin, 0)
    in_x1 = min(ixmax, shape[1])
    in_y0 = max(iymin, 0)
    in_y1 = min(iymax, shape[0])
    image_mask = np.zeros(shape, dtype=float)
    if in_x1 > in_x0 and in_y1 > in_y0:
        image_mask[in_y0:in_y1, in_x0:in_x1] = effective[
            in_y0 - iymin:in_y1 - iymin,
            in_x0 - ixmin:in_x1 - ixmin,
        ]
    return _CombinedMaskGeometry(
        mask=image_mask,
        requested_area_pixels=requested_area,
        in_map_area_pixels=float(image_mask.sum()),
        skipped_degenerate_exclusions=skipped_degenerate_exclusions,
    )


def _physical_region_to_image(text: str, header: fits.Header) -> str:
    """Apply a FITS physical-to-image LTM/LTV transform to DS9 shapes."""
    sx = float(header.get("LTM1_1", 1.0))
    sy = float(header.get("LTM2_2", 1.0))
    ox = float(header.get("LTV1", 0.0))
    oy = float(header.get("LTV2", 0.0))
    radial_scale = 0.5 * (abs(sx) + abs(sy))
    if not all(np.isfinite(value) for value in (sx, sy, ox, oy)) or sx == 0 or sy == 0:
        raise ValueError("Exposure map has invalid LTM/LTV physical-coordinate transform")

    shape_pattern = re.compile(
        r"^(?P<indent>\s*)(?P<exclude>-?)(?P<shape>circle|annulus|polygon|ellipse|box)"
        r"\s*\((?P<args>[^)]*)\)(?P<tail>.*)$",
        re.IGNORECASE,
    )

    def transform_line(line: str) -> str:
        match = shape_pattern.match(line)
        if not match:
            return line
        try:
            values = [float(value.strip()) for value in match.group("args").split(",")]
        except ValueError as exc:
            raise ValueError(f"Unsupported physical DS9 region arguments: {line}") from exc
        shape = match.group("shape").lower()
        if len(values) < 2:
            raise ValueError(f"Physical DS9 region lacks center coordinates: {line}")
        # FITS physical coordinates are detector pixels, whereas DS9 image
        # coordinates are one-based.  ``regions`` converts the latter back to
        # zero-based arrays, so the LTM/LTV transform needs the corresponding
        # half-pixel convention here.  This also makes a region converted from
        # the event X/Y WCS land on the same pixels of an exposure map.
        values[0] = sx * values[0] + ox - 0.5
        values[1] = sy * values[1] + oy - 0.5
        if shape == "polygon":
            if len(values) % 2:
                raise ValueError(f"Physical polygon has an odd coordinate count: {line}")
            for index in range(2, len(values), 2):
                values[index] = sx * values[index] + ox - 0.5
                values[index + 1] = sy * values[index + 1] + oy - 0.5
        elif shape in {"circle", "annulus"}:
            for index in range(2, len(values)):
                values[index] *= radial_scale
        elif shape in {"ellipse", "box"}:
            if len(values) >= 4:
                values[2] *= abs(sx)
                values[3] *= abs(sy)
        args = ",".join(f"{value:.10g}" for value in values)
        return (
            f"{match.group('indent')}{match.group('exclude')}{match.group('shape')}"
            f"({args}){match.group('tail')}"
        )

    return "\n".join(transform_line(line) for line in text.splitlines()) + "\n"


def _measure_mask(
    exposure: np.ndarray,
    mask: np.ndarray,
    *,
    requested_area_pixels: float | None = None,
    skipped_degenerate_exclusions: int = 0,
) -> ExposureMeasure:
    area = float(mask.sum())
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Region has zero geometric area on the exposure map")
    finite = np.isfinite(exposure)
    positive = finite & (exposure > 0)
    valid_area = float((mask * positive).sum())
    nan_area = float((mask * (~finite)).sum())
    zero_area = float((mask * (finite & (exposure <= 0))).sum())
    exposure_sum = float(np.sum(mask * np.where(positive, exposure, 0.0)))
    if exposure_sum <= 0:
        raise ValueError("Region has no positive exposure")
    requested_area = float(requested_area_pixels if requested_area_pixels is not None else area)
    area_tolerance = 1e-9 * max(1.0, requested_area, area)
    if requested_area + area_tolerance < area:
        raise ValueError("Requested region area cannot be smaller than its in-map area")
    requested_area = max(requested_area, area)
    return ExposureMeasure(
        exposure_sum=exposure_sum,
        geometric_area_pixels=area,
        valid_area_pixels=valid_area,
        coverage_fraction=valid_area / area,
        zero_exposure_fraction=zero_area / area,
        nan_fraction=nan_area / area,
        requested_area_pixels=requested_area,
        in_map_fraction=area / requested_area,
        skipped_degenerate_exclusions=int(skipped_degenerate_exclusions),
    )


def measure_region_exposure(
    exposure_map: str | Path,
    include_region: str | Path,
    *,
    exclusion_regions: Sequence[str | Path] = (),
    mask_mode: str = "exact",
) -> ExposureMeasure:
    """Integrate one exposure image over the exact effective extraction region."""
    # 方法：曝光图比值法标定 ON/OFF 背景缩放因子：把（含排除区的）有效提取区域
    #       投影到 wxtpipeline/wxtproducts 生成的曝光图（.exp/.expcorr，单位 s）上，
    #       逐像元积分 exposure_sum = sum(mask * expmap)；ON/OFF 缩放取
    #       alpha = source_exposure_sum / background_exposure_sum，等价于逐像元
    #       曝光加权的 BACKSCAL 之比（OFF 谱 BACKSCAL 随后写为 source/alpha）。
    #       官方语义：源区为半径 67 像元的圆（对应约 9 角分）、曝光图 imgbin=16、
    #       0.5-4.0 keV（PI 50-400，增益 10 eV/ch）。
    # 参考：本地 external_sources/epwxtdas-runtime-reference/help/wxtproducts.html
    #       与 help/wxtpipeline.html（曝光图/源区/PI 范围的产品定义）；
    #       ON/OFF 缩放 alpha 的显著性用法见 Li & Ma, 1983, ApJ 272, 317
    #       (doi:10.1086/161095)。
    path = Path(exposure_map)
    with fits.open(path, memmap=False) as hdul:
        image_hdu = next((hdu for hdu in hdul if hdu.data is not None and hdu.data.ndim == 2), None)
        if image_hdu is None:
            raise ValueError(f"Exposure map contains no 2-D image: {path}")
        exposure = np.asarray(image_hdu.data, dtype=float)
        header = image_hdu.header.copy()
        wcs = WCS(header)
    paths = [Path(include_region), *(Path(item) for item in exclusion_regions)]
    geometry = _combined_region_geometry(paths, wcs, header, exposure.shape, mode=mask_mode)
    return _measure_mask(
        exposure,
        geometry.mask,
        requested_area_pixels=geometry.requested_area_pixels,
        skipped_degenerate_exclusions=geometry.skipped_degenerate_exclusions,
    )


def _write_source_region(path: Path, ra: float, dec: float, radius_arcsec: float) -> None:
    path.write_text(
        f"# Region file format: DS9 version 4.1\nfk5\n"
        f"circle({ra:.7f},{dec:.7f},{radius_arcsec:.3f}\")\n",
        encoding="ascii",
    )


def _event_xy_wcs(event_path: Path) -> WCS:
    """Build the detector X/Y WCS used by XSELECT region files."""
    with fits.open(event_path, memmap=False) as hdul:
        event_hdu = next(
            (
                hdu
                for hdu in hdul
                if getattr(hdu, "columns", None) is not None
                and {"X", "Y"}.issubset(
                    {str(name).upper() for name in hdu.columns.names}
                )
            ),
            None,
        )
        if event_hdu is None:
            raise ValueError(f"WXT event file lacks an X/Y event table: {event_path}")
        header = event_hdu.header
        names = [str(name).upper() for name in event_hdu.columns.names]
        x_index = names.index("X") + 1
        y_index = names.index("Y") + 1

        def keyword(prefix: str, index: int) -> Any:
            value = header.get(f"{prefix}{index}")
            if value is None:
                raise ValueError(
                    f"WXT event file lacks {prefix}{index} for X/Y WCS: {event_path}"
                )
            return value

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = [keyword("TCTYP", x_index), keyword("TCTYP", y_index)]
        wcs.wcs.crpix = [keyword("TCRPX", x_index), keyword("TCRPX", y_index)]
        wcs.wcs.crval = [keyword("TCRVL", x_index), keyword("TCRVL", y_index)]
        wcs.wcs.cdelt = [keyword("TCDLT", x_index), keyword("TCDLT", y_index)]
        x_unit = header.get(f"TCUNI{x_index}")
        y_unit = header.get(f"TCUNI{y_index}")
        if x_unit is not None and y_unit is not None:
            wcs.wcs.cunit = [x_unit, y_unit]
    return wcs


def _source_response_check(files: WXTObservationFiles, source: Path, *, confirmed: bool) -> dict:
    """Require the native 67-pixel aperture or an explicitly confirmed ARF."""
    if confirmed:
        return {"compatible": True, "basis": "user_confirmed_region_response", "arf": str(files.arf)}
    try:
        from regions import Regions, CirclePixelRegion

        wcs = _event_xy_wcs(files.cleaned_event)

        def circle(path):
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?im)^\s*physical\s*$", "image", text)
            if not re.search(r"(?im)^\s*(image|fk5|icrs)\s*$", text):
                text = "image\n" + text
            parsed = Regions.parse(text, format="ds9")
            region = _pixel_region(parsed[0], wcs) if len(parsed) == 1 else None
            if not isinstance(region, CirclePixelRegion) or not region.meta.get("include", True):
                raise ValueError("Source aperture must be a single inclusion circle")
            return np.array([region.center.x, region.center.y]), float(region.radius)

        center, radius = circle(source)
        if files.source_region is not None:
            native_center, native_radius = circle(files.source_region)
            basis = "native_source_region"
        elif files.pipeline_source_pha is not None:
            with fits.open(files.pipeline_source_pha, memmap=False) as hdul:
                region = hdul["REG00101"].data
                if len(region) != 1 or str(region[0]["SHAPE"]).strip().upper() != "CIRCLE":
                    raise ValueError("Native PHA region is not a single circle")
                row = region[0]
                native_center = np.array([float(row["X"][0])-1, float(row["Y"][0])-1])
                native_radius = float(row["R"][0])
            basis = "native_PHA_REG00101"
        else:
            raise ValueError("No native source aperture establishes the ARF position")
        # A 540-arcsec circle is 66.15 physical pixels in this L2 WCS. The
        # two-percent tolerance permits that documented standard approximation;
        # one pixel limits centroid rounding without accepting another source.
        compatible = (abs(native_radius-67) <= 1.34 and abs(radius-67) <= 1.34
                      and float(np.linalg.norm(center-native_center)) <= 1.0)
        return {"compatible": bool(compatible), "basis": basis, "arf": str(files.arf),
                "radius_pixels": radius, "native_radius_pixels": native_radius,
                "center_offset_pixels": float(np.linalg.norm(center-native_center)),
                "radius_tolerance_pixels": 1.34, "center_tolerance_pixels": 1.0}
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return {"compatible": False, "basis": "unverified", "reason": str(exc), "arf": str(files.arf)}


def _sector_polygon_physical(
    center: SkyCoord,
    start_deg: float,
    stop_deg: float,
    inner_arcsec: float,
    outer_arcsec: float,
    event_wcs: WCS,
    *,
    samples: int = 80,
) -> str:
    angles = np.linspace(start_deg, stop_deg, samples) * u.deg
    outer = center.directional_offset_by(angles, outer_arcsec * u.arcsec)
    inner = center.directional_offset_by(angles[::-1], inner_arcsec * u.arcsec)
    coords = SkyCoord(
        ra=np.concatenate((outer.ra.deg, inner.ra.deg)) * u.deg,
        dec=np.concatenate((outer.dec.deg, inner.dec.deg)) * u.deg,
        frame="fk5",
    )
    # ``world_to_pixel`` is zero-based, while the DS9 image coordinates used
    # by XSELECT are one-based.  A physical region is interpreted directly in
    # the event detector X/Y system, so add exactly one pixel here.
    detector_x, detector_y = event_wcs.world_to_pixel(coords)
    physical_x = np.asarray(detector_x, dtype=float) + 1.0
    physical_y = np.asarray(detector_y, dtype=float) + 1.0
    if not np.all(np.isfinite(physical_x)) or not np.all(np.isfinite(physical_y)):
        raise ValueError("Cross4lobes region extends outside the reference-map WCS")
    coords = zip(physical_x, physical_y)
    return "polygon(" + ",".join(f"{x:.7f},{y:.7f}" for x, y in coords) + ")"


def _write_background_region(
    path: Path,
    ra: float,
    dec: float,
    base_pa_deg: float,
    sectors: Sequence[tuple[float, float, float, float]],
    *,
    samples: int,
    event_path: Path,
) -> None:
    center = SkyCoord(ra, dec, unit="deg", frame="fk5")
    event_wcs = _event_xy_wcs(event_path)
    lines = ["# Region file format: DS9 version 4.1", "physical"]
    lines.extend(
        _sector_polygon_physical(
            center,
            float(base_pa_deg) + start,
            float(base_pa_deg) + stop,
            inner,
            outer,
            event_wcs,
            samples=samples,
        )
        for start, stop, inner, outer in sectors
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _infer_footprint_edge_pa_deg(path: Path) -> float:
    """Infer the four-fold background orientation from a non-zero footprint."""
    from scipy.spatial import ConvexHull

    with fits.open(path, memmap=False) as hdul:
        image_hdu = next(
            (hdu for hdu in hdul if hdu.data is not None and hdu.data.ndim == 2),
            None,
        )
        if image_hdu is None:
            raise ValueError(f"Footprint image contains no 2-D image: {path}")
        data = np.asarray(image_hdu.data, dtype=float)
        wcs = WCS(image_hdu.header).celestial

    mask = np.isfinite(data) & (data > 0)
    ys, xs = np.nonzero(mask)
    if xs.size < 200:
        raise ValueError(f"Footprint image has too few non-zero pixels: {path}")
    hull = ConvexHull(np.column_stack((xs.astype(float), ys.astype(float))))
    vertices = np.column_stack((xs[hull.vertices], ys[hull.vertices])).astype(float)
    segments = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    angles = np.degrees(np.arctan2(segments[:, 1], segments[:, 0])) % 180.0
    folded = np.where(angles >= 90.0, angles - 90.0, angles)
    phase = np.deg2rad(2.0 * folded)
    edge_angle = 0.5 * np.degrees(
        np.arctan2(np.sum(lengths * np.sin(phase)), np.sum(lengths * np.cos(phase)))
    )
    if edge_angle < 0.0:
        edge_angle += 90.0

    ny, nx = data.shape
    x0, y0 = (nx - 1.0) / 2.0, (ny - 1.0) / 2.0
    step = min(80.0, max(1.0, min(nx, ny) / 4.0))
    x1 = x0 + step * np.cos(np.deg2rad(edge_angle))
    y1 = y0 + step * np.sin(np.deg2rad(edge_angle))
    center = wcs.pixel_to_world(x0, y0)
    direction = wcs.pixel_to_world(x1, y1)
    return float(center.position_angle(direction).to_value(u.deg) % 360.0)


def _alpha_exposure_products(
    files: WXTObservationFiles,
) -> tuple[Path, Path, str, str | None]:
    """Return source/background maps used for WXT ON/OFF scaling.

    The source aperture is integrated on the unmasked ``.exp`` product.
    Background uses ``.expcorr`` when available because it carries the WXT
    spatial correction.  The caller may fall back to ``.exp`` when the
    corrected map has no usable background support.
    """
    if files.exposure_correction is not None:
        return files.exposure_map, files.exposure_correction, "expcorr", None
    return (
        files.exposure_map,
        files.exposure_map,
        "exp",
        "WXT .expcorr is unavailable; background exposure integration fell back "
        "to the ARM-excluded region on .exp.",
    )


def _cross4lobes_orientation(
    files: WXTObservationFiles,
) -> tuple[float, Path, str]:
    """Return the footprint-derived PA and its provenance for cross4lobes."""
    if files.image is not None:
        return _infer_footprint_edge_pa_deg(files.image), files.image, "img"
    if files.exposure_correction is not None:
        return (
            _infer_footprint_edge_pa_deg(files.exposure_correction),
            files.exposure_correction,
            "expcorr",
        )
    raise ValueError(
        "WXT cross4lobes background requires an .img footprint or .expcorr fallback"
    )


_DS9_REGION_SHAPE = re.compile(
    r"^\s*(?:[a-z][a-z0-9_]*\s*;\s*)?(?P<sign>[+-]?)\s*"
    r"(?P<shape>circle|annulus|polygon|ellipse|box|sector)\s*\(",
    re.IGNORECASE,
)


def _validate_arm_region(path: str | Path) -> tuple[str, ...]:
    """Return WXT ARM shapes, accepting a genuinely empty no-mask product."""

    region_path = Path(path)
    shape_lines: list[str] = []
    substantive_lines: list[str] = []
    for raw_line in region_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.lower().startswith("global"):
            continue
        if line.lower() in {"physical", "image", "fk5", "icrs", "j2000"}:
            continue
        substantive_lines.append(line)
        match = _DS9_REGION_SHAPE.match(line)
        if match is None:
            continue
        shape_lines.append(line)
    if not shape_lines and substantive_lines:
        raise ValueError(f"WXT ARM region contains no DS9 shapes: {region_path}")
    return tuple(shape_lines)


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
    if exposure <= 0 or backscal <= 0:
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


def _pha_total_counts(path: Path, pi_range: tuple[int, int] | None = None) -> int:
    with fits.open(path, memmap=False) as hdul:
        data = _fits_extension(hdul, "SPECTRUM").data
        if data is None or "COUNTS" not in data.names:
            raise ValueError(f"PHA lacks COUNTS: {path}")
        counts = np.asarray(data["COUNTS"], dtype=np.int64)
        if pi_range is not None:
            if "CHANNEL" not in data.names:
                raise ValueError(f"PHA lacks CHANNEL for band count check: {path}")
            channels = np.asarray(data["CHANNEL"], dtype=int)
            lo, hi = pi_range
            counts = counts[(channels >= lo) & (channels <= hi)]
        return int(counts.sum())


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

    rmf_channels = None
    with fits.open(rmf, memmap=False) as rmf_hdul:
        for hdu in rmf_hdul:
            data = hdu.data
            if data is not None and getattr(data, "names", None) and "CHANNEL" in data.names:
                rmf_channels = np.asarray(data["CHANNEL"], dtype=int)
                break
    if rmf_channels is not None and channels.size:
        if not np.all(np.isin(channels, rmf_channels)):
            raise ValueError("PHA CHANNEL values are not covered by RMF EBOUNDS")

    arf_bounds = None
    with fits.open(arf, memmap=False) as arf_hdul:
        for hdu in arf_hdul:
            data = hdu.data
            names = getattr(data, "names", None)
            if data is not None and names and {"ENERG_LO", "ENERG_HI"} <= set(names):
                lo = np.asarray(data["ENERG_LO"], dtype=float)
                hi = np.asarray(data["ENERG_HI"], dtype=float)
                if lo.size and hi.size:
                    arf_bounds = (float(np.nanmin(lo)), float(np.nanmax(hi)))
                break
    if arf_bounds is not None:
        fit_lo, fit_hi = fit_energy_range_keV
        if arf_bounds[0] > fit_lo or arf_bounds[1] < fit_hi:
            raise ValueError(
                f"ARF range {arf_bounds} does not cover fit range {fit_energy_range_keV}"
            )
    return {
        "pha_channels": int(channels.size),
        "rmf_channel_check": rmf_channels is not None,
        "arf_energy_range_keV": arf_bounds,
    }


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
            net = n_on - alpha*n_off
            snr = li_ma_snr(n_on, n_off, alpha, signed=True)
            count = n_on if minimum_source_counts is not None else net
            threshold = minimum_source_counts if minimum_source_counts is not None else minimum_net_counts
            eligible = (count > threshold and snr > minimum_significance) if strict_thresholds else (
                count >= threshold and snr >= minimum_significance)
            return TimeResolvedSegment(index=0, start=parts[0][0], stop=parts[-1][1],
                n_on=n_on, n_off=n_off, alpha=alpha, net_counts=net, significance=snr,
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



def _event_mjdref(path: Path) -> tuple[float, str] | None:
    with fits.open(path, memmap=False) as hdul:
        headers = [hdu.header for hdu in hdul]
        for header in headers:
            if "MJDREF" in header:
                mjdref = float(header["MJDREF"])
                return mjdref, str(header.get("TIMESYS", "TT")).lower()
            if "MJDREFI" in header or "MJDREFF" in header:
                mjdref = float(header.get("MJDREFI", 0.0)) + float(header.get("MJDREFF", 0.0))
                return mjdref, str(header.get("TIMESYS", "TT")).lower()
    return None


def _pipeline_t0(
    event: Path,
    trigger_time_utc: str | None,
    t100_start: float,
    mission: str | None,
) -> dict[str, Any]:
    """Return the single T0 definition used by duration outputs and plots."""
    if trigger_time_utc is not None:
        reference = _event_mjdref(event)
        trigger = Time(trigger_time_utc, scale="utc")
        mission_time = None
        if reference is not None:
            mjdref, scale = reference
            mission_time = float((trigger - Time(mjdref, format="mjd", scale=scale)).to_value("s"))
        return {
            "source": "external_trigger",
            "mission_time_s": mission_time,
            "utc": trigger.utc.isot,
        }
    anchor = time_from_mission_seconds(mission, t100_start)
    return {
        "source": "t100_start",
        "mission_time_s": float(t100_start),
        "utc": anchor.utc.isot if anchor is not None else None,
    }


def _time_reference_provenance(
    event: Path, anchor: Time | None, mission_time_s: float | None
) -> dict[str, Any]:
    """Record, but do not replace, the FITS clock consistency check."""
    reference = _event_mjdref(event)
    if reference is None:
        return {"available": False, "matches_mission_clock": None}
    mjdref, scale = reference
    result: dict[str, Any] = {
        "available": True,
        "mjdref": mjdref,
        "timesys": scale.upper(),
    }
    if anchor is None or mission_time_s is None or not np.isfinite(mission_time_s):
        result["matches_mission_clock"] = None
        return result
    from_fits = Time(mjdref, format="mjd", scale=scale) + TimeDelta(
        float(mission_time_s), format="sec"
    )
    delta_s = float((anchor - from_fits).to_value("sec"))
    result.update(
        {
            "utc_from_fits": from_fits.utc.isot,
            "mission_clock_delta_s": delta_s,
            "matches_mission_clock": abs(delta_s) <= 1e-3,
        }
    )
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


_XSELECT_STAGES = frozenset({
    "provisional_events", "final_events", "standard_products", "lightcurves", "t100_spectra",
    "t90_spectra", "bayesian_block_spectra",
})


@register_pipeline("ep.wxt.pointing")
class WXTPointingPipeline(InstrumentPipeline[WXTPointingInput, WXTPointingResult]):
    """Normal-pointing WXT workflow with explicit region review."""

    stages = (
        PipelineStage("discover"),
        PipelineStage("pipeline_spectrum", ("discover",)),
        PipelineStage("regions", ("discover",)),
        PipelineStage("provisional_events", ("discover", "regions")),
        PipelineStage("exposure_arm_qc", ("discover", "regions", "provisional_events")),
        PipelineStage("cosmic_ray_qc", ("discover", "provisional_events", "exposure_arm_qc")),
        PipelineStage("final_events", ("discover", "regions", "exposure_arm_qc", "cosmic_ray_qc")),
        PipelineStage("standard_products", ("discover", "regions", "final_events", "exposure_arm_qc")),
        PipelineStage("galactic_absorption", ("discover",)),
        PipelineStage("duration", ("final_events", "exposure_arm_qc")),
        PipelineStage("lightcurves", ("discover", "regions", "final_events", "exposure_arm_qc", "duration", "standard_products")),
        PipelineStage("t100_spectra", ("discover", "regions", "duration", "exposure_arm_qc")),
        PipelineStage("t90_spectra", ("discover", "regions", "duration", "exposure_arm_qc")),
        PipelineStage("ogip_finalize", ("discover", "final_events", "duration", "t100_spectra", "t90_spectra", "exposure_arm_qc")),
        PipelineStage("bayesian_block_spectra", ("discover", "regions", "duration", "final_events", "ogip_finalize", "exposure_arm_qc")),
        PipelineStage("fit", ("discover", "galactic_absorption", "pipeline_spectrum", "ogip_finalize", "bayesian_block_spectra")),
        PipelineStage("fluxcurve", ("lightcurves", "duration", "fit", "bayesian_block_spectra")),
        PipelineStage("report", tuple(stage for stage in (
            "discover", "galactic_absorption", "regions", "provisional_events",
            "exposure_arm_qc", "cosmic_ray_qc", "final_events", "standard_products", "lightcurves", "duration",
            "pipeline_spectrum", "t100_spectra", "t90_spectra", "ogip_finalize",
            "bayesian_block_spectra", "fit",
            "fluxcurve",
        ))),
    )

    def __init__(
        self,
        input_data: WXTPointingInput,
        *,
        config: InstrumentConfig,
        extractor: Extractor = extract_products_with_xselect,
        nhtot_query: Callable[..., dict[str, Any]] | None = None,
        catalog: Catalog | None = None,
    ):
        super().__init__(input_data, config=config)
        self.analysis_workspace = self.workspace
        self.extractor = extractor
        self.nhtot_query = nhtot_query
        self._catalog = catalog
        self._catalog_files: WXTObservationFiles | None = None

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        config: InstrumentConfig,
        target_name: str | None = None,
        ra_deg: float,
        dec_deg: float,
        source_label: str | None = None,
        output_root: Path | str | None = None,
        target_id: str | None = None,
        source_id: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Build a pointing workflow from scanned products.

        The target name identifies the astronomical object, such as ``EP260119a``.
        The optional source label identifies its files in the observation, such
        as ``s1``. The legacy keywords ``target_id`` and ``source_id`` refer to
        these same two values.
        """
        if target_name is not None and target_id is not None and target_name != target_id:
            raise ValueError("target_name and target_id must agree")
        if source_label is not None and source_id is not None and source_label != source_id:
            raise ValueError("source_label and source_id must agree")
        if target_name is None:
            target_name = target_id
        if target_name is None:
            raise TypeError("target_name is required")
        input_options = {
            field.name: kwargs.pop(field.name)
            for field in fields(WXTPointingInput)
            if field.name != "root" and field.name in kwargs
        }
        input_data = WXTPointingInput(
            target_id=target_name, root=catalog.root, output_root=output_root,
            ra_deg=ra_deg, dec_deg=dec_deg,
            source_id=source_label if source_label is not None else source_id,
            **input_options,
        )
        return cls(input_data, config=config, catalog=catalog, **kwargs)

    def run(
        self,
        *,
        until: str | None = None,
        resume: bool | None = None,
    ) -> WXTPointingResult:
        """Run the WXT pipeline with a concrete result type for callers and IDEs."""

        if self.analysis_workspace != self.workspace:
            (self.analysis_workspace / ".pipeline").mkdir(parents=True, exist_ok=True)
        return cast(WXTPointingResult, super().run(until=until, resume=resume))

    def input_fingerprint_data(self) -> Any:
        if self.analysis_workspace == self.workspace:
            return self.input
        return replace(self.input, redshift=0.0)

    def _stage_path(self, name: str) -> Path:
        if name in {"fit", "fluxcurve", "report"} and self.analysis_workspace != self.workspace:
            return self.analysis_workspace / ".pipeline" / f"{name}.json"
        return super()._stage_path(name)

    def include_config_in_input_fingerprint(self) -> bool:
        """Let each WXT stage track its own configuration dependencies."""
        return False

    def stage_input_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Include a user-supplied XSELECT mission database in extraction fingerprints."""
        override = os.environ.get("XSELECT_MDB")
        return (Path(override),) if override and stage.name in _XSELECT_STAGES else ()

    def stage_config_dependencies(self, stage: PipelineStage) -> Any:
        """Track consumed configuration groups; upstream hashes cover propagation.

        Extraction groups are conservative: shared extraction options may refresh
        several extraction stages. The report records the entire configuration,
        so any configuration change refreshes it without discarding analysis.
        """
        config = self.config
        groups = {
            "discover": ("scanner", "scan_rules", "detector", "detector_pattern", "modules"),
            "galactic_absorption": ("galactic_absorption",),
            "pipeline_spectrum": ("spectrum", "energy_range_keV"),
            "regions": ("regions",),
            "provisional_events": ("extraction",),
            "exposure_arm_qc": ("background_scaling", "regions"),
            "cosmic_ray_qc": ("plotting",),
            "final_events": ("extraction",),
            "duration": ("duration", "mission", "plotting"),
            "lightcurves": ("extraction", "plotting"),
            "standard_products": ("extraction", "background_scaling"),
            "t100_spectra": ("extraction", "background_scaling"),
            "t90_spectra": ("extraction", "background_scaling"),
            "ogip_finalize": ("background_scaling", "extraction", "spectrum", "energy_range_keV"),
            "bayesian_block_spectra": ("bayesian_block_spectra", "extraction", "background_scaling"),
            "fit": ("fitting", "bxa", "spectrum", "energy_range_keV", "plotting", "response_type"),
            "fluxcurve": ("flux_curve", "spectrum", "energy_range_keV", "plotting"),
        }
        if stage.name not in groups:
            # Report serializes all config; unknown stages stay conservative.
            return {"config": config, "redshift": self.input.redshift}
        dependencies = {name: getattr(config, name) for name in groups[stage.name]}
        dependencies["instrument"] = (config.name, config.pipeline)
        if stage.name == "discover" and self._catalog_files is not None:
            # Paths and selection identity invalidate a changed catalog view.
            # The discovered files' content is checked by the stage output fingerprints.
            dependencies["catalog_selection"] = asdict(self._catalog_files)
        if stage.name == "fit":
            dependencies["redshift"] = self.input.redshift
            if config.fitting.enabled and config.fitting.method != "bxa":
                dependencies["flux_band_keV"] = self._fit_flux_band_keV
        if stage.name in _XSELECT_STAGES:
            dependencies["command_timeout_s"] = config.execution.command_timeout_s
        return dependencies

    @property
    def _fit_flux_band_keV(self) -> tuple[float, float]:
        return self.config.flux_curve.energy_range_keV or EP_FLUX_BAND_KEV

    @property
    def _flux_curve_band_label(self) -> str:
        # BXA has its own flux configuration and keeps its existing display label.
        emin, emax = EP_FLUX_BAND_KEV if self.config.fitting.method == "bxa" else self._fit_flux_band_keV
        return f"{emin:g}-{emax:g} keV"

    def stage_code_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Resolve the loaded source files that affect the selected stage.

        Resolve against the active editable or wheel installation.
        A missing declared file fails in the base stage fingerprint.
        """
        if stage.name == "cosmic_ray_qc":
            return (Path(__file__).with_name("cosmic_rays.py"),)

        from .. import fit_cache, fit_kwargs
        from jinwu import io, time
        from jinwu.instruments import base as instrument_base, config, ep_reports
        from jinwu.integrations import heasoft, heasoft_grouping, xselect
        from jinwu.integrations.xspec import session as xspec_session_module
        from jinwu.ogip import base, data
        from jinwu.plotting import plot, plotstyle
        from jinwu.spectral import bxa_fit, fit, galactic, spectrum_prep
        from jinwu.timing import binning, timescale
        from jinwu.utils import provenance
        from jinwu.workflows import products

        scan_dependencies = (instrument_base, WXTScanner)
        dependencies = {
            "discover": (*scan_dependencies, config),
            "galactic_absorption": (galactic,),
            "regions": (xselect,),
            "provisional_events": (xselect,),
            "final_events": (xselect,),
            "lightcurves": (base, data, plot, plotstyle, products, time, xselect),
            "duration": (products, plot, binning, timescale, time, io, data),
            "standard_products": (xselect, products, io),
            "t100_spectra": (xselect,),
            "t90_spectra": (xselect,),
            "ogip_finalize": (li_ma_snr, products),
            "bayesian_block_spectra": (xselect,),
            "fit": (
                *scan_dependencies,
                config, fit, xspec_session_module, spectrum_prep, heasoft_grouping,
                heasoft, bxa_fit, products, plot, fit_kwargs, fit_cache,
            ),
            "fluxcurve": (products, plotstyle),
            "report": (ep_reports, provenance),
        }
        return tuple(module_source_path(source) for source in dependencies.get(stage.name, ()))

    @property
    def approval_path(self) -> Path:
        return self.workspace / "regions" / "approved.json"

    def _has_current_region_approval(self) -> bool:
        """审批是否仍然对应当前 regions.json 内容（哈希校验）。"""
        approval = self.approval_path
        region_manifest = self.workspace / "regions" / "regions.json"
        if not approval.is_file() or not region_manifest.is_file():
            return False
        try:
            payload = json.loads(approval.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        recorded = payload.get("region_manifest_sha256")
        return bool(recorded) and recorded == _file_hash(region_manifest)

    def approve_regions(self, *, note: str = "approved") -> Path:
        """Approve the current region proposal and allow downstream stages."""
        region_manifest = self.workspace / "regions" / "regions.json"
        if not region_manifest.is_file():
            raise RuntimeError("Run the pipeline through exposure_arm_qc before approval")
        payload = json.loads(region_manifest.read_text(encoding="utf-8"))
        approval = {
            "note": note,
            "region_manifest_sha256": _file_hash(region_manifest),
        }
        return _json_dump(self.approval_path, approval)

    def validate_input(self) -> None:
        if self.config.name.upper() != "WXT":
            raise ValueError(f"WXTPointingPipeline requires WXT config, got {self.config.name}")
        if self.config.reporting.enabled and self.config.reporting.language != "zh":
            raise NotImplementedError(
                "WXT 报告目前仅支持 language='zh'；其他语言为未来实现"
            )
        root = self.input.resolved_root()
        if not root.is_dir():
            raise FileNotFoundError(f"WXT product directory does not exist: {root}")
        if not np.isfinite(float(self.input.ra_deg)) or not 0.0 <= float(self.input.ra_deg) < 360.0:
            raise ValueError("ra_deg must be finite and in [0, 360)")
        if not np.isfinite(float(self.input.dec_deg)) or not -90.0 <= float(self.input.dec_deg) <= 90.0:
            raise ValueError("dec_deg must be finite and in [-90, 90]")
        if self.input.trigger_time_utc is not None:
            try:
                Time(self.input.trigger_time_utc, scale="utc")
            except Exception as exc:
                raise ValueError("trigger_time_utc must be a valid UTC time") from exc
        if self.input.cosmic_ray_frame_count_threshold < 0:
            raise ValueError("cosmic_ray_frame_count_threshold must be non-negative")
        if self.input.time_range_met is not None:
            lo, hi = self.input.time_range_met
            if not np.isfinite([lo, hi]).all() or hi <= lo:
                raise ValueError("time_range_met requires finite increasing EP MET bounds")
        if self._catalog is not None:
            files = discover_wxt_files(
                self.input, config=cast(InstrumentConfig, self.config), catalog=self._catalog,
            )
            for path in asdict(files).values():
                if isinstance(path, Path) and not path.is_file():
                    raise FileNotFoundError(f"WXT catalog product does not exist: {path}")
            self._catalog_files = files

    def _files(self, context: Mapping[str, StageResult]) -> WXTObservationFiles:
        data = context["discover"].data
        expected_root = self.input.resolved_root()
        discovered_root = data.get("discovery_root")
        if discovered_root is None:
            raise RuntimeError(
                "WXT discover metadata does not record its input root; rerun with "
                "resume=False to rebuild stale pipeline manifests"
            )
        resolved_discovered_root = Path(discovered_root).expanduser().resolve()
        if resolved_discovered_root != expected_root:
            raise RuntimeError(
                "WXT discover result belongs to a different input directory: "
                f"cached={resolved_discovered_root}, current={expected_root}. "
                "Rerun with resume=False."
            )
        path_fields = {
            "cleaned_event", "exposure_map", "exposure_correction", "image", "arm_region",
            "rmf", "arf", "gti", "source_region", "background_region", "source_catalog",
            "pipeline_source_pha", "pipeline_background_pha",
            "unfiltered_event",
        }
        payload = {
            key: (Path(value) if key in path_fields and value is not None else value)
            for key, value in data.items()
            if key in WXTObservationFiles.__dataclass_fields__
        }
        files = WXTObservationFiles(**payload)
        cosmic = context.get("cosmic_ray_qc")
        if cosmic and cosmic.outputs.get("filtered_event"):
            files = replace(files, cleaned_event=Path(cosmic.outputs["filtered_event"]),
                            exposure_map=Path(cosmic.outputs["filtered_exposure_map"]),
                            exposure_correction=(Path(cosmic.outputs["filtered_exposure_correction"])
                                if cosmic.outputs.get("filtered_exposure_correction") else None))
        return files

    def _prefix(self, files: WXTObservationFiles) -> str:
        detector = files.detector.replace("CMOS", "CMOS")
        return _safe_token(f"ep{files.obsid}_wxt{detector}_{self.input.target_name}")

    def _extract(
        self,
        files: WXTObservationFiles,
        *,
        outdir: Path,
        label: str,
        role: str,
        products: Sequence[str],
        regions: Sequence[Path],
        time_range: tuple[float, float] | None = None,
        stage: str,
        filter_energy_band: bool = True,
        band_name: str = "full",
    ) -> XSelectRunResult:
        band = self.config.extraction.bands.get(band_name)
        if band is None:
            raise ValueError(f"Unknown extraction band: {band_name}")
        pha_range = band.pi_range if band is not None and filter_energy_band else None
        with self.stage_environment(stage) as env, xselect_mdb_environment(env) as extraction_env:
            return self.extractor(
                files.cleaned_event,
                outdir,
                products=products,
                prefix=self._prefix(files),
                label=label,
                role=role,
                time_range=time_range if time_range is not None else self.input.time_range_met,
                time_format=self.config.extraction.time_format,
                pha_range=pha_range,
                region=regions,
                lc_binsize=(
                    self.config.extraction.lightcurve_binsize_s
                    if "lightcurve" in products else None
                ),
                image_binsize=(
                    self.config.extraction.image_binsize if "image" in products else None
                ),
                overwrite=True,
                env=extraction_env,
                timeout=(
                    self.config.extraction.timeout_s
                    or self.config.execution.command_timeout_s
                ),
            )

    def execute_stage(self, stage: PipelineStage, context: Mapping[str, StageResult]) -> StageResult:
        if stage.name not in {"discover", "galactic_absorption", "pipeline_spectrum", "fit", "fluxcurve", "report"}:
            files = self._files(context)
            if files.cleaned_event is None or files.exposure_map is None:
                return StageResult(data={"status": "missing_inputs", "reason":
                    "L3-only input: event and exposure map are required for timing/re-extraction",
                    "segments": [], "bands": {}})
        handler = getattr(self, f"_stage_{stage.name}")
        return handler(context)

    def _stage_cosmic_ray_qc(self, context) -> StageResult:
        from .cosmic_rays import screen_cosmic_ray_frames

        files = self._files(context)
        result = screen_cosmic_ray_frames(
            files.cleaned_event, Path(context["provisional_events"].outputs["source_event"]),
            files.unfiltered_event, self.workspace / "cosmic_ray_qc",
            threshold=self.input.cosmic_ray_frame_count_threshold,
            confirmed_frames=self.input.confirmed_cosmic_ray_frames,
            make_plots=self.config.plotting.enabled,
        )
        outputs = dict(result.pop("outputs", {}))
        if result.get("live_exposure_fraction") is not None:
            for name in ("exposure_map", "exposure_correction"):
                original = getattr(files, name)
                if original is None:
                    continue
                with fits.open(original, memmap=False) as hdul:
                    copied = fits.HDUList([hdu.copy() for hdu in hdul])
                for hdu in copied:
                    if hdu.data is not None and isinstance(hdu.data, np.ndarray) and hdu.data.dtype.names is None:
                        hdu.data = np.asarray(hdu.data, dtype=float) * result["live_exposure_fraction"]
                path = self.workspace / "cosmic_ray_qc" / original.name
                copied.writeto(path, overwrite=True)
                outputs[f"filtered_{name}"] = str(path)
        path = _json_dump(self.workspace / "cosmic_ray_qc" / "cosmic_ray_qc.json", result)
        outputs["manifest"] = str(path)
        return StageResult(status=(PipelineStatus.NEEDS_REVIEW if result.get("requires_review")
                                  else PipelineStatus.COMPLETED), outputs=outputs, data=result,
                           message=("Confirmed frames cannot be safely excluded: inspect CMOSFRAM/time metadata"
                                    if result.get("requires_review") else None))

    def _stage_discover(self, context) -> StageResult:
        files = self._catalog_files
        if files is None:
            files = discover_wxt_files(self.input, config=self.config, catalog=self._catalog)
        outputs = {
            key: str(value)
            for key, value in asdict(files).items()
            if isinstance(value, Path)
        }
        data = {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(files).items()
        }
        data["discovery_root"] = str(self.input.resolved_root())
        return StageResult(outputs=outputs, data=data)

    def _stage_galactic_absorption(self, context) -> StageResult:
        config = self.config.galactic_absorption
        cache = self.workspace / "galactic_absorption" / "nhtot.json"
        result = resolve_galactic_absorption(
            self.input.ra_deg,
            self.input.dec_deg,
            cache_path=cache,
            equinox=config.equinox,
            service=config.service,
            timeout_s=config.timeout_s,
            use_cache=config.use_cache,
            query=self.nhtot_query,
        )
        return StageResult(outputs={"nhtot": str(cache)}, data=result.to_dict())

    def _stage_pipeline_spectrum(self, context) -> StageResult:
        """Register and validate the source spectrum delivered in the input directory.

        This product is intentionally not rewritten: its background scaling and
        response links belong to the upstream WXT pipeline and must remain
        distinguishable from Jinwu's T100/T90 re-extractions.
        """
        files = self._files(context)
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
                self.config.spectrum.fit_energy_range_keV or self.config.energy_range_keV
            ),
        )
        with fits.open(source, memmap=False) as hdul:
            gti = hdul["GTI"].data if "GTI" in hdul else None
            start = float(np.min(gti["START"])) if gti is not None and len(gti) else None
            stop = float(np.max(gti["STOP"])) if gti is not None and len(gti) else None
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
                "response_checks": response_checks,
                "start_met": start,
                "stop_met": stop,
            },
        )

    def _copy_or_generate_regions(
        self, files: WXTObservationFiles
    ) -> tuple[Path, Path, str, str, dict[str, Any]]:
        region_dir = self.workspace / "regions"
        region_dir.mkdir(parents=True, exist_ok=True)
        source_out = region_dir / "source.reg"
        background_out = region_dir / "background.reg"

        source_input = Path(self.input.source_region).expanduser().resolve() if self.input.source_region else files.source_region
        background_input = (
            Path(self.input.background_region).expanduser().resolve()
            if self.input.background_region
            else None
        )
        background_metadata: dict[str, Any] = {
            "background_strategy": self.config.regions.background_strategy,
            "official_background_region": (
                str(files.background_region) if files.background_region else None
            ),
        }
        if source_input is not None:
            shutil.copy2(source_input, source_out)
            source_origin = "user" if self.input.source_region else "official"
        else:
            if self.input.ra_deg is None or self.input.dec_deg is None:
                raise ValueError("Generating a WXT source region requires ra_deg and dec_deg")
            radius = self.config.regions.source_radius_arcsec
            if radius is None:
                raise ValueError("WXT source_radius_arcsec is not configured")
            _write_source_region(source_out, self.input.ra_deg, self.input.dec_deg, radius)
            source_origin = "generated"

        if background_input is not None:
            shutil.copy2(background_input, background_out)
            background_origin = "user"
            background_metadata["background_strategy"] = "user_region"
        else:
            if self.input.ra_deg is None or self.input.dec_deg is None:
                raise ValueError("Generating a WXT background region requires ra_deg and dec_deg")
            if self.config.regions.background_strategy != "generated_cross4lobes":
                raise ValueError(
                    "WXT requires background_strategy='generated_cross4lobes' "
                    "unless an explicit background_region is provided"
                )
            if self.config.regions.background_orientation != "footprint_edge":
                raise ValueError(
                    "WXT generated_cross4lobes requires background_orientation='footprint_edge'"
                )
            base_pa, orientation_path, orientation_product = _cross4lobes_orientation(files)
            _write_background_region(
                background_out,
                self.input.ra_deg,
                self.input.dec_deg,
                base_pa,
                self.config.regions.background_sectors,
                samples=self.config.regions.background_polygon_samples,
                event_path=files.cleaned_event,
            )
            background_origin = "generated_cross4lobes"
            background_metadata.update(
                {
                    "base_pa_deg": base_pa,
                    "orientation_path": str(orientation_path),
                    "orientation_product": orientation_product,
                    "orientation_sha256": _file_hash(orientation_path),
                    "coordinate_frame": "physical",
                    "event_wcs_path": str(files.cleaned_event),
                    "event_wcs_sha256": _file_hash(files.cleaned_event),
                    "sectors": [list(item) for item in self.config.regions.background_sectors],
                    "polygon_samples": self.config.regions.background_polygon_samples,
                }
            )
        return source_out, background_out, source_origin, background_origin, background_metadata

    def _stage_regions(self, context) -> StageResult:
        files = self._files(context)
        source, background, source_origin, background_origin, background_metadata = (
            self._copy_or_generate_regions(files)
        )
        arm_shapes: tuple[str, ...] = ()
        response_check = _source_response_check(files, source, confirmed=self.input.response_compatible)
        effective_background = background
        arm_mask_status = "unavailable"
        if files.arm_region is not None:
            arm_shapes = _validate_arm_region(files.arm_region)
            if arm_shapes:
                effective_background = build_effective_ds9_region(
                    background,
                    (files.arm_region,),
                    self.workspace / "regions" / "background_effective.reg",
                    default_frame="physical",
                )
                arm_mask_status = "applied"
            else:
                arm_mask_status = "empty_no_exclusion"
        region_manifest = _json_dump(
            self.workspace / "regions" / "regions.json",
            {
                "source": str(source),
                "background": str(background),
                "background_effective": str(effective_background),
                "arm": str(files.arm_region) if files.arm_region else None,
                "arm_mask_status": arm_mask_status,
                "source_origin": source_origin,
                "source_response_check": response_check,
                "background_origin": background_origin,
                **background_metadata,
                "source_sha256": _file_hash(source),
                "background_sha256": _file_hash(background),
                "background_effective_sha256": _file_hash(effective_background),
                "arm_sha256": _file_hash(files.arm_region) if files.arm_region else None,
                "background_effective_semantics": (
                    "background_minus_arm" if arm_shapes else "background"
                ),
                "background_extraction_regions": [str(effective_background)],
                "arm_exclusion_shape_count": len(arm_shapes),
            },
        )
        return StageResult(
            outputs={
                "source_region": str(source),
                "background_region": str(background),
                "background_effective_region": str(effective_background),
                "manifest": str(region_manifest),
            },
            data={
                "source_origin": source_origin,
                "source_response_check": response_check,
                "background_origin": background_origin,
                **background_metadata,
            },
        )

    def _region_paths(self, context) -> tuple[Path, Path, list[Path]]:
        outputs = context["regions"].outputs
        source = Path(outputs["source_region"])
        background = Path(outputs["background_region"])
        effective_background = Path(outputs["background_effective_region"])
        return source, background, [effective_background]

    def _stage_provisional_events(self, context) -> StageResult:
        files = self._files(context)
        source_region, _, background_regions = self._region_paths(context)
        outdir = self.workspace / "provisional"
        src = self._extract(
            files, outdir=outdir, label="provisional_full", role="src",
            products=("events", "image"), regions=[source_region], stage="provisional_events_src",
        )
        bkg = self._extract(
            files, outdir=outdir, label="provisional_full", role="bkg",
            products=("events", "image"), regions=background_regions, stage="provisional_events_bkg",
        )
        required = {"source_event": src.events, "source_image": src.image, "background_event": bkg.events, "background_image": bkg.image}
        if any(value is None for value in required.values()):
            raise RuntimeError("XSELECT did not return all provisional WXT products")
        outputs = {key: str(value) for key, value in required.items() if value is not None}
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs)

    def _stage_exposure_arm_qc(self, context) -> StageResult:
        files = self._files(context)
        source_region, background_region, background_regions = self._region_paths(context)
        mode = self.config.background_scaling.mask_mode
        source_map, background_map, background_product, fallback_warning = (
            _alpha_exposure_products(files)
        )
        try:
            source = measure_region_exposure(source_map, source_region, mask_mode=mode)
        except ValueError as exc:
            raise ValueError(
                "Source region has no usable support on the WXT .exp exposure map; "
                "this is not an .expcorr background-mask failure. Verify the target "
                "coordinates, input product directory, and cached discover result, "
                "then rerun with resume=False. "
                f"source_region={source_region}, exposure_map={source_map}, "
                f"input_root={self.input.resolved_root()}; cause: {exc}"
            ) from exc

        try:
            before = measure_region_exposure(
                background_map,
                background_region,
                mask_mode=mode,
            )
            background = measure_region_exposure(
                background_map,
                background_regions[0],
                mask_mode=mode,
            )
        except ValueError as exc:
            if background_map == files.exposure_map:
                raise
            fallback_warning = (
                f"WXT .expcorr could not support the selected background region "
                f"({exc}); background exposure integration fell back to the "
                "ARM-excluded region on .exp."
            )
            background_map = files.exposure_map
            background_product = "exp"
            before = measure_region_exposure(
                background_map,
                background_region,
                mask_mode=mode,
            )
            background = measure_region_exposure(
                background_map,
                background_regions[0],
                mask_mode=mode,
            )
        alpha = source.exposure_sum / background.exposure_sum
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Invalid WXT exposure-map alpha: {alpha}")
        scaling = BackgroundScalingResult(
            alpha=alpha,
            source=source,
            background=background,
            background_before_arm=before,
            arm_excluded_exposure=max(before.exposure_sum - background.exposure_sum, 0.0),
            source_exposure_product="exp",
            source_exposure_path=str(source_map),
            source_exposure_sha256=_file_hash(source_map),
            background_exposure_product=background_product,
            background_exposure_path=str(background_map),
            background_exposure_sha256=_file_hash(background_map),
            background_fallback_warning=fallback_warning,
        )
        data = asdict(scaling)
        data["source_response_check"] = context["regions"].data.get("source_response_check", {})
        # Compatibility aliases for consumers of the earlier single-map QC schema.
        data.update(
            {
                "exposure_product": (
                    "exp" if background_product == "exp" else "exp/expcorr"
                ),
                "exposure_path": str(background_map),
                "exposure_sha256": _file_hash(background_map),
                "fallback_warning": fallback_warning,
            }
        )
        data["exposure_coverage_warning"] = (
            min(source.coverage_fraction, background.coverage_fraction) < 1.0
        )
        data["boundary_clipping_warning"] = (
            min(source.in_map_fraction, background.in_map_fraction) < 1.0
        )
        data["skipped_degenerate_exclusions"] = (
            background.skipped_degenerate_exclusions
        )
        data["region_geometry_warning"] = (
            "Ignored "
            f"{background.skipped_degenerate_exclusions} zero-area background "
            "exclusion polygon(s); they have no geometric or exposure contribution."
            if background.skipped_degenerate_exclusions
            else None
        )
        if fallback_warning is not None:
            data["warning"] = fallback_warning
        qc = _json_dump(self.workspace / "regions" / "exposure_qc.json", data)
        has_approval = self._has_current_region_approval()
        needs_review = (
            self.config.regions.require_review
            and not self.input.auto_approve_regions
            and not has_approval
        )
        response_unverified = not data["source_response_check"].get("compatible", False)
        needs_review = needs_review or response_unverified
        if self.input.auto_approve_regions and not has_approval and not response_unverified:
            self.approve_regions(note="auto-approved by WXTPointingInput")
        if needs_review:
            return StageResult(
                status=PipelineStatus.NEEDS_REVIEW,
                outputs={"qc": str(qc), "region_manifest": context["regions"].outputs["manifest"]},
                data=data,
                message=("Source aperture/ARF compatibility needs review; supply its compatible response and "
                         "set response_compatible=True" if response_unverified else
                         "Review source/background/ARM exposure diagnostics and call approve_regions()"),
            )
        outputs = {"qc": str(qc)}
        if self._has_current_region_approval():
            outputs["approval"] = str(self.approval_path)
        return StageResult(outputs=outputs, data=data)

    def _stage_final_events(self, context) -> StageResult:
        files = self._files(context)
        source_region, _, background_regions = self._region_paths(context)
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        exposure_fraction = context.get("cosmic_ray_qc", StageResult()).data.get("live_exposure_fraction", 1.0)
        source_sum = float(context["exposure_arm_qc"].data["source"]["exposure_sum"]) * exposure_fraction
        background_sum = float(context["exposure_arm_qc"].data["background"]["exposure_sum"]) * exposure_fraction
        outdir = self.workspace / "events"
        src = self._extract(
            files, outdir=outdir, label="search_full", role="src",
            products=("events",), regions=[source_region], stage="final_events_src",
        )
        bkg = self._extract(
            files, outdir=outdir, label="search_full", role="bkg",
            products=("events",), regions=background_regions, stage="final_events_bkg",
        )
        if src.events is None or bkg.events is None:
            raise RuntimeError("XSELECT did not return final source/background events")
        _write_event_scaling(src.events, alpha, source_sum)
        _write_event_scaling(bkg.events, 1.0, background_sum)
        outputs = {"source_event": str(src.events), "background_event": str(bkg.events)}
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs, data={"alpha": alpha})

    def _stage_standard_products(self, context) -> StageResult:
        files = self._files(context)
        source_region, _, background_regions = self._region_paths(context)
        window = self.input.time_range_met
        spectrum = self._extract_duration_spectrum(
            context, label="observation", start=window[0] if window else None, stop=window[1] if window else None,
        )
        outputs = dict(spectrum.outputs)
        outputs.update({key: context["final_events"].outputs[key] for key in ("source_event", "background_event")})
        for band_name in self.config.extraction.bands:
            outdir = self.workspace / "lightcurves" / band_name
            src = self._extract(
                files, outdir=outdir, label=f"{band_name}_fixed", role="src",
                products=("lightcurve",), regions=[source_region],
                stage=f"lightcurve_{band_name}_src", band_name=band_name,
            )
            bkg = self._extract(
                files, outdir=outdir, label=f"{band_name}_fixed", role="bkg",
                products=("lightcurve",), regions=background_regions,
                stage=f"lightcurve_{band_name}_bkg", band_name=band_name,
            )
            if src.lightcurve is None or bkg.lightcurve is None:
                raise RuntimeError(f"XSELECT did not return {band_name} light curves")
            prefix = f"{band_name}_source"
            outputs.update(collect_xselect_artifacts(src).outputs(prefix))
            outputs.update(collect_xselect_artifacts(bkg).outputs(f"{band_name}_background"))
            outputs[f"{band_name}_source_lc"] = str(src.lightcurve)
            outputs[f"{band_name}_background_lc"] = str(bkg.lightcurve)
            net = build_net_lightcurve(src.lightcurve, bkg.lightcurve, alpha=context["final_events"].data["alpha"])
            base = outdir / f"{self._prefix(files)}_{band_name}_net_lc"
            outputs.update({f"{band_name}_{key}": str(path) for key, path in save_net_lightcurve(net, base).items()})
        return StageResult(outputs=outputs)

    def _stage_lightcurves(self, context) -> StageResult:
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        duration = context["duration"].data
        t0 = duration.get("t0") or {}
        t0_met = t0.get("mission_time_s")
        try:
            timezero = float(t0_met)
        except (TypeError, ValueError):
            timezero = math.nan
        if not np.isfinite(timezero):
            raise RuntimeError("Duration stage did not provide a finite T0 mission time for light curves")
        time_axis = dict(duration.get("time_axis") or {})
        time_anchor = None
        utc = t0.get("utc")
        if utc is not None:
            try:
                time_anchor = Time(str(utc), scale="utc")
            except Exception as exc:
                logger.debug("Duration UTC anchor could not be reconstructed: %s", exc)
                time_axis["relative_seconds_only"] = True
                time_axis["warning"] = (
                    "Duration UTC anchor could not be reconstructed; "
                    "light curves use relative T0 seconds without a UTC label."
                )
        outputs: dict[str, str] = {}
        bands_data: dict[str, Any] = {}
        raw = context["standard_products"].outputs
        for band_name, band in self.config.extraction.bands.items():
            base = Path(raw[f"{band_name}_net_ecsv"])
            plots = ()
            if self.config.plotting.enabled:
                plots = plot_net_lightcurve(
                    load_net_lightcurve(base), base.with_name(base.stem + "_plot"),
                    title=f"{self.input.target_name} WXT {band_name} count light curve",
                    timezero=timezero,
                    timezero_obj=time_anchor,
                    formats=self.config.plotting.formats,
                    dpi=self.config.plotting.dpi,
                )
                if self.config.plotting.required and len(plots) != len(self.config.plotting.formats):
                    raise RuntimeError(f"Required {band_name} light-curve plots were not produced")
            outputs.update({key: value for key, value in raw.items() if key.startswith(f"{band_name}_")})
            outputs.update({f"{band_name}_plot_{path.suffix.lstrip('.')}": str(path) for path in plots})
            bands_data[band_name] = {
                "energy_range_keV": list(band.energy_range_keV),
                "pi_range": list(band.pi_range) if band.pi_range else None,
                "alpha": alpha,
                "net_ecsv": str(base),
                "time_axis": {
                    **time_axis,
                    "t0_met": timezero,
                    "t0_utc": utc,
                    "anchor_source": t0.get("source"),
                },
            }
        manifest = _json_dump(self.workspace / "lightcurves" / "lightcurves.json", bands_data)
        outputs["manifest"] = str(manifest)
        return StageResult(outputs=outputs, data={"bands": bands_data})

    def _stage_duration(self, context) -> StageResult:
        from jinwu.timing.timescale import txx

        source = Path(context["final_events"].outputs["source_event"])
        background = Path(context["final_events"].outputs["background_event"])
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        cfg = self.config.duration
        duration = txx(
            source,
            background=background,
            alpha=alpha,
            p0=cfg.p0,
            block_snr_threshold=cfg.block_snr_threshold,
            cumulative_mode=cfg.cumulative_mode,
            evt_binsize=cfg.event_binsize_s,
            nmc=cfg.nmc,
            seed=cfg.seed,
        )
        start = float(duration.get("t90_tstart", math.nan))
        stop = float(duration.get("t90_tstop", math.nan))
        if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
            raise RuntimeError("Txx did not produce a finite positive T90 interval")
        duration.setdefault("negative_net_policy", "signed")
        duration["evt_binsize"] = cfg.event_binsize_s
        duration["diagnostic_min_t100_bins"] = cfg.diagnostic_min_t100_bins
        duration["focus_t100"] = cfg.focus_t100
        duration["diagnostic_context_fraction"] = cfg.diagnostic_context_fraction
        duration["t0"] = _pipeline_t0(
            source,
            self.input.trigger_time_utc,
            float(duration["t100_tstart"]),
            self.config.mission,
        )
        time_anchor = None
        time_warning = None
        if self.input.trigger_time_utc is not None:
            time_anchor = Time(self.input.trigger_time_utc, scale="utc")
        else:
            time_anchor = time_from_mission_seconds(
                self.config.mission, duration["t0"]["mission_time_s"]
            )
            if time_anchor is None:
                time_warning = (
                    f"No registered MET-to-UTC conversion for mission "
                    f"{self.config.mission!r}; duration plots use relative seconds."
                )
        duration["time_axis"] = {
            "anchor_source": duration["t0"]["source"],
            "mission": self.config.mission,
            "time_format": mission_time_format(self.config.mission),
            "utc": duration["t0"]["utc"],
            "relative_seconds_only": time_anchor is None,
            "warning": time_warning,
            "fits_time_reference": _time_reference_provenance(
                source, time_anchor, duration["t0"]["mission_time_s"]
            ),
        }
        path = _json_dump(self.workspace / "duration" / "duration.json", duration)
        outputs = {"duration": str(path)}
        if self.config.plotting.enabled:
            from jinwu.plotting.plot import plot_event_txx

            plot_base = self.workspace / "duration" / f"{self.input.target_name}_wxt_txx"
            t0_seconds = duration["t0"].get("mission_time_s")
            plot_timezero = time_anchor if time_anchor is not None else t0_seconds
            for extension in self.config.plotting.formats:
                plot_path = plot_base.with_suffix(f".{extension}")
                figure, _ = plot_event_txx(
                    source,
                    duration,
                    background=background,
                    alpha=alpha,
                    srcname=self.input.target_name,
                    title=f"{self.input.target_name} WXT duration",
                    out=plot_path,
                    timezero=plot_timezero,
                    min_t100_bins=cfg.diagnostic_min_t100_bins,
                    focus_t100=cfg.focus_t100,
                    t100_context_fraction=cfg.diagnostic_context_fraction,
                )
                try:
                    import matplotlib.pyplot as plt

                    plt.close(figure)
                except Exception as exc:
                    logger.debug("Failed to close duration plot figure: %s", exc)
                outputs[f"plot_{extension}"] = str(plot_path)
            if self.config.plotting.required:
                missing = [value for key, value in outputs.items() if key.startswith("plot_") and not Path(value).is_file()]
                if missing:
                    raise RuntimeError(f"Required duration plots were not produced: {missing}")
        return StageResult(outputs=outputs, data=json.loads(path.read_text()))

    def _extract_duration_spectrum(
        self,
        context: Mapping[str, StageResult],
        *,
        label: str,
        start: float | None,
        stop: float | None,
    ) -> StageResult:
        files = self._files(context)
        source_region, _, background_regions = self._region_paths(context)
        outdir = self.workspace / "spectra" / label
        src = self._extract(
            files, outdir=outdir, label=f"{label}_full", role="src",
            products=("spectrum",), regions=[source_region], time_range=(start, stop) if start is not None else None,
            stage=f"{label}_spectrum_src", filter_energy_band=False,
        )
        bkg = self._extract(
            files, outdir=outdir, label=f"{label}_full", role="bkg",
            products=("spectrum",), regions=background_regions, time_range=(start, stop) if start is not None else None,
            stage=f"{label}_spectrum_bkg", filter_energy_band=False,
        )
        if src.spectrum is None or bkg.spectrum is None:
            raise RuntimeError(f"XSELECT did not return {label} source/background PHA")
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        # Finish all PHA writes before this stage records its output hashes.
        source, background, rmf, arf = _finalize_pha_pair(
            src.spectrum,
            bkg.spectrum,
            alpha=alpha,
            rmf=files.rmf,
            arf=files.arf,
            alpha_rtol=self.config.background_scaling.alpha_rtol,
            exposure_rtol=self.config.background_scaling.exposure_rtol,
        )
        outputs = {
            "source_pha": str(source), "background_pha": str(background),
            "rmf": str(rmf), "arf": str(arf),
        }
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs, data={"start": start, "stop": stop, "time_basis": label})

    def _stage_t100_spectra(self, context) -> StageResult:
        duration = context["duration"].data
        return self._extract_duration_spectrum(
            context,
            label="t100",
            start=float(duration["t100_tstart"]),
            stop=float(duration["t100_tstop"]),
        )

    def _stage_t90_spectra(self, context) -> StageResult:
        duration = context["duration"].data
        return self._extract_duration_spectrum(
            context,
            label="t90",
            start=float(duration["t90_tstart"]),
            stop=float(duration["t90_tstop"]),
        )

    def _stage_ogip_finalize(self, context) -> StageResult:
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
                    source, self.config.extraction.bands["full"].pi_range
                ),
                "background_event_counts": _event_interval_count(background_events, start, stop),
                "background_pha_counts": _pha_total_counts(
                    background, self.config.extraction.bands["full"].pi_range
                ),
            }
            if count_checks["source_event_counts"] != count_checks["source_pha_counts"]:
                raise ValueError(f"{label} source event/PHA count mismatch: {count_checks}")
            if count_checks["background_event_counts"] != count_checks["background_pha_counts"]:
                raise ValueError(f"{label} background event/PHA count mismatch: {count_checks}")
            n_on = float(count_checks["source_event_counts"])
            n_off = float(count_checks["background_event_counts"])
            count_checks.update(
                {
                    "n_on": n_on,
                    "n_off": n_off,
                    "alpha": alpha,
                    "net_counts": n_on - alpha * n_off,
                    "significance": li_ma_snr(n_on, n_off, alpha, signed=True),
                }
            )
            response_checks = _validate_ogip_bundle(
                source,
                background,
                rmf,
                arf,
                fit_energy_range_keV=(
                    self.config.spectrum.fit_energy_range_keV or self.config.energy_range_keV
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

    def _stage_bayesian_block_spectra(self, context) -> StageResult:
        cfg = self.config.bayesian_block_spectra
        segments_path = self.workspace / "spectra" / "bayesian_blocks" / "segments.json"
        if not cfg.enabled:
            _json_dump(segments_path, [])
            return StageResult(outputs={"segments": str(segments_path)}, data={"segments": []})
        duration = context["duration"].data
        source_event = Path(context["final_events"].outputs["source_event"])
        background_event = Path(context["final_events"].outputs["background_event"])
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        with fits.open(source_event, memmap=False) as hdul:
            gti = hdul["GTI"].data
            live_intervals = [(float(a), float(b)) for a, b in zip(gti["START"], gti["STOP"])]
        span = self.input.time_range_met or (
            float(duration["t100_tstart"]), float(duration["t100_tstop"]))
        segments = merge_bayesian_blocks_for_spectra(
            duration["bb_edges_time"],
            _event_times(source_event),
            _event_times(background_event),
            alpha=alpha,
            t_start=span[0],
            t_stop=span[1],
            minimum_net_counts=cfg.minimum_net_counts,
            minimum_significance=cfg.minimum_significance,
            minimum_source_counts=getattr(cfg, "minimum_source_counts", None),
            strict_thresholds=getattr(cfg, "strict_thresholds", True),
            valid_intervals=live_intervals,
        )
        files = self._files(context)
        source_region, _, background_regions = self._region_paths(context)
        outputs: dict[str, str] = {"segments": str(segments_path)}
        segment_payload = []
        for segment in segments:
            if not segment.fit_eligible:
                segment_payload.append({**asdict(segment), "bin_gate_applied": True})
                continue
            label = f"bb{segment.index:03d}_full"
            outdir = self.workspace / "spectra" / "bayesian_blocks" / f"bb{segment.index:03d}"
            # The numerical bins are half-open except at the final boundary;
            # XSELECT ranges are inclusive, so omit a shared right-edge photon.
            shared_stop = any(other.start == segment.stop for other in segments)
            extraction_stop = float(np.nextafter(segment.stop, -np.inf)) if shared_stop else segment.stop
            reused = next((name for name in ("t100_spectra", "t90_spectra")
                           if name in context and context[name].data.get("start") == segment.start
                           and context[name].data.get("stop") == extraction_stop), None)
            if reused:
                outdir.mkdir(parents=True, exist_ok=True)
                source_pha, background_pha = outdir / f"{label}_src.pha", outdir / f"{label}_bkg.pha"
                shutil.copy2(context[reused].outputs["source_pha"], source_pha)
                shutil.copy2(context[reused].outputs["background_pha"], background_pha)
            else:
                src = self._extract(
                    files, outdir=outdir, label=label, role="src", products=("spectrum",),
                    regions=[source_region], time_range=(segment.start, extraction_stop),
                    stage=f"bb{segment.index:03d}_src", filter_energy_band=False,
                )
                bkg = self._extract(
                    files, outdir=outdir, label=label, role="bkg", products=("spectrum",),
                    regions=background_regions, time_range=(segment.start, extraction_stop),
                    stage=f"bb{segment.index:03d}_bkg", filter_energy_band=False,
                )
                if src.spectrum is None or bkg.spectrum is None:
                    raise RuntimeError(f"XSELECT did not return PHA for {label}")
                source_pha, background_pha = src.spectrum, bkg.spectrum
                outputs.update(collect_xselect_artifacts(src).outputs(f"bb{segment.index:03d}_source"))
                outputs.update(collect_xselect_artifacts(bkg).outputs(f"bb{segment.index:03d}_background"))
            source, background, rmf, arf = _finalize_pha_pair(
                source_pha, background_pha, alpha=alpha, rmf=files.rmf, arf=files.arf,
                alpha_rtol=self.config.background_scaling.alpha_rtol,
                exposure_rtol=self.config.background_scaling.exposure_rtol,
            )
            key = f"bb{segment.index:03d}"
            outputs[f"{key}_source_pha"] = str(source)
            outputs[f"{key}_background_pha"] = str(background)
            outputs[f"{key}_rmf"] = str(rmf)
            outputs[f"{key}_arf"] = str(arf)
            item = asdict(segment)
            item.update({"label": key, "bin_gate_applied": True, "source_pha": str(source), "background_pha": str(background),
                         "rmf": str(rmf), "arf": str(arf), "exposure_s": _pha_values(source)[0]})
            pi_range = self.config.extraction.bands["full"].pi_range
            observed = (_pha_total_counts(source, pi_range), _pha_total_counts(background, pi_range))
            if observed != (segment.n_on, segment.n_off):
                raise RuntimeError(f"Merged bin {label} PHA/event count mismatch: {observed} vs {(segment.n_on, segment.n_off)}")
            item["extraction_stop"] = extraction_stop
            item["extraction_basis"] = f"reused_{reused}" if reused else "XSELECT"
            segment_payload.append(item)
        _json_dump(segments_path, segment_payload)
        return StageResult(outputs=outputs, data={"segments": segment_payload,
            "count_gate": ("source_counts" if cfg.minimum_source_counts is not None else "net_counts"),
            "minimum_source_counts": cfg.minimum_source_counts,
            "minimum_net_counts": cfg.minimum_net_counts,
            "strict_thresholds": cfg.strict_thresholds,
            "minimum_significance": cfg.minimum_significance,
            "time_basis": "user_interval" if self.input.time_range_met else "t100",
            "valid_intervals": live_intervals,
            "status": "ready" if any(s.fit_eligible for s in segments) else "insufficient_counts"})

    def _prepare_one(self, label: str, source: Path, background: Path, rmf: Path, arf: Path):
        from jinwu.spectral.spectrum_prep import prepare_spectra

        manifest = build_wxt_spectrum_manifest(
            source=source, background=background, arf=arf, rmf=rmf,
            obsid=self.input.obsid, detector="WXT", source_id=label,
            layout="jinwu_wxt_pipeline", provenance="jinwu_pipeline",
        )
        fit_dir = self.analysis_workspace / "fit" / label
        catalog = Catalog(root=manifest.root, manifests=[manifest])
        if self.analysis_workspace != self.workspace:
            from ..fit_cache import prepare_wxt_cached

            return prepare_wxt_cached(catalog, self.config, self.workspace / "prepared" / label)
        prepared_catalog = prepare_spectra(
            catalog,
            outdir=fit_dir / "prepared",
            config=self.config,
            overwrite=True,
        )
        if not prepared_catalog.spectra or not prepared_catalog.spectra[0].ready:
            detail = "; ".join(prepared_catalog.diagnostics) or "unknown preparation failure"
            raise RuntimeError(f"Unable to prepare {label} spectrum: {detail}")
        prepared = prepared_catalog.spectra[0]

        return prepared

    @xspec_session()
    def _fit_one(
        self,
        label: str,
        source: Path,
        background: Path,
        rmf: Path,
        arf: Path,
        *,
        galactic_nh_1e22: float,
        candidate_keys: Sequence[str] | None = None,
    ):
        from jinwu.spectral.fit import fit_xray_models
        prepared = self._prepare_one(label, source, background, rmf, arf)
        fit_dir = self.analysis_workspace / "fit" / label

        method = self.config.fitting.method
        effective_candidate_keys = (
            candidate_keys
            if candidate_keys is not None
            else self.config.fitting.candidate_keys
        )

        if method == "bxa":
            # BXA / UltraNest 嵌套采样：透传 BXAConfig 字段与相关 fitting 项。
            # 输出目录用 workspace/'bxa'/<label>/；缺 bxa/xspec 时惰性导入抛
            # ImportError，由 _stage_fit 既有的 try/except 记为 fit_error（跳过
            # 语义，不伪造后验、不崩溃）。fit_prepared_bxa 不接受 plot_*/
            # calculate_errors/error_delta_stat/selection_metric，故不透传这些项。
            from jinwu.spectral.bxa_fit import fit_xray_models_bxa

            bxa_cfg = self.config.bxa
            return fit_xray_models_bxa(
                prepared,
                outdir=self.analysis_workspace / "bxa" / label,
                model_class=self.config.fitting.model_class,
                absorption_mode=self.config.fitting.absorption_mode,
                candidate_keys=effective_candidate_keys,
                galactic_nh_1e22=galactic_nh_1e22,
                redshift=self.input.redshift,
                stat_method=self.config.fitting.statistic,
                abundance=self.config.fitting.abundance,
                cross_section=self.config.fitting.cross_section,
                srcname=self.input.target_name,
                instname=f"WXT_{label}",
                n_live_points=bxa_cfg.n_live_points,
                evidence_tolerance=bxa_cfg.evidence_tolerance,
                speed=bxa_cfg.speed,
                resume=bxa_cfg.resume,
                calculate_flux_chain=bxa_cfg.calculate_flux_chain,
                flux_erange=bxa_cfg.flux_erange,
            )

        fit_options = {}
        if self.analysis_workspace != self.workspace:
            from ..fit_cache import candidate_fitter

            fit_options["candidate_fitter"] = candidate_fitter(self.workspace / "candidate_fits")
        comparison = fit_xray_models(
            prepared,
            outdir=fit_dir,
            model_class=self.config.fitting.model_class,
            absorption_mode=self.config.fitting.absorption_mode,
            candidate_keys=effective_candidate_keys,
            selection_metric=self.config.fitting.selection_metric,
            galactic_nh_1e22=galactic_nh_1e22,
            redshift=self.input.redshift,
            flux_band_keV=self._fit_flux_band_keV,
            srcname=self.input.target_name,
            instname=f"WXT_{label}",
            **model_fit_options(self.config, plots=True),
            **fit_options,
        )

        if method == "chain":
            # Major A 修复：pipeline 比较层不保留 adopted 模型的 XSPEC 会话。
            # fit_prepared 只在开头清空会话、结尾不清空，fit_xray_models 结尾也不
            # 清空，故比较返回时 AllData/AllModels 仍加载着“最后被评估的候选”——
            # 未必是 adopted_key 采纳模型。而 run_xspec_chain 只能对“当前已加载会话”
            # 跑链（spectra= 仅用于计数选择、refit=True 只对当前会话 Fit.perform()，
            # 二者都不能从 prepared 谱重建 adopted 会话）。若在此直接跑链，会对错误
            # 模型伪造后验并触发一次昂贵的默认 5 万步 MCMC。为遵守“绝不在非 adopted
            # 模型上跑链、绝不把错模型的链标 completed”，这里显式清空遗留会话并诚实
            # 记为 skipped；返回的 XRayModelComparisonResult 契约不变（下游 _stage_fit
            # 的 adopted_fit/comparison_json/failure_logs 完全复用）。
            # 如需真正的 MCMC 链，请改用 fit_spectral(method="chain")，或对 adopted
            # 候选的 prepared 谱直接调用 run_xspec_chain。
            adopted_key = getattr(comparison, "adopted_key", None)
            try:
                import xspec  # noqa: PLC0415 - 惰性、可选依赖

                xspec.AllData.clear()
                xspec.AllModels.clear()
            except Exception:  # noqa: BLE001 - 缺 xspec 时无遗留会话可清，安全跳过
                pass
            chain_status: dict[str, Any] = {
                "status": "skipped",
                "adopted_key": adopted_key,
                "reason": (
                    "pipeline comparison layer does not retain the adopted model's "
                    "XSPEC session; refusing to sample the last-evaluated (possibly "
                    "non-adopted) candidate. Use fit_spectral(method='chain') or call "
                    "run_xspec_chain directly on the adopted candidate's prepared "
                    "spectrum."
                ),
            }
            _json_dump(fit_dir / "chain_status.json", chain_status)
            logger.warning(
                "XSPEC MCMC chain skipped for %s: %s", label, chain_status["reason"]
            )

        return comparison

    def _fit_bins_joint(self, segments, *, galactic_nh_1e22: float):
        """Fit all eligible bins once with one extra NH and independent shapes."""
        from jinwu.spectral.fit import fit_xray_models

        prepared = [self._prepare_one(f"bb{int(item['index']):03d}",
            Path(item["source_pha"]), Path(item["background_pha"]), Path(item["rmf"]), Path(item["arf"]))
            for item in segments]
        if self.config.fitting.method != "mle":
            raise NotImplementedError("WXT shared-NH bin comparison currently requires method='mle'")
        fit_options = {}
        if self.analysis_workspace != self.workspace:
            from ..fit_cache import candidate_fitter

            fit_options["candidate_fitter"] = candidate_fitter(self.workspace / "candidate_fits")
        return fit_xray_models(prepared, outdir=self.analysis_workspace / "fit" / "wxt_bins_joint",
            model_class=self.config.fitting.model_class,
            absorption_mode=self.config.fitting.absorption_mode,
            candidate_keys=self.config.fitting.candidate_keys,
            selection_metric=self.config.fitting.selection_metric,
            galactic_nh_1e22=galactic_nh_1e22, redshift=self.input.redshift,
            flux_band_keV=self._fit_flux_band_keV,
            shared_absorption_only=True,
            srcname=self.input.target_name, instname="WXT_bins_joint",
            **model_fit_options(self.config, plots=True), **fit_options)

    def _stage_fit(self, context) -> StageResult:
        summary_path = self.analysis_workspace / "fit" / "fit_summary.json"
        if not self.config.fitting.enabled:
            _json_dump(summary_path, {"enabled": False, "fits": {}})
            return StageResult(outputs={"summary": str(summary_path)}, data={"fits": {}})
        galactic_nh = float(context["galactic_absorption"].data["tbabs_nh_1e22"])
        ogip = context["ogip_finalize"].outputs
        comparisons: dict[str, Any] = {}
        failure_logs: dict[str, dict[str, str]] = {}

        # comparison_intervals 决定整段谱拟合哪些时段（bb 分段始终拟合）。
        intervals = [
            label
            for label in self.config.fitting.comparison_intervals
            if label in ("pipeline", "t100", "t90")
        ]
        interval_sources = {
            "pipeline": lambda: (
                Path(context["pipeline_spectrum"].outputs["source_pha"]),
                Path(context["pipeline_spectrum"].outputs["background_pha"]),
                Path(context["pipeline_spectrum"].outputs["rmf"]),
                Path(context["pipeline_spectrum"].outputs["arf"]),
            ),
            "t100": lambda: (
                Path(ogip["t100_source_pha"]),
                Path(ogip["t100_background_pha"]),
                Path(ogip["t100_rmf"]),
                Path(ogip["t100_arf"]),
            ),
            "t90": lambda: (
                Path(ogip["source_pha"]),
                Path(ogip["background_pha"]),
                Path(ogip["rmf"]),
                Path(ogip["arf"]),
            ),
        }

        def run_comparison(label: str) -> None:
            available = context["pipeline_spectrum"].outputs if label == "pipeline" else ogip
            required = "source_pha" if label in {"pipeline", "t90"} else "t100_source_pha"
            if required not in available:
                return
            source, background, rmf, arf = interval_sources[label]()
            try:
                comparisons[label] = self._fit_one(
                    label, source, background, rmf, arf,
                    galactic_nh_1e22=galactic_nh,
                )
            except Exception as exc:
                # 单时段失败不拖垮整个 fit 阶段；bb 段回退到配置候选集。
                detail = f"{type(exc).__name__}: {exc}"
                logger.warning("Fit failed for interval %s: %s", label, detail)
                comparisons[label] = {"fit_error": detail}
                failure_logs.setdefault(label, {})["interval"] = detail

        for label in intervals:
            run_comparison(label)

        def adopted_fit(value: Any) -> dict[str, Any]:
            return value.adopted_fit if hasattr(value, "adopted_fit") else value

        segments = [item for item in context["bayesian_block_spectra"].data.get("segments", [])
                    if item.get("fit_eligible", True) and item.get("source_pha")]
        if segments:
            try:
                joint = self._fit_bins_joint(segments, galactic_nh_1e22=galactic_nh)
                comparisons["wxt_bins_joint"] = joint
                selected = adopted_fit(joint)
                groups = selected.get("per_group", [])
                indices = [group.get("spectrum_indices", []) for group in groups]
                if (len(groups) != len(segments) or any(len(index) != 1 for index in indices)
                        or sorted(index[0] for index in indices) != list(range(1, len(segments)+1))):
                    raise RuntimeError("Joint fit did not return one independent group per WXT bin")
                for group in groups:
                    item = segments[int(group["spectrum_indices"][0])-1]
                    key = f"bb{int(item['index']):03d}"
                    fit = dict(selected)
                    fit.update(parameters=group["parameters"], flux_unabs=group.get("flux_unabs"),
                               flux_abs=group.get("flux_abs"), joint_fit="wxt_bins_joint",
                               statistics_scope="all_WXT_bins_joint", group_index=group["group_index"])
                    comparisons[key] = fit
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                logger.warning("Shared-NH WXT bin fit failed: %s", detail)
                comparisons["wxt_bins_joint"] = {"fit_error": detail}
                failure_logs["wxt_bins_joint"] = {"interval": detail}

        # 把失败时段的磁盘日志登记进 failure_logs（若 _fit_one 已写出）。
        for label in list(failure_logs):
            for path in sorted((self.analysis_workspace / "fit" / label / "models").glob("*/fit_failure.log")):
                failure_logs[label][path.parent.name] = str(path)

        def _is_failed(value: Any) -> bool:
            return isinstance(value, dict) and "fit_error" in value

        fit_results = {
            key: adopted_fit(value)
            for key, value in comparisons.items()
            if not _is_failed(value)
        }
        compact = {
            key: {
                "statistics": value.get("statistics"),
                "model": value.get("model"),
                "parameters": value.get("parameters"),
                "flux_abs": value.get("flux_abs"),
                "flux_unabs": value.get("flux_unabs"),
                "per_group": value.get("per_group"),
                "data_groups": value.get("data_groups"),
                "shared_absorption_only": value.get("shared_absorption_only"),
                "joint_fit": value.get("joint_fit"),
                "statistics_scope": value.get("statistics_scope"),
                "group_index": value.get("group_index"),
                "rate": value.get("rate"),
                "fit_products": value.get("fit_products"),
                "report_txt": value.get("report_txt"),
                "plot_fit": value.get("plot_fit"),
                "plot_fits": value.get("plot_fits"),
                "warnings": value.get("warnings"),
                "xspec_settings": value.get("xspec_settings"),
                "model_key": value.get("model_key"),
                "model_family": value.get("model_family"),
                "absorption_mode": value.get("absorption_mode"),
                "metrics": value.get("metrics"),
                "shape_status": value.get("shape_status"),
                "derived_parameters": value.get("derived_parameters"),
                "requested_statistic": self.config.fitting.statistic,
                "effective_statistic": value.get("effective_statistic", "wstat"),
            }
            for key, value in fit_results.items()
        }
        comparison_payload: dict[str, Any] = {}
        for key, value in comparisons.items():
            if _is_failed(value):
                comparison_payload[key] = {
                    "adopted_key": None,
                    "adopted_reason": value["fit_error"],
                    "candidates": {},
                }
            elif hasattr(value, "to_dict"):
                comparison_payload[key] = value.to_dict()
            else:
                comparison_payload[key] = {
                    "adopted_key": compact.get(key, {}).get("model_key"),
                    "adopted_reason": "legacy single-model fit",
                    "candidates": {compact.get(key, {}).get("model_key") or "legacy": compact.get(key, {})},
                }
        for label, value in comparisons.items():
            if hasattr(value, "failures"):
                for candidate_key in value.failures:
                    path = self.analysis_workspace / "fit" / label / "models" / candidate_key / "fit_failure.log"
                    if path.is_file():
                        failure_logs.setdefault(label, {})[candidate_key] = str(path)
        _json_dump(
            summary_path,
            {
                "enabled": True,
                "fits": compact,
                "model_comparisons": comparison_payload,
                "failure_logs": failure_logs,
            },
        )
        outputs = {"summary": str(summary_path)}
        for key, value in compact.items():
            if value.get("report_txt"):
                outputs[f"{key}_report"] = str(value["report_txt"])
            products = value.get("fit_products") or {}
            for product_key, product_value in products.items():
                if product_key == "plots":
                    for index, path in enumerate(product_value):
                        outputs[f"{key}_plot_{index}"] = str(path)
                elif product_value:
                    outputs[f"{key}_{product_key}"] = str(product_value)
        for label, value in comparisons.items():
            if hasattr(value, "comparison_json") and value.comparison_json:
                outputs[f"{label}_model_comparison_json"] = str(value.comparison_json)
            if hasattr(value, "comparison_txt") and value.comparison_txt:
                outputs[f"{label}_model_comparison_txt"] = str(value.comparison_txt)
            for candidate_key, candidate in getattr(value, "candidates", {}).items():
                products = candidate.get("fit_products") or {}
                for product_key, product_value in products.items():
                    if product_key == "plots":
                        for index, path in enumerate(product_value):
                            outputs[f"{label}_{candidate_key}_plot_{index}"] = str(path)
                    elif product_value:
                        outputs[f"{label}_{candidate_key}_{product_key}"] = str(product_value)
                summary = self.analysis_workspace / "fit" / label / "models" / candidate_key / "summary_zh.txt"
                if summary.is_file():
                    outputs[f"{label}_{candidate_key}_summary_zh"] = str(summary)
            for candidate_key in getattr(value, "failures", {}):
                candidate_dir = self.analysis_workspace / "fit" / label / "models" / candidate_key
                failure_json = candidate_dir / "fit_failure.json"
                failure_summary = candidate_dir / "summary_zh.txt"
                failure_log = candidate_dir / "fit_failure.log"
                if failure_json.is_file():
                    outputs[f"{label}_{candidate_key}_failure_json"] = str(failure_json)
                if failure_summary.is_file():
                    outputs[f"{label}_{candidate_key}_summary_zh"] = str(failure_summary)
                if failure_log.is_file():
                    outputs[f"{label}_{candidate_key}_xspec_log"] = str(failure_log)
        return StageResult(
            status=PipelineStatus.COMPLETED if fit_results else PipelineStatus.FAILED,
            message=None if fit_results else "No requested spectral fit succeeded; inspect failure_logs",
            outputs=outputs,
            data={
                "fits": compact,
                "model_comparisons": comparison_payload,
                "failure_logs": failure_logs,
            },
        )

    def _stage_fluxcurve(self, context) -> StageResult:
        output_base = self.analysis_workspace / "fluxcurve" / f"{self.input.target_name}_wxt_fluxcurve"
        fits_by_label = context["fit"].data.get("fits", {})
        if not self.config.flux_curve.enabled or not fits_by_label:
            status = "disabled" if not self.config.flux_curve.enabled else "fit_unavailable"
            manifest = _json_dump(output_base.with_suffix(".json"), {"status": status})
            return StageResult(outputs={"manifest": str(manifest)}, data={"status": status})

        energy_range = self._fit_flux_band_keV
        if self.config.fitting.method == "bxa":
            energy_range = (
                self.config.flux_curve.energy_range_keV
                or self.config.spectrum.fit_energy_range_keV
                or self.config.energy_range_keV
            )
        segments = context["bayesian_block_spectra"].data.get("segments", [])
        duration = context["duration"].data
        fallback = None
        if not any(f"bb{int(item['index']):03d}" in fits_by_label for item in segments):
            native = context["pipeline_spectrum"].data
            if "t90" not in fits_by_label and "pipeline" in fits_by_label and native.get("start_met") is not None:
                fallback = {"index": 0, "start": native["start_met"], "stop": native["stop_met"],
                            "significance": 0.0}
        curve = build_flux_curve(
            fits_by_label,
            segments,
            duration,
            energy_range_keV=energy_range,
            include_t90_aggregate=self.config.flux_curve.include_t90_aggregate,
        )
        if fallback is not None:
            native_curve = build_flux_curve({"bb000": fits_by_label["pipeline"]}, [fallback], {},
                energy_range_keV=energy_range, include_t90_aggregate=False)
            curve = FluxCurveResult(science_points=(), aggregate_points=tuple(
                replace(point, label="pipeline", kind="observation_integrated")
                for point in native_curve.science_points), status="observation_integrated")
        quicklook = ()
        if self.config.flux_curve.build_quicklook and "t90" in fits_by_label:
            full_path = context["lightcurves"].data["bands"]["full"]["net_ecsv"]
            net_curve = load_net_lightcurve(full_path)
            aggregate = next((point for point in curve.aggregate_points if point.label == "t90"), None)
            if aggregate is not None:
                quicklook = build_quicklook_flux_curve(
                    net_curve,
                    t90_flux=aggregate.flux,
                    t90_start=float(context["duration"].data["t90_tstart"]),
                    t90_stop=float(context["duration"].data["t90_tstop"]),
                    energy_range_keV=energy_range,
                    model_key=fits_by_label["t90"].get("model_key"),
                    model_expression=fits_by_label["t90"].get("model"),
                )
        curve = FluxCurveResult(
            science_points=curve.science_points,
            aggregate_points=curve.aggregate_points,
            quicklook_points=quicklook,
            status=curve.status,
        )
        outputs_saved = save_flux_curve(
            curve,
            output_base,
            formats=self.config.plotting.formats if self.config.plotting.enabled else (),
            dpi=self.config.plotting.dpi,
            title=f"{self.input.target_name} WXT unabsorbed {self._flux_curve_band_label} flux curve",
        )
        if self.config.plotting.enabled and self.config.plotting.required:
            missing_formats = [
                extension for extension in self.config.plotting.formats
                if f"plot_{extension}" not in outputs_saved
            ]
            if missing_formats:
                raise RuntimeError(f"Required flux-curve plots were not produced: {missing_formats}")
        positive_quicklook = [
            point
            for point in curve.quicklook_points
            if np.isfinite(point.flux) and point.flux > 0.0
        ]
        quicklook_peak = max(positive_quicklook, key=lambda point: point.flux, default=None)
        return StageResult(
            outputs={key: str(path) for key, path in outputs_saved.items()},
            data={
                "status": curve.status,
                "n_science_points": len(curve.science_points),
                "n_aggregate_points": len(curve.aggregate_points),
                "n_quicklook_points": len(curve.quicklook_points),
                "science_points": [asdict(point) for point in curve.science_points],
                "aggregate_points": [asdict(point) for point in curve.aggregate_points],
                "quicklook_peak_flux": quicklook_peak.flux if quicklook_peak else None,
                "quicklook_peak_time": quicklook_peak.time if quicklook_peak else None,
                "quicklook_peak_significance": (
                    quicklook_peak.significance if quicklook_peak else None
                ),
            },
        )

    def _stage_report(self, context) -> StageResult:
        if not self.config.reporting.enabled:
            return StageResult(data={"enabled": False})
        report = self.analysis_workspace / "report" / "wxt_pipeline_report.json"
        payload = {
            "target_id": self.input.target_name,
            "config": asdict(self.config),
            "stages": {
                name: {"outputs": result.outputs, "data": result.data}
                for name, result in context.items()
            },
            "environment": collect_runtime_environment(),
        }
        fits = context["fit"].data.get("fits", {})
        t90_fit = fits.get("t90", {})
        products = context["ogip_finalize"].data.get("products", {})
        fit_intervals: dict[str, dict[str, Any]] = {
            "pipeline": {
                "display_name": "输入目录原始 pipeline 整段观测谱",
                "description": (
                    "原始 WXT pipeline GTI；"
                    f"源谱曝光 {context['pipeline_spectrum'].data.get('source_exposure', 'N/A')} s"
                ),
            },
            "t100": {
                "display_name": "T100 时段谱",
                "description": "按自动 T100 起止时间抽取",
                "start_met": products.get("t100", {}).get("start"),
                "stop_met": products.get("t100", {}).get("stop"),
            },
            "t90": {
                "display_name": "T90 时段谱",
                "description": "按自动 T90 起止时间抽取",
                "start_met": products.get("t90", {}).get("start"),
                "stop_met": products.get("t90", {}).get("stop"),
            },
        }
        for segment in context["bayesian_block_spectra"].data.get("segments", []):
            label = f"bb{int(segment['index']):03d}"
            fit_intervals[label] = {
                "display_name": f"时间分辨谱 {label}",
                "description": (
                    f"Bayesian-block 合并段；净计数 {float(segment['net_counts']):.4g}；"
                    f"signed Li & Ma {float(segment['significance']):.4g} sigma"
                ),
                "start_met": segment.get("start"),
                "stop_met": segment.get("stop"),
            }
        discover = context["discover"].data
        summary_payload = {
            "target_id": self.input.target_name,
            "candidate_id": _candidate_id(
                str(discover.get("obsid")),
                str(discover.get("detector")),
                discover.get("source_id"),
            ),
            "obsid": discover.get("obsid"),
            "detector": discover.get("detector"),
            "source_id": discover.get("source_id"),
            "ra_deg": self.input.ra_deg,
            "dec_deg": self.input.dec_deg,
            "t0": context["duration"].data.get("t0", {}),
            "duration": context["duration"].data,
            "t90_spectrum": {
                "start_met": context["duration"].data.get("t90_tstart"),
                "stop_met": context["duration"].data.get("t90_tstop"),
                "t0_met": context["duration"].data.get("t0", {}).get("mission_time_s"),
            },
            "t90_counts": context["ogip_finalize"].data.get("count_checks", {}),
            "galactic_absorption": context["galactic_absorption"].data,
            "fit": t90_fit,
            "fits": fits,
            "model_comparisons": context["fit"].data.get("model_comparisons", {}),
            "fit_intervals": fit_intervals,
            "integrated_fits": {
                label: fits.get(label, {})
                for label in ("pipeline", "t100")
            },
            "flux_curve": context["fluxcurve"].data,
            "energy_band": list(
                self.config.spectrum.fit_energy_range_keV or self.config.energy_range_keV
            ),
            "redshift": self.input.redshift,
            "outputs": {
                "report": str(report),
                "workspace": str(self.workspace),
                "spectrum_plot": next(
                    iter(t90_fit.get("plot_fits") or []), None
                ),
                "flux_curve": context["fluxcurve"].outputs.get("plot_png")
                or context["fluxcurve"].outputs.get("ecsv"),
            },
        }
        report_dir = self.analysis_workspace / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        detail_text = render_observation_summary(summary_payload)
        detail_txt = report_dir / "summary_detail_zh.txt"
        detail_txt.write_text(detail_text + "\n", encoding="utf-8")

        wechat_messages = render_wechat_fit_messages(summary_payload)
        wechat_dir = report_dir / "wechat"
        wechat_dir.mkdir(parents=True, exist_ok=True)
        wechat_paths: dict[str, str] = {}
        candidate_blocks: list[str] = []
        adopted_blocks: list[str] = []
        comparisons = summary_payload.get("model_comparisons") or {}
        for message_key, message in wechat_messages.items():
            label, candidate_key = message_key.split("__", 1)
            selected = str((comparisons.get(label) or {}).get("adopted_key") or "")
            if not selected:
                selected = str((fits.get(label) or {}).get("model_key") or "")
            if label == "event":
                status = "无拟合"
            else:
                status = "自动采用" if candidate_key == selected else "候选对比"
            interval_name = str(
                (fit_intervals.get(label) or {}).get("display_name")
                or ("未生成能谱拟合" if label == "event" else label)
            )
            safe_key = _safe_token(message_key)
            message_path = wechat_dir / f"{safe_key}_zh.txt"
            message_path.write_text(message + "\n", encoding="utf-8")
            wechat_paths[message_key] = str(message_path)
            block = f"【{interval_name} | {candidate_key} | {status}】\n{message}"
            if label != "event" and candidate_key == selected:
                adopted_blocks.append(block)
            else:
                candidate_blocks.append(block)

        summary_sections: list[str] = []
        if candidate_blocks:
            summary_sections.append("【候选模型对比】\n\n" + "\n\n".join(candidate_blocks))
        if adopted_blocks:
            summary_sections.append("【自动采用模型】\n\n" + "\n\n".join(adopted_blocks))
        summary_text = "\n\n".join(summary_sections)
        summary_txt = self.analysis_workspace / "report" / "summary_zh.txt"
        summary_txt.write_text(summary_text + "\n", encoding="utf-8")
        summary_payload["outputs"]["summary_detail_zh"] = str(detail_txt)
        summary_payload["outputs"]["summary_zh"] = str(summary_txt)
        summary_payload["outputs"]["wechat_messages"] = wechat_paths
        summary_json = _json_dump(report_dir / "summary.json", summary_payload)

        report_products = {
            "summary_json": str(summary_json),
            "summary_txt": str(summary_txt),
            "summary_detail_txt": str(detail_txt),
            **{f"wechat_{_safe_token(key)}": value for key, value in wechat_paths.items()},
        }
        payload["report_products"] = report_products
        payload["artifacts"] = build_artifact_index(
            {
                **{name: result.outputs for name, result in context.items()},
                "report_products": report_products,
            }
        )
        _json_dump(report, payload)
        if self.config.reporting.print_summary:
            print(summary_text)
        return StageResult(
            outputs={
                "report": str(report),
                "summary_json": str(summary_json),
                "summary_txt": str(summary_txt),
                "summary_detail_txt": str(detail_txt),
                **{
                    f"wechat_{_safe_token(key)}": value
                    for key, value in wechat_paths.items()
                },
            },
            data={
                "summary": summary_text,
                "summary_detail": detail_text,
                "wechat_messages": wechat_paths,
            },
        )

    def build_result(self, context: Mapping[str, StageResult]) -> WXTPointingResult:
        files = self._files(context) if "discover" in context else None
        alpha = None
        if "exposure_arm_qc" in context and "alpha" in context["exposure_arm_qc"].data:
            alpha = float(context["exposure_arm_qc"].data["alpha"])
        duration = context.get("duration").data if "duration" in context else None
        ogip = context.get("ogip_finalize")
        segments = []
        if "bayesian_block_spectra" in context:
            segments = [
                TimeResolvedSegment(**{key: item[key] for key in TimeResolvedSegment.__dataclass_fields__
                                       if key in item})
                for item in context["bayesian_block_spectra"].data.get("segments", [])
            ]
        plot_groups: dict[str, tuple[Path, ...]] = {}

        def add_plot(title: str, candidates: Sequence[str | Path | None]) -> None:
            paths = [Path(path) for path in candidates if path]
            png = next((path for path in paths if path.suffix.lower() == ".png"), None)
            selected = png or next(
                (path for path in paths if path.suffix.lower() == ".svg"),
                None,
            )
            if selected is not None:
                plot_groups[title] = (selected,)

        if "duration" in context:
            add_plot(
                "T100/T90/T50 时标诊断",
                (context["duration"].outputs.get("plot_png"), context["duration"].outputs.get("plot_svg")),
            )
        if "lightcurves" in context:
            for band in ("full", "soft", "hard"):
                add_plot(
                    f"{band} 能段净计数光变",
                    (
                        context["lightcurves"].outputs.get(f"{band}_plot_png"),
                        context["lightcurves"].outputs.get(f"{band}_plot_svg"),
                    ),
                )
        if "fit" in context:
            fit_names = {
                "pipeline": "输入目录原始 pipeline 整段能谱拟合",
                "t100": "T100 时段能谱拟合",
                "t90": "T90 时段能谱拟合",
            }
            fit_data = context["fit"].data.get("fits", {})
            labels = [label for label in ("pipeline", "t100", "t90") if label in fit_data]
            labels.extend(sorted(label for label in fit_data if label.startswith("bb")))
            labels.extend(label for label in fit_data if label not in labels)
            for label in labels:
                item = fit_data[label]
                add_plot(
                    fit_names.get(label, f"时间分辨能谱拟合 {label}"),
                    item.get("plot_fits") or (item.get("plot_fit"),),
                )
        if "fluxcurve" in context:
            add_plot(
                f"{self._flux_curve_band_label} flux curve",
                (context["fluxcurve"].outputs.get("plot_png"), context["fluxcurve"].outputs.get("plot_svg")),
            )
        report_outputs = context["report"].outputs if "report" in context else {}
        curve_data = context.get("fluxcurve", StageResult()).data
        flux_points = curve_data.get("science_points") or curve_data.get("aggregate_points") or []
        t0 = (duration or {}).get("t0", {})
        spectrum_bins = [dict(item) for item in context.get("bayesian_block_spectra", StageResult()).data.get("segments", [])]
        for point in flux_points:
            label = point["label"]
            if not label.startswith("bb"):
                product = context.get("pipeline_spectrum" if label == "pipeline" else "ogip_finalize", StageResult())
                prefix = "t100_" if label == "t100" else ""
                if product.outputs.get(f"{prefix}source_pha"):
                    spectrum_bins.append({"label": label, "start": point["start"], "stop": point["stop"],
                        "fit_eligible": True, "bin_gate_applied": False, "bin_kind": point.get("kind"),
                        **{key: product.outputs[f"{prefix}{key}"] for key in ("source_pha", "background_pha", "rmf", "arf")}})
        bins_by_label = {item.get("label", f"bb{int(item.get('index', 0)):03d}"): item for item in spectrum_bins}
        for item in spectrum_bins:
            if item.get("source_pha") and item.get("exposure_s") is None:
                item["exposure_s"] = _pha_values(Path(item["source_pha"]))[0]
        fits_by_label = context.get("fit", StageResult()).data.get("fits", {})
        flux_rows = [{"time_reference": "ep", "t0_utc": t0.get("utc"),
            "t_start": point["start"], "t_stop": point["stop"], "t_center": point["time"],
            "flux": point["flux"], "error_minus": point.get("error_low"),
            "error_plus": point.get("error_high"),
            "flux_band_keV": [point["energy_min_keV"], point["energy_max_keV"]],
            "flux_frame": "observer", "flux_kind": "unabsorbed",
            "model_key": point.get("model_key"), "status": "spectral_fit",
            "confidence": fits_by_label.get(point["label"], {}).get("xspec_settings", {}).get("profile_confidence"),
            "error_kind": fits_by_label.get(point["label"], {}).get("xspec_settings", {}).get("profile_error_kind"),
            "error_status": fits_by_label.get(point["label"], {}).get("flux_unabs", {}).get("error_status"),
            "shape_status": (fits_by_label.get(point["label"], {}).get("shape_status") or {}).get("status"),
            "statistics_scope": fits_by_label.get(point["label"], {}).get("statistics_scope", "single_interval"),
            "cosmic_ray_status": context.get("cosmic_ray_qc", StageResult()).data.get("status", "not_testable"),
            "bin_kind": point.get("kind"), "instrument": "WXT",
            "obsid": files.obsid if files else None, "label": point["label"],
            "segment": point["label"], "detector": files.detector if files else None,
            "is_upper_limit": False, "flux_unit": "erg cm^-2 s^-1",
            "exposure_s": bins_by_label.get(point["label"], {}).get("exposure_s")}
            for point in flux_points]
        return WXTPointingResult(
            fit_summary=Path(context["fit"].outputs["summary"]) if "fit" in context and context["fit"].outputs.get("summary") else None,
            workspace=self.workspace,
            status=self.status().status.value,
            files=files,
            alpha=alpha,
            duration=duration,
            t90_source_pha=Path(ogip.outputs["source_pha"]) if ogip and ogip.outputs.get("source_pha") else None,
            t90_background_pha=Path(ogip.outputs["background_pha"]) if ogip and ogip.outputs.get("background_pha") else None,
            segments=segments,
            report=Path(report_outputs["report"]) if report_outputs.get("report") else None,
            summary=(
                Path(report_outputs["summary_txt"])
                if report_outputs.get("summary_txt") else None
            ),
            plot_groups=plot_groups,
            flux_rows=flux_rows,
            cosmic_ray_qc=context.get("cosmic_ray_qc", StageResult()).data,
            standard_products=dict(context.get("standard_products", StageResult()).outputs
                                   or context.get("pipeline_spectrum", StageResult()).outputs),
            spectrum_bins=spectrum_bins,
        )
