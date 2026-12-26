"""Measure aperture exposures and derive WXT ON/OFF background scaling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from jinwu.utils.provenance import sha256_file

from .observation import WXTObservationFiles
from .geometry import _combined_region_geometry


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
    #       曝光图采用上游产品设置。事件的 0.5–4.0 keV 范围由
    #       event_pi_ranges 按本次响应的 EBOUNDS 确定。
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


def exposure_diagnostics(
    files: WXTObservationFiles, source_region: Path, background_region: Path,
    effective_background: Path, *, mode: str, input_root: Path,
) -> dict[str, Any]:
    """Integrate both regions, including the ARM mask, before approval."""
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
            f"input_root={input_root}; cause: {exc}"
        ) from exc

    try:
        before = measure_region_exposure(
            background_map,
            background_region,
            mask_mode=mode,
        )
        background = measure_region_exposure(
            background_map,
            effective_background,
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
            effective_background,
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
        source_exposure_sha256=sha256_file(source_map),
        background_exposure_product=background_product,
        background_exposure_path=str(background_map),
        background_exposure_sha256=sha256_file(background_map),
        background_fallback_warning=fallback_warning,
    )
    data = asdict(scaling)
    # Compatibility aliases for consumers of the earlier single-map QC schema.
    data.update(
        {
            "exposure_product": (
                "exp" if background_product == "exp" else "exp/expcorr"
            ),
            "exposure_path": str(background_map),
            "exposure_sha256": scaling.exposure_sha256,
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
    return data
