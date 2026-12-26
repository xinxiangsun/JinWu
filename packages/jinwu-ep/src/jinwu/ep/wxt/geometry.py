"""Rasterize DS9 regions on the WXT detector grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np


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
