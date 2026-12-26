"""Prepare WXT regions and verify source apertures against the response."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any, Sequence

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from jinwu.integrations.xselect import build_effective_ds9_region
from jinwu.settings import RegionConfig
from jinwu.utils.provenance import sha256_file, write_json
from jinwu.workflows.pipeline import StageResult

from .observation import WXTObservationFiles, WXTPointingInput
from .geometry import _pixel_region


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


def _copy_or_generate_regions(
    files: WXTObservationFiles, inputs: WXTPointingInput, config: RegionConfig, region_dir: Path,
) -> tuple[Path, Path, str, str, dict[str, Any]]:
    region_dir.mkdir(parents=True, exist_ok=True)
    source_out = region_dir / "source.reg"
    background_out = region_dir / "background.reg"

    source_input, background_input = inputs.external_regions()
    source_input = source_input or files.source_region
    background_metadata: dict[str, Any] = {
        "background_strategy": config.background_strategy,
        "official_background_region": (
            str(files.background_region) if files.background_region else None
        ),
    }
    if source_input is not None:
        shutil.copy2(source_input, source_out)
        source_origin = "user" if inputs.source_region else "official"
    else:
        if inputs.ra_deg is None or inputs.dec_deg is None:
            raise ValueError("Generating a WXT source region requires ra_deg and dec_deg")
        radius = config.source_radius_arcsec
        if radius is None:
            raise ValueError("WXT source_radius_arcsec is not configured")
        _write_source_region(source_out, inputs.ra_deg, inputs.dec_deg, radius)
        source_origin = "generated"

    if background_input is not None:
        shutil.copy2(background_input, background_out)
        background_origin = "user"
        background_metadata["background_strategy"] = "user_region"
    else:
        if inputs.ra_deg is None or inputs.dec_deg is None:
            raise ValueError("Generating a WXT background region requires ra_deg and dec_deg")
        if config.background_strategy != "generated_cross4lobes":
            raise ValueError(
                "WXT requires background_strategy='generated_cross4lobes' "
                "unless an explicit background_region is provided"
            )
        if config.background_orientation != "footprint_edge":
            raise ValueError(
                "WXT generated_cross4lobes requires background_orientation='footprint_edge'"
            )
        base_pa, orientation_path, orientation_product = _cross4lobes_orientation(files)
        _write_background_region(
            background_out,
            inputs.ra_deg,
            inputs.dec_deg,
            base_pa,
            config.background_sectors,
            samples=config.background_polygon_samples,
            event_path=files.cleaned_event,
        )
        background_origin = "generated_cross4lobes"
        background_metadata.update(
            {
                "base_pa_deg": base_pa,
                "orientation_path": str(orientation_path),
                "orientation_product": orientation_product,
                "orientation_sha256": sha256_file(orientation_path),
                "coordinate_frame": "physical",
                "event_wcs_path": str(files.cleaned_event),
                "event_wcs_sha256": sha256_file(files.cleaned_event),
                "sectors": [list(item) for item in config.background_sectors],
                "polygon_samples": config.background_polygon_samples,
            }
        )
    return source_out, background_out, source_origin, background_origin, background_metadata


def prepare_regions(
    files: WXTObservationFiles, inputs: WXTPointingInput, config: RegionConfig, region_dir: Path,
) -> StageResult:
    """Write the proposal with hashes of the source, background and ARM exclusion."""
    source, background, source_origin, background_origin, background_metadata = (
        _copy_or_generate_regions(files, inputs, config, region_dir)
    )
    arm_shapes: tuple[str, ...] = ()
    response_check = _source_response_check(files, source, confirmed=inputs.response_compatible)
    effective_background = background
    arm_mask_status = "unavailable"
    if files.arm_region is not None:
        arm_shapes = _validate_arm_region(files.arm_region)
        if arm_shapes:
            effective_background = build_effective_ds9_region(
                background,
                (files.arm_region,),
                region_dir / "background_effective.reg",
                default_frame="physical",
            )
            arm_mask_status = "applied"
        else:
            arm_mask_status = "empty_no_exclusion"
    region_manifest = write_json(
        region_dir / "regions.json",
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
            "source_sha256": sha256_file(source),
            "background_sha256": sha256_file(background),
            "background_effective_sha256": sha256_file(effective_background),
            "arm_sha256": sha256_file(files.arm_region) if files.arm_region else None,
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
