"""ICRS positions, angular regions and observed footprints shared by instruments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from jinwu.time import Time, scalar_time


def _position(value):
    if not isinstance(value, SkyCoord) or not value.isscalar:
        raise ValueError("center must be a scalar SkyCoord")
    coord = value.icrs
    if not np.isfinite([coord.ra.deg, coord.dec.deg]).all():
        raise ValueError("center must be finite")
    return coord


def _angle(radius):
    value = u.Quantity(radius).to(u.deg)
    if value.ndim or not 0 < value.value <= 180:
        raise ValueError("radius must be a scalar angle in (0, 180] degrees")
    return value


@dataclass(frozen=True, slots=True)
class SkyFootprint:
    """Time-tagged instrument region or display contour.

    Pass an existing MOC, or supply a scalar SkyCoord center and angular
    radius, or a vector of polygon vertices. Analytic shapes are drawable
    without HEALPix packages. Rasterization is explicit and preserves the input.
    """

    name: str
    moc: Any = None
    kind: str = "footprint"
    source: str | None = None
    valid_at: Time | None = None
    center: SkyCoord | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    valid_from: Time | None = None
    valid_to: Time | None = None
    radius: u.Quantity | None = None
    vertices: SkyCoord | None = None

    def __post_init__(self) -> None:
        if self.moc is None and self.radius is None and self.vertices is None:
            raise ValueError("supply a MOC, center and radius, or polygon vertices")
        if self.radius is not None:
            if self.center is None or self.vertices is not None:
                raise ValueError("a circular field requires a center and no vertices")
            object.__setattr__(self, "radius", _angle(self.radius))
        if self.center is not None:
            object.__setattr__(self, "center", _position(self.center))
        if self.vertices is not None:
            if not isinstance(self.vertices, SkyCoord) or self.vertices.ndim != 1 or self.vertices.size < 3:
                raise ValueError("a polygon needs at least three vertices")
            coords = self.vertices.icrs
            if not np.isfinite(coords.ra.deg).all() or not np.isfinite(coords.dec.deg).all():
                raise ValueError("polygon vertices must be finite")
            object.__setattr__(self, "vertices", coords)
        for field_name in ("valid_at", "valid_from", "valid_to"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, scalar_time(value))
        if self.valid_from is not None and self.valid_to is not None and self.valid_from > self.valid_to:
            raise ValueError("footprint valid_from must not be later than valid_to")

    @property
    def instrument(self) -> str:
        """Grouping label used for union and consistent plot colors."""
        return str(self.metadata.get("instrument") or self.metadata.get("mission") or self.name)

    @property
    def is_coverage(self) -> bool:
        """Exclude error regions and credible contours from exposure unions."""
        return self.kind.strip().lower() not in {
            "localization",
            "localisation",
            "position",
            "candidate",
            "credible",
            "credible_region",
            "occultation",
            "planned",
            "prediction",
            "display_only",
        }

    def as_moc(self, max_depth: int | None = None):
        """Return the native MOC, or rasterize the analytic shape at a given HEALPix order."""
        if self.moc is not None and max_depth is None:
            return self.moc
        depth = 10 if max_depth is None else max_depth
        if self.radius is not None:
            return spherical_cap_moc(self.center, self.radius, max_depth=depth)[0]
        if self.vertices is not None:
            from mocpy import MOC

            return MOC.from_polygon_skycoord(self.vertices, max_depth=depth)
        return self.moc.degrade_to_order(depth) if depth < self.moc.max_order else self.moc

    def applies_at(self, when: Time | str | None) -> bool:
        if when is None:
            return True
        target = scalar_time(when)
        if self.valid_from is not None and target < scalar_time(self.valid_from):
            return False
        if self.valid_to is not None and target >= scalar_time(self.valid_to):
            return False
        if self.valid_from is not None or self.valid_to is not None:
            return True
        if self.valid_at is None:
            return True
        return abs((target - scalar_time(self.valid_at)).to_value("s")) < 1.0

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "valid_at_utc": self.valid_at.utc.isot if self.valid_at is not None else None,
            "valid_from_utc": self.valid_from.utc.isot if self.valid_from is not None else None,
            "valid_to_utc": self.valid_to.utc.isot if self.valid_to is not None else None,
            "metadata": dict(self.metadata),
        }
        if self.center is not None:
            result.update({"ra_deg": float(self.center.ra.deg), "dec_deg": float(self.center.dec.deg)})
        if self.radius is not None:
            result["radius_deg"] = float(self.radius.to_value(u.deg))
        if self.vertices is not None:
            result["vertices"] = np.column_stack((self.vertices.ra.deg, self.vertices.dec.deg)).tolist()
        return result


@dataclass(frozen=True, slots=True)
class Localization:
    """A candidate position or error region displayed on a sky map."""

    name: str
    center: SkyCoord
    radius: u.Quantity | None = None
    source: str | None = None
    confidence: float | None = None
    instrument: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _position(self.center))
        if self.radius is not None:
            object.__setattr__(self, "radius", _angle(self.radius))
        if self.confidence is not None:
            confidence = float(self.confidence)
            if not 0.0 < confidence <= 1.0:
                raise ValueError("localization confidence must lie in (0, 1]")
            object.__setattr__(self, "confidence", confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ra_deg": float(self.center.ra.deg),
            "dec_deg": float(self.center.dec.deg),
            "radius_deg": float(self.radius.to_value(u.deg)) if self.radius is not None else None,
            "source": self.source,
            "confidence": self.confidence,
            **({"instrument": self.instrument} if self.instrument is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class CoverageResult:
    """Coverage probabilities and attitude provenance for one instrument."""

    instrument: str
    status: str
    probability: float | None
    footprint: SkyFootprint | None = None
    geometry_footprint: SkyFootprint | None = None
    state_footprint: SkyFootprint | None = None
    geometry_probability: float | None = None
    geometric_probability: float | None = None
    state_probability: float | None = None
    source: str | None = None
    reference_time: Time | None = None
    target_time: Time | None = None
    reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in (
            "probability",
            "geometry_probability",
            "geometric_probability",
            "state_probability",
        ):
            value = getattr(self, field_name)
            if value is None:
                continue
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < -1e-12 or numeric > 1.0 + 1e-12:
                raise ValueError(f"{field_name} must lie in [0, 1] or be None")
            object.__setattr__(self, field_name, min(1.0, max(0.0, numeric)))
        if self.geometry_probability is None and self.geometric_probability is not None:
            object.__setattr__(self, "geometry_probability", self.geometric_probability)
        elif self.geometric_probability is None and self.geometry_probability is not None:
            object.__setattr__(self, "geometric_probability", self.geometry_probability)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "status": self.status,
            "probability": self.probability,
            "geometry_probability": self.geometry_probability,
            "geometric_probability": self.geometric_probability,
            "state_probability": self.state_probability,
            "footprint": self.footprint.to_dict() if self.footprint else None,
            "geometry_footprint": self.geometry_footprint.to_dict() if self.geometry_footprint else None,
            "state_footprint": self.state_footprint.to_dict() if self.state_footprint else None,
            "source": self.source,
            "reference_time_utc": self.reference_time.utc.isot if self.reference_time else None,
            "target_time_utc": self.target_time.utc.isot if self.target_time else None,
            "reasons": list(self.reasons),
            "metadata": dict(self.metadata),
        }


def _adaptive_cap_moc(center: SkyCoord, radius: u.Quantity, max_depth: int):
    """Rasterize a spherical cap with a conservative nested-HEALPix boundary.

    This is used only when MOCPy's cone wrapper returns an area incompatible
    with its own pixel-resolution bound (observed for symmetric coordinates
    with some mocpy/Astropy combinations).  Interior cells are retained at
    their first wholly-contained level and boundary cells are retained at the
    requested maximum level.
    """
    import healpy as hp
    from mocpy import MOC

    depth = int(max_depth)
    cap_radius = float(radius.to_value(u.rad))
    vector = np.array(center.icrs.cartesian.xyz.value, dtype=float).reshape(3)
    vector /= np.linalg.norm(vector)
    candidates = np.arange(12, dtype=np.int64)
    selected_ipix: list[np.ndarray] = []
    selected_depth: list[np.ndarray] = []
    for order in range(depth + 1):
        nside = 2**order
        x, y, z = hp.pix2vec(nside, candidates, nest=True)
        dot = np.clip(vector[0] * x + vector[1] * y + vector[2] * z, -1.0, 1.0)
        distance = np.arccos(dot)
        pixel_radius = float(hp.max_pixrad(nside))
        inside = distance + pixel_radius <= cap_radius
        outside = distance - pixel_radius > cap_radius
        take = inside if order < depth else ~outside
        if np.any(take):
            selected_ipix.append(candidates[take])
            selected_depth.append(np.full(np.count_nonzero(take), order, dtype=np.uint8))
        boundary = ~(inside | outside)
        if order == depth or not np.any(boundary):
            break
        candidates = (candidates[boundary, None] * 4 + np.arange(4, dtype=np.int64)).reshape(-1)
    if not selected_ipix:
        return MOC.new_empty(max_depth=depth)
    return MOC.from_healpix_cells(
        ipix=np.concatenate(selected_ipix),
        depth=np.concatenate(selected_depth),
        max_depth=depth,
    )


def spherical_cap_moc(
    center: SkyCoord,
    radius: u.Quantity | float,
    *,
    max_depth: int,
) -> tuple[Any, str]:
    """Return a cap MOC and the construction method used.

    ``MOC.from_cone`` is preferred.  Its sky fraction is checked against the
    analytic cap area; an adaptive HEALPix construction replaces only a
    demonstrably bad cone result, preserving a finite-resolution MOC rather
    than approximating the cap with a fixed polygon.
    """
    from mocpy import MOC

    radius_q = _angle(u.Quantity(radius, u.deg))
    import healpy as hp

    center = _position(center)
    if not 0 <= max_depth <= 29:
        raise ValueError("max_depth must be in [0, 29]")
    angle = float(radius_q.to_value(u.rad))
    # A cell crossing the cap boundary extends at most two pixel radii.
    margin = 2 * hp.max_pixrad(2**int(max_depth))
    minimum = (1 - math.cos(max(0., angle - margin))) / 2
    maximum = (1 - math.cos(min(math.pi, angle + margin))) / 2
    try:
        moc = MOC.from_cone(
            lon=center.icrs.ra,
            lat=center.icrs.dec,
            radius=radius_q,
            max_depth=int(max_depth),
        )
        if minimum <= float(moc.sky_fraction) <= maximum:
            return moc, "mocpy_from_cone"
    except (TypeError, ValueError, RuntimeError):
        pass
    return _adaptive_cap_moc(center.icrs, radius_q, int(max_depth)), "adaptive_healpix"


def footprint_from_circle(
    name: str,
    *,
    ra_deg: float,
    dec_deg: float,
    radius: u.Quantity | float,
    source: str | None = None,
    valid_at: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    kind: str = "localization",
    max_depth: int = 10,
    metadata: dict[str, Any] | None = None,
) -> SkyFootprint:
    """Create an ICRS circular footprint or localization."""
    center = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    radius_q = u.Quantity(radius, u.deg).to(u.deg)
    moc, method = spherical_cap_moc(center, radius_q, max_depth=int(max_depth))
    return SkyFootprint(
        name=name,
        moc=moc,
        kind=kind,
        source=source,
        valid_at=scalar_time(valid_at) if valid_at else None,
        center=center,
        radius=radius_q,
        metadata={**(metadata or {}), "geometry_method": method, "native_moc_order": int(max_depth)},
        valid_from=scalar_time(valid_from) if valid_from else None,
        valid_to=scalar_time(valid_to) if valid_to else None,
    )


def footprint_from_polygon(
    name: str,
    *,
    ra_deg: Iterable[float],
    dec_deg: Iterable[float],
    source: str | None = None,
    valid_at: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    kind: str = "footprint",
    max_depth: int = 10,
    metadata: dict[str, Any] | None = None,
) -> SkyFootprint:
    """Create a footprint from an ICRS polygon."""
    from mocpy import MOC

    center = SkyCoord(list(ra_deg), list(dec_deg), unit="deg", frame="icrs")
    if center.size < 3:
        raise ValueError("a polygon needs at least three vertices")
    moc = MOC.from_polygon_skycoord(center, max_depth=int(max_depth))
    # Average unit vectors rather than RA/DEC scalars so a polygon crossing
    # 0/360 degrees receives a sensible representative center for plots.
    vector = center.cartesian.xyz.mean(axis=1)
    representative_cartesian = SkyCoord(
        x=vector[0], y=vector[1], z=vector[2], unit="", representation_type="cartesian", frame="icrs"
    ).icrs
    representative = SkyCoord(
        representative_cartesian.spherical.lon,
        representative_cartesian.spherical.lat,
        frame="icrs",
    )
    return SkyFootprint(
        name=name,
        moc=moc,
        kind=kind,
        source=source,
        valid_at=scalar_time(valid_at) if valid_at else None,
        center=representative,
        vertices=center,
        metadata=metadata or {},
        valid_from=scalar_time(valid_from) if valid_from else None,
        valid_to=scalar_time(valid_to) if valid_to else None,
    )


def instrument_unions(footprints: Iterable[SkyFootprint], *, uppercase: bool = False) -> dict[str, Any]:
    """Combine supplied fields per instrument without merging in display contours.

    Time selection and provenance checks must already have been applied.
    """
    result = {}
    for region in footprints:
        if region.is_coverage and not region.metadata.get("predicted"):
            name = region.instrument.upper() if uppercase else region.instrument
            moc = region.as_moc()
            result[name] = result[name].union(moc) if name in result else moc
    return result


def exposure_moc(image, wcs, *, threshold=0 * u.s, order=11):
    """Rasterize positive fixed-pointing exposure at HEALPix pixel centers.

    Parameters are a 2D exposure in seconds, celestial WCS, minimum exposure
    (time Quantity, inclusive) and output HEALPix order. Return a native MOC.
    """
    import healpy as hp
    from mocpy import MOC

    limit = threshold.to_value(u.s)
    if not np.isfinite(limit) or limit < 0 or not 0 <= order <= 14:
        raise ValueError("invalid exposure threshold or HEALPix order")
    if not np.isfinite(image).any():
        raise ValueError("no finite exposure pixels")
    ny, nx = image.shape
    center = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
    corners = wcs.pixel_to_world([-0.5, nx - 0.5, nx - 0.5, -0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5])
    radius = center.separation(corners).rad.max()
    if not 0 < radius < np.deg2rad(30):
        raise ValueError("expected a compact pointing WCS")
    pixels = hp.query_disc(2**order, center.cartesian.xyz.value, radius, nest=True)

    kept = []
    for start in range(0, len(pixels), 250000):
        ids = pixels[start : start + 250000]
        coords = SkyCoord(*hp.pix2ang(2**order, ids, nest=True, lonlat=True), unit="deg")
        y, x = wcs.world_to_array_index(coords)
        ok = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        values = image[y[ok], x[ok]]
        kept.append(ids[ok][np.isfinite(values) & (values > 0) & (values >= limit)])
    cells = np.concatenate(kept) if kept else np.array([], dtype=int)
    if not len(cells):
        return MOC.new_empty(max_depth=order)
    return MOC.from_healpix_cells(
        ipix=cells, depth=np.full(len(cells), order, dtype=np.uint8), max_depth=order
    )
