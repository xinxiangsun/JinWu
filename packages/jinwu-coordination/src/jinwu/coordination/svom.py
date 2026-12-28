"""As-flown SVOM pointings and geometric fields, independent of any GW alert.

SOQT reports one J2000 attitude per AFST interval. It is not an attitude
time series or an instrument GTI. Sky position angles run north through east.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlencode

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from jinwu.localization import SkyFootprint, spherical_cap_moc
from jinwu.time import Time, scalar_time

__all__ = ["SVOMPointing", "svom_pointing", "svom_earth", "svom_saa", "svom_ground_track"]

GRM_RADIUS = 60 * u.deg
ECLAIRS_WIDTH = 89 * u.deg
ECLAIRS_FULLY_CODED_WIDTH = 23 * u.deg

_SOQT = "https://soqt.smoc.ac.cn/getSearchDataListPage"
_SATCHECKER = "https://satchecker.cps.iau.org/tools/get-tle-data/"
# CNES SSTOMP v1.1 (2025-11-26), GRM_SAA_POINTS and ECLAIRS_SAA_POINTS.
# Source pairs are (latitude, longitude). Here all pairs are (east longitude, latitude).
SAA_SOURCE = "https://sstomp.cnes.fr/sstomp/files/SVOM_Mission_Parameters.txt"
SAA_BOUNDARIES = {
    "GRM": ((45, -32), (45, -26), (-36, 6.5), (-64, 1.5), (-100, -9), (-100, -32), (44.95, -32)),
    "ECLAIRs": ((0, -32), (24, -32), (22, -26), (7, -21.6), (-8.5, -19), (-40.6, -2.2),
                (-56.5, -2.1), (-76, -2), (-90, -8), (-97, -13), (-90, -32)),
}
# Local +Z of GRD A/B/C in the VT frame (columns 3 of GRD_*_VT_BIAS_MATRIX).
# https://sstomp.cnes.fr/sstomp/files/SVOM_Mission_Parameters.txt v1.1
_GRD_AXES = (
    (0.8651073661638475, 0.0075036131095036, 0.5015305980689049),
    (0.8664931568669166, 0.4291376248389555, -0.2550107998700938),
    (0.8656368631119814, -0.4359070019401921, -0.2462882597306707),
)


def _saa_flags(lon, lat):
    """Apply both planning polygons. Ambiguous edge points stay unknown."""
    from matplotlib.path import Path

    points = np.column_stack(((lon + 180) % 360 - 180, lat))
    for name, vertices in SAA_BOUNDARIES.items():
        polygon = Path(vertices)
        inner = polygon.contains_points(points, radius=-1e-9)
        outer = polygon.contains_points(points, radius=1e-9)
        yield name, np.where(inner == outer, inner, np.nan)


def svom_saa(longitude: u.Quantity, latitude: u.Quantity) -> dict[str, bool | None]:
    """Test an Earth subpoint against the two SSTOMP v1.1 planning polygons.

    Supply scalar angles (east, north). Return None on a boundary. These are
    instrument-specific geometric estimates, independent of flight status.
    """
    lon, lat = longitude.to_value(u.deg), latitude.to_value(u.deg)
    if not np.isscalar(lon) or not np.isscalar(lat) or not np.isfinite(lon) or not -90 <= lat <= 90:
        raise ValueError("expected a finite longitude and latitude")
    return {name: bool(flag[0]) if np.isfinite(flag[0]) else None for name, flag in _saa_flags(lon, lat)}


def svom_ground_track(earth: SkyFootprint, *, half_window=1000 * u.s):
    """Model the SVOM track at one-second steps around a svom_earth snapshot.

    Reuse its selected TLE and age cut. Return an array per instrument with
    offset (s), east longitude and latitude (deg), and SSTOMP SAA (0/1/NaN).
    """
    from astropy.coordinates import CartesianRepresentation, ITRS, TEME
    from astropy.utils import iers
    from sgp4.api import Satrec

    span = half_window.to_value(u.s)
    if not np.isfinite(span) or not 0 < span <= 86400:
        raise ValueError("half_window must be a positive duration up to 24 h")
    entry = earth.metadata["tle"]
    satellite = Satrec.twoline2rv(entry["tle_line1"], entry["tle_line2"])
    offsets = np.arange(-int(span), int(span) + 1, dtype=float)
    times = earth.valid_at + offsets * u.s
    epoch = Time(satellite.jdsatepoch, satellite.jdsatepochF, format="jd", scale="utc")
    error, pos, _ = satellite.sgp4_array(times.utc.jd1, times.utc.jd2)
    good = (error == 0) & (abs((times - epoch).sec) <= earth.metadata.get("max_age_s", 86400))
    frame = TEME(CartesianRepresentation(pos[good].T * u.km), obstime=times[good])
    with iers.conf.set_temp("auto_download", False):
        site = frame.transform_to(ITRS(obstime=times[good])).earth_location
    lon, lat = site.lon.deg, site.lat.deg
    return {key: np.column_stack((offsets[good], lon, lat, flags))
            for key, flags in _saa_flags(lon, lat)}


def _get_json(url, allow_proxy_dns):
    import requests
    from jinwu.utils.http import public_get

    with requests.Session() as client:
        client.trust_env = False
        with public_get(url, get=client.get, allow_proxy_dns=allow_proxy_dns, timeout=20) as reply:
            return reply.json()


@dataclass(frozen=True)
class SVOMPointing:
    """One AFST observation, with UTC bounds, J2000 boresight and angular roll."""

    obs_id: str
    time: Time
    start: Time
    stop: Time
    boresight: SkyCoord
    roll: u.Quantity
    source: str

    def __post_init__(self):
        times = self.time, self.start, self.stop
        if not all(t.isscalar for t in times) or not self.start <= self.time < self.stop:
            raise ValueError("require a matching AFST interval")
        if not self.boresight.isscalar or not self.roll.isscalar:
            raise ValueError("expected one boresight and one roll angle")
        if not np.isfinite([self.boresight.icrs.ra.deg, self.boresight.icrs.dec.deg, self.roll.to_value(u.deg)]).all():
            raise ValueError("require finite scalar pointing and roll angles")

    def grm_centers(self, *, alignment: str = "nominal") -> dict[str, SkyCoord]:
        """Return ICRS axes of GRD01/A, GRD02/B and GRD03/C in that order.

        'nominal' uses the 30 deg tilt and GRM azimuths 0, 240, 120 deg
        (Sun et al. 2026, doi:10.1088/1674-4527/ae75bc). 'sstomp' applies
        the GRD-to-VT alignment of CNES SSTOMP parameters v1.1 instead.
        Neither model implies live exposure or a hard sensitivity cutoff.
        """
        # Xsat is the boresight. PA(+Zsat) = -Roll, PA(+Ysat) = 90 deg - Roll.
        # The GRM-frame azimuth increases from +Zsat towards -Ysat.
        if alignment == "nominal":
            bearing = -self.roll - [0, 240, 120] * u.deg
            tilt = 30 * u.deg
        elif alignment == "sstomp":
            x, y, z = np.array(_GRD_AXES).T
            bearing = np.arctan2(y, z) * u.rad - self.roll
            tilt = np.arccos(x) * u.rad
        else:
            raise ValueError("alignment must be 'nominal' or 'sstomp'")
        axes = self.boresight.icrs.directional_offset_by(bearing, tilt)
        return dict(zip(("GRD01", "GRD02", "GRD03"), axes, strict=True))

    def eclairs_footprint(self, *, fully_coded: bool = False) -> SkyFootprint:
        """Ideal ECLAIRs field before Earth occultation, for display or integration.

        Use a square in the instrument tangent plane, with great-circle sides.
        Full widths of 89 deg (total) and 23 deg (fully coded) are from
        doi:10.1088/1674-4527/ae75c4, Table 1. This is not a response map.
        """
        width = ECLAIRS_FULLY_CODED_WIDTH if fully_coded else ECLAIRS_WIDTH
        radius = np.arctan(np.sqrt(2) * np.tan(width / 2))
        vertices = self.boresight.icrs.directional_offset_by(
            [45, 135, 225, 315] * u.deg - self.roll, radius
        )
        return SkyFootprint(
            "ECLAIRs fully coded" if fully_coded else "ECLAIRs",
            kind="display_only", source=self.source, center=self.boresight,
            valid_from=self.start, valid_to=self.stop, vertices=vertices,
            metadata={"instrument": "ECLAIRs", "obs_id": self.obs_id, "fully_coded": fully_coded,
                      "roll_deg": self.roll.to_value(u.deg), "earth_removed": False},
        )

    def masks(self, earth: SkyFootprint | None = None, *, order: int = 10,
              alignment: str = "nominal", grm_radius: u.Quantity = GRM_RADIUS,
              instruments=("GRM", "ECLAIRs")) -> dict:
        """Build model MOCs at one HEALPix order, without any live-time claim.

        Return both ECLAIRs outlines before occultation (suffix '_fov').
        With a simultaneous SVOM limb, also return Earth, visible ECLAIRs,
        its fully coded part, three visible GRD cones and their GRM union.
        The default 60 degree cone cut follows the SSTOMP planning convention.
        Supply an angle quantity to change it. No energy response is implied.
        Select one or both instruments to avoid constructing unused masks.
        """
        if earth is not None and (
            earth.kind != "occultation" or earth.instrument != "SVOM" or earth.valid_at is None
            or abs((earth.valid_at - self.time).sec) > 1e-6
        ):
            raise ValueError("require the SVOM Earth limb at the pointing time")
        requested = {instruments} if isinstance(instruments, str) else set(instruments)
        if not requested or requested - {"GRM", "ECLAIRs"}:
            raise ValueError("select GRM and/or ECLAIRs")
        result = {}
        if "ECLAIRs" in requested:
            result["ECLAIRs_fov"] = self.eclairs_footprint().as_moc(order)
            result["fully_coded_fov"] = self.eclairs_footprint(fully_coded=True).as_moc(order)
        if earth is None:
            return result
        blocked = earth.as_moc(order)
        result["Earth"] = blocked
        visible = blocked.complement()
        if "ECLAIRs" in requested:
            result["ECLAIRs"] = result["ECLAIRs_fov"].intersection(visible)
            result["fully_coded"] = result["fully_coded_fov"].intersection(result["ECLAIRs"])
        if "GRM" in requested:
            for name, center in self.grm_centers(alignment=alignment).items():
                cone, _ = spherical_cap_moc(center, grm_radius.to(u.deg), max_depth=order)
                result[name] = cone.intersection(visible)
            result["GRM"] = result["GRD01"].union(result["GRD02"], result["GRD03"])
        return result


def _utc_day(time):
    # strftime rounds to the display precision and can cross midnight.
    ymd = time.utc.ymdhms
    return f"{ymd.year:04d}-{ymd.month:02d}-{ymd.day:02d}"


def _afst_rows(day, allow_proxy_dns):
    # SOQT's "total" can differ from the number of AFST intervals in either
    # direction. Follow the actual pages, and retain the matched page's URL.
    size = 100
    for page in range(1, 101):
        params = dict(limit=size, offset=(page - 1) * size, page=page, sort="zx_start_date",
                      order="asc", start_time=day, end_time=day, radio="AFST", search="")
        url = _SOQT + "?" + urlencode(params)
        batch = _get_json(url, allow_proxy_dns)["rows"]
        for row in batch:
            yield row, url
        if len(batch) < size:
            return
    raise ValueError("SOQT returned too many pages for one day")


def svom_pointing(
    time: Time | str | float, *, afst: dict | None = None, allow_proxy_dns: bool = False
) -> SVOMPointing | None:
    """Query the public SMOC as-flown log at UTC (or GPS seconds).

    A complete SOQT JSON response supplied as *afst* bypasses network access.
    Return None for gaps, never a planned or neighbouring pointing. Intervals
    are half-open. Ambiguous matches or invalid data raise.
    *allow_proxy_dns* opts into synthetic DNS for direct HTTPS only.
    Transport failures propagate to the caller.
    """
    t = scalar_time(time)
    if afst is None:
        rows = _afst_rows(_utc_day(t), allow_proxy_dns)
    else:
        rows = ((row, "SOQT AFST (supplied)") for row in afst["rows"])
    match = None
    for record, source in rows:
        start = scalar_time(record["zx_start_date"])
        stop = scalar_time(record["zx_end_date"])
        if not start < stop:
            raise ValueError("invalid SOQT AFST interval")
        if not start <= t < stop:
            continue
        if match is not None:
            raise ValueError("overlapping SOQT AFST observations")
        if any(record.get(key) is None for key in ("ra", "dec", "roll", "obs_id_number")):
            raise ValueError("incomplete SOQT AFST pointing")
        ra, dec, roll = (float(record[key]) for key in ("ra", "dec", "roll"))
        if not 0 <= ra < 360 or not record["obs_id_number"]:
            raise ValueError("invalid AFST pointing or observation number")
        match = SVOMPointing(str(record["obs_id_number"]), t, start, stop,
                             SkyCoord(ra, dec, unit=u.deg), roll * u.deg, source)
    return match


def _limb(position, height):
    """Directions tangent to WGS84 plus a height increment on both semiaxes."""
    from astropy.coordinates import CartesianRepresentation, GCRS, ITRS, UnitSphericalRepresentation
    from erfa import eform

    a, flattening = eform(1)  # WGS84 in metres
    scale = a * np.array([1, 1, 1 - flattening]) * u.m + height
    fixed = position.transform_to(ITRS(obstime=position.obstime))
    sat = (fixed.cartesian.xyz / scale).to_value(u.one)
    distance = np.linalg.norm(sat)
    if not np.isfinite(distance) or distance <= 1:
        raise ValueError("SVOM must lie above the requested limb")
    # In scaled coordinates the tangency circle satisfies dot(v, sat) = dot(v, v) = 1.
    axis = sat / distance
    cross = np.cross(axis, [0, 0, 1])  # low-inclination SVOM orbit
    cross /= np.linalg.norm(cross)
    angle = np.arange(720) * np.pi / 360
    ring = np.outer(np.cos(angle), cross) + np.outer(np.sin(angle), np.cross(axis, cross))
    tangent = axis / distance + np.sqrt(1 - distance**-2) * ring
    vectors = np.vstack((-sat, tangent - sat)) * scale
    # Remove distance before translating from GCRS to the barycentric frame.
    rays = ITRS(CartesianRepresentation(vectors.T), obstime=position.obstime)
    gcrs = rays.transform_to(GCRS(obstime=position.obstime))
    sky = SkyCoord(gcrs.realize_frame(gcrs.represent_as(UnitSphericalRepresentation))).icrs
    return sky, fixed.earth_location


def svom_earth(
    time: Time | str | float, *, tle: dict | None = None, max_age: u.Quantity = 24 * u.h,
    limb_height: u.Quantity = 0 * u.km, allow_proxy_dns: bool = False,
) -> SkyFootprint | None:
    """Approximate the SVOM Earth limb using historical SatChecker elements.

    *time* is UTC or GPS seconds. Pass the full get-tle-data JSON as *tle*
    to work offline. The closest epoch (possibly after the event) within
    *max_age* wins. No elements within the limit gives None. Propagation uses
    SGP4 and a WGS84 limb sampled every 0.5 deg around its tangency circle.
    *limb_height* adds a length to both semiaxes for sensitivity checks only.
    The returned occultation polygon has no atmospheric or livetime model.
    Uses the local Astropy Earth orientation table (no implicit downloads).
    For recent epochs supply current IERS data via earth_orientation_table.set.
    Requires jinwu-coordination[svom].
    """
    from astropy.coordinates import CartesianRepresentation, TEME
    from astropy.utils import iers

    try:
        from sgp4.api import SGP4_ERRORS, Satrec
        from sgp4.io import verify_checksum
    except ImportError as exc:
        raise ImportError("SVOM orbit propagation requires jinwu-coordination[svom]") from exc

    t = scalar_time(time)
    height = u.Quantity(limb_height).to(u.km)
    if not height.isscalar or not np.isfinite(height.value) or height.value < 0:
        raise ValueError("limb_height must be a nonnegative finite length")
    limit = u.Quantity(max_age).to_value(u.s)
    if not np.isscalar(limit) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("max_age must be a positive duration")
    source = "IAU SatChecker (supplied)"
    if tle is None:
        day = Time(_utc_day(t), scale="utc").jd
        padding = int(np.ceil(limit / 86400))
        source = _SATCHECKER + "?" + urlencode(dict(
            id=60089, id_type="catalog", start_date_jd=day - padding, end_date_jd=day + padding + 1,
        ))
        tle = _get_json(source, allow_proxy_dns)
    closest = None
    for row in tle["data"]:
        first, second = row["tle_line1"], row["tle_line2"]
        if not (first.startswith("1 60089U 24116B ") and second.startswith("2 60089 ")
                and all(len(s) == 69 and s[-1].isdigit() for s in (first, second))):
            raise ValueError("expected an SVOM TLE (NORAD 60089, 2024-116B)")
        verify_checksum(first, second)
        sat = Satrec.twoline2rv(first, second)
        epoch = Time(sat.jdsatepoch, sat.jdsatepochF, format="jd", scale="utc")
        age = abs((t - epoch).sec)
        if age <= limit and (closest is None or age < closest[0]):
            closest = age, epoch, sat, row
    if closest is None:
        return None

    age, epoch, sat, row = closest
    error, position, _ = sat.sgp4(t.jd1, t.jd2)
    if error:
        raise ValueError(f"SVOM orbit propagation failed: {SGP4_ERRORS[error]}")
    r = np.array(position) * u.km
    with iers.conf.set_temp("auto_download", False):
        sky, site = _limb(TEME(CartesianRepresentation(r), obstime=t), height)
    return SkyFootprint(
        "SVOM Earth (TLE)", center=sky[0], vertices=sky[1:], kind="occultation",
        valid_at=t, source=source,
        metadata={"instrument": "SVOM", "method": "SGP4", "tle": row,
                  "epoch_utc": epoch.isot, "age_s": age, "max_age_s": limit, "ellipsoid": "WGS84",
                  "limb_height_km": height.value, "lat_deg": site.lat.deg,
                  "lon_deg": site.lon.deg, "altitude_km": site.height.to_value(u.km)},
    )
