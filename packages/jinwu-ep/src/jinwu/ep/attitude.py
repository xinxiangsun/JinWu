"""Einstein Probe attitude samples, optional J2000 orbit and filter telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from jinwu.io.fits import inherit_time_header, mjdref_components
from jinwu.time import Time, scalar_time
from scipy.spatial.transform import Rotation, Slerp

__all__ = ["EPAttitude", "EPFrame", "EPTimeError", "mkf_ground_track", "saaline"]


# GRS80 equatorial radius used by HEASoft atFunctions.h and WXTDAS prefilter.
_EARTH_RADIUS = 6_378_137.0 * u.m


class EPTimeError(ValueError):
    """A requested epoch is outside the file or across a telemetry gap."""


def _samples(path, extension):
    """Read independent time axes in EP seconds, retaining the applied offset."""
    with fits.open(path, memmap=False) as hdus:
        hdu = hdus[extension]
        header = inherit_time_header(hdus[0].header, hdu.header)
        if header.get("TELESCOP") != "EP":
            raise ValueError(f"expected EP telemetry in {path}")
        unit = u.Unit(hdu.columns["TIME"].unit or header.get("TIMEUNIT", "s"))
        zero = float(header.get("TIMEZERO", header.get("TIMEZERI", 0) + header.get("TIMEZERF", 0)))
        # WXT2FITS writes TIMEZERO=-1 in ATT/ORB, but the mission filter
        # table and HEASoft coordfits/attfile.c use the TIME column directly.
        raw = header.get("CREATOR") == "WXT2FITS V1.1" and zero == -1 and extension in ("ATTITUDE", "ORBIT")
        if header.get("TIMEREF", "LOCAL").upper() not in ("LOCAL", "TOPOCENTER"):
            raise ValueError("expected local spacecraft times")
        offset = 0.0 if raw else (zero * u.Unit(header.get("TIMEUNIT", "s"))).to_value(u.s)
        if any(key in header for key in ("MJDREF", "MJDREFI")):
            epoch = Time(*mjdref_components(header), format="mjd", scale=header["TIMESYS"].lower())
            delta = (epoch - Time(0, format="ep")).to_value(u.s)
            if abs(delta) > 1e-6:
                offset += delta
        seconds = unit.to(u.s, np.asarray(hdu.data["TIME"], float)) + offset
        if (
            seconds.ndim != 1
            or seconds.size < 1
            or not np.all(np.isfinite(seconds))
            or np.any(np.diff(seconds) <= 0)
        ):
            raise ValueError(f"{path}: TIME must be finite, strictly increasing and nonempty")
        info = dict(
            path=str(path),
            obs_id=str(header.get("OBS_ID", "")),
            timezero=zero,
            applied_offset_s=offset,
            time_basis="WXTDAS TIME" if raw else "FITS time",
        )
        if extension == "ATTITUDE":
            values = np.asarray(hdu.data["QPARAM"], float)
        elif extension == "ORBIT":
            if any("ECEF" in str(c).upper() or "ITRF" in str(c).upper() for c in hdu.header.cards):
                raise ValueError("expected a J2000 inertial EP orbit")
            values = np.column_stack(
                [u.Unit(hdu.columns[k].unit).to(u.m, np.asarray(hdu.data[k], float)) for k in "XYZ"]
            )
            if np.any(~np.isfinite(values)) or np.any(np.linalg.norm(values, axis=1) <= _EARTH_RADIUS.value):
                raise ValueError("invalid EP geocentric position")
        else:
            values = {}
            for key in ("SAA", "ACS_SAA", "SAFEHOLD", "SETTLED", "SAT_LON", "SAT_LAT"):
                if key not in hdu.columns.names:
                    continue
                column = hdu.columns[key]
                data = np.asarray(hdu.data[key], dtype=float)
                if column.null is not None:
                    data = np.where(data == column.null, np.nan, data)
                if key in ("SAT_LON", "SAT_LAT"):
                    data = u.Unit(column.unit or "deg").to(u.deg, data)
                values[key] = data
    return seconds, values, info


def _bracket(t, seconds, limit):
    """Validate both endpoints of every interpolation and return nearest indices."""
    right = np.clip(np.searchsorted(seconds, t), 0, len(seconds) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(abs(seconds[left] - t) <= abs(seconds[right] - t), left, right)
    exact = abs(t - seconds[nearest]) <= np.maximum(1e-9, 2 * abs(np.spacing(t)))
    if np.any(~np.isfinite(t)) or np.any(~exact & ((t < seconds[0]) | (t > seconds[-1]))):
        raise EPTimeError("time outside EP telemetry range; no extrapolation")
    if np.any(~exact & (seconds[right] - seconds[left] > limit + 1e-8)):
        raise EPTimeError(f"EP telemetry gap exceeds {limit:g} s")
    return np.where(exact, seconds[nearest], t), nearest


@dataclass(frozen=True)
class EPFrame:
    """One star-tracker-to-sky rotation and optional contemporaneous telemetry."""

    time: Time
    rotation: Rotation
    position: u.Quantity | None
    flags: dict[str, int]
    sources: dict

    @property
    def saa(self) -> bool | None:
        """Orbit-derived MKF SAA flag at this epoch, independent of live exposure."""
        value = self.flags.get("SAA")
        return bool(value) if value in (0, 1) else None

    @property
    def earth_center(self) -> SkyCoord | None:
        """Line of sight to Earth from the J2000 inertial orbit, without parallax."""
        if self.position is None:
            return None
        direction = SkyCoord(*(-self.position.to_value(u.m)), representation_type="cartesian").spherical
        return SkyCoord(direction.lon, direction.lat, frame="icrs")

    @property
    def earth_radius(self) -> u.Quantity | None:
        """Angular limb for a spherical Earth, without an atmospheric margin."""
        if self.position is None:
            return None
        return np.arcsin(_EARTH_RADIUS / np.linalg.norm(self.position)).to(u.deg)

    def to_dict(self):
        """Return the time, XYZW rotation, orbit, raw filter flags and input records."""
        stamp = self.time.utc.replicate()
        stamp.precision = 6
        info = dict(
            time_utc=stamp.isot,
            time_ep_s=float(self.time.ep),
            quaternion_xyzw=self.rotation.as_quat().tolist(),
            flags=self.flags,
            in_saa=self.saa,
            sources=self.sources,
            earth=None,
            coverage_basis="geometric_only",
            live_exposure="unknown",
        )
        if self.position is not None:
            center = self.earth_center
            info["earth"] = dict(
                ra_deg=float(center.ra.deg),
                dec_deg=float(center.dec.deg),
                radius_deg=float(self.earth_radius.value),
                radius_m=float(_EARTH_RADIUS.value),
                spacecraft_position_m=self.position.to_value(u.m).tolist(),
            )
        return info


class EPAttitude:
    """Time-indexed EP ATTITUDE quaternions, with optional ORBIT and FILTER tables."""

    @classmethod
    def open(cls, path, *, orbit=None, mkf=None, max_gap=2 * u.s):
        """Load local EP FITS paths. Reject interpolation brackets longer than max_gap.

        The WXT2FITS V1.1 timing convention follows WXTDAS and HEASoft
        coordinator. All other products use the FITS time offset. The filter
        flags are nearest samples, never evidence of per-CMOS exposure.
        """
        return cls(path, orbit=orbit, mkf=mkf, max_gap=max_gap)

    def __init__(self, path, *, orbit=None, mkf=None, max_gap=2 * u.s):
        self.max_gap_s = float(max_gap.to_value(u.s))
        if not np.isfinite(self.max_gap_s) or self.max_gap_s <= 0:
            raise ValueError("max_gap must be a finite positive duration")
        self.path = Path(path).expanduser().resolve(strict=True)
        self._seconds, q, info = _samples(self.path, "ATTITUDE")
        if (
            q.shape != (len(self._seconds), 4)
            or len(q) < 2
            or not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-3, rtol=0)
        ):
            raise ValueError("expected at least two finite unit XYZW quaternions in QPARAM")
        self._slerp = Slerp(self._seconds, Rotation.from_quat(q))
        info["max_gap_s"] = self.max_gap_s
        self.sources = {"attitude": info}
        self._telemetry = {}
        for key, file, ext in (("orbit", orbit, "ORBIT"), ("mkf", mkf, "FILTER")):
            if file is None:
                continue
            seconds, values, meta = _samples(Path(file).expanduser().resolve(strict=True), ext)
            if info["obs_id"] and meta["obs_id"] and info["obs_id"] != meta["obs_id"]:
                raise ValueError(f"{key} OBS_ID differs from attitude")
            self.sources[key] = meta
            self._telemetry[key] = (seconds, values)

    @property
    def times(self):
        """Return the recorded sample times in the EP mission format."""
        return Time(self._seconds, format="ep")

    def rotation_at(self, time: Time) -> Rotation:
        """Interpolate a scalar or 1-D Time to a SciPy rotation (shortest-path SLERP)."""
        if not isinstance(time, Time) or time.ndim > 1 or np.any(time.mask):
            raise ValueError("supply scalar or one-dimensional Time, using format='ep' for EP seconds")
        t, _ = _bracket(time.to_value("ep"), self._seconds, self.max_gap_s)
        return self._slerp(t.item() if time.isscalar else t)

    def _position_at(self, times):
        if "orbit" not in self._telemetry:
            raise ValueError("Earth visibility requires an EP orbit file")
        seconds, positions = self._telemetry["orbit"]
        t, _ = _bracket(times.ep, seconds, self.max_gap_s)
        pos = np.stack([np.interp(t, seconds, axis) for axis in positions.T], axis=-1) * u.m
        if np.any(np.linalg.norm(pos, axis=-1) <= _EARTH_RADIUS):
            raise ValueError("invalid interpolated spacecraft position")
        return pos

    def earth_elevation(self, times: Time, source: SkyCoord):
        """Signed elevation above the geometric limb in degrees, for one or paired directions."""
        if np.any(times.mask) or not (source.isscalar or source.shape == times.shape):
            raise ValueError("expected one direction or one per unmasked time")
        pos = self._position_at(times)
        center = SkyCoord(*np.moveaxis(-pos.value, -1, 0), representation_type="cartesian").spherical
        separation = SkyCoord(center.lon, center.lat).separation(source.icrs)
        return separation - np.arcsin(_EARTH_RADIUS / np.linalg.norm(pos, axis=-1)).to(u.deg)

    def earth_visible(self, times: Time, source: SkyCoord):
        """Test a direction against the spherical Earth at one or more measured times."""
        if not source.isscalar or np.any(times.mask):
            raise ValueError("expected a single sky position and unmasked times")
        return self.earth_elevation(times, source) > 0 * u.deg

    def at(self, time: Time | str) -> EPFrame:
        """Return one EPFrame for a Time or UTC string, with no extrapolation."""
        if not isinstance(time, (Time, str)):
            raise TypeError("use Time(seconds, format='ep') for EP mission seconds")
        time = scalar_time(time)
        rotation = self.rotation_at(time)
        position = self._position_at(time) if "orbit" in self._telemetry else None
        flags = {}
        sources = self.sources
        if "mkf" in self._telemetry:
            seconds, values = self._telemetry["mkf"]
            try:
                _, index = _bracket(time.ep, seconds, self.max_gap_s)
            except EPTimeError:
                # Optional flags must not suppress a valid geometric pointing.
                flags = {}
            else:
                flags = {k: int(v[index]) for k, v in values.items()
                         if k not in ("SAT_LON", "SAT_LAT") and np.isfinite(v[index])
                         and v[index] >= 0 and v[index].is_integer()}
                sample = Time(seconds[index], format="ep").utc
                sample.precision = 6
                mkf = dict(self.sources["mkf"], sample_utc=sample.isot, offset_s=float(seconds[index] - time.ep))
                if "SAT_LON" in values and "SAT_LAT" in values:
                    lon, lat = float(values["SAT_LON"][index]), float(values["SAT_LAT"][index])
                    if -180 <= lon <= 360 and -90 <= lat <= 90:
                        mkf.update(lon_deg=(lon + 180) % 360 - 180, lat_deg=lat)
                sources = dict(sources, mkf=mkf)
        time = time.replicate()
        time.precision = 9
        return EPFrame(time, rotation, position, flags, sources)


def saaline(path, *, at=None) -> u.Quantity | None:
    """Read an open EP SAA reference from a local east-longitude, latitude CSV.

    Each row is a pair in degrees without a header. Wrap longitudes to
    [-180, 180). Omit the overlay before launch for an optional UTC time or
    GPS seconds. A reference is for display only. Use EPFrame.saa for status.
    """
    if at is not None and scalar_time(at) < Time("2024-01-09T07:03:00", scale="utc"):
        return None
    line = np.loadtxt(Path(path).expanduser(), delimiter=",", ndmin=2)
    if line.shape[0] < 2 or line.shape[1] != 2 or not np.isfinite(line).all():
        raise ValueError("expected at least two finite longitude,latitude pairs")
    lon, lat = line.T
    if np.any((lon < -180) | (lon > 360) | (np.abs(lat) > 90)):
        raise ValueError("invalid SAA longitude or latitude in degrees")
    lon[:] = (lon + 180) % 360 - 180
    if np.allclose(line[0], line[-1]) or np.any(np.abs(np.diff(lon)) > 180):
        raise ValueError("expected an open EP reference without a longitude wrap")
    return line * u.deg


def mkf_ground_track(path, time, *, half_window=1000 * u.s):
    """Return MKF samples (offset s, longitude deg, latitude deg, SAA) near UTC time.

    Longitudes increase eastward. No interpolation or extrapolation. Invalid
    flags are NaN. Missing SAT_LON or SAT_LAT gives an empty (0, 4) array.
    """
    seconds, fields, _ = _samples(Path(path), "FILTER")
    dt = seconds - scalar_time(time).ep
    span = half_window.to_value(u.s)
    if not np.isfinite(span) or span <= 0:
        raise ValueError("half_window must be a finite positive duration")
    if not {"SAT_LON", "SAT_LAT"} <= fields.keys():
        return np.empty((0, 4))
    lon, lat = fields["SAT_LON"], fields["SAT_LAT"]
    keep = (abs(dt) <= span) & (lon >= -180) & (lon <= 360) & (abs(lat) <= 90)
    saa = fields["SAA"][keep] if "SAA" in fields else np.full(keep.sum(), np.nan)
    return np.column_stack((dt[keep], (lon[keep] + 180) % 360 - 180, lat[keep],
                            np.where(np.isin(saa, (0, 1)), saa, np.nan)))
