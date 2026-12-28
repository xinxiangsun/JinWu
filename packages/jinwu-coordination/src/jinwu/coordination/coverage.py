"""Observed fields, time selection and spatial unions across instruments."""

from dataclasses import dataclass
from functools import reduce

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from jinwu.localization import SkyFootprint, instrument_unions, probability_in_footprint
from jinwu.localization.regions import exposure_moc
from jinwu.time import Time, scalar_time

from .gti import read_gti


@dataclass(frozen=True)
class ExposureField:
    """One integrated exposure map and matching GTIs, with no instantaneous assumption."""

    footprint: SkyFootprint
    intervals: tuple[tuple[Time, Time], ...]

    def __post_init__(self):
        if self.footprint.metadata.get("predicted"):
            raise ValueError("a predicted footprint is not an observed exposure")
        if not self.footprint.is_coverage:
            raise ValueError("a localization or credible region is not an exposure")
        if any(not isinstance(t, Time) or not t.isscalar or t.mask for pair in self.intervals for t in pair):
            raise ValueError("GTI boundaries must be unmasked scalar times")
        if (
            not self.intervals
            or any(b <= a for a, b in self.intervals)
            or any(a[1] > b[0] for a, b in zip(self.intervals, self.intervals[1:]))
        ):
            raise ValueError("require sorted nonempty nonoverlapping GTIs")

    def active_at(self, time: Time) -> bool:
        """Use half-open good-time intervals, including start and excluding stop."""
        return any(a <= time < b for a, b in self.intervals)

    @classmethod
    def from_fits(cls, instrument, exposure, events, *, threshold=0 * u.s, order=11, ext=0, gti_ext=None):
        """Rasterize positive exposure >= threshold at HEALPix centers for a fixed pointing."""
        with fits.open(exposure) as hdus, fits.open(events) as evt:
            intervals = tuple(sorted(read_gti(evt, ext=gti_ext)))
            hdu = hdus[ext]
            header = hdu.header
            for h in (evt[0].header, *[x.header for x in evt if x.name == "EVENTS"]):
                if "SLEW" in str(h.get("OBS_MODE", "")).upper():
                    raise ValueError("slews require time resolved footprints")
                for key in ("OBS_ID", "DETNAM", "INSTRUME"):
                    if key in h and key in header and str(h[key]).strip() != str(header[key]).strip():
                        raise ValueError(f"inconsistent {key}")
            if "SLEW" in str(header.get("OBS_MODE", "")).upper():
                raise ValueError("slews require time resolved footprints")
            image = hdu.data * u.Unit(header["BUNIT"]).to(u.s)
            moc = exposure_moc(image, WCS(header).celestial, threshold=threshold, order=order)
        field = SkyFootprint(
            instrument,
            moc,
            kind="integrated_exposure",
            source=str(exposure),
            metadata=dict(events=str(events), threshold_s=float(threshold.to_value(u.s)), order=order),
        )
        return cls(field, intervals)


def coverage_history(skymap, fields, *, time):
    """Return a per-pointing table and union MOC in order of completion.

    Pass None for skymap to report areas only (deg²). Probability columns
    remain masked in that case. The UTC/GPS reference sets offsets in seconds.
    Integrated masks are never split proportionally at GTI boundaries.
    """
    from mocpy import MOC

    if skymap is not None and not np.isclose(skymap.total_probability, 1.0):
        raise ValueError("require a normalized probability map")
    t = scalar_time(time)
    union = MOC.new_empty(skymap.max_level if skymap is not None else 0)
    previous = 0.0
    rows = []
    for field in sorted(fields, key=lambda f: f.intervals[-1][1]):
        fp = field.footprint
        region = fp.as_moc()
        union = union.union(region)
        p = probability_in_footprint(skymap, union) if skymap is not None else np.nan
        rows.append(
            (
                fp.instrument,
                fp.source,
                fp.metadata.get("events"),
                field.intervals[0][0].utc.isot,
                field.intervals[-1][1].utc.isot,
                (field.intervals[0][0] - t).sec,
                (field.intervals[-1][1] - t).sec,
                sum((b - a).sec for a, b in field.intervals),
                field.active_at(t),
                region.sky_fraction * 4 * np.pi * (180 / np.pi) ** 2,
                probability_in_footprint(skymap, region) if skymap is not None else np.nan,
                p - previous,
                p,
                fp.metadata.get("threshold_s"),
                fp.metadata.get("order"),
                union.sky_fraction * 4 * np.pi * (180 / np.pi) ** 2,
            )
        )
        previous = p
    if not rows:
        raise ValueError("no fields supplied")
    table = Table(
        rows=rows,
        names="instrument exposure events start_utc stop_utc start_s stop_s gti_s in_gti area_deg2 probability new_probability cumulative threshold_s order cumulative_area_deg2".split(),
    )
    if skymap is None:
        for name in ("probability", "new_probability", "cumulative"):
            table[name] = np.ma.masked_all(len(table))
    table.meta.update(
        trigger=t.utc.isot,
        skymap=str(skymap.source) if skymap is not None else None,
        basis="completed integrated fields",
    )
    return table, union


def coverage_at(fields, *, time, snapshots=()):
    """Return MOCs by instrument and their union/intersection at one instant.

    Accept measured, time-stamped SkyFootprints such as WXTGeometry.footprint.
    A fixed exposure mask is assumed stationary within its GTIs. Optional
    snapshots are measured CoverageResult objects at this exact time. Geometry
    alone cannot establish live event-data coverage.
    """
    t = scalar_time(time)
    active = []
    for field in fields:
        if isinstance(field, SkyFootprint):
            if field.valid_at is None or not field.source or field.kind == "integrated_exposure":
                raise ValueError("use a sourced instantaneous footprint or an ExposureField with GTIs")
            if abs((field.valid_at - t).sec) <= 1e-6 and field.applies_at(t):
                active.append(field)
        elif field.active_at(t):
            active.append(field.footprint)
    groups = instrument_unions(active)
    for item in snapshots:
        if (
            item.footprint is None
            or not item.footprint.is_coverage
            or item.reference_time is None
            or abs((item.reference_time - t).sec) > 1.0e-5
            or item.status != "observed"
        ):
            raise ValueError("require measured geometry at this instant")
        key = f"{item.instrument}_geometry"
        moc = item.footprint.as_moc()
        groups[key] = groups[key].union(moc) if key in groups else moc
    if groups:
        masks = list(groups.values())
        groups["any_active"] = reduce(lambda a, b: a.union(b), masks)
        groups["all_active"] = reduce(lambda a, b: a.intersection(b), masks)
    return groups


def simultaneous_coverage(skymap, fields, *, time, snapshots=()):
    """Integrate a normalized probability map over the MOCs returned by coverage_at."""
    if not np.isclose(skymap.total_probability, 1.0):
        raise ValueError("require a normalized probability map")
    regions = coverage_at(fields, time=time, snapshots=snapshots)
    return {key: probability_in_footprint(skymap, moc) for key, moc in regions.items()}
