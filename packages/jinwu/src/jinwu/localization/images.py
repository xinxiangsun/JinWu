"""WCS cutouts for host and counterpart charts, with per-localization coverage checks."""

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from .catalogs import DR11, NoImageCoverage, _cone, _direct_get, dr11_cutout_request, dr11_rgb


_DEFAULT_SURVEYS = (
    "CDS/P/PanSTARRS/DR1/color-i-r-g",
    "CDS/P/SDSS9/color",
    "CDS/P/DSS2/red",
)
_SURVEY_LABELS = dict(zip(_DEFAULT_SURVEYS, ("Pan-STARRS DR1 i/r/g", "SDSS DR9 color", "DSS2 red"), strict=True))
_SURVEY_LABELS[DR11] = "DESI Legacy Surveys DR11 grz"
_SURVEY_LABELS["skyview-dss2"] = "SkyView DSS2 red"
_CUTOUT_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"


def _position(row):
    ra, dec = float(row["ra_deg"]), float(row["dec_deg"])
    if not np.isfinite([ra, dec]).all() or not 0 <= ra < 360 or not -90 <= dec <= 90:
        raise ValueError("Expected finite ICRS ra_deg in [0, 360) and dec_deg in [-90, 90]")
    return SkyCoord(ra, dec, unit="deg", frame="icrs")


def _cutout_image(hdus):
    """Read celestial FITS images with grayscale, CDS RGB(A) or DR11 grz axes."""
    if hdus[0].header.get("VERSION") == "DR11" and hdus[0].header.get("NAXIS") == 3:
        return dr11_rgb(hdus)
    for hdu in hdus:
        data = hdu.data
        if data is None:
            continue
        grayscale = data.ndim == 2
        rgb = data.ndim == 3 and data.shape[0] in (3, 4) and data.dtype == np.uint8 and "CTYPE3" not in hdu.header
        if not (grayscale or rgb):
            continue
        wcs = WCS(hdu.header)
        if not wcs.has_celestial:
            continue
        if grayscale:
            usable = np.isfinite(data)
        else:
            data = np.moveaxis(data, 0, -1)
            usable = data[..., 3] > 0 if data.shape[-1] == 4 else np.any(data != 0, axis=-1)
        if not usable.any():
            raise NoImageCoverage("No usable survey pixels cover this field")
        if hdu.header.get("INSTRUME") != "ROSAT":
            visible = data[..., :3] if data.ndim == 3 else data
            if np.all(np.ptp(visible[usable], axis=0) == 0):
                raise NoImageCoverage("Blank optical cutout")
        return data, wcs.celestial, usable
    raise ValueError("Finding chart requires a celestial WCS FITS image")


def _coverage(wcs, usable, circles, counterparts):
    """Check the centers, edges and interiors of *each* circle and all supplied positions."""
    samples = []
    centers = []
    angles, radii = np.meshgrid(np.arange(0, 360, 5), np.linspace(.05, 1, 20))
    for circle in circles:
        points = _position(circle).directional_offset_by(angles*u.deg, radii*circle["radius_arcsec"]*u.arcsec)
        # Astropy 5 returns nested lists for a grid of sky coordinates.
        y, x = np.asarray(wcs.world_to_array_index(points))
        inside = (y >= 0) & (x >= 0) & (y < usable.shape[0]) & (x < usable.shape[1])
        samples.append(float(np.count_nonzero(usable[y[inside], x[inside]]) / inside.size))
    for position in (*circles, *counterparts):
        y, x = wcs.world_to_array_index(_position(position))
        centers.append(bool(0 <= y < usable.shape[0] and 0 <= x < usable.shape[1] and usable[y, x]))
    if not any(centers) and not any(samples):
        raise NoImageCoverage("No image coverage at the requested positions")
    return dict(status="completed" if all(centers) and all(f == 1 for f in samples) else "partial_coverage",
                centers_covered=centers, circle_sample_fractions=samples)


@dataclass(frozen=True, eq=False)
class SkyImage:
    """One survey image in FITS orientation, with its celestial WCS and coverage."""

    data: np.ndarray
    wcs: WCS
    survey: str = ""
    status: str = "unverified"

    @classmethod
    def read(cls, path, *, localizations=(), counterparts=()):
        """Read the FITS image and check each supplied ICRS error circle and position."""
        with fits.open(path) as hdus:
            data, wcs, usable = _cutout_image(hdus)
            survey = hdus[0].header.get("SURVEY", "")
        status = "unverified"
        if localizations or counterparts:
            status = _coverage(wcs, usable, localizations, counterparts)["status"]
        return cls(data, wcs, survey, status)

    def crop(self, center: SkyCoord, width: u.Quantity):
        """Crop all channels to the same angular width and update the WCS."""
        from astropy.nddata import Cutout2D

        plane = self.data if self.data.ndim == 2 else self.data[..., 0]
        cut = Cutout2D(plane, center, width, wcs=self.wcs)
        return SkyImage(self.data[cut.slices_original], cut.wcs, self.survey)

    @cached_property
    def pixels(self):
        """Display-ready pixels, shared by the PNG and interactive views."""
        data = self.data
        if data.ndim == 3:
            return data
        low, high = np.percentile(data[np.isfinite(data)], (2, 99.5))
        if low >= high:
            low, high = np.nanmin(data), np.nanmax(data)
        if high > low:
            data = np.clip((data.astype(float) - low) / (high - low), 0, 1) * 255
        return np.nan_to_num(data).astype(np.uint8)


def _optical_surveys(center, extent_arcsec, *, dr11_first=True):
    choices = (DR11, *_DEFAULT_SURVEYS) if dr11_first else (*_DEFAULT_SURVEYS, DR11)
    if center.dec.deg + extent_arcsec / 3600 < -30:
        choices = tuple(s for s in choices if "PanSTARRS" not in s)
    return (*choices, "skyview-dss2")


def download_cutout(coord: SkyCoord, radius: u.Quantity, output, *, surveys=None,
                    localizations=None, counterparts=()):
    """Save the first fully covered FITS cutout or the best partial image.

    Supply a scalar sky position, angular radius and output FITS path.
    By default check the entire circle and try DR11, optical HiPS and
    SkyView DSS2. Supply a sequence of survey IDs to set the order, or
    ("RASS",) for the ROSAT broad-band counts map. The optional localizations
    use ra_deg, dec_deg, radius_arcsec inside the requested field. Additional
    counterpart positions use ra_deg and dec_deg. Returns the selected survey
    and all attempts, distinguishing missing pixels from service failures.
    """
    center, degrees = _cone(coord, radius)
    extent = degrees * 3600
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Cutout already exists: {path}")
    circles = localizations or [dict(ra_deg=center.ra.deg, dec_deg=center.dec.deg, radius_arcsec=extent)]
    if surveys is None:
        surveys = _optical_surveys(center, extent)
    if not surveys or isinstance(surveys, str):
        raise ValueError("Supply a non-empty sequence of survey IDs")
    attempts = []
    selected = None
    best = None
    anchor = min(range(len(circles)), key=lambda i: circles[i]["radius_arcsec"])
    for survey in surveys:
        if survey in ("RASS", "skyview-dss2"):
            url = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
            # SkyView RASS broad-band count map, nominal 45 arcsec pixels.
            pixels = max(40, int(np.ceil(2.5 * extent / 45))) if survey == "RASS" else 512
            size = pixels * 45 if survey == "RASS" else 2.5 * extent
            params = dict(Position=f"{center.ra.deg},{center.dec.deg}", Coordinates="J2000",
                          Survey="RASS" if survey == "RASS" else "DSS2 Red",
                          Projection="Tan", Pixels=pixels, Size=size / 3600, Return="FITS")
        elif survey == DR11:
            url, params = dr11_cutout_request(center, 1.25 * extent * u.arcsec)
        else:
            url = _CUTOUT_URL
            params = dict(hips=survey, ra=center.ra.deg, dec=center.dec.deg, fov=2.5*extent/3600,
                          width=900, height=900, projection="TAN", coordsys="icrs", format="fits")
        entry = {"survey": survey, "endpoint": url, "parameters": params,
                 "query_utc": datetime.now(timezone.utc).isoformat()}
        attempts.append(entry)
        try:
            response = _direct_get(url, params=params)
            entry["endpoint"] = response.url
            with fits.open(BytesIO(response.content)) as hdus:
                data, wcs, usable = dr11_rgb(hdus) if survey == DR11 else _cutout_image(hdus)
                if survey == "RASS" and hdus[0].header.get("SURVEY") != "RASS bbC":
                    raise ValueError("Expected a ROSAT RASS broad-band counts map")
                if survey.endswith(("/color", "/color-i-r-g")) and data.ndim != 3:
                    raise ValueError("Color survey returned a grayscale image")
                coverage = _coverage(wcs, usable, circles, counterparts)
            entry.update(coverage)
            centers, fractions = coverage["centers_covered"], coverage["circle_sample_fractions"]
            score = (centers[anchor], sum(centers), min(fractions), fractions[anchor])
            if best is None or score > best:
                selected = (response.content, entry)
                best = score
            if entry["status"] == "completed":
                break
        except NoImageCoverage as exc:
            entry.update(status="no_coverage", error=str(exc))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            entry.update(status="failed", error=str(exc))
    if selected is None:
        status = "no_coverage" if all(a["status"] == "no_coverage" for a in attempts) else "failed"
        return {"status": status, "attempts": attempts}
    content, choice = selected
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp_path = Path(temporary) / path.name
        temp_path.write_bytes(content)
        temp_path.replace(path)
    return {**choice, "attempts": attempts}
