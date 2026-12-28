"""Direct-access survey light curves. Preserve native photometry and passbands."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time

from jinwu.utils.provenance import write_json
from .catalogs import _cone, _direct_get, _read_votable

_ATLAS = "https://fallingstar-data.com/forcedphot/"
_HILIGT = "https://xmmuls.esac.esa.int/ULSnewservice_passthru"
_ZTF = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
FLUX_UNIT = u.erg / (u.cm**2 * u.s)


def atlas_template_changes(table: Table) -> list[dict]:
    """Flag documented ATLAS reference changes spanned by usable c/o exposures.

    Pass the output of read_atlas, optionally with a narrower usable mask.
    The two early transitions in the ATLAS FAQ are approximate. The service
    notice of 2026-12-18 gives a UTC timestamp for the later c/o replacement.
    This is not an exhaustive template history. Check WPDATE and WPDIR in
    the individual image headers before interpreting a flux step.
    """
    times = table["MJD"][table["usable"] & np.isin(table["F"], ("c", "o"))]
    if len(times) < 2:
        return []
    first, last = np.min(times), np.max(times)
    changes = []
    for mjd in (58417., 58882.):
        if first < mjd <= last:
            changes.append(dict(mjd=mjd, approximate=True, source=_ATLAS + "faq/"))
    utc = "2026-12-17T19:45:00"
    mjd = float(Time(utc, scale="utc").mjd)
    if first < mjd <= last:
        changes.append(dict(mjd=mjd, utc=utc, approximate=False, source=_ATLAS + "resultdesc/"))
    return changes


def read_atlas(path, *, coord: SkyCoord | None = None) -> Table:
    """Read an ATLAS forced difference-image result, retaining signed fluxes.

    The input is the server text file, including its MJD header. MJD is the
    exposure start in UTC. When supplied, coord checks the forced position
    to 1 arcsec. The returned table keeps the original flags and individual
    exposures. Use the boolean usable column before plotting.
    https://fallingstar-data.com/forcedphot/resultdesc/
    """
    lines = Path(path).read_text(encoding="utf-8-sig").strip().splitlines()
    if not lines or not lines[0].lstrip("# ").startswith("MJD"):
        raise ValueError("Expected an ATLAS ###MJD header")
    lines[0] = lines[0].lstrip("# ")
    table = Table.read(lines, format="ascii.basic", guess=False, fast_reader=False)
    required = {"MJD", "uJy", "duJy", "F", "err", "Obs"}
    if not required <= set(table.colnames):
        raise ValueError(f"Missing ATLAS fields: {sorted(required - set(table.colnames))}")
    for key, unit in (("MJD", u.d), ("uJy", u.uJy), ("duJy", u.uJy)):
        table[key] = table[key].astype(float)
        table[key].unit = unit
    if coord is not None and len(table):
        if not {"RA", "Dec"} <= set(table.colnames):
            raise ValueError("ATLAS coordinates are required to check the forced position")
        offset = coord.icrs.separation(SkyCoord(table["RA"], table["Dec"], unit=u.deg))
        if not np.all(np.isfinite(offset) & (offset <= 1*u.arcsec)):
            raise ValueError("ATLAS forced position differs from the selected candidate by more than 1 arcsec")
    table["camera"] = [str(obs)[:3] for obs in table["Obs"]]
    table["usable"] = np.ma.filled(
        np.isfinite(table["MJD"]) & np.isfinite(table["uJy"]) & np.isfinite(table["duJy"]) &
        (table["duJy"] > 0) & (table["err"] == 0), False)
    table.meta.update(measurement="difference flux", time="exposure start MJD UTC", quality="err=0, finite, duJy>0")
    table.meta["reference_changes"] = atlas_template_changes(table)
    table.sort("MJD")
    return table


def query_atlas(coord: SkyCoord, *, mjd_min: float, mjd_max: float, token: str, output,
                wait_seconds: float = 60) -> Table:
    """Submit or resume one ATLAS difference-image job for a UTC MJD interval.

    Use a separate output directory for each position and interval. A timeout
    leaves the task URL on disk. Repeat with the same arguments to retrieve it.
    Token is the API token, never included in the saved request. Returns the
    individual exposures from :func:`read_atlas`. No server job is deleted.
    https://fallingstar-data.com/forcedphot/apiguide/
    """
    import requests

    center, _ = _cone(coord, 1*u.arcsec)
    if not np.isfinite([mjd_min, mjd_max, wait_seconds]).all() or mjd_min >= mjd_max or wait_seconds < 0:
        raise ValueError("Expected increasing UTC MJD bounds and a nonnegative ATLAS wait")
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    state, raw = folder / "job.json", folder / "atlas.txt"
    params = dict(ra=float(center.ra.deg), dec=float(center.dec.deg), mjd_min=float(mjd_min),
                  mjd_max=float(mjd_max), use_reduced=False)
    job = json.loads(state.read_text()) if state.is_file() else {}
    if (job and job.get("request") != params) or (raw.exists() and not job):
        raise ValueError("ATLAS output belongs to another request")
    if raw.is_file():
        return read_atlas(raw, coord=center)
    if not token or not all(32 < ord(char) < 127 for char in token):
        raise ValueError("ATLAS requires an API token or a saved difference file")

    def trusted(url):
        endpoint = urljoin(_ATLAS, url)
        parts = urlsplit(endpoint)
        if parts.scheme != "https" or parts.netloc != "fallingstar-data.com" or not parts.path.startswith("/forcedphot/"):
            raise ValueError("Unexpected ATLAS service URL")
        return endpoint

    with requests.Session() as client:
        client.trust_env = False
        client.headers.update(Authorization="Token " + token, Accept="application/json")
        if not job:
            response = client.post(_ATLAS + "queue/", data=params, timeout=25, allow_redirects=False)
            if response.status_code != 201:
                raise RuntimeError(f"ATLAS submission HTTP {response.status_code}, Retry-After {response.headers.get('Retry-After')}")
            job = dict(request=params, url=trusted(response.json()["url"]), submitted_utc=Time.now().utc.isot)
            write_json(state, job)
        deadline = time.monotonic() + wait_seconds
        while True:
            response = client.get(trusted(job["url"]), timeout=25, allow_redirects=False)
            delay = 10
            if response.status_code == 429 or response.status_code >= 500:
                retry = response.headers.get("Retry-After", "")
                delay = max(1, int(retry)) if retry.isdigit() else 10
            elif response.status_code == 200:
                status = response.json()
                if status.get("error_msg") or status.get("use_reduced"):
                    raise RuntimeError("ATLAS job failed or returned reduced images, check job.json")
                if status.get("finishtimestamp"):
                    url = status.get("result_url")
                    if not url:
                        raise RuntimeError("ATLAS finished without a result URL")
                    result = client.get(trusted(url), timeout=30, allow_redirects=False)
                    if result.status_code != 200:
                        raise RuntimeError(f"ATLAS download HTTP {result.status_code}")
                    temporary = raw.with_suffix(".tmp")
                    temporary.write_bytes(result.content)
                    table = read_atlas(temporary, coord=center)
                    temporary.replace(raw)
                    return table
            else:
                raise RuntimeError(f"ATLAS task lookup HTTP {response.status_code}")
            if time.monotonic() + delay > deadline:
                raise TimeoutError(f"ATLAS job pending, resume using {state}")
            time.sleep(delay)


def query_ztf(coord: SkyCoord, radius: u.Quantity = 2*u.arcsec) -> Table:
    """Return IRSA ZTF object photometry around a scalar ICRS position.

    The angular radius selects light curves, not individual exposures.
    Retain oid, filtercode, exposure-start MJD, magnitude, error and catflags.
    https://irsa.ipac.caltech.edu/docs/program_interface/ztf_lightcurve_api.html
    """
    center, degrees = _cone(coord, radius)
    params = dict(POS=f"CIRCLE {center.ra.deg} {center.dec.deg} {degrees}", FORMAT="VOTABLE")
    response = _direct_get(_ZTF, params=params, timeout=60)
    table = _read_votable(response.content)
    if not {"oid", "filtercode", "mjd", "mag", "magerr", "catflags"} <= set(table.colnames):
        raise ValueError("Invalid ZTF photometry response")
    table.meta.update(endpoint=response.url, query_utc=Time.now().utc.isot, time="exposure start MJD UTC",
                      query_center_deg=[float(center.ra.deg), float(center.dec.deg)], radius_deg=degrees)
    return table


def query_hiligt(coord: SkyCoord, mission: str, *, photon_index=2., nh_cm2=3e20, sigma=2) -> list[dict]:
    """Return native ESA HILIGT JSON for a position and one survey, e.g. RosatSurvey.

    Requests catalog values if available, otherwise the server's power-law
    conversion with the given index, absorbing column (cm^-2) and limit
    significance (sigma). Check the *returned* band, model and limit level.
    See König et al. (2022), https://doi.org/10.1016/j.ascom.2021.100529.
    """
    center, _ = _cone(coord, 1*u.arcsec)
    if not mission.isalnum() or not mission.isascii():
        raise ValueError("Expected one HILIGT mission code")
    if (photon_index not in (.5, 1, 1.5, 1.7, 2, 2.5, 3, 3.5) or nh_cm2 not in (1e20, 3e20, 1e21)
            or sigma not in (1, 2, 3)):
        raise ValueError("Select a power law, NH and upper-limit level supported by HILIGT")
    params = dict(mission=mission, ra=center.ra.deg, dec=center.dec.deg, label=mission, bands="all",
                  FORMAT="JSON", ulsig=sigma, model="plaw", specparam=f"{photon_index:g}",
                  nh=f"{nh_cm2:.1E}".replace("+", ""), usecat="yes")
    response = _direct_get(_HILIGT, params=params, timeout=55)
    return check_hiligt(response.json(), center, mission=mission)


def check_hiligt(data, coord: SkyCoord, *, mission=None) -> list[dict]:
    """Check the survey status, ICRS position and any saved query label."""
    if not isinstance(data, list) or not data:
        raise ValueError("HILIGT returned no survey status")
    for row in data:
        if mission is not None and row.get("_label") and row["_label"] != mission:
            raise ValueError(f"HILIGT label {row['_label']} does not match {mission}")
        if row["_status"] == "NoDataFound":
            # An empty response can omit both coordinates.
            if mission is not None and "_ra" not in row and "_dec" not in row:
                continue
        elif row["_status"] != "Ok":
            raise ValueError(f"Unexpected HILIGT status for {mission}: {row['_status']}")
        position = SkyCoord(float(row["_ra"]), float(row["_dec"]), unit=u.deg)
        if not coord.separation(position) < 1*u.arcsec:
            raise ValueError("HILIGT result is for another position")
    return data
