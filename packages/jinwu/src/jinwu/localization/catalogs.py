"""Catalog queries and cutouts shared by the host finder and EP finding charts."""

from datetime import datetime, timezone
from io import BytesIO
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.votable import parse
from astropy.table import Table
from astropy.wcs import WCS


DR11 = "ls-dr11"
GAIA = "I/355/gaiadr3"
DISTANCES = "I/352/gedr3dis"
ROSAT = "J/A+A/588/A103/cat2rxs"
ERASS = "J/A+A/682/A34/erass1-m"
STONKS = "J/A+A/687/A250/catalog"
PS1 = "II/349/ps1"
GLADE = "VII/291/gladep"
# ICRS longitude, latitude (degrees), and identifier in each native table.
CATALOG_FIELDS = {
    DR11: ("RA", "DEC", "LS_ID_DR11"),
    "NED": ("RA", "DEC", "Object Name"),
    GLADE: ("RAJ2000", "DEJ2000", "GLADE+"),
    PS1: ("RAJ2000", "DEJ2000", "objID"),
    GAIA: ("RA_ICRS", "DE_ICRS", "Source"),
    "SIMBAD": ("ra", "dec", "main_id"),
    ROSAT: ("RAJ2000", "DEJ2000", "2RXS"),
    ERASS: ("RA_ICRS", "DE_ICRS", "IAUName"),
    STONKS: ("RAJ2000", "DEJ2000", "MS-ID"),
}

DR11_PIXEL_SCALE = 0.262  # arcsec per pixel
_TAP = "https://datalab.noirlab.edu/tap/sync"
_VIEWER = "https://www.legacysurvey.org/viewer"
_TRACTOR = (
    "ls_id_dr11", "release", "brickid", "brickname", "objid", "brick_primary",
    "ra", "dec", "type", "shape_r", "sersic", "ref_cat", "ref_id", "maskbits", "fitbits",
    *(f"{name}_{band}" for band in "griz"
      for name in ("flux", "flux_ivar", "nobs", "fracflux", "mw_transmission")),
)
_REDSHIFT = ("z_spec", "survey", "z_phot_mean", "z_phot_std", "z_phot_mean_i", "z_phot_std_i")


def _direct_get(url, *, params, timeout=30):
    """Make a direct request, ignoring inherited proxies and user credentials."""
    import requests

    with requests.Session() as client:
        client.trust_env = False
        response = client.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response


def _read_votable(content):
    """VizieR and TAP can return HTTP 200 for an error or a truncated table."""
    document = parse(BytesIO(content))
    for element in (document, *document.resources, *document.iter_tables()):
        for info in element.infos:
            if (info.name or "").lower() == "error" or (
                (info.name or "").upper() == "QUERY_STATUS" and (info.value or "").upper() in {"ERROR", "OVERFLOW"}
            ):
                raise RuntimeError((info.content or info.value).strip() or "unusable VOTable")
    first = next(document.iter_tables(), None)
    return first.to_table(use_names_over_ids=True) if first is not None else Table()


def _cone(coord, radius):
    if not isinstance(coord, SkyCoord) or not isinstance(radius, u.Quantity):
        raise TypeError("Expected a SkyCoord and an angular Quantity")
    center = coord.icrs
    degrees = radius.to_value(u.deg)
    if not center.isscalar or not np.isfinite([center.ra.deg, center.dec.deg]).all():
        raise ValueError("Expected a finite scalar sky position")
    if not radius.isscalar or not 0 < degrees < 180:
        raise ValueError("Expected a scalar angular radius between 0 and 180 degrees")
    return center, float(degrees)


def query_catalog(coord: SkyCoord, radius: u.Quantity, catalog: str, *, vizier_server=None) -> Table:
    """Query DR11, SIMBAD, NED or a VizieR catalog, retaining service provenance."""
    if catalog == DR11:
        return query_desi_dr11(coord, radius)
    if catalog == "SIMBAD":
        return query_simbad(coord, radius)
    if catalog == "NED":
        from astroquery.ipac.ned import NedClass

        client = NedClass()
        client._session.trust_env = False
        with TemporaryDirectory(prefix="jinwu-ned-") as cache:
            client.cache_location = cache
            table = client.query_region(coord, radius=radius)
        endpoint = client.OBJ_SEARCH_URL
    else:
        from astroquery.vizier import Vizier

        servers = (vizier_server,) if vizier_server else (
            Vizier.VIZIER_SERVER, "vizier.cfa.harvard.edu", "vizier.idia.ac.za")
        failures = []
        for server in dict.fromkeys(servers):
            try:
                client = Vizier(columns=["**"], row_limit=-1, timeout=20, vizier_server=server)
                client._session.trust_env = False
                response = client.query_region_async(coord, radius=radius, catalog=catalog, cache=False)
                response.raise_for_status()
                table = _read_votable(response.content)
                endpoint = response.url
                break
            except (OSError, ValueError, RuntimeError, IndexError) as exc:
                failures.append(f"{server}: {exc}")
        else:
            raise RuntimeError(f"VizieR {catalog} query failed ({'; '.join(failures)})")
    icrs = coord.icrs
    table.meta.update(catalog=catalog, endpoint=endpoint, query_utc=datetime.now(timezone.utc).isoformat(),
                      query_center_deg=[float(icrs.ra.deg), float(icrs.dec.deg)],
                      query_radius_arcsec=float(radius.to_value(u.arcsec)))
    return table


def catalog_positions(catalog: str, table: Table) -> SkyCoord:
    """Read and validate the native ICRS degree columns for a supported sky catalog."""
    ra, dec, _ = CATALOG_FIELDS[catalog]
    if not {ra, dec}.issubset(table.colnames):
        raise ValueError(f"Catalog {catalog} lacks {ra} or {dec}")
    # All configured coordinate columns are in degrees. NED labels them
    # "degrees", which Astropy cannot parse as a VOUnit.
    ras, decs = np.asarray(table[ra], dtype=float), np.asarray(table[dec], dtype=float)
    if (np.ma.is_masked(table[ra]) or np.ma.is_masked(table[dec])
            or not np.all((ras >= 0) & (ras < 360) & (np.abs(decs) <= 90))):
        raise ValueError(f"Invalid ICRS coordinates in {catalog}")
    return SkyCoord(ras, decs, unit=u.deg)


def gaia_source_id(row) -> str:
    """Return an exact Gaia source identifier, rejecting rounded floating-point IDs."""
    value = row["Source"]
    if isinstance(value, (float, np.floating)) or not str(value).isdigit():
        raise ValueError("Gaia Source must be an exact integer or decimal string")
    return str(value)


def classify_ps1_source(row) -> tuple[str, int, list[str]]:
    """Classify PS1 position matches using documented ObjectThin flags.

    The score is an existing display heuristic, not a host probability.
    Flags: Flewelling et al. (2020), doi:10.3847/1538-4365/abb82d, Tables D1/D2.
    """
    columns = row.colnames
    qual = int(row["Qual"]) if "Qual" in columns and not np.ma.is_masked(row["Qual"]) else 0
    info = int(row["f_objID"]) if "f_objID" in columns and not np.ma.is_masked(row["f_objID"]) else 0
    extended = [label for set_flag, label in (
        (qual & 0x1, "QF_OBJ_EXT"), (info & 0x800000, "EXT"),
    ) if set_flag]
    if extended:
        return "Galaxy", 100 if len(extended) == 2 else 90, extended
    quasar = [label for bit, label in (
        (0x4, "ICRF_QSO"), (0x8, "HERN_QSO_P60"), (0x10, "HERN_QSO_P05"),
    ) if info & bit]
    if quasar:
        return "Galaxy", 80, quasar
    if info & 0x800:
        return "Star", 50, ["LARGE_PM"]
    return "Unknown", 0, ["No PS1 extended or QSO flag"]


def classify_gaia_source(src, gaia_table=None) -> tuple[str, int, list[str]]:
    """Classify one Gaia row for display using its PGal and galaxy flags."""
    columns = src.colnames if gaia_table is None else gaia_table.colnames
    features = []

    if 'PGal' in columns:
        pgal = src['PGal']
        if not np.ma.is_masked(pgal) and np.isfinite(pgal):
            features.append(f"✓ PGal参数: {pgal:.3f} (Gaia星系概率)")
            if pgal > 0.5:
                return 'Galaxy', int(pgal * 100), features

    gal_column = next((name for name in ('Gal?', 'Gal') if name in columns), None)
    if gal_column is not None:
        try:
            value = src[gal_column]
            gal = int(value) if not np.ma.is_masked(value) and np.isfinite(value) else 0
            if gal > 0:
                features.append(f"✓ Gal标志: {gal} (Gaia星系标志位)")
                return 'Galaxy', 80, features
        except (KeyError, TypeError, ValueError):
            pass

    return "Star", 30, features


def query_simbad(coord: SkyCoord, radius: u.Quantity) -> Table:
    """Query SIMBAD objects, identifications, magnitudes and published distances.

    Pass a scalar sky position and angular radius. The result is the native
    TAP table (ICRS degrees, J2000, proper motions in mas/yr, parallax in mas).
    Multiple distance references can give several rows per object. Keep their
    individual units, methods and bibcodes. See Wenger et al. (2000),
    https://doi.org/10.1051/aas:2000332.
    """
    import requests

    center, degrees = _cone(coord, radius)
    ra, dec = float(center.ra.deg), float(center.dec.deg)
    sql = (
        "SELECT b.main_id,b.ra,b.dec,b.otype,b.sp_type,b.rvz_redshift,"
        "b.plx_value,b.plx_err,b.pmra,b.pmdec,i.ids,"
        'f."B",f."V",f."G",f."R",f."J",f."H",f."K",d.* '
        "FROM basic AS b LEFT JOIN ids AS i ON i.oidref=b.oid "
        "LEFT JOIN allfluxes AS f ON f.oidref=b.oid "
        "LEFT JOIN mesDistance AS d ON d.oidref=b.oid "
        f"WHERE CONTAINS(POINT('ICRS',b.ra,b.dec),CIRCLE('ICRS',{ra},{dec},{degrees}))=1"
    )
    params = dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable", QUERY=sql)
    failures = []
    with requests.Session() as client:
        client.trust_env = False
        for server in ("simbad.cds.unistra.fr", "simbad.idia.ac.za", "simbad.cfa.harvard.edu"):
            url = f"https://{server}/simbad/sim-tap/sync"
            try:
                response = client.get(url, params=params, timeout=(6, 20))
                response.raise_for_status()
                table = _read_votable(response.content)
                if not {"main_id", "ra", "dec", "otype"} <= set(table.colnames):
                    raise ValueError("Missing SIMBAD positions or identifiers")
            except (OSError, ValueError, RuntimeError, IndexError) as exc:
                failures.append(f"{server}: {exc}")
                continue
            table.meta.update(catalog="SIMBAD", endpoint=url, query=sql,
                              query_utc=datetime.now(timezone.utc).isoformat(),
                              query_center_deg=[ra, dec], query_radius_arcsec=degrees * 3600)
            return table
    raise RuntimeError("SIMBAD query failed: " + "; ".join(failures))


def _viewer_catalog(center, degrees):
    """Request the enclosing spherical rectangle, including fields crossing RA=0."""
    ra, dec = center.ra.deg, center.dec.deg
    if abs(dec) + degrees >= 90:
        raise ValueError("Legacy Viewer cannot query a box spanning a celestial pole")
    width = np.rad2deg(np.arcsin(np.sin(np.deg2rad(degrees)) / np.cos(np.deg2rad(dec))))
    params = dict(ralo=(ra - width) % 360, rahi=(ra + width) % 360,
                  declo=dec - degrees, dechi=dec + degrees)
    response = _direct_get(f"{_VIEWER}/{DR11}/cat.fits", params=params)
    if response.content.strip() == b"No catalog sources in layer and RA,Dec box":
        table = Table(names=("LS_ID_DR11", "RA", "DEC", "TYPE"), dtype=("i8", float, float, "U3"))
    else:
        with fits.open(BytesIO(response.content)) as hdus:
            if len(hdus) < 2 or not isinstance(hdus[1], fits.BinTableHDU):
                raise ValueError("Expected a DR11 Tractor FITS binary table")
            data = hdus[1].data
            table = Table({key: data[key] for key in data.names if key.lower() in _TRACTOR})
    return table, response.url


def query_desi_dr11(coord: SkyCoord, radius: u.Quantity) -> Table:
    """Query the DESI Legacy Imaging Surveys DR11 without contacting CDS.

    Parameters
    ----------
    coord : SkyCoord
        Scalar cone center, transformed to ICRS.
    radius : Quantity
        Angular search radius, e.g. ``30 * u.arcsec``.

    Returns
    -------
    astropy.table.Table
        Primary Tractor sources with selected photometry and catalog redshifts,
        ordered by angular distance. See :func:`match_desi_dr11` for derived fields.
        If NOIRLab TAP fails, the Legacy Viewer supplies Tractor data only.
        The endpoint, time, fallback reason and redshift availability are in metadata.
    """
    center, degrees = _cone(coord, radius)
    ra, dec = float(center.ra.deg), float(center.dec.deg)
    fields = [f"t.{name}" for name in _TRACTOR] + [f"p.{name}" for name in _REDSHIFT]
    sql = (f"SELECT {','.join(fields)} FROM ls_dr11.tractor AS t "
           "LEFT JOIN ls_dr11.photo_z AS p ON t.ls_id_dr11=p.ls_id_dr11 "
           f"WHERE t.brick_primary=1 AND 't'=Q3C_RADIAL_QUERY(t.ra,t.dec,{ra},{dec},{degrees})")
    params = dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable", QUERY=sql)
    try:
        response = _direct_get(_TAP, params=params)
        table = match_desi_dr11(_read_votable(response.content), center, radius)
        table.meta.update(endpoint=response.url, service="NOIRLab TAP")
    except (OSError, ValueError, RuntimeError) as exc:
        try:
            raw, url = _viewer_catalog(center, degrees)
            table = match_desi_dr11(raw, center, radius)
        except (OSError, ValueError, IndexError) as viewer_error:
            raise RuntimeError(f"DR11 TAP failed ({exc}); Legacy Viewer failed ({viewer_error})") from viewer_error
        table.meta.update(endpoint=url, service="Legacy Viewer", fallback_reason=str(exc))
    table.meta.update(catalog=DR11, query_utc=datetime.now(timezone.utc).isoformat(),
                      query_center_deg=[ra, dec], query_radius_arcsec=degrees * 3600)
    return table


def match_desi_dr11(table: Table, coord: SkyCoord, radius: u.Quantity) -> Table:
    """Select and annotate primary DR11 sources in an angular cone.

    Parameters
    ----------
    table : astropy.table.Table
        DR11 Tractor or primary sweep rows with LS_ID_DR11, RA, DEC and TYPE.
        Unitless input uses the catalog convention (degrees, arcsec for SHAPE_R,
        nanomaggies for flux). Optional photo-z columns must already be joined
        by LS_ID_DR11.
    coord : SkyCoord
        Scalar cone center.
    radius : Quantity
        Angular search radius.

    Returns
    -------
    astropy.table.Table
        Catalog fields, separation in arcsec, observed AB magnitudes and
        linearized errors for positive fluxes with valid inverse variance.
        Classification is candidate evidence only. The redshift field identifies
        a catalog reference or a photometric PDF mean for extended sources.

    References
    ----------
    https://www.legacysurvey.org/dr11/catalogs/ and https://www.legacysurvey.org/dr11/bitmasks/
    """
    center, degrees = _cone(coord, radius)
    names = {name.lower(): name for name in table.colnames}
    columns = [names[key] for key in (*_TRACTOR, *_REDSHIFT) if key in names]
    missing = {"ls_id_dr11", "ra", "dec", "type"} - names.keys()
    if missing:
        raise ValueError(f"Missing DR11 fields: {sorted(missing)}")
    result = Table({key.upper(): table[key] for key in columns}, meta=table.meta, copy=False)
    if "BRICK_PRIMARY" in result.colnames:
        result = result[np.ma.filled(result["BRICK_PRIMARY"] == 1, False)]
    if "RELEASE" in result.colnames and not np.isin(result["RELEASE"], [11010, 11011]).all():
        raise ValueError("Unexpected Legacy Surveys release for DR11")
    if any(np.ma.is_masked(result[key]) for key in ("LS_ID_DR11", "RA", "DEC", "TYPE")):
        raise ValueError("Masked DR11 identifier, position or morphology")
    if result["LS_ID_DR11"].dtype.kind not in "iu":
        raise ValueError("LS_ID_DR11 requires an integer column to preserve all digits")

    def set_unit(key, unit):
        if key not in result.colnames:
            return
        column = result[key]
        if column.unit is not None and column.unit != unit:
            # Tractor FITS uses the plural "nanomaggies", unknown to Astropy.
            source = u.Unit(str(column.unit).replace("nanomaggies", "nanomaggy"))
            result[key] = column * source.to(unit)
        result[key].unit = unit

    set_unit("RA", u.deg)
    set_unit("DEC", u.deg)
    if not np.all((result["RA"] >= 0) & (result["RA"] < 360)):
        raise ValueError("DR11 right ascension must be in [0, 360) degrees")
    positions = SkyCoord(result["RA"], result["DEC"], unit=u.deg)
    distances = center.separation(positions)
    if not np.isfinite(distances).all():
        raise ValueError("Invalid DR11 position")
    result["separation_arcsec"] = distances.to(u.arcsec)
    result = result[distances.deg <= degrees]
    result.sort("separation_arcsec")
    result.convert_bytestring_to_unicode()
    if len(np.unique(result["LS_ID_DR11"])) != len(result):
        raise ValueError("Duplicate primary LS_ID_DR11 in DR11 catalog")
    result.meta["photo_z_available"] = any(key in result.colnames for key in ("Z_PHOT_MEAN", "Z_PHOT_MEAN_I"))
    set_unit("SHAPE_R", u.arcsec)

    def numeric(key):
        if key not in result.colnames:
            return np.full(len(result), np.nan)
        return np.asarray(np.ma.filled(result[key].astype(float, copy=False), np.nan))

    for band in "griz":
        flux_key, ivar_key = f"FLUX_{band.upper()}", f"FLUX_IVAR_{band.upper()}"
        set_unit(flux_key, u.nmgy)
        set_unit(ivar_key, u.nmgy**-2)
        flux, ivar = numeric(flux_key), numeric(ivar_key)
        valid = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
        snr = flux * np.sqrt(np.where(valid, ivar, np.nan))
        result[f"snr_{band}"] = snr
        result[f"{band}mag"] = (22.5 - 2.5 * np.log10(np.where(snr > 0, flux, np.nan))) * u.mag
        result[f"e_{band}mag"] = (2.5 / np.log(10) / np.where(snr > 0, snr, np.nan)) * u.mag

    morphology = np.char.strip(np.asarray(result["TYPE"], dtype=str))
    extended = np.isin(morphology, ["REX", "EXP", "DEV", "SER"])
    if not (extended | np.isin(morphology, ["PSF", "DUP"])).all():
        raise ValueError("Invalid DR11 TYPE, expected a Tractor morphology")
    bits = np.ma.filled(result["FITBITS"], 0) if "FITBITS" in result.colnames else np.zeros(len(result), int)
    stellar = (morphology == "PSF") & ((bits & ((1 << 12) | (1 << 8))) != 0)
    result["classification"] = np.select(
        [extended, stellar, morphology == "DUP"], ["Galaxy", "Star", "Duplicate"], default="PointSource")
    flags = ((0, "FORCED_POINTSOURCE"), (8, "TYCHO2"), (12, "GAIA_POINTSOURCE"), (13, "ITERATIVE"))
    quality_keys = [key for key in ("FITBITS", "MASKBITS") if key in result.colnames]
    result["evidence"] = np.asarray([
        "|".join([f"TYPE={kind}", *(f"{key}={result[key][i]}" for key in quality_keys),
                  *(label for bit, label in flags if fit & (1 << bit))])
        for i, (kind, fit) in enumerate(zip(morphology, bits, strict=True))
    ], dtype=str)

    # Z_SPEC is a reference redshift (see SURVEY). Do not assign a galaxy
    # photo-z to a PSF or DUP just because the photo-z table contains a row.
    z = numeric("Z_SPEC")
    reference = np.isfinite(z) & (z != -99)
    result["redshift"] = np.where(reference, z, np.nan)
    result["redshift_field"] = np.where(reference, "Z_SPEC", "").astype("U13")
    result["redshift_std"] = np.full(len(result), np.nan)
    for suffix in ("_I", ""):
        key = f"Z_PHOT_MEAN{suffix}"
        mean, std = numeric(key), numeric(f"Z_PHOT_STD{suffix}")
        use = extended & ~np.isfinite(result["redshift"]) & np.isfinite(mean) & (mean >= 0)
        result["redshift"][use] = mean[use]
        result["redshift_field"][use] = key
        valid_std = use & np.isfinite(std) & (std >= 0)
        result["redshift_std"][valid_std] = std[valid_std]
    return result


def dr11_cutout_request(coord: SkyCoord, radius: u.Quantity):
    """Return Legacy Viewer URL and parameters for a square grz FITS cutout.

    The half-width is at least the supplied angular radius about the ICRS
    center. Use native sampling for small fields and up to 512 pixels per side.
    """
    center, degrees = _cone(coord, radius)
    width = 2 * degrees * 3600
    size = min(512, max(2, int(np.ceil(width / DR11_PIXEL_SCALE))))
    return f"{_VIEWER}/fits-cutout", dict(
        ra=float(center.ra.deg), dec=float(center.dec.deg), layer=DR11, bands="grz",
        size=size, pixscale=max(DR11_PIXEL_SCALE, width / size), invvar=1)


class NoImageCoverage(ValueError):
    """A survey returned a valid file without usable pixels at this position."""


def dr11_rgb(hdus):
    """Return display RGB, celestial WCS and usable-pixel mask from DR11 FITS HDUs.

    Use inverse variance where available. The Viewer omits it for some
    resampled cutouts and pads uncovered areas with zeros.
    """
    from astropy.visualization import make_lupton_rgb

    header, data = hdus[0].header, hdus[0].data
    bands = header.get("BANDS", "")
    if (header.get("VERSION") != "DR11" or not set("grz").issubset(bands)
            or data is None or data.ndim != 3 or len(data) != len(bands)):
        raise ValueError("Expected a Legacy Surveys DR11 grz FITS cube")
    indices = [bands.index(band) for band in "grz"]
    planes = data[indices]
    valid = np.isfinite(planes)
    if len(hdus) > 1 and hdus[1].header.get("IMAGETYP") == "INVVAR":
        valid &= hdus[1].data[indices] > 0
    else:
        valid &= planes != 0
    usable = valid.any(axis=0)
    wcs = WCS(header, naxis=2).celestial
    if not wcs.has_celestial:
        raise ValueError("Missing DR11 celestial WCS")
    if not usable.any():
        raise NoImageCoverage("No usable DR11 pixels")
    g, r, z = np.where(valid, planes, 0)
    rgb = make_lupton_rgb(z * .45, r, g * 1.45, minimum=-.004, stretch=.055, Q=8)
    rgb[~usable] = 0
    if np.all(np.ptp(rgb[usable], axis=0) == 0):
        raise NoImageCoverage("Blank DR11 cutout")
    return rgb, wcs, usable
