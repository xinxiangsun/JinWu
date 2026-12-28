"""GW distance propagation, galaxy ranking and 3D posterior draws."""

import astropy.units as u
import numpy as np
from astropy.table import Table
from jinwu.localization import match_positions

from .skymap import load_volume


def rank_galaxies(skymap, coordinates, *, weights=None, distance_error=None):
    """Rank SkyCoord luminosity distances by Euclidean posterior density and optional weights.

    Marginalize Gaussian catalog errors by Gauss-Hermite quadrature. Relative
    scores only, conditional on supplied galaxies. Singer et al. (2016).
    """
    coords = coordinates.icrs.reshape(-1)
    d = coords.distance.to_value(u.Mpc)
    sky = load_volume(skymap)
    ranks = match_positions(sky, coords)
    density = ranks["density_vol"].value
    if distance_error is not None:
        from jinwu.localization.skymap import pixel_indices
        from ligo.skymap.distance import conditional_pdf
        from ligo.skymap.moc import uniq2nest

        sigma = np.broadcast_to(distance_error.to_value(u.Mpc), d.shape)
        if np.any(~np.isfinite(sigma) | (sigma < 0)):
            raise ValueError("invalid distance errors")
        t = sky.table
        level, pix = uniq2nest(t["UNIQ"])
        idx = pixel_indices(level, pix, coords)
        if np.any(idx < 0):
            raise ValueError("galaxy outside supplied map")
        rows = t[idx]
        x, w = np.polynomial.hermite.hermgauss(32)
        dist = d[:, None] + np.sqrt(2) * sigma[:, None] * x
        r = np.maximum(dist, 1.0e-10)
        pdf = conditional_pdf(r, *[np.asarray(rows[k])[:, None] for k in ("DISTMU", "DISTSIGMA", "DISTNORM")])
        density = ranks["density"].value * (np.where(dist > 0, pdf / r**2, 0) @ w) / ((dist > 0) @ w)
    weight = np.ones(len(d)) if weights is None else np.asarray(weights, float)
    if weight.shape != d.shape or np.any(~np.isfinite(weight) | (weight < 0)):
        raise ValueError("invalid galaxy weights")
    score = density * weight
    if not np.isfinite(score).all() or score.sum() <= 0:
        raise ValueError("no finite positive catalog support")
    ranks["index"] = np.arange(len(d))
    ranks["position"] = coords
    ranks["catalog_weight"] = score / score.sum()
    return ranks[np.argsort(-score)]


def luminosity_bounds(skymap, limits, *, quantiles=(0.05, 0.5, 0.95)):
    """Propagate distance to 4πD_L²F in erg/s for redshifted observer bands.

    Quantiles describe variation of conditional bounds with distance. No
    bolometric or rest-frame band correction, no joint confidence claim.
    """
    from pathlib import Path

    from ligo.skymap.distance import conditional_ppf
    from ligo.skymap.io import read_sky_map

    if Path(limits.meta["SKYMAP"]).resolve() != Path(skymap).resolve():
        raise ValueError("map mismatch")
    table = read_sky_map(str(skymap), moc=True)
    q = np.asarray(quantiles, float)
    if q.ndim != 1 or not len(q) or not np.all((q > 0) & (q < 1)):
        raise ValueError("expected distance quantiles inside (0,1)")
    keys = np.asarray(table["UNIQ"])
    order = np.argsort(keys)
    indices = order[np.searchsorted(keys[order], limits["UNIQ"]).clip(max=len(order) - 1)]
    if not np.array_equal(keys[indices], limits["UNIQ"]):
        raise ValueError("native UNIQ mismatch")
    d = conditional_ppf(
        q[None, :], *[np.asarray(table[k])[indices, None] for k in ("DISTMU", "DISTSIGMA", "DISTNORM")]
    )
    if not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("missing distance information")
    flux = np.array([(r["flux_ul"] * u.Unit(r["unit"])).to_value(u.erg / u.cm**2 / u.s) for r in limits])
    result = limits.copy()
    result["luminosity_ul"] = 4 * np.pi * (d * u.Mpc.to(u.cm)) ** 2 * flux[:, None] * u.erg / u.s
    result.meta["distance_quantiles"] = q.tolist()
    return result


def injection_study(skymap, recover, *, trials, seed, condition_on_distance=False):
    """Sample 3D BAYESTAR posteriors and call recover(SkyCoord, rng) on all trials.

    The instrument-specific callback must inject and search at fixed settings
    and return a boolean per draw, including missed or unobserved directions.
    """
    from astropy.coordinates import SkyCoord
    from astropy_healpix import HEALPix
    from jinwu.utils.provenance import sha256_file
    from ligo.skymap.distance import conditional_ppf
    from ligo.skymap.io import read_sky_map
    from ligo.skymap.moc import uniq2nest, uniq2pixarea

    if trials < 1 or seed is None:
        raise ValueError("positive trials and explicit seed required")
    table = read_sky_map(str(skymap), moc=True)
    level, pix = uniq2nest(table["UNIQ"])
    masses = np.asarray(table["PROBDENSITY"]) * uniq2pixarea(table["UNIQ"])
    if not np.isclose(masses.sum(), 1.0, atol=1e-6):
        raise ValueError("non-normalized GW map")
    if not np.all(np.isfinite(masses) & (masses >= 0)):
        raise ValueError("invalid pixel probabilities")
    mu, sigma, norm = [np.asarray(table[k]) for k in ("DISTMU", "DISTSIGMA", "DISTNORM")]
    valid = np.isfinite(mu) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(norm) & (norm > 0)
    missing = float(masses[~valid].sum() / masses.sum())
    if missing >= 1 or (missing > 0 and not condition_on_distance):
        raise ValueError(f"missing distance information over probability {missing:.8g}")
    masses[~valid] = 0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(table), size=trials, p=masses / masses.sum())
    ra, dec = np.empty((2, trials))
    for order in np.unique(level[idx]):
        keep = level[idx] == order
        hp = HEALPix(nside=2 ** int(order), order="nested")
        lon, lat = hp.healpix_to_lonlat(pix[idx[keep]], dx=rng.random(keep.sum()), dy=rng.random(keep.sum()))
        ra[keep], dec[keep] = lon.deg, lat.deg
    d = conditional_ppf(
        rng.random(trials), *[np.asarray(table[k])[idx] for k in ("DISTMU", "DISTSIGMA", "DISTNORM")]
    )
    if not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("unusable conditional distances")
    detected = np.asarray(recover(SkyCoord(ra * u.deg, dec * u.deg, distance=d * u.Mpc), rng))
    if detected.shape != (trials,) or detected.dtype != bool:
        raise ValueError("one boolean recovery per injection required")
    t = Table(dict(UNIQ=table["UNIQ"][idx], ra_deg=ra, dec_deg=dec, distance_mpc=d, recovered=detected))
    t.meta.update(
        seed=int(seed),
        sha256=sha256_file(skymap),
        conditional_efficiency=float(detected.mean()),
        missing_probability=missing,
    )
    return t
