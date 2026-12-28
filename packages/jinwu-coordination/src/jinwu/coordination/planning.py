"""Plan fields from a user-supplied ranked catalog."""

import numpy as np
from astropy.table import Table


def plan_followup(galaxies, *, radius, n_pointings):
    """Greedy circular fields maximizing uncovered ranked catalog mass, no scheduling."""
    import astropy.units as u
    from astropy.coordinates import search_around_sky

    if not 0 < radius.to_value(u.deg) <= 180 or n_pointings < 1:
        raise ValueError("invalid radius or field count")
    coords = galaxies["position"]
    i, j, *_ = search_around_sky(coords, coords, radius)
    weights = np.array(galaxies["catalog_weight"])
    rows = []
    for _ in range(n_pointings):
        gains = np.bincount(i, weights=weights[j], minlength=len(coords))
        k = np.argmax(gains)
        if gains[k] <= 0:
            break
        rows.append((galaxies["index"][k], coords[k].ra.deg, coords[k].dec.deg, gains[k]))
        weights[j[i == k]] = 0
    return Table(rows=rows, names=["index", "ra_deg", "dec_deg", "new_catalog_weight"])
