"""Names and geometric intersections for the four supported mission products."""

from itertools import combinations
from math import pi

import astropy.units as u

INSTRUMENTS = ("GBM", "WXT", "GRM", "ECLAIRs")


def select_instruments(names):
    if isinstance(names, str):
        names = (names,)
    keys = {str(name).strip().upper() for name in names}
    selected = tuple(n for n in INSTRUMENTS if n.upper() in keys)
    if len(keys) != len(selected):
        raise ValueError(f"expected instrument names from {INSTRUMENTS}, got {names!r}")
    return selected


def intersections(names):
    """Yield keys in the same order regardless of the caller's argument order."""
    for count in range(2, len(names) + 1):
        for group in combinations(names, count):
            yield "_and_".join(group), group


def areas_deg2(probabilities, masks):
    """Use the same finalized masks as the posterior integrals, including empty ones."""
    sphere = (4 * pi * u.sr).to_value(u.deg**2)
    return {k: None if v is None else float(masks[k].sky_fraction * sphere) for k, v in probabilities.items()}


def format_probability(value, *, unknown="未知"):
    """Avoid turning small nonzero probabilities (or incomplete coverage) into 0 or 100%."""
    if value is None:
        return unknown
    if 0 < value < 1e-5:
        return "<0.001%"
    if .99999 < value < 1:
        return ">99.999%"
    return f"{value:.3%}"
