"""Unit conversion shared by physical observables and timing inputs."""
import astropy.units as u
import numpy as np


def _values(x, unit, name, *, positive=False):
    """Convert once at the boundary, keeping scalar inputs scalar."""
    if np.ma.is_masked(x):
        raise ValueError(f"{name} contains missing values")
    a = u.Quantity(x, unit, dtype=float).to_value(unit)
    if not np.size(a) or not np.all(np.isfinite(a)) or (positive and np.any(a <= 0)):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    # Unmasked VOTable columns can still be Astropy MaskedNDArray.
    return np.asarray(a)[()]
