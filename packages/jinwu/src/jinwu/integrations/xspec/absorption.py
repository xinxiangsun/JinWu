"""Fixed neutral absorption on the incident energy bins of a response."""

from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np

from .session import _require_xspec, xspec_session
from jinwu.utils._units import _values


@dataclass(frozen=True, slots=True)
class XspecAbsorption:
    """A fixed TBabs, optionally multiplied by zTBabs, for bin_transmission.

    Supply Galactic and optional host columns as scalar inverse-area Quantities.
    Supply a nonnegative redshift with the host column. The requested abundance
    table must already be active. This callable neither clears the PyXspec
    session nor changes Xset. It uses the native cross sections of TBabs.

    See Wilms, Allen & McCray (2000), ApJ 542, 914, and the XSPEC tbabs manual.
    The model treats neutral absorption and does not model Compton scattering.
    """

    galactic_nh: u.Quantity
    host_nh: u.Quantity | None = None
    redshift: float | None = None
    abundance: str = "wilm"

    def __post_init__(self):
        if self.galactic_nh is None:
            raise ValueError("Supply galactic_nh as a column density")
        if (self.host_nh is None) != (self.redshift is None):
            raise ValueError("Supply host_nh and redshift together")
        if self.redshift is not None and not 0 <= self.redshift < np.inf:
            raise ValueError("redshift must be finite and nonnegative")
        for column in (self.galactic_nh, self.host_nh):
            if column is not None and (
                not isinstance(column, u.Quantity) or not column.isscalar
                or not 0 <= column.to_value(u.cm**-2) < np.inf
            ):
                raise ValueError("NH must be a nonnegative finite scalar column density")

    @property
    def metadata(self):
        """Physical parameters for the scan, with columns in cm^-2."""
        return {
            "model": "TBabs" if self.host_nh is None else "TBabs*zTBabs",
            "galactic_nh_cm2": float(self.galactic_nh.to_value(u.cm**-2)),
            "host_nh_cm2": None if self.host_nh is None else float(self.host_nh.to_value(u.cm**-2)),
            "redshift": self.redshift, "abundance": self.abundance,
        }

    @xspec_session()
    def __call__(self, lo, hi):
        """Return transmission per ordered incident bin with limits in keV."""
        xspec = _require_xspec()
        if xspec.Xset.abund.split(":")[0].strip() != self.abundance:
            raise ValueError(f"Set xspec.Xset.abund to {self.abundance!r} before evaluating absorption")
        lo = _values(lo, u.keV, "lo", positive=True)
        hi = _values(hi, u.keV, "hi", positive=True)
        if (lo.ndim != 1 or hi.shape != lo.shape or np.any(hi <= lo)
                or np.any(lo[1:] < hi[:-1])):
            raise ValueError("Expected positive, ordered, non-overlapping incident bins")
        edges = np.unique(np.concatenate((lo, hi)))
        select = np.searchsorted(edges, lo)
        energies = edges.tolist()
        components = [("TBabs", [float(self.galactic_nh.to_value(u.cm**-2)) / 1e22])]
        if self.host_nh is not None:
            components.append(("zTBabs", [float(self.host_nh.to_value(u.cm**-2)) / 1e22,
                                          float(self.redshift)]))
        transmission = np.ones(lo.size)
        for name, params in components:
            values = []
            xspec.callModelFunction(name, energies, params, values)
            transmission *= np.asarray(values)[select]
        return transmission
