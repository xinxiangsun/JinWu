"""Combine independent flux likelihoods with a shared gamma/X-ray ratio.

See Anderson et al. (2015, arXiv:1502.03081) for joint likelihoods. Here the
shared parameter is the median ratio of the emitting population. Event-specific
flux uncertainty and scatter are integrated before multiplying across events.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import astropy.units as u
from astropy.table import QTable
import numpy as np
from scipy.special import logsumexp, ndtr

from jinwu.utils.provenance import write_ecsv

from .profiles import profile_intervals
from .upperlimit import GaussianNetRateObservation, _gaussian_rate_model

_FLUX = u.erg / (u.cm**2 * u.s)


def _flux(x):
    if np.ma.is_masked(x):
        raise ValueError("Flux values must not be masked")
    return u.Quantity(x, _FLUX, dtype=float)


def _grid(x, name, *, zero=False):
    if np.ma.is_masked(x):
        raise ValueError(f"{name} must not be masked")
    a = np.atleast_1d(u.Quantity(x, u.one, dtype=float).value)
    if (not a.size or a.ndim != 1 or not np.all(np.isfinite(a))
            or a[0] < 0 or np.any(np.diff(a) <= 0)):
        raise ValueError(f"{name} must be finite, nonnegative and strictly increasing")
    if zero and (a.size < 2 or a[0] != 0):
        raise ValueError(f"{name} must start at zero and include positive values")
    return a


@dataclass
class FluxLikelihood:
    """Single-event natural log likelihood on a nonnegative energy flux grid.

    ``flux`` includes zero and is in erg cm⁻² s⁻¹. An additive constant per
    event is arbitrary. For a profiled nuisance parameter set ``profile=True``.
    Record the band, spectral template and time convention in ``metadata``.
    """

    flux: u.Quantity
    loglike: np.ndarray
    profile: bool = False
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.flux = _flux(self.flux)
        _grid(self.flux.value, "flux", zero=True)
        if np.ma.is_masked(self.loglike):
            raise ValueError("Missing log likelihood in flux grid")
        self.loglike = np.asarray(self.loglike, dtype=float)
        if (self.loglike.shape != self.flux.shape or np.isnan(self.loglike).any()
                or not np.isfinite(self.loglike.max())):
            raise ValueError("Provide one log likelihood per flux with a finite maximum")

    @property
    def delta_stat(self):
        """Twice the log-likelihood drop from the best flux grid point."""
        return 2 * (self.loglike.max() - self.loglike)

    def upper_bound(self, delta_stat):
        """Outermost flux crossing at a specified drop, or None if unclosed."""
        return profile_intervals(self.flux, self.delta_stat, delta_stat)[-1][1]

    def write(self, path, *, overwrite=False):
        """Save the whole curve, units, profile flag and ECSV-compatible metadata."""
        path = Path(path).expanduser()
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        table = QTable({"flux": self.flux, "loglike": self.loglike},
                       meta={"profile": self.profile, "metadata": self.metadata})
        return write_ecsv(path, table)

    @classmethod
    def read(cls, path):
        """Read a full ECSV curve previously saved by write()."""
        table = QTable.read(Path(path).expanduser(), format="ascii.ecsv")
        if table["flux"].unit is None or not isinstance(table.meta.get("profile"), bool):
            raise ValueError("Expected a flux unit and an explicit profile flag")
        return cls(table["flux"], table["loglike"], table.meta["profile"], table.meta["metadata"])

    @classmethod
    def gaussian(cls, flux, measured, sigma, *, metadata=None):
        """Use a signed flux estimate and its positive Gaussian standard error."""
        value, error = _flux(measured), _flux(sigma)
        if (not value.isscalar or not error.isscalar or not np.isfinite(value)
                or not np.isfinite(error) or error.value <= 0):
            raise ValueError("Expected a scalar flux and positive finite sigma")
        z = ((_flux(flux) - value) / error).value
        return cls(flux, -0.5 * z**2, metadata=dict(metadata or {}))

    @classmethod
    def from_scan(cls, result, *, flux_per_amplitude=None):
        """Read an estimate_upper_limit result or its saved output directory.

        Requires the actual amplitude and delta_stat arrays. The ratio of the
        two reported bound units can recover the linear flux conversion when
        not supplied. This does not reconstruct a likelihood from a limit.
        """
        if isinstance(result, (str, Path)):
            path = Path(result).expanduser()
            info = json.loads((path / "upper_limit.json").read_text())
            bound = info["observed_upper_bound"]
            scan = np.genfromtxt(path / "likelihood_scan.csv", delimiter=",", names=True)
            meta = {k: info[k] for k in ("instrument", "interval", "energy_band_keV", "model_name")}
            meta["statistic"] = info["provenance"]["background_likelihood"]
            meta["config"] = info.get("config", {})
        else:
            from dataclasses import asdict
            scan = result.likelihood_scan
            bound = asdict(result.observed_upper_bound) if result.observed_upper_bound else None
            meta = {k: getattr(result, k) for k in ("instrument", "interval", "energy_band_keV", "model_name")}
            meta["statistic"] = result.provenance["background_likelihood"]
            meta["config"] = result.config
        if scan is None or np.size(scan["amplitude"]) < 2:
            raise ValueError("Missing observed likelihood scan")
        if flux_per_amplitude is None:
            if (not bound or bound["flux_upper"] is None or not bound["flux_unit"]
                    or bound["amplitude_upper"] <= 0):
                raise ValueError("Supply the template flux_per_amplitude")
            flux_per_amplitude = (bound["flux_upper"] / bound["amplitude_upper"]) * u.Unit(bound["flux_unit"])
        scale = _flux(flux_per_amplitude)
        if not scale.isscalar or not np.isfinite(scale) or scale.value <= 0:
            raise ValueError("Supply a positive scalar flux_per_amplitude")
        flux = scan["amplitude"] * scale
        return cls(flux, -0.5 * np.asarray(scan["delta_stat"]), meta["statistic"] != "known_background", meta)

    @classmethod
    def from_net_rate(cls, flux, observations, *, flux_per_amplitude):
        """Use signed Gaussian rates, response templates and channel covariance.

        ``flux_per_amplitude`` is the energy flux of the common unit template.
        Observations may be one GaussianNetRateObservation or independent ones.
        """
        items = ([observations] if isinstance(observations, GaussianNetRateObservation)
                 else list(observations))
        unit = _flux(flux_per_amplitude)
        if not items or not unit.isscalar or not np.isfinite(unit) or unit.value <= 0:
            raise ValueError("Supply observations and a positive flux_per_amplitude")
        signed, error, _, _, sources = _gaussian_rate_model(items)
        return cls.gaussian(flux, signed * unit, error * unit, metadata={
            "statistic": "gaussian_net_rate", "covariance": sources,
            "observations": [obs.name for obs in items],
            "energy_band_keV": items[0].energy_band_keV,
        })

    @classmethod
    def combine(cls, *curves):
        """Stack independent data at a common flux over their overlapping support.

        All curves must refer to the same flux definition. For several
        detectors observing one event, combine before integrating its scatter.
        """
        if not curves:
            raise ValueError("Supply at least one flux likelihood")
        stop = min(c.flux.value[-1] for c in curves)
        grid = np.unique(np.concatenate([c.flux.value[c.flux.value <= stop] for c in curves]))
        ll = sum(_convolve(c, grid, 0.) for c in curves)
        return cls(grid, ll, any(c.profile for c in curves), {"components": [c.metadata for c in curves]})


@dataclass
class FluxRatioEvent:
    """One event with gamma-ray likelihood and independent X-ray measurement.

    Supply a positive X-ray flux (erg cm⁻² s⁻¹) with optional log10 standard
    deviation ``x_sigma_dex``, or nonnegative posterior nodes and optional
    ``weights``. A zero-flux node contributes the gamma-ray null likelihood.
    For a lognormal measurement the supplied flux is its median. Condition on
    the X-ray data under the X-ray analysis prior. Do not reuse gamma data in it.
    """

    name: str
    gamma: FluxLikelihood
    x_flux: u.Quantity
    x_sigma_dex: float = 0.0
    weights: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("An event needs a nonempty name")
        if not isinstance(self.gamma, FluxLikelihood):
            raise TypeError("gamma must be a FluxLikelihood, not an upper bound")
        self.x_flux = np.atleast_1d(_flux(self.x_flux))
        x = self.x_flux.value
        if not x.size or x.ndim != 1 or not np.all(np.isfinite(x) & (x >= 0)):
            raise ValueError("X-ray flux draws must be nonnegative and finite")
        if not np.isfinite(self.x_sigma_dex) or self.x_sigma_dex < 0:
            raise ValueError("x_sigma_dex must be finite and nonnegative")
        if x.size > 1 and self.x_sigma_dex:
            raise ValueError("Use X-ray draws or x_sigma_dex, not both")
        w = np.ones_like(x) if self.weights is None else np.asarray(self.weights, dtype=float)
        if (np.ma.is_masked(self.weights) or w.shape != x.shape or np.any(w < 0)
                or not 0 < w.sum() < np.inf or not np.any((x > 0) & (w > 0))):
            raise ValueError("Supply aligned nonnegative weights with a positive finite sum")
        self.weights = w / w.sum()


def _normal_mass(z):
    """Interval masses along the last axis, using survival functions above zero."""
    lo, hi = z[:, :-1], z[:, 1:]
    return np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))


def _convolve(curve, median, width):
    """Average the piecewise linear likelihood over a lognormal in natural logs."""
    f, ll = curve.flux.value, curve.loglike
    if np.log(median.max()) + 6 * width > np.log(f[-1]) + 1e-12:
        raise ValueError("Extend the gamma flux grid to cover the largest median plus 6 log-sigma")
    if width == 0:
        i = np.searchsorted(f, median, side="left").clip(1, f.size - 1)
        t = np.clip((median - f[i-1]) / (f[i] - f[i-1]), 0, 1)
        with np.errstate(divide="ignore"):
            return np.logaddexp(ll[i-1] + np.log1p(-t), ll[i] + np.log(t))

    # For a linear segment only its probability and truncated first moment
    # are needed. Completing the square shifts the normal CDF by one width.
    log_f = np.r_[-np.inf, np.log(f[1:])]
    step = max(1, 250_000 // f.size)
    result = np.empty_like(median)
    for start in range(0, median.size, step):
        m = median[start:start + step, None]
        z = (log_f - np.log(m)) / width
        mass = _normal_mass(z)
        moment = m * np.exp(0.5 * width**2) * _normal_mass(z - width)
        right = np.clip((moment - f[:-1] * mass) / np.diff(f), 0, mass)
        weights = np.pad(mass - right, ((0, 0), (0, 1)))
        weights[:, 1:] += right
        with np.errstate(divide="ignore"):
            result[start:start + step] = logsumexp(ll + np.log(weights), axis=1)
    return result


@dataclass
class RatioStack:
    """Joint and per-event log likelihoods, axes (scatter_dex, dark_fraction, ratio)."""

    events: tuple[FluxRatioEvent, ...]
    ratio: np.ndarray
    scatter_dex: np.ndarray
    dark_fraction: np.ndarray
    per_event: dict[str, np.ndarray]
    loglike: np.ndarray

    @property
    def best_fit(self):
        """Grid maximum. Unidentified quantities at the all-dark null are NaN."""
        i, j, k = np.unravel_index(np.argmax(self.loglike), self.loglike.shape)
        if k == 0 or self.dark_fraction[j] == 1:
            return dict(ratio=0., scatter_dex=np.nan, dark_fraction=np.nan)
        return dict(ratio=self.ratio[k], scatter_dex=self.scatter_dex[i],
                    dark_fraction=self.dark_fraction[j])

    @property
    def delta_stat(self):
        """Profiled twice-log-likelihood drop versus ratio on the supplied grid."""
        return 2 * (self.loglike.max() - self.loglike.max(axis=(0, 1)))

    @property
    def ts(self):
        """Likelihood-ratio statistic against zero emission, without a sigma conversion."""
        return float(self.delta_stat[0])

    def upper_bound(self, delta_stat):
        """Interpolate the outermost crossing. Return None if the grid does not close."""
        return profile_intervals(self.ratio, self.delta_stat, delta_stat)[-1][1]


def stack_flux_ratio(events, ratio, *, scatter_dex=0., dark_fraction=0., allow_profile=False):
    """Scan median F_gamma/F_X, log10 intrinsic scatter and a zero-emission fraction.

    Use independent events and strictly increasing grids. The ratio grid starts
    at zero. The two nuisance parameters may be fixed scalars. The flux grid
    must cover each trial median through six log standard deviations. Use
    sufficiently dense grids and check convergence. When explicitly enabled,
    averaging a background profile over latent flux is an approximation.
    The null is nonregular. Calibrate TS with the same search on null data.
    """
    events = tuple(events)
    if not events or len({e.name for e in events}) != len(events):
        raise ValueError("Supply independent events with distinct names")
    r = _grid(ratio, "ratio", zero=True)
    scatter = _grid(scatter_dex, "scatter_dex")
    dark = _grid(dark_fraction, "dark_fraction")
    if dark[-1] > 1:
        raise ValueError("dark_fraction must be in [0, 1]")
    contributions = {}
    for event in events:
        curve = event.gamma
        keep = (event.weights > 0) & (event.x_flux.value > 0)
        zero_mass = event.weights[event.x_flux.value == 0].sum()
        x = event.x_flux.value[keep]
        log_w = np.log(event.weights[keep])
        if curve.profile and not allow_profile and (
            zero_mass or x.size > 1 or event.x_sigma_dex or scatter[-1] or dark[-1]
        ):
            raise ValueError("Use a marginal likelihood or explicitly set allow_profile=True")
        null = curve.loglike[0]
        emitting = np.full((scatter.size, r.size), null, dtype=float)
        for i, width in enumerate(np.hypot(scatter, event.x_sigma_dex) * np.log(10)):
            step = max(1, 250_000 // x.size)
            for start in range(1, r.size, step):
                medians = r[start:start+step, None] * x
                ll = _convolve(curve, medians.ravel(), width).reshape(medians.shape)
                emitting[i, start:start+step] = logsumexp(ll + log_w, axis=1)
        if zero_mass:
            emitting[:, 1:] = np.logaddexp(emitting[:, 1:], null + np.log(zero_mass))
        with np.errstate(divide="ignore"):
            contributions[event.name] = np.logaddexp(
                emitting[:, None, :] + np.log1p(-dark[:, None]), null + np.log(dark[:, None]))
        contributions[event.name][:, :, 0] = null
    joint = sum(contributions.values())
    if not np.isfinite(joint.max()):
        raise ValueError("No finite joint likelihood on this grid")
    return RatioStack(events, r, scatter, dark, contributions, joint)
