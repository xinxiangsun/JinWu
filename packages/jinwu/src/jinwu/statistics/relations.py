"""Straight-line population inference in the coordinates supplied by the caller.

The Gaussian latent-x model is the single-component case of Kelly (2007,
arXiv:0705.2774). Paired posterior draws use the interim-prior correction
of Mandel, Farr & Gair (2019, arXiv:1809.02063). No sample selection
function is inferred from the observations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr, logsumexp


def _array(value, name):
    if np.ma.is_masked(value) or getattr(value, "unit", None):
        raise ValueError(f"Supply unmasked numeric {name} in the chosen regression coordinates")
    a = np.asarray(value, dtype=float)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite and nonempty")
    return a


def _axis(nodes, name):
    x = _array(nodes, name)
    if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError(f"{name} grid must be 1D and strictly increasing")
    # Log trapezoidal weights including half-intervals at both endpoints.
    dx = np.diff(x, prepend=x[0], append=x[-1])
    return x, np.log((dx[:-1] + dx[1:]) / 2)


def _log_values(values):
    """Distinguish missing density values from explicit zero support (-inf)."""
    if np.ma.is_masked(values):
        raise ValueError("Missing values in log prior or log likelihood")
    return np.asarray(values, dtype=float)


def _log_normal(residual, variance):
    return -0.5 * (np.log(2 * np.pi * variance) + residual**2 / variance)


def _observed_logpdf(value, mean, variance, censor):
    """Gaussian density for detections or tail probability at a censoring threshold."""
    r = value - mean
    if not np.any(censor):
        return _log_normal(r, variance)
    z = censor * r / np.sqrt(variance)
    # A noiseless threshold at the mean has the zero-width Gaussian limit 1/2.
    z = np.where((r == 0) & (variance == 0), 0., z)
    return np.where(censor == 0, _log_normal(r, variance), log_ndtr(z))


@dataclass
class RelationSource:
    """One independent source represented by joint draws or likelihood quadrature.

    Use the named constructors. Both coordinates, all priors and the integration
    measure must refer to the same space, e.g. log10 energy and log10 peak energy.
    """

    x: np.ndarray
    y: np.ndarray
    log_weight: np.ndarray
    kind: str

    @classmethod
    def from_posterior(cls, x, y, *, log_prior, weights=None):
        """Recycle paired draws, dividing out the joint interim density.

        ``log_prior`` is a natural log density per dx dy, an array or a
        function of (x, y). Pass 0 explicitly for a constant prior on the
        relevant support. Optional weights are linear posterior masses.
        """
        x, y = _array(x, "x"), _array(y, "y")
        if x.ndim != 1 or y.shape != x.shape:
            raise ValueError("Supply paired 1D posterior draws")
        w = np.ones_like(x) if weights is None else _array(weights, "weights")
        if w.shape != x.shape or np.any(w < 0) or not 0 < w.sum() < np.inf:
            raise ValueError("Expected aligned nonnegative posterior weights with positive sum")
        keep = w > 0
        lp = log_prior(x, y) if callable(log_prior) else log_prior
        lp = np.broadcast_to(_log_values(lp), x.shape)[keep]
        if not np.all(np.isfinite(lp)):
            raise ValueError("The interim log_prior must be finite on positive-weight samples")
        return cls(x[keep], y[keep], np.log(w[keep]) - np.log(w.sum()) - lp, "posterior")

    @classmethod
    def from_likelihood(cls, x, y, loglike):
        """Integrate one likelihood on increasing x and y axes by trapezoidal rule.

        Supply a natural log likelihood matrix of shape (len(x), len(y)) or
        a vectorized function of (x, y). Check coverage and grid convergence.
        """
        x, log_dx = _axis(x, "x")
        y, log_dy = _axis(y, "y")
        xx, yy = np.meshgrid(x, y, indexing="ij")
        ll = _log_values(loglike(xx, yy) if callable(loglike) else loglike)
        if ll.shape != xx.shape or not np.isfinite(ll.max()):
            raise ValueError("Invalid log likelihood grid or no finite support")
        log_w = ll + log_dx[:, None] + log_dy
        keep = np.isfinite(log_w)
        return cls(xx[keep], yy[keep], log_w[keep], "likelihood")


@dataclass(frozen=True)
class LineFit:
    """Point estimate for y = intercept + slope*x with optional intrinsic y scatter."""

    method: str
    intercept: float
    slope: float
    scatter: float | None = None
    loglike: float | None = None
    scatter_at_bound: bool = False

    def predict(self, x):
        """Conditional line in the fitted coordinates, without observational noise."""
        return self.intercept + self.slope * _array(x, "x")


def _censor_flags(labels, n):
    if np.ma.is_masked(labels):
        raise ValueError("Missing censoring flags")
    labels = np.broadcast_to(labels, (n,))
    if not np.isin(labels, ["detected", "upper", "lower"]).all():
        raise ValueError("Use detected, upper or lower for each censoring flag")
    return (labels == "upper").astype(int) - (labels == "lower").astype(int)


class LinearRelation:
    """Linear regression with correlated errors, censoring and intrinsic y scatter.

    Supply 1D numeric ``x, y``, their Gaussian standard errors and measurement
    ``xy_cov`` (covariance, not correlation). Flags ``censor`` for y and
    ``x_censor`` for x are 'detected', 'upper' or 'lower'. For a censored
    observation pass its measurement threshold. At most one axis per row can
    be censored here. Use a joint likelihood for more complex observations.

    By default fit y conditional on measured x under a flat latent-x density.
    ``x_population=(mean, std)`` specifies a fixed Gaussian distribution of
    latent x. It is required for censored x or additional ``RelationSource``
    entries. These entries must be independent of the tabulated data.
    """

    def __init__(self, x=None, y=None, *, x_error=0., y_error=0., xy_cov=0.,
                 censor="detected", x_censor="detected", x_population=None, sources=()):
        self.sources = tuple(sources)
        if x is None and y is None and self.sources:
            x = y = np.empty(0)
        else:
            x, y = _array(x, "x"), _array(y, "y")
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError("Expected matched 1D x and y")
        self.x, self.y = x, y
        sx, sy, cov = [np.broadcast_to(_array(q, name), x.shape)
                       for q, name in [(x_error, "x_error"), (y_error, "y_error"), (xy_cov, "xy_cov")]]
        if (sx < 0).any() or (sy < 0).any() or (np.abs(cov) > sx * sy).any():
            raise ValueError("Invalid uncertainties or non-positive-semidefinite measurement covariance")
        self.vx, self.vy, self.cov = sx**2, sy**2, cov
        self.cy = _censor_flags(censor, x.size)
        self.cx = _censor_flags(x_censor, x.size)
        if np.any(self.cy * self.cx):
            raise ValueError("Use a joint likelihood for censoring in both coordinates")
        if x_population is None and (self.sources or self.cx.any()):
            raise ValueError("Specify the latent x_population=(mean, std)")
        self.x_population = x_population
        self._source_nodes = []
        if x_population is not None:
            pop = _array(x_population, "x_population")
            if pop.shape != (2,) or pop[1] <= 0:
                raise ValueError("x_population requires positive standard deviation")
            self.x_population = tuple(pop)
            mu, sd = self.x_population
            for src in self.sources:
                base = src.log_weight + _log_normal(src.x - mu, sd**2)
                self._source_nodes.append((src.x, src.y, base))

    def _conditional_y(self, a, b, s):
        mean = a + b * self.x
        var = s**2 + self.vy + b**2 * self.vx - 2 * b * self.cov
        if self.x_population is not None:
            mu, sd = self.x_population
            correction = b * self.vx - self.cov
            mean = mean - correction * (self.x - mu) / (sd**2 + self.vx)
            var = var - correction**2 / (sd**2 + self.vx)
        return mean, var

    def _measured(self, a, b, s):
        mean, var = self._conditional_y(a, b, s)
        ll = _observed_logpdf(self.y, mean, var, self.cy)
        if self.x_population is None:
            return ll
        mu, sd = self.x_population
        ll += _log_normal(self.x - mu, sd**2 + self.vx)
        if self.cx.any():
            # For an x limit, factor the same bivariate density as p(y) p(x|y).
            j = self.cx != 0
            residual = self.y[j] - (a + b * mu)
            vy = s**2 + self.vy[j] + (b * sd)**2
            c = self.cov[j] + b * sd**2
            x_mean = mu + c * residual / vy
            x_var = self.vx[j] + sd**2 - c**2 / vy
            ll[..., j] = (_log_normal(residual, vy)
                          + _observed_logpdf(self.x[j], x_mean, x_var, self.cx[j]))
        return ll

    def loglike(self, intercept, slope, scatter):
        """Natural log likelihood for scalar or broadcastable parameter values.

        Scatter is the standard deviation in y. A joint source integral is
        defined only at positive scatter, in the same coordinates as its nodes.
        """
        a, b, s = np.broadcast_arrays(*[_array(x, label) for x, label in
            [(intercept, "intercept"), (slope, "slope"), (scatter, "scatter")]])
        if (s < 0).any() or (self.sources and np.any(s == 0)):
            raise ValueError("Scatter must be nonnegative and positive for joint sources")
        result = np.empty(a.size)
        width = max([1, self.x.size] + [len(src.x) for src in self.sources])
        step = max(1, 250_000 // width)
        for i in range(0, a.size, step):
            aa, bb, ss = [v.flat[i:i + step][:, None] for v in (a, b, s)]
            with np.errstate(invalid="ignore", divide="ignore"):
                value = self._measured(aa, bb, ss).sum(axis=1)
            for x, y, base in self._source_nodes:
                value += logsumexp(base + _log_normal(y - aa - bb * x, ss**2), axis=1)
            result[i:i+step] = np.where(np.isfinite(value), value, -np.inf)
        return result.reshape(a.shape) if a.ndim else float(result[0])

    def effective_samples(self, intercept, slope, scatter):
        """Kish effective node counts per joint source at a specified line.

        This diagnoses importance-weight concentration, not chain autocorrelation.
        """
        if not np.isfinite(scatter) or scatter <= 0:
            raise ValueError("Supply positive scatter")
        result = []
        for x, y, base in self._source_nodes:
            log_w = base + _log_normal(y - intercept - slope * x, scatter**2)
            w = np.exp(log_w - logsumexp(log_w))
            result.append(1 / (w @ w))
        return np.asarray(result)

    def fit(self, method="mle", *, min_scatter=0.):
        """Fit by ML or use ``bces_yx``, ``bces_xy``, ``bces_bisector``,
        ``bces_orthogonal`` or ``odr`` on detections only.

        Joint sources require an explicit positive ML scatter floor resolved
        by their draws or likelihood grids. Inspect the floor and effective
        sample sizes. BCES and ODR return point estimates without a likelihood.
        """
        if method != "mle":
            if self.sources or self.cy.any() or self.cx.any() or min_scatter:
                raise ValueError("BCES and ODR accept detections only, without a scatter floor")
            if method == "odr":
                return self._odr()
            return self._bces(method)
        if not np.isfinite(min_scatter) or min_scatter < 0 or (self.sources and not min_scatter):
            raise ValueError("Use a positive min_scatter for joint sources")
        detected = (self.cx == 0) & (self.cy == 0)
        # One representative point per source is used only to start optimization.
        x = np.r_[self.x[detected], [np.median(src.x) for src in self.sources]]
        y = np.r_[self.y[detected], [np.median(src.y) for src in self.sources]]
        if x.size < 2 or np.ptp(x) == 0:
            if not self.sources and (np.all(self.cy == 1) or np.all(self.cy == -1)):
                raise ValueError("Only one direction of limits. No finite ML intercept")
            if not self.sources and not self.vx.any() and not self.cx.any():
                # A tilt about the single detected abscissa can satisfy every
                # limit ever more closely without changing any detection.
                if x.size:
                    direction = self.cy * (self.x - x[0])
                    separated = direction.min() >= 0 or direction.max() <= 0
                else:
                    upper, lower = self.x[self.cy > 0], self.x[self.cy < 0]
                    separated = upper.max() <= lower.min() or lower.max() <= upper.min()
                if separated:
                    raise ValueError("Separated limits do not constrain a finite ML slope")
            # Thresholds are usable as starting coordinates, never as detections.
            x, y = np.r_[x, self.x[~detected]], np.r_[y, self.y[~detected]]
            if x.size < 2 or np.ptp(x) == 0:
                raise ValueError("Two distinct x values are needed to identify a slope")
        pivot = x.mean()
        slope, offset = np.polyfit(x - pivot, y, 1)
        spread = max(np.std(y - slope * x), 0.1 * np.std(y), min_scatter, 1e-4)

        def objective(p):
            return -self.loglike(p[0] - p[1] * pivot, p[1], p[2])

        fit = minimize(objective, [offset, slope, spread], method="Nelder-Mead",
                       bounds=[(None, None), (None, None), (min_scatter, None)],
                       options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-8})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f"Linear likelihood optimization failed: {fit.message}")
        c, b, s = fit.x
        a = c - b * pivot
        # Near zero the likelihood depends on s² and can be numerically flat.
        # Confirm the boundary directly before reporting nonzero scatter.
        if s - min_scatter <= 1e-6 * max(1., spread):
            at_floor = self.loglike(a, b, min_scatter)
            if at_floor >= -fit.fun - 1e-10:
                return LineFit(method, a, b, min_scatter, at_floor, True)
            if min_scatter == 0 and not np.isfinite(at_floor) and s <= np.sqrt(np.finfo(float).eps)*spread:
                raise ValueError("Singular zero-scatter likelihood. Check errors or specify min_scatter")
        return LineFit(method, a, b, s, -fit.fun)

    def _bces(self, method):
        # Akritas & Bershady (1996), equations 8–10. All lines are reported
        # as y(x), including the inverted X|Y estimate.
        x, y = self.x - self.x.mean(), self.y - self.y.mean()
        vx, vy = np.mean(x*x - self.vx), np.mean(y*y - self.vy)
        cov = np.mean(x*y - self.cov)
        if method not in ("bces_yx", "bces_xy", "bces_bisector", "bces_orthogonal"):
            raise ValueError(f"Unknown regression method {method!r}")
        if vx <= 0 or (method != "bces_yx" and (vy <= 0 or cov == 0)):
            raise ValueError("BCES moments do not identify a finite slope")
        b = cov / vx
        if method == "bces_xy":
            b = vy / cov
        elif method == "bces_bisector":
            b = np.tan((np.arctan(b) + np.arctan(vy / cov)) / 2)
        elif method == "bces_orthogonal":
            b = np.tan(0.5 * np.arctan2(2 * cov, vx - vy))
        return LineFit(method, self.y.mean() - b*self.x.mean(), b)

    def _odr(self):
        # Minimize the squared Mahalanobis distance to the line, profiling
        # the intercept analytically at each angle. No intrinsic variance.
        if self.x.size < 2 or np.ptp(self.x) == 0 or (self.vy <= 0).any() or np.any(
                (self.vx > 0) & (self.cov**2 >= self.vx*self.vy)):
            raise ValueError("ODR needs distinct x, positive y errors and nonsingular covariances")

        def distance(angle, line=False):
            b = np.tan(angle)
            w = 1 / (self.vy + b*b*self.vx - 2*b*self.cov)
            d = self.y - b*self.x
            a = np.average(d, weights=w)
            return LineFit("odr", a, b) if line else np.sum(w*(d-a)**2)

        angles = np.linspace(-np.pi/2, np.pi/2, 181)
        distances = np.array([distance(angle) for angle in angles])
        if np.allclose(distances, distances[0], atol=0., rtol=1e-12):
            raise ValueError("ODR slope is unidentified")
        i = np.argmin(distances)
        fit = minimize_scalar(distance, bounds=(angles[max(0, i-1)], angles[min(i+1, 180)]),
                              method="bounded", options={"xatol": 1e-12})
        if not fit.success or abs(np.cos(fit.x)) < 1e-7:
            raise ValueError("ODR has no resolved finite minimum")
        return distance(fit.x, line=True)

    def posterior(self, intercept, slope, scatter, *, log_prior=None):
        """Evaluate a normalized 3D posterior grid with trapezoidal weights.

        Each axis is increasing. The default prior is uniform over the finite
        specified ranges in intercept, slope and linear scatter. A callable
        log_prior(a, b, s) can replace it. Check boundaries and resolution.
        """
        axes, log_widths = zip(*[_axis(v, k) for v, k in
            [(intercept, "intercept"), (slope, "slope"), (scatter, "scatter")]])
        a, b, s = np.meshgrid(*axes, indexing="ij", sparse=True)
        ll = self.loglike(a, b, s)
        lp = 0. if log_prior is None else np.broadcast_to(_log_values(log_prior(a, b, s)), ll.shape)
        log_volume = sum(np.meshgrid(*log_widths, indexing="ij", sparse=True))
        log_w = ll + lp + log_volume
        if not np.isfinite(log_w.max()):
            raise ValueError("Posterior grid must have finite support")
        return RelationPosterior(self, axes, ll, np.exp(log_w - logsumexp(log_w)))


@dataclass
class RelationPosterior:
    """Discrete posterior masses in (intercept, slope, scatter) order."""

    relation: LinearRelation
    axes: tuple
    loglike: np.ndarray
    weights: np.ndarray

    def summary(self, probabilities=(.16, .5, .84)):
        """Marginal inverse-CDF quantiles and endpoint masses in table metadata."""
        q = np.atleast_1d(_array(probabilities, "probabilities"))
        if q.ndim != 1 or q.min() < 0 or q.max() > 1:
            raise ValueError("Expected probabilities in [0, 1]")
        table = Table({"probability": q})
        for i, name in enumerate(("intercept", "slope", "scatter")):
            mass = self.weights.sum(axis=tuple(j for j in range(3) if j != i))
            table.meta[name + "_edge_mass"] = mass[[0, -1]].tolist()
            cdf = np.cumsum(mass[mass > 0])
            table[name] = self.axes[i][mass > 0][np.searchsorted(cdf, q * cdf[-1])]
        return table

    def _draw(self, rng, size):
        if not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("Prediction size must be a positive integer")
        idx = rng.choice(self.weights.size, size=size, p=self.weights.ravel())
        return tuple(axis[i, None] for axis, i in zip(self.axes, np.unravel_index(idx, self.weights.shape)))

    def predict(self, x, *, size=1000, seed=None, intrinsic=True):
        """Draw latent y at specified true x, shape (size, n_x), with optional scatter."""
        rng = np.random.default_rng(seed)
        a, b, s = self._draw(rng, size)
        x = np.atleast_1d(_array(x, "x"))
        if x.ndim != 1:
            raise ValueError("Expected scalar or 1D prediction coordinates")
        mean = a + b * x
        return mean + s * rng.standard_normal(mean.shape) if intrinsic else mean

    def predictive_check(self, *, size=1000, seed=None, detection_floor=None, saturation=None):
        """Replicate measured y given measured x and compare minus twice log likelihood.

        For censored data supply the measurement thresholds for every row,
        including detections. A value below detection_floor yields an upper
        limit, a value above saturation a lower limit. Returns observed and
        replicated discrepancies and the posterior predictive tail fraction.
        """
        data = self.relation
        if data.sources or data.cx.any():
            raise ValueError("A measurement model is required for joint sources or censored x")
        lo = -np.inf if detection_floor is None else np.broadcast_to(detection_floor, data.y.shape)
        hi = np.inf if saturation is None else np.broadcast_to(saturation, data.y.shape)
        if (not np.all(lo < hi) or np.any(data.y < lo) or np.any(data.y > hi)
                or np.any((data.cy == 1) & (data.y != lo))
                or np.any((data.cy == -1) & (data.y != hi))):
            raise ValueError("Supply thresholds consistent with every detection and limit")
        rng = np.random.default_rng(seed)
        mean, var = data._conditional_y(*self._draw(rng, size))
        y = mean + np.sqrt(var)*rng.standard_normal(mean.shape)
        flags = (y < lo).astype(int) - (y > hi).astype(int)
        observed = -2 * _observed_logpdf(data.y, mean, var, data.cy).sum(axis=1)
        replicated = -2 * _observed_logpdf(np.clip(y, lo, hi), mean, var, flags).sum(axis=1)
        return dict(observed=observed, replicated=replicated,
                    tail_fraction=float(np.mean(replicated >= observed)))
