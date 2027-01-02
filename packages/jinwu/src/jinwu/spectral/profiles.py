"""Response-folded likelihood scans with one shared nonnegative continuum amplitude."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import astropy.units as u
from astropy.table import MaskedColumn, QTable
import numpy as np

from jinwu.statistics.count_profile import _ProfileLikelihood
from jinwu.statistics.profiles import profile_intervals
from jinwu.utils._units import _values
from jinwu.utils.provenance import jsonable, write_ecsv

from .count_data import _observation_summary, _prepare_counts, _validate_interval
from .scan_inputs import _scan_spectra
from .shapes import _ENERGIES, _PARAMETERS, _photon_shape

_NORM = u.photon / (u.cm**2 * u.s * u.keV)
_TIE = 1e-7  # numerical tolerance in twice-log-likelihood drop, not a confidence cut


def _parameters(values, *, varying):
    result = {}
    for key, value in values.items():
        name = key.lower()
        if name in result:
            raise ValueError(f"Repeated parameter {name}")
        energy = name in _ENERGIES
        x = _values(value, u.keV if energy else u.one, name, positive=energy)
        if varying:
            if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
                raise ValueError(f"Grid {name} needs at least two strictly increasing values")
            result[name] = x.copy()
        else:
            if x.ndim:
                raise ValueError(f"Fixed parameter {name} must be scalar")
            result[name] = float(x)
    return result


def _validate_shape(model, grid, fixed):
    if model not in _PARAMETERS:
        raise ValueError(f"Choose a model from {tuple(_PARAMETERS)}")
    if not grid or grid.keys() & fixed.keys():
        raise ValueError("Provide a nonempty grid and keep scanned and fixed parameters separate")
    if (set(grid) | set(fixed)) not in _PARAMETERS[model]:
        raise ValueError(f"Invalid {model} parameters. Expected one of {_PARAMETERS[model]}")
    p = {**grid, **fixed}
    if model == "grbm":
        if np.min(p["alpha"]) <= np.max(p["beta"]):
            raise ValueError("Band requires alpha > beta throughout the grid")
        if "epeak" in p and (np.min(p["alpha"]) <= -2 or np.max(p["beta"]) >= -2):
            raise ValueError("Band epeak requires alpha > -2 and beta < -2 throughout the grid")
    if model == "cutoffpl" and "epeak" in p and np.max(p["photon_index"]) >= 2:
        raise ValueError("cutoffpl epeak requires photon_index < 2 throughout the grid")


@dataclass(frozen=True, slots=True, eq=False)
class ProfileScan:
    """A sampled likelihood surface, with shape axes in grid insertion order.

    Energy coordinates are observer-frame keV. The amplitude is the model
    coefficient in photons cm^-2 s^-1 keV^-1. Statistic is twice the drop
    from a saturated count model, with Gaussian measurements at their means.
    """

    model: str
    grid: dict[str, np.ndarray]
    fixed: dict[str, float]
    statistic: np.ndarray
    amplitude: np.ndarray
    metadata: dict

    def __post_init__(self):
        _validate_shape(self.model, self.grid, self.fixed)
        shape = tuple(len(v) for v in self.grid.values())
        for data in self.statistic, self.amplitude:
            if (np.ma.is_masked(data) or data.shape != shape
                    or not np.all(np.isfinite(data)) or np.any(data < 0)):
                raise ValueError("Expected one finite nonnegative statistic and amplitude per point")

    def __repr__(self) -> str:
        sizes = {name: len(values) for name, values in self.grid.items()}
        return (f"ProfileScan(model={self.model!r}, axis_sizes={sizes}, "
                f"fixed={self.fixed}, warnings={len(self.metadata.get('warnings', ()))})")

    @property
    def delta_stat(self):
        """Twice the log-likelihood drop relative to the best sampled shape."""
        return self.statistic - self.statistic.min()

    @property
    def best_fit(self):
        """Unique grid minimum, or None for ties or a zero source amplitude."""
        indices = np.argwhere(self.delta_stat <= _TIE)
        if len(indices) != 1:
            return None
        index = tuple(indices[0])
        norm = float(self.amplitude[index])
        if norm == 0:
            return None
        return {**self.fixed, **{k: float(v[i]) for (k, v), i in zip(self.grid.items(), index)},
                "norm": norm, "statistic": float(self.statistic[index])}

    @property
    def boundary(self):
        """Sides of each scanned axis touched by any tied global minimum."""
        minima = self.delta_stat <= _TIE
        return {
            name: tuple(label for j, label in [(0, "low"), (-1, "high")]
                        if np.any(np.take(minima, j, axis=i)))
            for i, name in enumerate(self.grid)
        }

    def _surface(self, axes, at=None):
        at = _parameters(at or {}, varying=False)
        if (len(set(axes)) != len(axes) or not set(axes) <= self.grid.keys()
                or not at.keys() <= self.grid.keys() - set(axes)):
            raise ValueError("Choose scanned axes and condition only on other scanned parameters")
        data = self.statistic
        names = list(self.grid)
        for name in self.grid:
            if name in axes:
                continue
            dim = names.index(name)
            if name in at:
                match = np.flatnonzero(np.isclose(self.grid[name], at[name], atol=0, rtol=1e-10))
                if match.size != 1:
                    raise ValueError(f"{name}={at[name]} must match exactly one sampled value")
                data = np.take(data, match[0], axis=dim)
            else:
                data = data.min(axis=dim)
            names.remove(name)
        return np.transpose(data, [names.index(k) for k in axes])

    def _axis(self, parameter, at):
        if parameter is not None:
            return parameter.lower()
        free = self.grid.keys() - {key.lower() for key in at or {}}
        if len(free) == 1:
            return next(iter(free))
        if "epeak" in free:
            return "epeak"
        raise ValueError(f"Specify a scanned parameter from {sorted(free)}")

    def profile(self, parameter=None, *, at=None):
        """Return a QTable profiling over all other sampled axes except those fixed by at.

        By default use the only free axis or epeak. A conditional slice
        uses its own minimum. The original statistic
        column retains the absolute fit difference between slices.
        local_minimum marks all members of minimum plateaus including
        one-sided minima at the edges, not independent detections.
        """
        name = self._axis(parameter, at)
        stat = self._surface([name], at)
        axis = self.grid[name]
        # A broad minimum can span several tied points. Flag the whole
        # plateau and let the caller see if it extends to an endpoint.
        starts = np.r_[0, np.flatnonzero(np.abs(np.diff(stat)) > _TIE) + 1]
        groups = np.minimum.reduceat(stat, starts)
        local = (groups < np.r_[np.inf, groups[:-1]]) & (groups < np.r_[groups[1:], np.inf])
        return QTable({
            name: axis * u.keV if name in _ENERGIES else axis,
            "statistic": stat, "delta_stat": stat - stat.min(),
            "local_minimum": np.repeat(local, np.diff(np.r_[starts, len(stat)])),
        }, meta={"model": self.model, "fixed": self.fixed, "at": _parameters(at or {}, varying=False)})

    def limits(self, parameter=None, *, delta_stat, at=None, log=False):
        """Return every allowed interval at an explicit drop. Open ends are None."""
        name = self._axis(parameter, at)
        table = self.profile(name, at=at)
        return profile_intervals(table[name], table["delta_stat"], delta_stat, log=log)

    def limits_by(self, parameter="epeak", *, by="alpha", delta_stat, at=None, log=False):
        """Tabulate conditional intervals versus a second scanned parameter.

        Each slice uses its own minimum. The delta_from_global column gives
        its penalty relative to the full grid minimum. Disjoint intervals
        occupy separate rows and unclosed ends are masked, never replaced
        by the grid extent. Energy columns carry keV.
        """
        name, by = parameter.lower(), by.lower()
        surface = self._surface([by, name], at)
        minimum = self.statistic.min()
        rows = []
        for coordinate, row in zip(self.grid[by], surface):
            drop = row - row.min()
            ranges = profile_intervals(self.grid[name], drop, delta_stat, log=log)
            for region, (lo, hi) in enumerate(ranges, 1):
                rows.append((coordinate, region, lo, hi, row.min() - minimum))
        table = QTable(meta={
            "model": self.model, "parameter": name, "by": by, "delta_stat": float(delta_stat),
            "reference": "conditional", "log_interpolation": bool(log), "fixed": self.fixed,
            "at": _parameters(at or {}, varying=False),
        })
        coordinate, region, lower, upper, penalty = zip(*rows)
        table[by] = np.asarray(coordinate) * u.keV if by in _ENERGIES else coordinate
        table["region"] = region
        for key, values in (("lower", lower), ("upper", upper)):
            table[key] = MaskedColumn(
                [np.nan if x is None else x for x in values], mask=[x is None for x in values],
                unit=u.keV if name in _ENERGIES else None,
            )
        table["delta_from_global"] = penalty
        return table

    def plot(self, *, delta_stat=None, at=None, ax=None):
        """Plot one free axis as a profile or two as a contour, without refitting.

        Supply one positive delta_stat for a common threshold. For more
        dimensions, take a slice with at or choose axes in plot_limits or
        plot_contour. An energy axis is preferentially drawn horizontally.
        """
        fixed = {key.lower() for key in at or {}}
        axes = [key for key in self.grid if key not in fixed]
        if len(axes) == 1:
            return self.plot_limits(axes[0], delta_stat=delta_stat, at=at, ax=ax)
        if len(axes) == 2:
            x, y = sorted(axes, key=lambda key: key not in _ENERGIES)
            options = {} if delta_stat is None else {"levels": (delta_stat,)}
            return self.plot_contour(x, y, at=at, ax=ax, **options)
        raise ValueError("Leave one or two scanned axes free, or use plot_limits or plot_contour")

    def plot_limits(self, parameter=None, *, delta_stat=None, at=None, ax=None):
        """Plot a profile, interpolating energy crossings on the displayed log axis."""
        from jinwu.plotting.profiles import plot_limits
        return plot_limits(self, self._axis(parameter, at), delta_stat=delta_stat, at=at, ax=ax)

    def plot_contour(self, x="epeak", y="alpha", *, levels=(1., 4., 9.), at=None, ax=None):
        """Plot the two-dimensional profile at explicit delta-statistic levels."""
        from jinwu.plotting.profiles import plot_contour
        return plot_contour(self, x, y, levels=levels, at=at, ax=ax)

    def to_table(self):
        """Return one row per grid point, preserving units and input provenance."""
        table = QTable()
        for name, a in zip(self.grid, np.meshgrid(*self.grid.values(), indexing="ij")):
            table[name] = a.ravel() * u.keV if name in _ENERGIES else a.ravel()
        table["norm"] = self.amplitude.ravel() * _NORM
        table["statistic"] = self.statistic.ravel()
        table["delta_stat"] = self.delta_stat.ravel()
        table.meta = {"model": self.model, "axes": list(self.grid), "fixed": self.fixed,
                      "provenance": json.dumps(jsonable(self.metadata), allow_nan=False)}
        return table

    def write(self, path, *, overwrite=False):
        """Save the entire grid and provenance to ECSV without replacing existing work by default."""
        path = Path(path).expanduser()
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        return write_ecsv(path, self.to_table())

    @classmethod
    def read(cls, path):
        """Load an ECSV scan and verify its Cartesian order and derived drops."""
        table = QTable.read(Path(path).expanduser(), format="ascii.ecsv")
        meta = table.meta
        if any(np.ma.is_masked(column) for column in table.columns.values()):
            raise ValueError("Missing values in saved scan")
        grid = _parameters({k: np.unique(table[k]) for k in meta["axes"]}, varying=True)
        shape = tuple(map(len, grid.values()))
        if len(table) != np.prod(shape):
            raise ValueError("Incomplete Cartesian scan")
        for k, v in zip(grid, np.meshgrid(*grid.values(), indexing="ij")):
            target = v.ravel() * u.keV if k in _ENERGIES else v.ravel()
            if not np.all(table[k] == target):
                raise ValueError("Out-of-order or repeated scan rows")
        result = cls(meta["model"], grid, _parameters(meta["fixed"], varying=False),
                     np.asarray(table["statistic"]).reshape(shape),
                     table["norm"].to_value(_NORM).reshape(shape), json.loads(meta["provenance"]))
        if not np.allclose(table["delta_stat"], result.delta_stat.ravel(), rtol=1e-12, atol=1e-12):
            raise ValueError("Inconsistent likelihood drops in saved scan")
        return result


def scan(
    spectra, *, model="grbm", interval=None, transmission=None, bin_transmission=None,
    arf_mode="bin", quadrature_order=8, **parameters,
) -> ProfileScan:
    """扫描能谱参数。标量固定参数，递增数组定义扫描轴。

    Parameters
    ----------
    spectra : PreparedSpectrum, PreparedJointSpectrum, ScanSpectrum or sequence
        可以直接传入 ``jw.spectrum`` 的结果。联合扫描的计数谱应独立，
        具有相同的源谱形和归一化。先确认时间覆盖与交叉定标。
    model : str
        默认 Band 谱（``"grbm"`` 或 ``"band"``）。每种谱形都要给全参数。
    interval : pair of floats, optional
        记录共同的起止时刻（秒）。不会切分事件，也不会替换各谱的曝光。
    transmission, bin_transmission : callable, optional
        固定透射率，按积分节点或入射能量箱给出，二选一。默认不加吸收。
    arf_mode, quadrature_order : optional
        有效面积的处理方式与逐能箱积分阶数，详见 ``profile_scan``。
    **parameters
        能量按观测者系 keV 或能量 Quantity 给出。至少一个参数是严格递增数组，
        轴顺序与关键字顺序一致。Band 用 ``alpha``、``beta`` 及 ``epeak`` 或 ``e0``。
        ``cutoffpl`` 用 ``photon_index`` 及 ``epeak`` 或 ``ecut``。
        ``powerlaw`` 用 ``photon_index``。``bknpower`` 用 ``gamma1``、``gamma2``、``ebreak``。

    Returns
    -------
    ProfileScan
        每个网格点重新优化共享的非负归一化。先看 ``best_fit``、``boundary`` 和
        ``metadata["warnings"]``。``limits`` 的端点为 ``None`` 表示该侧未闭合。
        统计量差阈值须显式选择，不自动换算成置信度。

    Examples
    --------
    对已准备的 ``spec`` 固定两个指数，仅扫描谱峰能量。将 ``alpha`` 也换成
    递增数组即可做二维扫描。

    .. code-block:: python

        import numpy as np
        import jinwu as jw

        result = jw.scan(spec, alpha=-1.8, beta=-2.3, epeak=np.geomspace(0.1, 3000, 161))
        print(result.best_fit, result.boundary)
        print(result.limits(delta_stat=2.706, log=True))
    """
    model = model.lower()
    if model == "band":
        model = "grbm"
    if model not in _PARAMETERS:
        raise ValueError(f"Choose a model from {tuple(_PARAMETERS)} or 'band'")
    allowed = set().union(*_PARAMETERS[model])
    grid, fixed = {}, {}
    for key, value in parameters.items():
        if key.lower() not in allowed:
            raise ValueError(f"Unknown {model} parameter {key!r}. Choose from {sorted(allowed)}")
        if np.isscalar(value) or getattr(value, "ndim", None) == 0:
            fixed[key] = value
        else:
            grid[key] = value
    if not grid:
        raise ValueError("Pass at least one array to scan, for example epeak=[1, 10, 100]")
    return profile_scan(
        spectra, grid=grid, fixed=fixed, model=model, interval=interval,
        transmission=transmission, bin_transmission=bin_transmission,
        arf_mode=arf_mode, quadrature_order=quadrature_order,
    )


def profile_scan(
    spectra, *, grid, fixed=None, model="grbm", interval=None, transmission=None,
    bin_transmission=None, arf_mode="bin", quadrature_order=8,
) -> ProfileScan:
    """Profile a shared nonnegative normalization over a grid of spectral shapes.

    spectra
        One ScanSpectrum, PreparedSpectrum, PreparedJointSpectrum, or a sequence
        of these. Use independent data with the same source spectrum and
        normalization. Time alignment and cross-calibration are caller choices.
        Prepared products use the source PHA grouping, good channels, BACKSCAL,
        live exposures and Poisson flags. Gaussian background errors are
        independent unless a ScanSpectrum specifies a covariance.
    grid, fixed
        Named, increasing arrays and fixed scalars. Energy parameters are
        observer-frame keV or energy Quantities. Shape parameters not requested
        in a projection are minimized over the supplied grid only.
    model
        grbm (alpha, beta and epeak or e0), cutoffpl (photon_index and
        ecut or epeak), powerlaw (photon_index) or bknpower (gamma1, gamma2,
        ebreak). The continuous Band shape uses a 100 keV pivot, including
        breaks below 1 keV. Other models use a 1 keV power-law coefficient.
    interval
        Optional common analysis window in seconds, recorded without slicing
        data or replacing live exposures.
    transmission
        Optional fixed multiplicative transmission. Called once per spectrum
        on the flat keV integration nodes. Must return values in [0, 1].
        No absorption or redshift correction is applied implicitly.
    bin_transmission
        Alternatively provide a fixed factor per incident-energy bin as
        a function of two arrays (lower_keV, upper_keV). This follows
        the bin convention of XSPEC multiplicative components.
    arf_mode
        Bin means use matching ARF/RMF grids. Choose "interpolate" to
        recover the older node-wise area interpolation on different grids.
    quadrature_order
        Number of Gauss-Legendre nodes per incident-energy bin.

    Returns a ProfileScan. Its drops describe a finite sampled surface, without
    converting thresholds to significance or calibrating boundary coverage.
    """
    model = model.lower()
    grid = _parameters(grid, varying=True)
    fixed = _parameters(fixed or {}, varying=False)
    _validate_shape(model, grid, fixed)
    interval = None if interval is None else _validate_interval(_values(interval, u.s, "interval"))
    shape = tuple(len(x) for x in grid.values())
    statistic, amplitude = np.empty(shape), np.empty(shape)
    inputs = list(_scan_spectra(
        spectra, quadrature_order, arf_mode=arf_mode, transmission=transmission,
        bin_transmission=bin_transmission,
    ))
    terms = [spec.background_likelihood for spec, _, _ in inputs]
    notes, observations, prepared = [], [], []
    for index in np.ndindex(shape):
        parameters = {**fixed, **{k: float(x[i]) for (k, x), i in zip(grid.items(), index)}}
        density = _photon_shape(model, parameters)
        templates = [response.fold(density) for _, response, _ in inputs]
        if not prepared:
            for (spec, response, band), template in zip(inputs, templates):
                item = _prepare_counts(
                    spec.observation, template, likelihood=spec.background_likelihood,
                    fractional_systematic=spec.fractional_background_systematic,
                    warnings_list=notes, allow_zero_template=True,
                )
                prepared.append(item)
                summary = _observation_summary(item, fixed_shape=False)
                summary.update(
                    energy_band_keV=list(band), background_likelihood=spec.background_likelihood,
                    fractional_background_systematic=spec.fractional_background_systematic,
                    response_folding="rsp" if spec.matrix_includes_area else "rmf_arf",
                    selected_channels=int(response.channel_mask.sum()),
                )
                observations.append(summary)
            data = prepared
        else:
            data = [replace(item, unit_source_counts=counts)
                    for item, counts in zip(prepared, templates)]
        try:
            fit = _ProfileLikelihood(data, terms).fit()
        except (RuntimeError, ValueError) as exc:
            exc.add_note(f"Spectral grid point {parameters}")
            raise
        statistic[index] = fit.fit_statistic
        amplitude[index] = fit.amplitude_mle

    if np.ptp(statistic) <= _TIE:
        notes.append("Flat likelihood on the grid. The spectral shape is not identified.")
    if np.any(amplitude[statistic <= statistic.min() + _TIE] == 0):
        notes.append("Zero source normalization at the minimum. Shape parameters are unidentified.")
    return ProfileScan(model, grid, fixed, statistic, amplitude, {
        "statistic": "profile_deviance", "amplitude": "shared_nonnegative",
        "energy_unit": "keV", "normalization_unit": str(_NORM),
        "pivot_keV": 100 if model == "grbm" else 1, "frame": "observer",
        "interval_s": None if interval is None else list(interval),
        "quadrature_order": int(quadrature_order), "observations": observations,
        "transmission": None if transmission is None else getattr(
            transmission, "__qualname__", type(transmission).__name__),
        "bin_transmission": None if bin_transmission is None else getattr(
            bin_transmission, "__qualname__", type(bin_transmission).__name__),
        "transmission_parameters": jsonable(getattr(
            transmission if bin_transmission is None else bin_transmission, "metadata", None)),
        "arf_mode": arf_mode, "warnings": notes,
    })
