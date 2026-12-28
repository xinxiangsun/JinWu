"""Read one official PESummary analysis at a time without deserializing objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from jinwu.utils.provenance import sha256_file

_DEFAULT = ("mass_1_source", "mass_2_source", "chirp_mass_source", "chi_eff",
            "luminosity_distance", "theta_jn", "redshift")
_UNITS = {**dict.fromkeys(("mass_1", "mass_2", "chirp_mass", "total_mass", "final_mass"), u.Msun),
          **dict.fromkeys(("psi", "theta_jn", "ra", "dec", "tilt_1", "tilt_2", "iota", "phase",
                          "phi_jl", "phi_12"), u.rad), "luminosity_distance": u.Mpc, "geocent_time": u.s}


def _number(group, key):
    value = np.asarray(group[key][()]).item()
    return value.decode() if isinstance(value, bytes) else value


@dataclass(frozen=True)
class GWPosterior:
    """One equal-weight LVK posterior. Samples retain the official field names and units.

    Masses are in solar masses (detector frame unless suffixed _source),
    times in GPS seconds, distances in Mpc and angles in radians.
    The sample of highest stored log likelihood is not an optimizer result.
    """

    path: Path
    sha256: str
    label: str
    labels: tuple[str, ...]
    samples: np.ndarray
    waveform: dict

    @property
    def max_likelihood_index(self):
        """Row with the largest finite log_likelihood within this analysis."""
        if "log_likelihood" not in self.samples.dtype.names:
            raise ValueError("posterior lacks log_likelihood")
        ll = self.samples["log_likelihood"]
        if not np.any(np.isfinite(ll)):
            raise ValueError("no finite posterior log_likelihood")
        return int(np.argmax(np.where(np.isfinite(ll), ll, -np.inf)))

    def summary(self, parameters=None, *, level=0.9):
        """Return a table with median and equal-tail lower/upper bounds at fractional level."""
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        keys = parameters if parameters is not None else [p for p in _DEFAULT if p in self.samples.dtype.names]
        if isinstance(keys, str):
            keys = (keys,)
        rows = []
        for name in keys:
            values = self.samples[name]
            if not np.isfinite(values).all() or not np.isrealobj(values):
                raise ValueError(f"non-finite or complex samples for {name}")
            lo, median, hi = np.quantile(values, [(1 - level) / 2, .5, (1 + level) / 2])
            unit = _UNITS.get(name.removesuffix("_source"), "")
            rows.append((name, str(unit), median, lo, hi))
        if not rows:
            raise ValueError("provide posterior parameter names from samples.dtype.names")
        return Table(rows=rows, names=("parameter", "unit", "median", "lower", "upper"),
                     meta=dict(label=self.label, level=level, samples=len(self.samples), sha256=self.sha256))

    def corner(self, parameters=("mass_1_source", "mass_2_source", "luminosity_distance", "theta_jn"),
               **kwargs):
        """Plot selected parameters in their native units. Return a corner Figure."""
        import corner

        from jinwu.plotting.plotstyle import corner_kwargs, style_context

        table = self.summary(parameters)
        labels = {"mass_1_source": r"$m_1^\mathrm{src}\ (M_\odot)$",
                  "mass_2_source": r"$m_2^\mathrm{src}\ (M_\odot)$",
                  "chirp_mass_source": r"$\mathcal{M}^\mathrm{src}\ (M_\odot)$",
                  "chirp_mass": r"$\mathcal{M}^\mathrm{det}\ (M_\odot)$",
                  "total_mass_source": r"$M^\mathrm{src}\ (M_\odot)$",
                  "mass_ratio": r"$q=m_2/m_1$",
                  "luminosity_distance": r"$D_L$ (Mpc)", "theta_jn": r"$\theta_{JN}$ (rad)",
                  "chi_eff": r"$\chi_\mathrm{eff}$"}
        kwargs.setdefault("labels", [labels.get(k, k + (f" [{s}]" if s else ""))
                                     for k, s in zip(table["parameter"], table["unit"])])
        with style_context():
            style = corner_kwargs()
            style["data_kwargs"].update(ms=2, alpha=.075)
            return corner.corner(np.column_stack([self.samples[k] for k in table["parameter"]]),
                                 **(style | kwargs))


def read_posterior(path, *, label=None):
    """Read an LVK PESummary HDF5 posterior, e.g. GWTC-2.1 or GWTC-5.0.

    Pass the exact analysis label for mixed samples or another waveform.
    The default uses the unique IMRPhenomXPHM analysis (including SpinTaylor),
    or the only available analysis. Ambiguous files require an explicit label.
    """
    import h5py

    path = Path(path).expanduser().resolve()
    with h5py.File(path, "r") as f:
        labels = tuple(k for k, g in f.items() if isinstance(g, h5py.Group) and "posterior_samples" in g)
        if label is None:
            choices = labels if len(labels) == 1 else [
                k for k in labels if k.split(":")[-1] in ("IMRPhenomXPHM", "IMRPhenomXPHM-SpinTaylor")
            ]
            if len(choices) == 1:
                label = choices[0]
        if label not in labels:
            raise ValueError(f"select a PESummary posterior label from {labels!r}")
        analysis = f[label]
        samples = analysis["posterior_samples"][()]
        if samples.ndim != 1 or not len(samples) or not samples.dtype.names:
            raise ValueError("expected nonempty structured posterior samples")
        for k in ("weights", "weight", "log_weight", "log_weights"):
            if k in analysis or k in samples.dtype.names:
                raise ValueError("weighted posterior requires explicit resampling")
        meta = analysis.get("meta_data/meta_data", {})
        wave = {k: _number(meta, k) for k in ("approximant", "f_ref", "f_low", "f_start", "f_final", "duration")
                if k in meta and isinstance(meta[k], h5py.Dataset)}
        flags = meta.get("approximant_flags", {})
        wave["flags"] = {k: _number(flags, k) for k in flags}
        args = analysis.get("meta_data/other/likelihood/waveform_arguments", {})
        for k in ("pn_amplitude_order", "pn_phase_order", "pn_spin_order", "pn_tidal_order"):
            if k in args:
                wave["flags"][k] = _number(args, k)
    samples.setflags(write=False)
    return GWPosterior(path, sha256_file(path), label, labels, samples, wave)
