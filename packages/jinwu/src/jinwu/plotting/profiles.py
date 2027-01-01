"""Diagnostic views of sampled spectral likelihoods. No fitting or file I/O."""

from __future__ import annotations

import numpy as np

from .plotstyle import format_log_axis, get_style, resolve_layout, style_context

_LABELS = {
    "alpha": r"$\alpha$", "beta": r"$\beta$", "photon_index": r"$\Gamma$",
    "gamma1": r"$\Gamma_1$", "gamma2": r"$\Gamma_2$",
    "e0": r"$E_0$ (keV)", "epeak": r"$E_{\mathrm{p,obs}}$ (keV)",
    "ecut": r"$E_{\mathrm{cut}}$ (keV)", "ebreak": r"$E_{\mathrm{break}}$ (keV)",
}


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        with style_context():
            _, ax = plt.subplots(**resolve_layout("single")["figure_kwargs"])
    return ax


def _coordinate(ax, axis, name, values):
    if name.startswith("e"):
        getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}lim")(values[0], values[-1])
    getattr(ax, f"set_{axis}label")(_LABELS[name])
    if name.startswith("e"):
        format_log_axis(ax, axis)


def plot_limits(result, parameter="epeak", *, delta_stat=None, at=None, ax=None):
    """Show one profile. A shaded range touching a frame edge is open there."""
    name = parameter.lower()
    table = result.profile(name, at=at)
    x, y = result.grid[name], np.asarray(table["delta_stat"])
    ranges = () if delta_stat is None else result.limits(
        name, delta_stat=delta_stat, at=at, log=name.startswith("e"),
    )
    ax = _axes(ax)
    palette = get_style()["palette"]
    if delta_stat is not None:
        for left, right in ranges:
            lo = x[0] if left is None else getattr(left, "value", left)
            hi = x[-1] if right is None else getattr(right, "value", right)
            ax.axvspan(lo, hi, color=palette["net"], alpha=0.14, linewidth=0)
            if left is not None:
                ax.plot(lo, delta_stat, "o", color=palette["model"], zorder=4)
            if right is not None:
                ax.plot(hi, delta_stat, "o", color=palette["model"], zorder=4)
        ax.axhline(delta_stat, color=palette["model"], ls="--", lw=1.2, label=rf"$\Delta S={delta_stat:g}$")
    ax.plot(x, y, color=palette["data"], lw=1.7)
    _coordinate(ax, "x", name, x)
    ax.set_ylabel(r"$\Delta S$" if not at else r"$\Delta S$ (conditional)")
    span = max(float(y.max()), delta_stat or 0.0)
    span = span if span > 1e-7 else 1.0
    ax.set_ylim(-0.045 * span, 1.095 * span)
    if delta_stat is not None:
        ax.legend(frameon=False)
    return ax


def plot_contour(result, x="epeak", y="alpha", *, levels=(1., 4., 9.), at=None, ax=None):
    """Show a two-axis profile and requested contours that cross the grid."""
    x, y = x.lower(), y.lower()
    if x == y:
        raise ValueError("Choose two different scanned parameters")
    levels = np.atleast_1d(np.asarray(levels, dtype=float))
    if (levels.ndim != 1 or not len(levels) or not np.all(np.isfinite(levels))
            or np.any(levels <= 0) or np.any(np.diff(levels) <= 0)):
        raise ValueError("Contour levels must be finite, positive and increasing")
    surface = result._surface([y, x], at)
    drop = surface - surface.min()
    xx, yy = result.grid[x], result.grid[y]
    ax = _axes(ax)
    ax.grid(False)
    maximum = 1.15 * levels[-1]
    fill = ax.contourf(xx, yy, drop, levels=np.linspace(0, maximum, 65),
                       extend="max", cmap=get_style()["cmap"] + "_r")
    bar = ax.figure.colorbar(fill, ax=ax, pad=0.03)
    bar.set_label(r"$\Delta S$" if not at else r"$\Delta S$ (conditional)")
    bar.set_ticks([0, *levels], labels=["0", *(f"{v:g}" for v in levels)])
    visible = levels[levels < drop.max()]
    if visible.size:
        lines = ax.contour(xx, yy, drop, levels=visible, colors="white", linewidths=1.15)
        bar.add_lines(lines)
    ij = np.argwhere(drop <= 1e-7)
    if len(ij) == 1:
        i, j = ij[0]
        ax.plot(xx[j], yy[i], "o", ms=6, color=get_style()["palette"]["text"], mec="white", mew=1, clip_on=False)
    _coordinate(ax, "x", x, xx)
    _coordinate(ax, "y", y, yy)
    return ax
