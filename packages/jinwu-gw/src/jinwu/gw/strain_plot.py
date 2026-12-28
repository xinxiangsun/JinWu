"""Matplotlib figures from strain and matched-filter products. No data access."""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter
from jinwu.plotting.plotstyle import get_style, paper_figsize, series_style, set_plot_title, style_context


def _stack(n, title, xlabel, *, columns=1, height=2.08):
    fig, axes = plt.subplots(n, columns, squeeze=False, sharex=True, layout="constrained",
                             figsize=paper_figsize((11 if columns == 2 else 9.4, 1.0 + n * height)))
    set_plot_title(fig, title, weight="bold", fontsize=14)
    fig.supxlabel(xlabel, fontsize=11)
    for ax in axes.flat:
        ax.grid(axis="both", alpha=.18, linewidth=.6)
        ax.tick_params(direction="in", top=True, right=True)
    return fig, axes


def _label(ax, text, color):
    ax.text(.018, .94, text, transform=ax.transAxes, va="top", ha="left",
            fontsize=11, weight="bold", color=color,
            bbox=dict(facecolor=ax.get_facecolor(), alpha=.88, lw=0, pad=2))


def _offset(time):
    return f"Time from GPS {time.gps:.6f}  (s)"


def _range(window, times):
    left, right = window.to_value(u.s)
    if not times[0] <= left < right <= times[-1] + (times[1] - times[0]):
        raise ValueError("plot window must lie inside the data")
    return left, right


@style_context()
def plot_strain(data, window):
    """Raw h(t) in each interferometer, preserving native sample times."""
    fig, axes = _stack(len(data.series), f"{data.name}   /   Calibrated strain", _offset(data.time))
    for i, (k, s) in enumerate(data.series.items()):
        ax = axes[i, 0]
        x = s.times.value - data.time.gps
        a, b = _range(window, x)
        use = (x >= a) & (x < b)
        ax.plot(x[use], s.value[use], lw=.9, color=series_style(i)["color"])
        ax.set_xlim(a, b)
        ax.set_ylabel(k + "   $h(t)$")
    return fig


@style_context()
def plot_asd(data, spectra):
    """Plot the same one-sided amplitude spectra used for whitening."""
    fig, ax = plt.subplots(figsize=paper_figsize((9.4, 4.8)), layout="constrained")
    for i, (key, series) in enumerate(spectra.items()):
        freq = series.frequencies.value
        keep = (freq >= 10) & (freq <= 1024)
        style = series_style(i)
        ax.loglog(freq[keep], series.value[keep], lw=.85, color=style["color"], label=key)
    ax.grid(which="both", alpha=.2, lw=.6)
    ax.set(xlabel="Frequency (Hz)", ylabel=r"Strain ASD  [Hz$^{-1/2}$]", xlim=(10, 1024))
    set_plot_title(ax, f"{data.name}   /   Off-source noise", weight="bold", pad=10)
    ax.legend(ncol=len(spectra))
    return fig


def _q_mesh(ax, s, gps, norm):
    f = s.frequencies.value
    edges = np.geomspace(f[0] / np.sqrt(f[1] / f[0]), f[-1] * np.sqrt(f[-1] / f[-2]), len(f) + 1)
    x = s.t0.value - gps + (np.arange(len(s) + 1) - .5) * s.dt.value
    ax.grid(False)
    mesh = ax.pcolormesh(x, edges, np.maximum(s.value.T, 0.), cmap="inferno", norm=norm, rasterized=True)
    ax.set_yscale("log")
    ax.set_yticks([v for v in (16, 32, 64, 128, 256, 512, 1024) if f[0] <= v <= f[-1]])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    return mesh


@style_context()
def plot_qtransform(data, spectra):
    """Show GWpy Q energy, with a common normalization for all sites."""
    from matplotlib.colors import PowerNorm

    fig, axes = _stack(len(spectra), f"{data.name}   /   Q transform", _offset(data.time), height=2.45)
    # GWpy interpolates tile energies with splines. Clamp negative overshoot only in the display.
    peak = max(float(np.max(s.value)) for s in spectra.values())
    norm = PowerNorm(.64, vmin=0., vmax=peak)
    for i, (key, s) in enumerate(spectra.items()):
        ax = axes[i, 0]
        mesh = _q_mesh(ax, s, data.time.gps, norm)
        ax.set_ylabel("Frequency (Hz)")
        ax.text(.016, .93, f"{key}    Q = {s.q:.1f}", transform=ax.transAxes, color="white", va="top",
                weight="bold", bbox=dict(facecolor="#11091b", alpha=.77, lw=0, pad=3))
    fig.colorbar(mesh, ax=list(axes.flat), pad=.015, aspect=32, label="Normalized energy")
    return fig


@style_context()
def plot_waveforms(match, window):
    """Show detector strain and the unscaled PE projection with identical filtering."""
    colors = get_style()["palette"]
    low, high = match.display_band.to_value(u.Hz)
    fig, axes = _stack(len(match.snr), f"{match.name}   /   Whitened strain   ·   {low:g}–{high:g} Hz",
                       _offset(match.time), columns=2, height=2.25)
    axes[0, 0].set_title("Data", color=colors["data"], loc="left", pad=8)
    axes[0, 1].set_title("Residual", loc="left", pad=8)
    axes[0, 0].set_title("Template   ·   " + match.label, loc="right", fontsize=10, color=colors["model"], pad=8)
    limit = 0.
    for i, (key, s) in enumerate(match.data_white.items()):
        ax, right = axes[i]
        t = s.times.value - match.time.gps
        a, b = _range(window, t)
        use = (t >= a) & (t <= b)
        x, y, h = t[use], s.value[use], match.model_white[key].value[use]
        ax.plot(x, y, color=colors["data"], lw=1.)
        ax.plot(x, h, color=colors["model"], lw=1.55)
        right.plot(x, y - h, color=colors["text"], lw=.95)
        ax.set_ylabel("Whitened strain")
        limit = max(limit, np.abs([y, h, y - h]).max())
        when = match.reference.gps - match.time.gps + match.delays[key].to_value(u.s)
        for panel in (ax, right):
            _label(panel, key, colors["text"])
            if a < when < b:
                panel.axvline(when, ls=":", color=colors["muted"], lw=.9)
            panel.set_xlim(a, b)
    for ax in axes.flat:
        ax.set_ylim(-1.18 * limit, 1.18 * limit)
    return fig


@style_context()
def plot_snr(match, window):
    """Common geocentric lag, zero at the selected sample. Each site retains its own delay."""
    colors = get_style()["palette"]
    f1, f2 = match.band.to_value(u.Hz)
    fig, axes = _stack(len(match.snr) + 1, f"{match.name}   /   Matched filter   ·   {f1:g}–{f2:g} Hz",
                       f"Geocentric lag from GPS {match.reference.gps:.6f}  (ms)", height=1.58)
    t = match.lags.to_value(u.s)
    a, b = _range(window, t)
    use = (t >= a) & (t <= b)
    j = match.peak_index
    lines = {"Network": match.network, **match.snr}
    for i, (k, z) in enumerate(lines.items()):
        ax = axes[i, 0]
        color = colors["text"] if i == 0 else series_style(i - 1)["color"]
        y = np.abs(z)
        half = match.search.to_value(u.ms)
        ax.axvspan(-half, half, color=colors["muted"], alpha=.085, lw=0, zorder=-1)
        ax.plot(1000 * t[use], y[use], lw=1.65 if i == 0 else 1.3, color=color)
        ax.set(xlim=(a * 1000, b * 1000), ylim=(0, max(5, 1.21 * y[use].max())), ylabel="SNR")
        _label(ax, k, color)
        if use[j]:
            ax.axvline(1000 * t[j], ls=":", color=colors["muted"], lw=.9)
            ax.scatter(1000 * t[j], y[j], s=30, zorder=4, color=color, edgecolor="white", linewidth=.7)
            ax.text(.982, .92, f"{y[j]:.2f}", va="top", ha="right", transform=ax.transAxes, color=color,
                    weight="bold", fontsize=12, bbox=dict(facecolor=ax.get_facecolor(), alpha=.88, lw=0, pad=2))
    return fig


@style_context()
def plot_summary(match, qscans, window):
    """Plot the same physical waveform and common-lag statistic as the detailed figures."""
    from matplotlib.colors import PowerNorm

    if qscans.keys() != match.snr.keys() or any(
        not s.span[0] <= match.time.gps < s.span[1] for s in qscans.values()
    ):
        raise ValueError("time-frequency maps must cover the same event and detectors")
    colors = get_style()["palette"]
    sites = tuple(match.snr)
    n = len(sites)
    width = max(11, 4.55 * n)
    fig = plt.figure(figsize=paper_figsize((width, 8.8)), layout="constrained")
    layout = fig.add_gridspec(3, n, height_ratios=(1., 1.1, .95))
    j = match.peak_index
    set_plot_title(fig, f"{match.name}     /     {match.label}     ·     Network SNR  {match.network[j]:.2f}",
                   weight="bold", fontsize=14)
    norm = PowerNorm(.64, vmin=0., vmax=max(float(s.value.max()) for s in qscans.values()))
    scale = 0
    waves, images = [], []
    for i, k in enumerate(sites):
        ax = fig.add_subplot(layout[0, i])
        s = match.data_white[k]
        t = s.times.value - match.time.gps
        a, b = _range(window, t)
        use = (t >= a) & (t <= b)
        y, h = s.value[use], match.model_white[k].value[use]
        scale = max(scale, np.abs([y, h]).max())
        ax.plot(t[use], y, color=colors["data"], lw=.95, label="Data")
        ax.plot(t[use], h, color=colors["model"], lw=1.5, label="Template")
        ax.set_xlim(a, b)
        ax.set_title(k, loc="left", fontsize=13, weight="bold")
        ax.set_title(f"SNR  {abs(match.snr[k][j]):.2f}", loc="right", fontsize=11)
        ax.grid(alpha=.2, lw=.6)
        ax.set_xlabel("Time from trigger (s)")
        if i == 0:
            lo, hi = match.display_band.to_value(u.Hz)
            ax.set_ylabel(f"Whitened strain\n{lo:g}–{hi:g} Hz")
            ax.legend(loc="upper left", ncol=2, fontsize=9, handlelength=1.5, columnspacing=1.2)
        waves.append(ax)
        ax = fig.add_subplot(layout[1, i])
        mesh = _q_mesh(ax, qscans[k], match.time.gps, norm)
        ax.set_xlabel("Time from trigger (s)")
        if i == 0:
            ax.set_ylabel("Frequency (Hz)")
        ax.text(.035, .935, f"{k}    Q = {qscans[k].q:.1f}", transform=ax.transAxes, va="top",
                fontsize=10, color="white", weight="bold",
                bbox=dict(facecolor="#11091b", alpha=.8, lw=0, pad=2))
        images.append(ax)
    for ax in waves:
        ax.set_ylim(-1.2 * scale, 1.33 * scale)
    fig.colorbar(mesh, ax=images, orientation="horizontal", location="bottom", aspect=60,
                 shrink=.55, pad=.04, label="Normalized Q energy")
    ax = fig.add_subplot(layout[2, :])
    ax.grid(alpha=.22, lw=.6)
    half = match.search.to_value(u.ms)
    ax.axvspan(-half, half, lw=0, color=colors["muted"], alpha=.09)
    ms = match.lags.to_value(u.ms)
    use = abs(ms) <= 70
    for i, k in enumerate(sites):
        ax.plot(ms[use], np.abs(match.snr[k][use]), label=k, color=series_style(i)["color"], lw=1.2)
    ax.plot(ms[use], match.network[use], label="Network", color=colors["text"], lw=1.9)
    ax.scatter(ms[j], match.network[j], color=colors["text"], edgecolor="white", zorder=4)
    ax.legend(loc="upper right", ncol=2, handlelength=1.8, columnspacing=1.1, fontsize=10)
    lo, hi = match.band.to_value(u.Hz)
    top = max(match.network[use].max(), *(np.abs(s[use]).max() for s in match.snr.values()))
    ax.set(xlim=(-70, 70), ylim=(0, top * 1.12),
           ylabel=f"Matched-filter SNR\n{lo:g}–{hi:g} Hz",
           xlabel=f"Geocentric lag from GPS {match.reference.gps:.6f}  (ms)")
    return fig
