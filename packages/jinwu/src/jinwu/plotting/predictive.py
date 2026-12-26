"""Count-space diagnostics with pointwise predictive envelopes."""

import numpy as np


def plot_count_predictions(record, *, label, path):
    """Draw counts, residuals and cumulative Q-Q for one spectrum in a PNG."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
    from jinwu.plotting.plotstyle import apply_style

    apply_style()
    edges = record["energy_keV"]
    lo, hi = edges.T
    x = (lo + hi) / 2
    on = record["on"]
    replicated = record["replicated_on"]
    expected = record["expected_on"]
    mean = expected.mean(axis=0)
    limits = np.quantile(replicated, [0.05, 0.95], axis=0, method="inverted_cdf")
    width = np.sqrt(mean + np.var(expected, axis=0))
    residual = np.divide(on - mean, width, out=np.full_like(mean, np.nan), where=width > 0)
    fig = plt.figure(figsize=(11, 5.2), layout="constrained")
    try:
        grid = fig.add_gridspec(2, 2, width_ratios=(1.6, 1), height_ratios=(2, 1))
        counts = fig.add_subplot(grid[0, 0])
        res = fig.add_subplot(grid[1, 0], sharex=counts)
        qq = fig.add_subplot(grid[:, 1])
        color, fill = "#00685b", "#bde1db"
        counts.bar(lo, limits[1] - limits[0], bottom=limits[0], width=hi - lo, align="edge",
                   color=fill, label="90% predictive")
        counts.hlines(mean, lo, hi, color=color, linewidth=1.6, label="Mean")
        counts.scatter(x, on, s=13, color="#28364c", zorder=4, label="Observed")
        counts.set(ylabel="ON counts / group", title=label)
        counts.legend(ncol=3, frameon=False, loc="upper center", fontsize=9)
        counts.margins(y=.23)
        res.axhline(0, color="0.6", lw=1)
        res.scatter(x, residual, color="#28364c", s=13)
        if lo.min() > 0:
            res.set_xscale("log")
            span = hi.max() / lo.min()
            if span < 4:
                res.xaxis.set_major_locator(MaxNLocator(nbins=5))
            elif span < 100:
                ticks = (1, 2, 3, 4, 5, 7) if span < 12 else (1, 2, 3, 5)
                res.xaxis.set_major_locator(LogLocator(subs=ticks))
            res.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            res.xaxis.set_minor_formatter(NullFormatter())
        counts.tick_params(which="both", labelbottom=False)
        res.set(xlabel="Energy (keV)", ylabel="Standardized\nresidual")
        cumulative = np.r_[0, np.cumsum(mean)]
        a, b = np.quantile(replicated.cumsum(axis=1), [0.05, 0.95], axis=0, method="inverted_cdf")
        qq.fill_between(cumulative, np.r_[0, a], np.r_[0, b], color=fill)
        qq.plot(cumulative, cumulative, "--", lw=1.2, color=color)
        qq.plot(cumulative, np.r_[0, on.cumsum()], color="#28364c", lw=1.6)
        qq.set(xlabel="Expected cumulative ON", ylabel="Observed cumulative ON", title="Cumulative Q–Q")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)
