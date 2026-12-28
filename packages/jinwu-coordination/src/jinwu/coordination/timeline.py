"""Plot time coverage supplied by an observer or a matching workflow."""

from collections.abc import Mapping, Sequence
from datetime import timezone
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num
from matplotlib.figure import Figure

from jinwu.gti import merge_gti
from jinwu.plotting.plotstyle import (
    apply_style,
    fit_panel_aspect,
    get_style,
    paper_figsize,
    resolve_layout,
    series_style,
    set_plot_title,
)
from jinwu.time import Time


def plot_coverage_timeline(
    windows: Mapping[str, Sequence[tuple[Time, Time]]],
    *,
    t0: Time | None = None,
    xmode: Literal["relative", "utc"] = "relative",
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    colors: Mapping[str, str] | None = None,
    title: str | None = "Observation coverage",
) -> tuple[Figure, Axes]:
    """Draw a timeline with one row per instrument and gaps between windows.

    Parameters
    ----------
    windows
        Instrument labels in top-to-bottom order, each mapped to a sequence
        of (start, end) pairs of scalar Astropy times. At least one label is
        required. An empty sequence leaves that instrument's row blank.
        Use intervals that already express the desired coverage, such as
        valid time intervals for a target.
    t0
        Trigger time, required in relative mode. Times in different formats
        and scales are aligned through Astropy.
    xmode
        "relative" plots elapsed seconds from t0. "utc" uses UTC date ticks.
        Use relative mode for endpoints within a leap second.
    ax
        Existing axes, optionally sharing a time axis in the same coordinates.
        Existing explicit x-limits are respected. Default creates a figure.
    figsize
        Size in inches when creating a figure. The default height follows the
        number of instrument rows, or the active JinWu paper layout.
    colors
        Optional instrument-to-color mapping, shared with plot_sky_coverage.
    title
        Heading of a standalone timeline outside paper mode. None omits it.

    Returns
    -------
    fig, ax
        Matplotlib figure and timeline axes.
    """
    if xmode not in ("relative", "utc"):
        raise ValueError("xmode must be 'relative' or 'utc'")
    if xmode == "relative" and (
        not isinstance(t0, Time) or not t0.isscalar or t0.mask
    ):
        raise ValueError("relative mode requires t0 as an unmasked scalar Time")
    if not isinstance(windows, Mapping) or not windows:
        raise ValueError("windows must be a mapping with at least one instrument")

    rows = {}
    for name, intervals in windows.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("instrument labels must be nonempty strings")
        boundaries = []
        for index, pair in enumerate(intervals, start=1):
            message = f"{name}, interval {index}: expected two unmasked scalar times"
            try:
                start, end = pair
            except (TypeError, ValueError):
                raise ValueError(message) from None
            if any(
                not isinstance(time, Time) or not time.isscalar or time.mask
                for time in (start, end)
            ):
                raise ValueError(message)
            boundaries.extend((start, end))
        if not boundaries:
            rows[name] = None
            continue

        times = Time(boundaries)
        invalid = times[1::2] <= times[::2]
        if invalid.any():
            index = invalid.argmax() + 1
            raise ValueError(f"{name}, interval {index}: end must be later than start")
        if xmode == "relative":
            coordinates = (times - t0).sec
        else:
            coordinates = date2num(times.utc.to_datetime(timezone=timezone.utc))
        starts, stops = merge_gti(coordinates[::2], coordinates[1::2], tol=0)
        rows[name] = list(zip(starts, stops - starts))

    apply_style()
    palette = get_style()["palette"]
    standalone = ax is None
    if standalone:
        figure_kwargs = resolve_layout(figsize=figsize)["figure_kwargs"]
        if figsize is None:
            width, _ = figure_kwargs["figsize"]
            height = (0.95 + 0.39 * len(rows)) * plt.rcParams["font.size"] / 10
            figure_kwargs["figsize"] = paper_figsize((width, height))
        fig, ax = plt.subplots(**figure_kwargs)
    else:
        fig = ax.get_figure()

    for row, (name, ranges) in enumerate(rows.items()):
        if ranges:
            color = (colors or {}).get(name, series_style(row)["color"])
            ax.broken_barh(ranges, (row - 0.16, 0.32), facecolors=color, edgecolors="none")
    ax.set_yticks(range(len(rows)), labels=list(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", which="both", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set(color=palette["muted"], alpha=0.45)
    ax.tick_params(
        axis="x", which="major", direction="out", top=False,
        color=palette["muted"], labelcolor=palette["muted"],
    )
    ax.tick_params(axis="x", which="minor", top=False, bottom=False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", color=palette["muted"], linestyle="-", alpha=0.2)

    if xmode == "relative":
        ax.axvline(
            0, color=palette["reference"], linestyle=(0, (3, 2)), alpha=0.8,
            linewidth=plt.rcParams["lines.linewidth"] * 0.8,
        )
        ax.set_xlabel(r"Time since $T_0$ (s)")
    else:
        # ConciseDateFormatter puts the common date at the right of this row.
        ax.set_xlabel("UTC", loc="left")
        if standalone and not any(rows.values()):
            ax.set_xticks([])
        else:
            ax.xaxis_date(tz=timezone.utc)
            locator = AutoDateLocator(tz=timezone.utc, minticks=3, maxticks=7)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, tz=timezone.utc))

    if standalone:
        if title:
            set_plot_title(ax, title)
        fit_panel_aspect(ax, figsize=figsize, min_height=len(rows) * plt.rcParams["font.size"] / 40)
    return fig, ax
