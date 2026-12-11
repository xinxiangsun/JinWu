from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import date2num
import numpy as np
import pytest

from jinwu.coordination import plot_coverage_timeline
from jinwu.time import Time, TimeDelta


def _bar_bounds(ax):
    return [
        [(path.vertices[:, 0].min(), path.vertices[:, 0].max())
         for path in collection.get_paths()]
        for collection in ax.collections
    ]


def test_relative_timeline_preserves_gaps_and_shared_axis():
    t0 = Time("2026-01-01T00:00:00", scale="utc")
    before, zero, first_end, second_start, end = t0 + TimeDelta(
        [-3600, 0, 30, 70, 110], format="sec"
    )
    windows = {
        "EP/WXT": [
            (second_start, end),
            (zero.tt, first_end),
            (before, zero),
            (zero + TimeDelta(5, format="sec"), first_end),
        ],
        "Fermi/GBM": [(before, zero)],
        "EP/FXT": [],
    }
    fig, (lightcurve, lane) = plt.subplots(2, sharex=True)
    try:
        lightcurve.set_xlim(-80, 120)
        result = plot_coverage_timeline(windows, t0=t0, ax=lane)
        assert result == (fig, lane)
        assert [tick.get_text() for tick in lane.get_yticklabels()] == list(windows)
        assert lane.yaxis_inverted()
        wxt, gbm = _bar_bounds(lane)
        np.testing.assert_allclose(wxt, [(-3600, 30), (70, 110)], atol=1e-8, rtol=0)
        np.testing.assert_allclose(gbm, [(-3600, 0)], atol=1e-8, rtol=0)
        assert list(lane.lines[0].get_xdata()) == [0, 0]
        assert lightcurve.get_xlim() == lane.get_xlim() == (-80, 120)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("year", [2016, 2025])
def test_utc_timeline_uses_date_coordinates_across_midnight(year):
    start = datetime(year, 12, 31, 23, 30, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, 0, 30, tzinfo=timezone.utc)
    fig, ax = plot_coverage_timeline({"WXT": [(Time(start).tt, Time(end))]}, xmode="utc")
    try:
        [(actual_start, actual_end)] = _bar_bounds(ax)[0]
        np.testing.assert_allclose(
            [actual_start, actual_end], date2num([start, end]), atol=1e-11, rtol=0
        )
        assert actual_end - actual_start == pytest.approx(1 / 24, abs=1e-11)
        fig.canvas.draw()
        assert ax.get_xlabel() == "UTC"
    finally:
        plt.close(fig)


def test_leap_second_endpoint_can_be_plotted_in_elapsed_seconds():
    start = Time("2016-12-31T23:59:60", scale="utc")
    end = Time("2017-01-01T00:00:00", scale="utc")
    windows = {"GBM": [(start, end)]}
    with pytest.raises(ValueError, match="leap second"):
        plot_coverage_timeline(windows, xmode="utc")
    fig, ax = plot_coverage_timeline(windows, t0=start)
    try:
        np.testing.assert_allclose(_bar_bounds(ax), [[(0, 1)]], atol=1e-10, rtol=0)
    finally:
        plt.close(fig)


def test_utc_timeline_with_only_empty_rows_has_no_date_ticks():
    fig, ax = plot_coverage_timeline({"WXT": []}, xmode="utc")
    try:
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["WXT"]
        assert len(ax.get_xticks()) == 0
        assert not ax.collections
    finally:
        plt.close(fig)


@pytest.mark.parametrize("end_offset", [0, -1])
def test_rejects_nonpositive_windows_with_instrument_name(end_offset):
    t0 = Time("2026-01-01T00:00:00", scale="utc")
    end = t0 + TimeDelta(end_offset, format="sec")
    with pytest.raises(ValueError, match=r"WXT, interval 1.*end must be later"):
        plot_coverage_timeline({"WXT": [(t0, end)]}, t0=t0)


def test_relative_mode_requires_explicit_trigger():
    with pytest.raises(ValueError, match="requires t0"):
        plot_coverage_timeline({"WXT": []})
