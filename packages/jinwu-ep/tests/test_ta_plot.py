"""Plot-style contracts for the combined TA flux curve."""

from __future__ import annotations

import jinwu.ep.ta as ta
from jinwu.ep import ta_prepared
from jinwu.plotting.plotstyle import SERIES_COLORS


def _row(instrument):
    return {
        "instrument": instrument,
        "obsid": "001",
        "detector": "32" if instrument == "WXT" else None,
        "segment": "bin000",
        "t_start": 10.0,
        "t_stop": 20.0,
        "t_center": 15.0,
        "exposure_s": 8.0,
        "flux": 1e-12,
        "error_minus": None,
        "error_plus": None,
        "is_upper_limit": False,
    }


def test_ta_flux_plot_uses_series_palette(tmp_path, monkeypatch):
    captured = {}

    def save_figure(fig, path, formats):
        captured["fig"] = fig
        return {fmt: str(path.with_suffix(f".{fmt}")) for fmt in formats}

    monkeypatch.setattr(ta_prepared, "save_figure", save_figure)
    ta.save_ta_flux_curve(
        [_row("WXT"), _row("FXT")],
        tmp_path,
        title="Validation",
    )

    ax = captured["fig"].axes[0]
    lines = {line.get_marker(): line for line in ax.lines if line.get_marker() in {"o", "s"}}
    assert lines["o"].get_color() == SERIES_COLORS[0]
    assert lines["s"].get_color() == SERIES_COLORS[1]
