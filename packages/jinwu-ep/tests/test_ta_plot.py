"""Plot-style contracts for the combined TA flux curve."""

from __future__ import annotations

import json
from pathlib import Path

from astropy.table import Table

import jinwu.ep.ta as ta
from jinwu.ep.epta import prepared as ta_prepared
from jinwu.ep.fxt import FXTInput, FXTResult
from jinwu.ep.pipeline import EPInput, EPProducts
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

    def save_figure(fig, path, formats, **kwargs):
        captured["fig"] = fig
        captured["save_kwargs"] = kwargs
        return {fmt: str(path.with_suffix(f".{fmt}")) for fmt in formats}

    monkeypatch.setattr(ta_prepared, "save_figure", save_figure)
    weak = dict(_row("WXT"), is_detection=False, significance=0.8, detection_sigma=3.,
                significance_method="li_ma", count_band_keV=(0.5, 4.0))
    ta.save_ta_flux_curve(
        [weak, _row("FXT")],
        tmp_path,
        title="Validation",
    )

    assert captured["save_kwargs"]["bbox_inches"] == "tight"
    ax = captured["fig"].axes[0]
    lines = {line.get_marker(): line for line in ax.lines if line.get_marker() in {"o", "s"}}
    assert lines["o"].get_color() == SERIES_COLORS[0]
    assert lines["s"].get_color() == SERIES_COLORS[1]
    assert lines["o"].get_markerfacecolor() == "none"
    assert "WXT (below threshold)" in ax.get_legend_handles_labels()[1]
    table = Table.read(tmp_path / "flux_rows.ecsv")
    assert table["is_detection"].tolist() == [False, None]
    assert not table["is_upper_limit"][0]
    assert (table["count_energy_min_keV"][0], table["count_energy_max_keV"][0]) == (0.5, 4.)


def test_epta_standard_product_entry_saves_flux_density(tmp_path, monkeypatch):
    output = tmp_path / "analysis"
    root = tmp_path / "input"
    obsid = "06800001128"
    trigger = "2026-01-19T00:13:08.8249"
    standard = FXTResult(tmp_path / "standard", "completed")
    interval = {**_row("FXT"), "obsid": obsid, "is_upper_limit": True,
                "flux_band_keV": (0.5, 4.0), "flux_kind": "unabsorbed", "flux_frame": "observer",
                "shape": {"photon_index": 2.0}, "confidence": 0.9973, "model_key": "fixed_powerlaw",
                "time_reference": "seconds_since_t0", "t0_utc": trigger, "status": "conditional_on_shape"}
    fxt = FXTInput(root=root, target_id="EP test", ra_deg=1, dec_deg=2, obsids=(obsid,))
    request = EPInput(target_id="EP test", ra_deg=1, dec_deg=2, output_root=output,
                      trigger_time_utc=trigger, fxt=fxt)

    def fit(self, *, standard=None, **kwargs):
        return FXTResult(self.input.resolved_output_root(), "completed", flux_rows=[interval])

    monkeypatch.setattr(ta_prepared.FXTPipeline, "run", fit)
    result = ta.TApipeline(EPProducts(request, "completed", fxt=standard), sky={"enabled": False}).run()
    table = Table.read(result.products["flux_density_table"])
    assert table["obsid"].tolist() == [obsid]
    assert table["is_upper_limit"].tolist() == [True]
    assert table["fnu_uJy"][0] > 0
    assert Path(result.products["flux_density_plot"]).is_file()
    from jinwu.ep.reporting import load_ta_report
    from jinwu.reporting import render_ta_report

    assert "99.73%上限" in result.summary_zh and "流量 < 1e-12" in result.summary_zh
    assert "固定光子指数" in result.summary_zh
    assert Path(result.products["summary_zh"]).read_text().strip() == render_ta_report(result)
    persisted = json.loads(Path(result.products["report"]).read_text())
    assert render_ta_report(persisted) == result.summary_zh
    legacy = output / "old_ta_result.json"
    del persisted["result"]["briefing"], persisted["result"]["summary_zh"]
    legacy.write_text(json.dumps(persisted))
    assert render_ta_report(load_ta_report(legacy)) == result.summary_zh
    assert persisted["result"]["products"]["flux_density_table"] == result.products["flux_density_table"]
