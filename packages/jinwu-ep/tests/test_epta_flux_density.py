import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import QTable

from jinwu.ep.epta.evolution import spectral_evolution_row
from jinwu.ep.epta.flux_density import save_flux_density
from jinwu.photometry import OpticalObservation


def _interval(**changes):
    return {
        "instrument": "WXT", "obsid": "00000000001", "segment": "example",
        "t_start": 2.0, "t_stop": 10.0, "t_center": 6.0,
        "t0_utc": "2025-01-01T00:13:48", "flux": 3.0e-10,
        "error_minus": 1.0e-10, "error_plus": 1.4e-10,
        "error_status": "ok", "confidence": 0.683, "flux_band_keV": (0.5, 4.0),
        "flux_frame": "observer", "flux_kind": "unabsorbed", **changes,
    }


def test_power_law_matches_synthetic_spectrum_and_retains_conditional_upper_limit():
    fit = {
        "model_family": "powerlaw", "model": "tbabs*ztbabs*cflux*powerlaw",
        "xspec_settings": {"profile_confidence": 0.683},
        "parameters": {"powerlaw.PhoIndex": {"value": 2.1, "frozen": False,
                                            "error_lo": 0.95, "error_hi": 1.05}},
    }
    # Synthetic bounds from quadrature of E**(1-Gamma) over 0.5–4 keV.
    # The upper envelope peaks inside the index interval at Gamma = 3.033511.
    measurement = spectral_evolution_row(_interval(), fit=fit)["fnu_1keV"]
    np.testing.assert_allclose(
        [measurement[key] for key in ("fnu_uJy", "fnu_error_minus_uJy", "fnu_error_plus_uJy")],
        [61.6580077994, 35.5628023961, 42.3415152460], rtol=3e-10,
    )
    assert measurement["confidence"] is None
    assert "envelope" in measurement["uncertainty_method"]
    fit["parameters"]["powerlaw.PhoIndex"]["frozen"] = True
    fixed = spectral_evolution_row(_interval(), fit=fit)["fnu_1keV"]
    assert fixed["confidence"] == 0.683
    assert fixed["fnu_error_minus_uJy"] > 0
    interval = _interval(is_upper_limit=True, shape={"photon_index": 2.1}, confidence=0.9973)
    limit = spectral_evolution_row(interval)["fnu_1keV"]
    assert limit["fnu_uJy"] == measurement["fnu_uJy"]
    assert limit["confidence"] == 0.9973
    assert limit["fnu_error_minus_uJy"] is None


def test_grouped_thermal_density_uses_the_matching_group():
    fit = {"model_family": "apec", "fnu_1keV": {"fnu_uJy": 2.0, "method": "native"}}
    group = {"group_index": 2, "fnu_1keV": {"fnu_uJy": 3.0, "method": "native"}}
    point = spectral_evolution_row(_interval(), fit=fit, group=group)["fnu_1keV"]
    assert point["fnu_uJy"] == 3.0
    assert point["fnu_error_plus_uJy"] is None
    assert point["confidence"] is None


def test_write_flux_density_includes_unavailable_rows_and_anchor(tmp_path):
    first_clock = "2025-01-01T00:13:48"
    second_clock = "2025-01-01T00:13:50"
    rows = [
        spectral_evolution_row(_interval(), fit={"model_family": "apec"}),
        spectral_evolution_row(_interval(segment="next", t0_utc=second_clock), fit={
            "model_family": "apec", "fnu_1keV": {"fnu_uJy": 3.0, "method": "native"},
        }),
    ]
    # Earlier evolution files retained the source band confidence for a
    # thermal Fnu central estimate. Old reports can still be redrawn.
    rows[1]["fnu_1keV"]["confidence"] = 0.683
    input_table = tmp_path / "evolution.json"
    input_table.write_text(json.dumps(rows))
    result = save_flux_density(tmp_path, {"name": "EP-example", "trigger_time_utc": first_clock},
                               {"table": str(input_table)})
    table = QTable.read(result["table"])
    np.testing.assert_allclose(table["time_s"].value, [6.0, 8.0])
    assert table["fnu_uJy"].mask.tolist() == [True, False]
    assert table["confidence"].mask.tolist() == [True, True]
    assert json.loads(table["provenance"][1])["input_flux_confidence"] == 0.683
    assert table["status"].tolist() == ["pending", "ok"]
    assert result["available_rows"] == 1
    assert Path(result["plot"]).stat().st_size > 0


def test_in_memory_rows_provide_anchor_and_plot_unassigned_optical(tmp_path, monkeypatch):
    labels = []

    def capture_plot(figure, path):
        labels.extend(item.get_text() for item in figure.axes[0].get_legend().get_texts())
        return {"png": str(path)}

    monkeypatch.setattr("jinwu.ep.epta.flux_density.save_figure", capture_plot)
    xray = spectral_evolution_row(_interval(), fit={
        "model_family": "apec", "fnu_1keV": {"fnu_uJy": 3.0, "method": "native"},
    })
    optical = OpticalObservation.from_magnitude(
        time="2025-01-01T00:14:08", telescope="Test", instrument="Cam", band="r",
        magnitude=20 * u.mag, system="AB", source="Test notice",
    )
    products = save_flux_density(tmp_path, {"name": "EP-example"}, None, [optical],
                                 xray_rows=iter([xray]), active_counterpart="candidate A")
    table = QTable.read(products["table"])
    assert table.meta["t0_utc"] == xray["t0_utc"]
    assert table.meta["active_counterpart_id"] == "candidate A"
    np.testing.assert_allclose(table["time_s"].value, [6.0, 20.0])
    assert table["counterpart_id"].mask.tolist() == [True, True]
    assert set(labels) == {"WXT 1 keV", "r (unassigned)"}
    assert table.meta["xray_absorption_state"] == "unabsorbed"
