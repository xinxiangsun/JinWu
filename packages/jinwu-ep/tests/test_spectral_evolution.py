"""Science-record checks for grouped WXT fits and conditional flux limits."""

import json
from types import SimpleNamespace

from jinwu.ep.evolution import collect_ta_spectral_evolution, spectral_evolution_row
from jinwu.ep.ta import TAResult


def test_joint_wxt_groups_follow_fit_order_and_share_one_absorber(tmp_path):
    report = tmp_path / "model_comparison.json"
    model_key = "powerlaw_free_nh"
    shared_nh = {"value": 0.51, "error_lo": 0.12, "error_hi": 0.28, "error_status": "boundary",
                 "error_reasons": ["hit hard lower limit"]}
    parameters = {"TBabs.nH": {"value": 0.015, "frozen": True}, "zTBabs.nH": shared_nh,
                  "zTBabs.Redshift": {"value": 2.0, "frozen": True}}
    first_group = {**parameters, "powerlaw.PhoIndex": {"value": 1.8}}
    second_group = {
        **parameters, "zTBabs.nH": {"value": 0.51, "link": "2"},
        "powerlaw.PhoIndex": {"value": 2.4, "error_lo": 0.2, "error_hi": 0.3, "error_status": "ok"},
    }
    fit = {
        "model_key": model_key, "model_family": "powerlaw", "model": "TBabs*zTBabs*cflux*powerlaw",
        "parameters": first_group, "shared_absorption_only": True,
        "xspec_settings": {"profile_confidence": 0.90, "profile_error_kind": "single_parameter_profile"},
        "per_group": [
            {"spectrum_indices": [index], "group_index": index, "parameters": group}
            for index, group in enumerate((first_group, second_group), 1)
        ],
    }
    report.write_text(json.dumps({"adopted_key": model_key, "candidates": {model_key: fit}}))

    def row(obsid, start):
        return {
            "instrument": "WXT", "obsid": obsid, "detector": "CMOS1", "segment": "bb000",
            "t_start": start, "t_center": start + 1, "t_stop": start + 2, "flux": 1e-11,
            "model_key": model_key, "status": "joint_WXT_spectral_fit", "comparison_report": str(report),
        }

    in_fit_order = [row("001", 10), row("002", 0)]
    children = [
        SimpleNamespace(
            files=SimpleNamespace(obsid=item["obsid"], detector="CMOS1"),
            spectrum_bins=[{"index": 0, "source_pha": "source.pha"}], flux_rows=[item], workspace=tmp_path,
        )
        for item in in_fit_order
    ]
    result = TAResult(tmp_path, "completed", wxt_results=children, flux_rows=in_fit_order[::-1])
    earlier, later = collect_ta_spectral_evolution(result)

    assert earlier["gamma"]["value"] == 2.4
    assert later["gamma"]["value"] == 1.8 and later["gamma"]["status"] == "error_unavailable"
    assert earlier["additional_nh_redshift"] == 2.0
    nh = earlier["additional_nh_1e22"]
    assert (nh["value"], nh["error_minus"], nh["error_plus"], nh["confidence"]) == (0.51, 0.12, 0.28, 0.90)
    assert nh["status"] == "boundary_limited" and not nh["upper_limit"]
    assert nh["shared"] is True and [(item["t_start"], item["t_stop"]) for item in nh["support"]] == [(0, 2), (10, 12)]
    assert earlier["shared_absorption_id"] == later["shared_absorption_id"]
    assert later["additional_nh_1e22"] is None and later["galactic_nh_1e22"] is None
    assert earlier["total_effective_nh_1e22"] is None


def test_conditional_flux_and_broken_powerlaw_have_no_single_photon_index():
    fit = {"model": "tbabs*cflux*bknpower", "model_family": "bknpower",
           "parameters": {"TBabs.nH": {"value": 0.1, "error_lo": 0.1, "error_hi": 0.2,
                                      "error_status": "boundary"}, "bknpower.PhoIndx1": {"value": 3}}}
    detected = spectral_evolution_row({"flux": 1e-12}, fit=fit)
    assert detected["gamma"] is None
    assert detected["total_effective_nh_redshift"] == 0.0
    assert detected["galactic_nh_1e22"] is None
    assert detected["total_effective_nh_1e22"]["status"] == "boundary_limited"
    assert not detected["total_effective_nh_1e22"]["upper_limit"]

    upper = spectral_evolution_row({"flux": 1e-13, "is_upper_limit": True, "confidence": 0.95,
                                    "shape": {"photon_index": 2.0, "intrinsic_nh_1e22": 0.1}})
    assert upper["flux"]["value"] == 1e-13 and upper["flux"]["confidence"] == 0.95
    assert upper["flux"]["upper_limit"] and upper["gamma"] is None
    assert upper["additional_nh_1e22"] is None
    assert upper["assumed_limit_shape"]["photon_index"] == 2.0
