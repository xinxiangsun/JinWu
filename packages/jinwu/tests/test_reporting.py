"""Inline measurements shared by figure annotations, captions and text reports."""

from copy import deepcopy

import astropy.units as u
import pytest
from jinwu.reporting import (
    format_column_density,
    format_duration,
    format_fit_statistic,
    format_flux,
    format_parameter,
    format_photon_index,
)


def test_flux_intervals_and_units_in_all_formats():
    record = {
        "erg_cm2_s": 2.34e-11,
        "energy_range_keV": [0.5, 4],
        "frame": "observer",
        "error_lo": 2.1e-12,
        "error_hi": 3.2e-12,
        "error_status": "ok",
    }
    before = deepcopy(record)
    plain = format_flux(record, kind="unabsorbed")
    assert plain == "F = 2.34(-0.21/+0.32)e-11 erg s⁻¹ cm⁻² (0.5–4 keV, observer frame, unabsorbed)"
    md = format_flux(record, fmt="md")
    latex = format_flux(record, fmt="latex")
    math = r"F = (2.34^{+0.32}_{-0.21}) \times 10^{-11}\,\mathrm{erg\,s^{-1}\,cm^{-2}}"
    assert latex == r"\(" + math + r"\) (0.5--4 keV, observer frame)"
    assert md == "$" + math + "$ (0.5–4 keV, observer frame)"
    assert record == before
    assert (
        format_flux(
            2.34e-14 * u.W / u.m**2,
            (2.1e-15, 3.2e-15),
            kind="unabsorbed",
            frame="observer",
            band=(500 * u.eV, 4 * u.keV),
        )
        == plain
    )


def test_compose_measurements_and_limits_without_guessing_missing_errors():
    index = {"value": 2.1, "error_status": "unavailable", "error_lo": 0.1, "error_hi": 0.3}
    assert format_photon_index(index) == "Γ = 2.1 (interval unavailable)"
    assert format_photon_index(dict(index, frozen=True)) == "Γ = 2.1 (fixed)"
    assert format_flux({"erg_cm2_s": 3e-11, "error_status": "unconstrained"}).endswith("(interval unavailable)")
    assert format_flux(3e-11, limit="upper", confidence=0.9, fmt="latex").endswith(r"\) (90\%)")
    assert format_flux(3e-11, limit="upper").startswith("F < 3e-11")
    assert format_parameter("z", 2, limit="lower") == "z > 2"
    assert format_parameter(None, 0, 0.002, unit="s") == "(0 ± 2)e-3 s"
    assert (
        format_duration(1200 * u.ms, 20 * u.ms, name="T90", fmt="md") == r"$T_{90} = 1.2 \pm 0.02\,\mathrm{s}$"
    )
    assert format_column_density(3e20, fmt="latex") == r"\(N_{\rm H} = 3 \times 10^{20}\,\mathrm{cm^{-2}}\)"
    assert format_fit_statistic("wstat", 38.237, 41) == "W-stat/dof = 38.24/41"
    assert format_fit_statistic("chi2", 2.3, 0, fmt="md") == r"$\chi^2/\mathrm{dof} = 2.3/0$"


@pytest.mark.parametrize(
    "options",
    [
        {"error": (-1, 2)},
        {"error": (1,)},
        {"error": float("nan")},
        {"fmt": "pdf"},
        {"confidence": 90, "limit": "upper"},
        {"confidence": 0.95},
        {"limit": "lower", "error": 0.5},
        {"limit": "unknown"},
        {"digits": 0},
        {"band": (4, 0.5)},
        {"band": (1 * u.s, 4 * u.keV)},
        {"frame": "unknown"},
    ],
)
def test_reject_misleading_flux_fields(options):
    with pytest.raises(ValueError):
        format_flux(1.0, **options)


def _fit():
    return {
        "model": "TBabs*cflux*powerlaw",
        "model_key": "powerlaw_fixed_gal",
        "parameters": {
            "powerlaw.PhoIndex": {"value": 1.91, "error_status": "ok", "error_lo": 0.2, "error_hi": 0.3}
        },
        "energy_range": {"emin": 0.3, "emax": 10.0},
        "flux_abs": {"energy_range_keV": [0.5, 4], "erg_cm2_s": 7.6e-14},
        "flux_unabs": {
            "energy_range_keV": [0.5, 4],
            "erg_cm2_s": 1.2e-13,
            "error_status": "ok",
            "error_lo": 2e-14,
            "error_hi": 4e-14,
            "frame": "observer",
        },
        "statistics": {"method": "cstat", "value": 23.4, "dof": 25},
        "effective_statistic": "wstat",
        "xspec_settings": {"error_delta_stat": 1.0, "profile_confidence": 0.682689},
    }


def test_spectral_reports_use_effective_statistic_and_actual_flux_definition():
    from jinwu.reporting import (
        format_spectrum,
        render_xray_candidate,
        render_xspec_report,
    )

    fit = _fit()
    fit["text"] = "outdated summary"
    fit["parameters"].update(
        {
            "cflux.Emax": {"value": 4.0, "index": 3, "frozen": True},
            "cflux.Emin": {"value": 0.5, "index": 2, "frozen": True},
        }
    )
    original = deepcopy(fit)
    text = render_xspec_report(fit, show_text="raw XSPEC transcript")
    assert "W-stat/dof = 23.4/25" in text and "XSPEC setting: cstat" in text
    assert text.index("cflux.Emin") < text.index("cflux.Emax")
    assert "outdated" not in text and "raw XSPEC transcript" in text
    assert "Unabsorbed Flux (0.5-4 keV)" in text and "Absorbed Flux (0.5-4 keV)" in text
    observed = format_spectrum(fit, flux_kind="absorbed")
    assert "观测流量（吸收后）为 7.6e-14" in observed and "未吸收" not in observed
    assert "0.5–4 keV 未吸收流量" in format_spectrum(fit)
    assert "未吸收流量=1.2(-0.2/+0.4)e-13" in render_xray_candidate(fit)
    assert fit == original


@pytest.mark.parametrize("failure", ["uncomputed", "failed", "boundary", "command", "disabled"])
def test_unreliable_intervals_never_leak_into_public_or_technical_reports(failure):
    from jinwu.reporting import (
        format_spectrum,
        render_xray_candidate,
        render_xspec_summary,
    )

    fit = _fit()
    if failure in ("command", "disabled"):
        key = "profile_errors_succeeded" if failure == "command" else "calculate_errors"
        fit["xspec_settings"][key] = False
    else:
        fit["parameters"]["powerlaw.PhoIndex"]["error_status"] = fit["flux_unabs"]["error_status"] = failure
    for render in (format_spectrum, render_xray_candidate, render_xspec_summary):
        assert "/+" not in render(fit)
    assert "未吸收流量为 1.2e-13" in format_spectrum(fit)


def test_alert_and_followup_need_explicit_metadata():
    from jinwu.reporting import render_ep_alert, render_ta_report

    alert = render_ep_alert("00123456789", cmos="CMOS45", wxt_flux=1e-13 * u.W / u.m**2)
    assert "00123456789" in alert and "CMOS45" in alert and "1e-10 erg" in alert
    assert "GCN" not in alert and "自主后随" not in alert
    full = render_ep_alert("00123456789", fxt_position=(1.0, -3.0), gcn_notice=True, autonomous_followup=True)
    assert "已发送 GCN Notice" in full and "自主后随" in full and "1.0000, -3.0000" in full
    report = {
        "target": {"name": "WXT_A", "ra_deg": 4, "dec_deg": -7},
        "status": "waiting_for_input",
        "pending": [{"pipeline": "FXT", "state": "missing_local_products"}],
    }
    message = render_ta_report(report)
    assert "待获取" in message and "RA" not in message and "探测到" not in message
    report.update(
        sky={
            "localizations": [
                {"kind": "wxt_ground", "ra_deg": 359.99, "dec_deg": 0.0, "radius_arcsec": 180},
                {"kind": "fxt_ground", "ra_deg": 0.01, "dec_deg": 0.0},
            ]
        }
    )
    message = render_ta_report(report, fmt="latex", notes=["A&B"])
    assert "1.20 角分" in message and "误差圈内" in message
    assert r"WXT\_A" in message and r"A\&B" in message and "恒星" not in message


def test_optical_limits_use_original_units_and_times_without_inventing_a_trigger():
    from jinwu.photometry import OpticalObservation
    from jinwu.reporting import format_optical, render_ta_report

    meta = {
        "telescope": "NOT",
        "instrument": "Test",
        "time": "2026-01-01T01:12:00",
        "source": "test",
        "is_upper_limit": True,
    }
    mag = OpticalObservation.from_magnitude(magnitude=22.8, band="r", system="AB", **meta)
    fnu = OpticalObservation.from_fnu(band="z", fnu=3 * u.uJy, time_kind="start", **meta)
    assert "r > 22.8" in format_optical(mag)
    assert "z < 3" in format_optical(fnu) and "中点" not in format_optical(fnu)
    report = {"target": {"name": "EPtest"}, "briefing": {"optical": [mag.to_record(), fnu.to_record()]}}
    assert "触发后" not in render_ta_report(report)
    report["target"]["trigger_time_utc"] = "2026-01-01T00:00:00"
    text = render_ta_report(report)
    assert "中点在触发后 1.20 小时" in text and "开始在触发后 1.20 小时" in text
    assert "高红移" not in text


def test_wxt_adopted_summary_is_short_and_distinguishes_trigger_from_start():
    from jinwu.reporting import render_wxt_report

    t90 = _fit()
    t90["parameters"]["powerlaw.PhoIndex"]["value"] = 3.2
    payload = {
        "target_id": "EPtest",
        "t0": {"source": "external_trigger", "utc": "2026-01-01T00:00:00"},
        "fits": {"t100": _fit(), "t90": t90},
        "duration": {"t100": 55},
    }
    text = render_wxt_report(payload)
    assert "55 s" in text and "始于" not in text and "1.91" in text and "3.2" not in text
    assert "N/A" not in text and "AIC" not in text
    payload["t0"]["source"] = "t100_start"
    assert "始于 2026" in render_wxt_report(payload)


def test_bxa_report_reads_best_fit_without_fabricating_profile_or_posterior_errors():
    from jinwu.reporting import render_wxt_report, render_xspec_summary

    wrapped = {
        "model_key": "powerlaw_fixed_gal",
        "best_fit": _fit(),
        "sampler": "UltraNest",
        "logz": -30.0,
        "logzerr": 0.2,
    }
    text = render_wxt_report({"fits": {"t100": wrapped}})
    assert "光子指数为 1.91" in text and "BXA 最大似然点" in text
    assert "/+" not in text and "轮廓区间" not in text
    summary = render_xspec_summary(wrapped)
    assert "UltraNest" in summary and "logZ = -30 ± 0.2" in summary


def test_compatible_intervals_share_a_model_without_losing_limits_or_small_time_windows():
    from jinwu.reporting import render_ta_report

    rows = [
        {
            "instrument": "FXT",
            "segment": f"seg{i}",
            "fit": _fit(),
            "t_start": i + 3e-8,
            "t_stop": i + 0.001,
            "t0_utc": "2026-01-01T00:00:00",
            "since_trigger": True,
        }
        for i in range(4)
    ]
    result = {"briefing": {"spectra": rows}}
    text = render_ta_report(result)
    assert "共 4 个时段" in text and "触发后 0 至 0.001 s" in text
    assert text.count("吸收幂律") == 1 and text.count("光子指数为") == 3
    assert render_ta_report(result, max_intervals=None).count("光子指数为") == 4
    rows[2].pop("fit")
    rows[2].update(flux=2e-13, flux_kind="unabsorbed", is_upper_limit=True, confidence=0.9999997)
    assert "1 个为上限" in render_ta_report(result)
    full = render_ta_report(result, flux_kind="absorbed", max_intervals=None)
    assert "未吸收流量 < 2e-13" in full and "100%上限" not in full
    assert "4.13(-0.94/+1.16)e-10" in format_flux(4.13e-10, (0.94e-10, 1.16e-10), error_digits=None)
