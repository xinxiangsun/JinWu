"""Regression tests for timing diagnostics, version changes and data export."""
import json

import astropy.units as u
from astropy.table import Table
import numpy as np
import pytest

from jinwu.timing import pulse_shape, classify_spectral_evolution, background_stability
from jinwu.reporting import export_parameter_table, parameter_table
from jinwu.workflows import compare_runs


def test_asymmetric_pulse_interpolation_and_incomplete_coverage():
    t = np.array([0, 1, 2, 3, 5, 7])*u.s
    rate = np.array([2, 4, 6, 5, 4, 3])*u.ct/u.s
    p = pulse_shape(t, rate, baseline=2*u.ct/u.s)
    assert p.fwhm == 4*u.s and p.rise_time == 1*u.s and p.asymmetry == .5
    cut = pulse_shape(t, rate, baseline=2, max_gap=1.5)
    assert cut.fwhm is None and cut.rise_time == 1*u.s and cut.status == "incomplete"
    flat = pulse_shape(t, [0, 1, 3, 3, 1, 0])
    assert flat.peak_time == 2.5*u.s
    with pytest.raises(ValueError, match="peak_index"):
        pulse_shape(t, [0, 1, 3, 1, 3, 0])


def test_spectral_rank_tests_conflicts_and_joint_draws():
    t = np.arange(8)
    flux = np.array([1, 2, 5, 8, 6, 4, 3, 1])
    soft = np.arange(8, 0, -1)
    draw = np.stack([soft, flux, flux, flux])
    r = classify_spectral_evolution(t, draw*u.keV, flux, photon_flux=flux**2)
    assert r.mode == "yu2016" and r.label == "ambiguous"
    assert r.fractions["intensity_tracking"] == .75 and r.fractions["hard_to_soft"] == .25
    assert classify_spectral_evolution(t, draw, flux, min_fraction=.7).label == "intensity_tracking"
    assert classify_spectral_evolution(t, soft, soft).label == "ambiguous"
    assert classify_spectral_evolution(t[:5], soft[:5], flux[:5]).label == "ambiguous"
    with pytest.raises(ValueError, match="detection"):
        classify_spectral_evolution(t, soft, np.ma.masked_less(flux, 2))


def test_background_cases_integrate_with_exposure_and_keep_signed_counts():
    edges = np.arange(9.)
    live = np.array([1., .5, .5, 1., .5, 1., 1., 1.])
    q = background_stability(edges, [4, 2, 2, 1, 2, 4, 4, 4], exposure=live,
        source_interval=(3,5), windows={"both":[(0,3),(5,8)], "short":[(0,1)]},
        regions={"ring":([0,0,0,5,4,0,0,0], [.1,.1,.1,.4,.5,.1,.1,.1])})
    assert q.meta["reference"] == "both:p0"
    assert q["net"][0].value == pytest.approx(-3.)
    assert q["background_error"][0].value**2 == pytest.approx(20*(1.5/5)**2)
    assert q["status"][3] == "insufficient_bins"
    assert np.isnan(q["net_change"][3])
    assert q["background"][-1].value == 4 and q["net_change"][-1].value == pytest.approx(2)
    with pytest.raises(ValueError, match="overlap"):
        background_stability(edges, [3]*8, exposure=live, source_interval=(3,5), windows={"bad":[0,4]})
    with pytest.raises(ValueError, match="integer"):
        background_stability(edges, [.5]*8, exposure=live, source_interval=(3,5), windows={"bad":[0,2]})


def test_pipeline_comparison_normalizes_workspaces_and_preserves_types(tmp_path):
    runs = [tmp_path/"old", tmp_path/"new"]
    for i, root in enumerate(runs):
        folder = root/".pipeline"
        folder.mkdir(parents=True)
        item = {"stage":"fit", "stage_config_fingerprint":str(i),
                "result":{"data":{"flux":1.0+i*1.e-6, "status":"needs_review", "a/b":[1+i]},
                          "outputs":{"summary":str(root/"result.json")}},
                "output_fingerprints":{"responses":{"file.rmf":str(i)}}}
        (folder/"fit.json").write_text(json.dumps(item))
    delta = compare_runs(*runs, rtol=.001)
    assert set(delta["category"]) == {"response","configuration","science"}
    assert delta["delta"][delta["field"] == "/fit/result/data/a~1b/0"][0] == 1.
    assert len(compare_runs(runs[0],runs[0])) == 0
    q = compare_runs({"a":None,"x":True},{"b":None,"x":1})
    assert list(q["change"]) == ["removed","added","changed"]
    assert q["before"][0]=="null" and q["after"][0]==""


def test_parameter_export_preserves_limits_units_and_masks(tmp_path):
    rows = {
        "E_peak":{"value":220*u.keV, "error":(.04*u.MeV,.05*u.MeV)},
        "F_gamma":{"value":1.23e-11, "unit":"erg / (s cm2)", "limit":"upper", "confidence":.95},
        "slope":{"value":-1.2, "error_status":"boundary","error_lo":0., "error_hi":.6},
        "A&B":{"value":1., "frozen":True},
    }
    p = parameter_table(rows)
    assert p["minus"][0]==40 and p["plus"][0]==50 and p["minus"].mask[2]
    paths = export_parameter_table(p,tmp_path/"model",caption="10% & 90%",label="tab:spec_test")
    tex = paths["aastex"].read_text()
    assert r"\(< " in tex and r"E\_peak" in tex and r"10\% \& 90\%" in tex
    for key, fmt in [("ecsv","ascii.ecsv"),("mrt","ascii.cds")]:
        restored = Table.read(paths[key],format=fmt)
        np.testing.assert_allclose(restored["value"],p["value"],rtol=1.e-14)
        np.testing.assert_array_equal(restored["minus"].mask,p["minus"].mask)
        assert restored["kind"][1]=="upper" and restored["status"][2]=="boundary"
    with pytest.raises(FileExistsError):
        export_parameter_table(p,tmp_path/"model")
    bad = {"parameters":{"a":{"value":1.,"error_status":"ok","error_lo":.1,"error_hi":.2}},
           "xspec_settings":{"profile_errors_succeeded":False}}
    assert parameter_table(bad)["minus"].mask[0]
