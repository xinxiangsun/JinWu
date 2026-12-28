"""Boundary regressions for shared analysis contracts, without a PyXspec runtime."""

from dataclasses import replace

import astropy.units as u
from astropy.io import fits
from astropy.table import Table
import numpy as np
import pytest

from jinwu.settings import FitConfig
from jinwu.spectral import fit as fit_module
from jinwu.workflows.source_analysis import (
    LightcurveProduct,
    SourceAnalysisConfig,
    SourceAnalysisInput,
    SourceAnalysisPipeline,
    SpectralObservation,
)
from jinwu.spectral.spectrum_prep import PreparedSpectrum


T0 = "2025-01-01T00:13:08.1250"


def test_lightcurve_rebasing_resume_and_zero_error(tmp_path):
    path = tmp_path / "lc.ecsv"
    ref = "2025-01-01T00:14:08.1250"
    table = Table({
        "time_start": [0, 1] * u.min, "time_stop": [1, 2] * u.min,
        "value": [6, 0] * u.ct / u.min, "error": [1, 0] * u.ct / u.s,
    })
    table.meta.update({"target_id": "target", "reference_utc": ref, "kind": "total_rate"})
    table.write(path, format="ascii.ecsv")
    product = LightcurveProduct("lc.ecsv", "GECAM GRD17", "40–100 keV", ref)
    config = SourceAnalysisConfig(lightcurve_model="powerlaw")
    data = SourceAnalysisInput("target", tmp_path, tmp_path / "out", lightcurves=(product,), reference_utc=T0)
    pipeline = SourceAnalysisPipeline(data, config=config)

    result = pipeline.run()
    lc = result["stages"]["lightcurves"]
    summary = lc["data"]["lightcurves"][0]
    assert result["pipeline_status"] == "completed" and not result["fit_performed"]
    assert summary["time_range_s"] == pytest.approx([60, 180])
    assert summary["unit"] == "ct / min"
    assert summary["metadata"]["kind"] == "total_rate"
    assert summary["temporal_fit_status"] == "unavailable"
    assert pipeline.run(resume=True) == result

    table["value"][0] = 9
    table.write(path, format="ascii.ecsv", overwrite=True)
    updated = pipeline.run(resume=True)["stages"]["lightcurves"]
    assert updated["data"]["lightcurves"][0]["max"] == 9
    assert updated["outputs"]["lightcurve_0"] != lc["outputs"]["lightcurve_0"]

    wrong = replace(data, lightcurves=(replace(product, target_id="other"),))
    with pytest.raises(ValueError, match="another target"):
        SourceAnalysisPipeline(wrong, config=config).validate_input()


@pytest.mark.parametrize("unit, scale", [(u.ct / u.s, "linear"), (u.erg / u.cm**2 / u.s, "log")])
def test_source_pipeline_bin_average_uses_exposure_and_reports_fit(tmp_path, monkeypatch, unit, scale):
    from jinwu.plotting import plotstyle

    scales = []
    save = plotstyle.save_figure

    def capture_scales(fig, *args, **kwargs):
        scales.append((fig.axes[0].get_xscale(), fig.axes[0].get_yscale()))
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(plotstyle, "save_figure", capture_scales)
    start = np.array([1., 4., 10., 24.])
    stop = 2 * start
    values = 4 * np.log(stop / start) / (stop - start)
    table = Table({
        "time_start": start * u.s, "time_stop": stop * u.s,
        "value": values * unit, "error": 0.05 * values * unit,
        "exposure": 0.5 * start * u.s,
    })
    table.write(tmp_path / "lc.ecsv", format="ascii.ecsv")
    product = LightcurveProduct("lc.ecsv", "test detector", "calibrated band", T0)
    data = SourceAnalysisInput("target", tmp_path, tmp_path / "out", lightcurves=(product,), reference_utc=T0)
    config = SourceAnalysisConfig(lightcurve_model="powerlaw", lightcurve_sampling="bin_average")
    result = SourceAnalysisPipeline(data, config=config).run()

    summary = result["stages"]["lightcurves"]["data"]["lightcurves"][0]
    assert summary["temporal_fit_status"] == "requires_review"
    assert summary["temporal_fit_exposure"] == "ecsv_exposure"
    fit = summary["temporal_fit"]
    assert fit["fitted_bins"] == fit["partial_bins_assuming_uniform_exposure"] == 4
    assert fit["parameters"]["index"]["value"] == pytest.approx(-1.)
    outputs = result["stages"]["lightcurves"]["outputs"]
    assert {"lightcurve_0", "lightcurve_fit_0", "lightcurve_predictions_0"} <= outputs.keys()
    assert scales == [(scale, scale), (scale, scale)]


@pytest.mark.parametrize(
    "first_stop, second_stop, tolerance",
    [("18.1250", "18.1250", 0.001), ("09.1250", "10.1250", 2.0)],
    ids=["mismatched-bounds", "no-shared-time"],
)
def test_joint_epoch_rejects_mismatched_bounds_before_loading_xspec(tmp_path, first_stop, second_stop, tolerance):
    spec = PreparedSpectrum("FXT", "1", "FXTA", None, "extraction", None, "a.pha", None, None,
                            "a.rmf", 1, (0.3, 10.0))
    first = SpectralObservation(spec, T0, f"2025-01-01T00:13:{first_stop}", "cstat", "prompt")
    second = replace(first, start_utc="2025-01-01T00:13:09.1250",
                     stop_utc=f"2025-01-01T00:13:{second_stop}",
                     spectrum=replace(spec, module="FXTB", grouped_pha="b.pha"))
    data = SourceAnalysisInput("target", tmp_path, spectra=(first, second), reference_utc=T0)
    with pytest.raises(ValueError, match="different time intervals"):
        SourceAnalysisPipeline(data, config=SourceAnalysisConfig(simultaneity_tolerance_s=tolerance)).validate_input()


def test_joint_and_noncontemporaneous_routing(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    inputs.mkdir()
    for name in ("a", "b", "c"):
        for ext in ("pha", "rmf"):
            fits.PrimaryHDU().writeto(inputs / f"{name}.{ext}")

    spec = PreparedSpectrum("FXT", "1", "FXTA", None, "extraction", None, "a.pha", None, None,
                            "a.rmf", 1, (0.3, 10.0))
    stop = "2025-01-01T00:13:18.1250"
    first = SpectralObservation(spec, T0, stop, "cstat", "prompt")
    second = replace(first, statistic="pgstat", spectrum=replace(
        spec, instrument="GECAM", obsid="other", module="GRD17", grouped_pha="b.pha", rmf="b.rmf",
        energy_range_keV=(40.0, 100.0),
    ))
    third = replace(first, start_utc=stop, stop_utc="2025-01-01T00:13:28.1250", epoch="afterglow",
                    spectrum=replace(spec, obsid="2", grouped_pha="c.pha", rmf="c.rmf"))

    data = SourceAnalysisInput("target", inputs, tmp_path / "out", (first, second, third), (), T0)
    monkeypatch.setattr(SourceAnalysisPipeline, "runtime_versions", staticmethod(lambda spectral: {"xspec": "mock"}))
    calls = []

    def mock_fit(spectra, *, outdir, **kwargs):
        calls.append((spectra, kwargs))
        outdir.mkdir()
        path = outdir / "fit.mock"
        path.touch()
        keys = list(kwargs["statistics"])
        bands = {key: {"emin": s.energy_range_keV[0], "emax": s.energy_range_keV[1]}
                 for key, s in zip(keys, spectra)}
        flux = {"energy_range_keV": [0.5, 4.0], "frame": "observer", "erg_cm2_s": 1e-9,
                "error_lo": 1e-10, "error_hi": None, "error_status": "upper_open", "definition": "mock cflux"}
        return {
            "per_group": [{"member_spectra": [key], "flux_unabs": flux} for key in keys],
            "flux_unabs": flux, "energy_ranges": bands, "noticed_energy_ranges": bands,
            "cflux_extrapolated_spectra": [key for key in keys if key.startswith("other:")],
            "xspec_settings": {"error_delta_stat": 1.0},
            "fit_products": {name: str(path) for name in ("result_json", "report_txt", "xspec_log", "xcm")}
                            | {"plots": [str(path)]},
        }

    monkeypatch.setattr(fit_module, "fit_spectral", mock_fit)
    result = SourceAnalysisPipeline(data).run()
    assert result["stages"]["validate"]["data"]["joint_gti"]["prompt"]["status"] == "unverified"
    assert [len(spectra) for spectra, _ in calls] == [2, 1]
    assert calls[0][1]["statistics"] == {"1:FXTA": "cstat", "other:GRD17": "pgstat"}
    assert all(kwargs["explicit_bindings"] for _, kwargs in calls)
    rows = result["stages"]["lightcurves"]["data"]["flux_rows"]
    assert [row["epoch"] for row in rows] == ["prompt", "afterglow"]
    assert rows[0]["error_status"] == "upper_open"
    assert rows[0]["time_s"] == pytest.approx(5)
    assert rows[0]["cflux_extrapolated_spectra"] == ["other:GRD17"]
    assert rows[1]["member_spectra"] == ["2:FXTA"]


def test_common_exposure_uses_internal_gti_gaps_and_rejects_disjoint_coverage(tmp_path):
    from jinwu.time import Time

    t0 = Time(60000, format="mjd", scale="tt")
    start, stop = t0.utc.isot, (t0 + 10*u.s).utc.isot

    def member(label, starts, stops):
        path = tmp_path / f"{label}.pha"
        gti = fits.BinTableHDU.from_columns([
            fits.Column(name="START", format="D", unit="s", array=starts),
            fits.Column(name="STOP", format="D", unit="s", array=stops),
        ], name="GTI")
        gti.header.update(MJDREF=60000, TIMESYS="TT", TIMEREF="LOCAL")
        gti.writeto(path)
        spec = PreparedSpectrum("FXT", "1", label, None, None, None, path, None, None,
                                path, 1, (0.3, 10.0))
        return SpectralObservation(spec, start, stop, "cstat", "joint")

    a = member("A", [0, 2, 7], [3, 4, 10])
    b = member("B", [1, 5], [2, 8])
    data = SourceAnalysisInput("source", tmp_path, tmp_path/"out", (a, b), (), start)
    coverage = SourceAnalysisPipeline(data).common_exposure()["joint"]
    np.testing.assert_allclose(coverage["intervals_s"], [(1, 2), (7, 8)], atol=1e-7)
    assert coverage["common_gti_s"] == pytest.approx(2)
    assert coverage["members"]["1:A"]["coverage"] == pytest.approx(2/7)
    cfg = SourceAnalysisConfig(fit=FitConfig(enabled=False), min_common_fraction=0.5)
    with pytest.raises(ValueError, match="common GTI fraction"):
        SourceAnalysisPipeline(data, config=cfg).run(until="validate")
    with pytest.raises(ValueError, match="no common good time"):
        SourceAnalysisPipeline(replace(data, spectra=(a, member("C", [5], [6])))).common_exposure()
