from dataclasses import replace
import json

import numpy as np
import pytest
from astropy.io import fits

from jinwu.fermi.gbm import spectra
from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle
from jinwu.instruments.config import GBMContinuous
from jinwu.workflows.pipeline import StageResult, pipeline

_START = 789_693_867.0


def _header(**items):
    return fits.Header({"TELESCOP": "GLAST", "INSTRUME": "GBM", "DETNAM": "NAI_09", **items})


def _pha(path, *, background=False, scale=1.0, start=_START, stop=_START + 10, **clock):
    columns = [
        fits.Column(name="CHANNEL", format="J", array=[1, 2]),
        fits.Column(name="COUNTS", format="J", array=[4, 2]),
        fits.Column(name="QUALITY", format="I", array=[0, 0]),
    ]
    if background:
        columns.append(fits.Column(name="STAT_ERR", format="D", array=[0.5, 0.5]))
    spec = fits.BinTableHDU.from_columns(
        columns, name="SPECTRUM", header=_header(POISSERR=not background, BACKSCAL=scale, **clock),
    )
    gti = fits.BinTableHDU.from_columns([
        fits.Column(name="START", format="D", unit="s", array=[start]),
        fits.Column(name="STOP", format="D", unit="s", array=[stop]),
    ], name="GTI")
    with fits.HDUList([fits.PrimaryHDU(), spec, gti]) as hdus:
        hdus.writeto(path, overwrite=True)


def _response(path, *, windows=((_START - 5, _START + 15),), **clock):
    matrices = [
        fits.BinTableHDU.from_columns(
            [fits.Column(name="MATRIX", format="2E", array=[[5., 6.]])],
            name="SPECRESP MATRIX", header=_header(TSTART=start, TSTOP=stop, **clock),
        )
        for start, stop in windows
    ]
    with fits.HDUList([fits.PrimaryHDU(), *matrices]) as hdus:
        hdus.writeto(path, overwrite=True)


@pytest.fixture
def products(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pha = data / "gbm_n9_source.pha"
    bak = data / "gbm_n9_background.bak"
    rsp = data / "gbm_n9_response.rsp"
    _pha(pha)
    _pha(bak, background=True)
    _response(rsp)
    p, b, r = [
        DataFile(path, role, "test", "Fermi", "GBM", detector="n9")
        for path, role in zip((pha, bak, rsp), ("source_pha", "background_pha", "rsp"))
    ]
    bundle = SpectrumBundle(p, b, None, None, None, None, detector="n9", rsp=r)
    catalog = Catalog(data, [Manifest(data, "Fermi", "GBM", "gbm_spectra", bundles=[bundle])])
    return catalog, bundle, tmp_path / "job"


def _job(products):
    catalog, _, out = products
    cfg = GBMContinuous(name="GBMSpectra", pipeline="fermi.gbm.spectra")
    return pipeline(cfg, catalog, target_name="Mrk 421", output_root=out)


def test_prepared_response_review_when_time_coverage_has_a_gap(products, monkeypatch):
    _, bundle, _ = products
    rsp2 = bundle.rsp.path.with_suffix(".rsp2")
    _response(rsp2, windows=((_START, _START + 4), (_START + 5, _START + 10)))
    bundle.rsp2 = replace(bundle.rsp, path=rsp2, role="rsp2")
    bundle.rsp = None

    def unexpected(*args, **kwargs):
        pytest.fail("A response gap must stop before response interpolation")

    monkeypatch.setattr(spectra.response_selection, "single_response", unexpected)
    result = _job(products).run()
    assert result.science_status == "needs_review"
    assert result.stages["prepare"] == "completed"
    assert result.stages["fit"] == "pending"
    assert "1 s uncovered" in result.message


@pytest.mark.parametrize("case", ["missing_background", "background_range", "backscal", "clock", "duplicates"])
def test_prepared_invalid_product_does_not_reach_fit(products, monkeypatch, case):
    catalog, bundle, _ = products
    if case == "missing_background":
        bundle.background_pha = None
    elif case == "background_range":
        _pha(bundle.background_pha.path, background=True, start=_START + 1)
    elif case == "backscal":
        _pha(bundle.background_pha.path, background=True, scale=2.0)
    elif case == "clock":
        _pha(bundle.source_pha.path, TIMESYS="UTC")
    else:
        catalog.manifests[0].bundles.append(bundle)
    monkeypatch.setattr(spectra.fitting, "_fit_gbm_spectra", lambda **kwargs: pytest.fail())
    result = _job(products).run()
    assert result.science_status == "needs_review"
    assert result.stages["prepare"] == "needs_review"
    assert result.stages["fit"] == "pending"


def test_prepared_uses_computed_rsp2_and_keeps_selected_windows(products, monkeypatch):
    _, bundle, _ = products
    rsp2 = bundle.rsp.path.with_suffix(".rsp2")
    _response(rsp2, windows=((_START, _START + 4), (_START + 4, _START + 10)))
    bundle.rsp2 = replace(bundle.rsp, path=rsp2, role="rsp2")
    bundle.rsp = None

    def _collapse(raw, midpoint, output, detector, **kwargs):
        assert raw == rsp2 and detector == "n9"
        assert midpoint == _START + 5
        assert kwargs["time_intervals"] == ((_START, _START + 10),)
        assert kwargs["channel_rule"] == "contained"
        output.mkdir(parents=True)
        rsp = output / "n9.rsp"
        _response(rsp)
        return rsp, {"time_weighting": "exposure_weighted"}

    def _fit(**data):
        assert data["rsp_paths"]["n9"].endswith("/responses/n9.rsp")
        assert data["spectra"]["n9"]["channel_rule"] == "contained"
        assert data["require_all"] and data["seg"] == (_START, _START + 10)
        return StageResult(data={"science_result": "conditional"})

    monkeypatch.setattr(spectra.response_selection, "single_response", _collapse)
    monkeypatch.setattr(spectra.fitting, "_fit_gbm_spectra", _fit)
    job = _job(products)
    job.config.spectrum = replace(job.config.spectrum, channel_rule="contained")
    result = job.run()
    assert result.science_status == "complete"
    report = json.loads(open(result.products["fit"]).read())
    assert report["response_selection"]["n9"]["time_weighting"] == "exposure_weighted"


def test_fit_options_and_replaced_inputs_have_separate_cache_dependencies(products, monkeypatch):
    _, bundle, _ = products
    job = _job(products)
    stages = []
    run_stage = job.execute_stage

    def record(stage, context):
        stages.append(stage.name)
        return run_stage(stage, context)

    monkeypatch.setattr(job, "execute_stage", record)
    monkeypatch.setattr(spectra.fitting, "_fit_gbm_spectra", lambda **kwargs: StageResult())
    job.run()
    assert stages == ["prepare", "response", "fit"]
    stages.clear()
    job.config.upper_limit = replace(job.config.upper_limit, detection_power=0.95)
    job.run()
    assert stages == ["fit"]
    stages.clear()
    with fits.open(bundle.rsp.path, mode="update") as hdus:
        hdus[0].header["TEST"] = True
    job.run()
    assert stages == ["response", "fit"]
    stages.clear()
    with fits.open(bundle.background_pha.path, mode="update") as hdus:
        hdus[1].data["COUNTS"][0] += 1
    job.run()
    assert stages == ["prepare", "response", "fit"]


def test_official_responses_retry_edges_but_reject_gaps(tmp_path, monkeypatch):
    from jinwu.fermi.gbm import response_generation as generation

    analysis = GBMContinuous().gbm_analysis
    source = (_START, _START + 10)
    attempts = []
    windows = [((_START + 1, _START + 11),), ((_START - 1, _START + 12),)]

    def generate(data, inputs, interval, detectors, directory, config):
        attempts.append(interval)
        response = directory / "n9.rsp2"
        _response(response, windows=windows.pop(0))
        return {"n9": response}

    monkeypatch.setattr(generation, "_run_official", generate)
    args = ({}, None, source, ("n9",), tmp_path, analysis)
    _, coverage = generation._generate_responses_official(*args)
    assert attempts[0] == source and len(attempts) == 2
    assert attempts[1][0] < _START - 1 and attempts[1][1] > _START + 10
    assert coverage["n9"]["generator_interval_met"] == attempts[1]
    assert coverage["n9"]["initial_response_windows_met"] == ((_START + 1, _START + 11),)
    attempts.clear()
    windows.append(((_START, _START + 3), (_START + 4, _START + 10)))
    with pytest.raises(ValueError, match="n9: .*1 s uncovered"):
        generation._generate_responses_official(*args)
    assert attempts == [source]
