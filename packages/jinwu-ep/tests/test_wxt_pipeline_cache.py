from dataclasses import replace

import pytest

from jinwu.instruments.config import WXT
from jinwu.workflows.pipeline import PipelineStage, StageResult
from jinwu.instruments.ep_reports import render_observation_summary, render_wechat_fit_messages
from jinwu.ep.wxt import WXTPointingInput, WXTPointingPipeline
from jinwu.ep.wxt import pipeline as wxt


def _input(tmp_path):
    return WXTPointingInput(
        target_id="cache-check", root=tmp_path, output_root=tmp_path / "results",
        ra_deg=1.0, dec_deg=2.0,
    )


def test_wxt_flux_band_change_resumes_upstream_stages(tmp_path, monkeypatch):
    executed = []

    def execute(job, stage, context):
        executed.append(stage.name)
        if stage.name == "fit":
            return StageResult(data={"flux_band_keV": list(job._fit_flux_band_keV)})
        if stage.name == "fluxcurve":
            return StageResult(data=context["fit"].data)
        return StageResult()

    monkeypatch.setattr(WXTPointingPipeline, "execute_stage", execute)
    monkeypatch.setattr(WXTPointingPipeline, "build_result", lambda job, context: context)

    config = WXT()
    inputs = _input(tmp_path)
    job = WXTPointingPipeline(inputs, config=config)
    job.run(resume=False)
    executed.clear()

    job.run(resume=True)
    assert executed == []

    new_curve = replace(config.flux_curve, energy_range_keV=(0.8, 3.0))
    changed = WXT(flux_curve=new_curve)
    result = WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fit", "fluxcurve", "report"]
    assert result["fluxcurve"].data["flux_band_keV"] == [0.8, 3.0]

    executed.clear()
    changed = WXT(flux_curve=replace(new_curve, build_quicklook=False))
    WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fluxcurve", "report"]


def test_wxt_fit_fingerprints_effective_flux_band_for_selected_method(tmp_path):
    config = WXT()
    stage = PipelineStage("fit")
    inputs = _input(tmp_path)

    def fingerprint(fitting, energy_range_keV):
        job = WXTPointingPipeline(inputs, config=WXT(
            fitting=fitting,
            flux_curve=replace(config.flux_curve, energy_range_keV=energy_range_keV),
        ))
        return job._stage_config_fingerprint(stage)

    assert fingerprint(config.fitting, None) == fingerprint(config.fitting, (0.5, 4.0))
    bxa = replace(config.fitting, method="bxa")
    assert fingerprint(bxa, (0.5, 4.0)) == fingerprint(bxa, (0.8, 3.0))


def test_wxt_custom_band_label_uses_mle_flux_limits(tmp_path):
    curve = replace(WXT().flux_curve, energy_range_keV=(0.8, 3.0))
    inputs = _input(tmp_path)
    mle = WXTPointingPipeline(inputs, config=WXT(flux_curve=curve))
    bxa = WXTPointingPipeline(inputs, config=WXT(
        flux_curve=curve, fitting=replace(WXT().fitting, method="bxa"),
    ))
    assert mle._flux_curve_band_label == "0.8-3 keV"
    assert bxa._flux_curve_band_label == "0.5-4 keV"


@pytest.mark.parametrize(("limits", "label"), [
    ((0.5, 4.0), "0.5-4 keV 未吸收流量"),
    ((0.8, 3.0), "0.8-3 keV 未吸收流量"),
    (None, "未吸收流量"),
])
def test_wxt_summary_renderers_report_actual_flux_band(limits, label):
    parameters = {"cflux.lg10Flux": {"value": -9.0}}
    if limits is not None:
        parameters.update({"cflux.Emin": {"value": limits[0]}, "cflux.Emax": {"value": limits[1]}})
    payload = {"fits": {"t90": {"model_key": "powerlaw_nh0", "parameters": parameters}},
               "energy_band": (0.5, 4.0)}

    detail = render_observation_summary(payload)
    message = render_wechat_fit_messages(payload)["t90__powerlaw_nh0"]
    for text in (detail, message):
        assert f"；{label}=1e-9 erg s^-1 cm^-2" in text


def test_wxt_fit_fingerprints_grouping_and_fit_option_code(tmp_path, monkeypatch):
    job = WXTPointingPipeline(_input(tmp_path), config=WXT())
    fit = PipelineStage("fit")
    discover = PipelineStage("discover")
    resolve = wxt.module_source_path
    dependencies = {"heasoft_grouping.py", "heasoft.py", "fit_kwargs.py"}
    assert dependencies <= {path.name for path in job.stage_code_dependencies(fit)}

    for name in dependencies:
        replacement = tmp_path / name
        replacement.write_text("version = 1\n")

    def code_path(module):
        path = resolve(module)
        return tmp_path / path.name if path.name in dependencies else path

    monkeypatch.setattr(wxt, "module_source_path", code_path)
    original_discover = job._stage_code_fingerprint(discover)
    for name in sorted(dependencies):
        before = job._stage_code_fingerprint(fit)
        (tmp_path / name).write_text("version = 2\n")
        assert job._stage_code_fingerprint(fit) != before
        assert job._stage_code_fingerprint(discover) == original_discover
