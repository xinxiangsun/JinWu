from dataclasses import asdict, replace

import pytest

from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle
from jinwu.instruments.config import WXT
from jinwu.workflows.pipeline import PipelineStage, StageResult, pipeline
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


def _catalog(tmp_path):
    obsid = "11900560514"
    manifest = Manifest(tmp_path, "EP", "WXT", "test", obsid=obsid, detector="CMOS48")

    def product(role, name, source_id=None):
        path = tmp_path / name
        path.write_text(name)
        item = DataFile(path, role, "test", "EP", "WXT", obsid=obsid,
                        detector="CMOS48", source_id=source_id)
        manifest.files.append(item)
        return item

    shared_rmf = product("rmf", "wxt.rmf")
    product("cleaned_event", "wxt_po_cl.evt")
    for source_id in ("s1", "s2"):
        source = product("source_pha", f"{source_id}.pha", source_id)
        background = product("background_pha", f"{source_id}.bak", source_id)
        arf = product("arf", f"{source_id}.arf", source_id)
        product("source_region", f"{source_id}.reg", source_id)
        manifest.bundles.append(SpectrumBundle(
            source, background, arf, shared_rmf, None, obsid,
            detector="CMOS48", source_id=source_id,
        ))
    return Catalog(tmp_path, [manifest])


def test_wxt_catalog_names_preserve_the_legacy_input_and_serialization(tmp_path):
    catalog = _catalog(tmp_path)
    config = WXT()
    coordinates = {"ra_deg": 1, "dec_deg": 2}
    job = pipeline(config, catalog, target_name="EP260119a",
                   source_label="s1", **coordinates)
    legacy = WXTPointingPipeline.from_catalog(
        catalog, config=config, target_id="EP260119a", source_id="s1", **coordinates,
    )
    both = WXTPointingPipeline.from_catalog(
        catalog, config=config, target_name="EP260119a", target_id="EP260119a",
        source_label="s1", source_id="s1", **coordinates,
    )

    assert job.input.target_name == job.input.target_id == "EP260119a"
    assert job.input.source_label == job.input.source_id == "s1"
    assert asdict(job.input) == asdict(legacy.input) == asdict(both.input)
    assert job._input_fingerprint() == legacy._input_fingerprint()

    result = job.run(until="discover")
    assert result.files.source_label == result.files.source_id == "s1"
    assert asdict(result.files)["source_id"] == "s1"
    assert "source_label" not in asdict(result.files)


@pytest.mark.parametrize(("names", "exception", "message"), [
    ({}, TypeError, "target_name is required"),
    ({"target_name": "A", "target_id": "B"}, ValueError, "target_name and target_id must agree"),
    ({"target_name": "A", "source_label": "s1", "source_id": "s2"}, ValueError,
     "source_label and source_id must agree"),
])
def test_wxt_catalog_rejects_missing_or_conflicting_names(tmp_path, names, exception, message):
    with pytest.raises(exception, match=message):
        WXTPointingPipeline.from_catalog(
            _catalog(tmp_path), config=WXT(), ra_deg=1, dec_deg=2, **names,
        )


def test_wxt_catalog_selection_and_response_content_invalidate_discovery(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    calls = []
    discover = WXTPointingPipeline._stage_discover

    def record(job, context):
        result = discover(job, context)
        calls.append(result.data["source_id"])
        return result

    def rescan(*args, **kwargs):
        pytest.fail("discover tried to scan a supplied catalog")

    monkeypatch.setattr(WXTPointingPipeline, "_stage_discover", record)
    monkeypatch.setattr(wxt, "scan", rescan)

    def run(source_label):
        job = WXTPointingPipeline.from_catalog(
            catalog.select_source(source_label), config=WXT(detector="CMOS48"),
            target_name="same-target", ra_deg=1, dec_deg=2, obsid="11900560514",
            output_root=tmp_path / "results",
        )
        return job.run(until="discover", resume=True)

    first = run("s1")
    assert first.files.source_label == "s1"
    assert first.files.pipeline_source_pha.name == "s1.pha"
    assert first.files.arf.name == "s1.arf"
    assert first.files.source_region.name == "s1.reg"
    assert run("s1").files == first.files
    assert calls == ["s1"]

    second = run("s2")
    assert second.files.pipeline_source_pha.name == "s2.pha"
    assert second.files.arf.name == "s2.arf"
    assert calls == ["s1", "s2"]
    second.files.rmf.write_text("changed response at the same path")
    assert run("s2").files == second.files
    assert calls == ["s1", "s2", "s2"]
    assert [bundle.source_id for bundle in catalog.bundles] == ["s1", "s2"]
    assert sorted(item.source_id for item in catalog.manifests[0].by_role("arf")) == ["s1", "s2"]


@pytest.mark.parametrize(("change", "input_options", "message"), [
    ("none", {}, "multiple sources"),
    ("none", {"detector": "CMOS49"}, "11900560514/CMOS48"),
    ("selected", {"source_label": "s2"}, "available: s1"),
    ("multiple_cmos", {}, "CMOS48.*CMOS49"),
    ("foreign", {}, "other instruments: FXT"),
])
def test_wxt_rejects_ambiguous_or_excluded_catalog_choices_before_workspace(
    tmp_path, change, input_options, message,
):
    catalog = _catalog(tmp_path)
    if change == "selected":
        catalog = catalog.select_source("s1")
    elif change == "multiple_cmos":
        catalog.manifests.append(replace(catalog.manifests[0], detector="CMOS49"))
    elif change == "foreign":
        catalog.manifests.append(Manifest(tmp_path, "EP", "FXT", "test"))

    output = tmp_path / "results"
    job = WXTPointingPipeline.from_catalog(
        catalog, config=WXT(), target_name="same-target", ra_deg=1, dec_deg=2,
        output_root=output, **input_options,
    )
    with pytest.raises(ValueError, match=message):
        job.run(until="discover")
    assert not output.exists()


def test_wxt_catalog_uses_config_detector_pattern_and_preserves_directory_entry(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path).select_source("s1")
    catalog.manifests.append(replace(catalog.manifests[0], detector="CMOS49"))
    config = WXT(detector_pattern="cmos48")
    inputs = _input(tmp_path)
    job = WXTPointingPipeline(inputs, config=config, catalog=catalog)
    selected = job.run(until="discover").files
    assert selected.detector == "CMOS48"

    calls = []

    def scan(root, *, config):
        calls.append((root, config))
        return replace(catalog, manifests=[catalog.manifests[0]])

    monkeypatch.setattr(wxt, "scan", scan)
    legacy = WXTPointingPipeline(inputs, config=config).run(until="discover", resume=False)
    assert legacy.files == selected
    assert calls == [(tmp_path, config)]


def test_wxt_catalog_can_discover_events_without_prepared_spectrum(tmp_path):
    catalog = _catalog(tmp_path).select_source("s1")
    manifest = catalog.manifests[0]
    manifest.bundles = []
    manifest.files = [
        item for item in manifest.files if item.role not in {"source_pha", "background_pha"}
    ]
    selected = WXTPointingPipeline(_input(tmp_path), config=WXT(), catalog=catalog)
    result = selected.run(until="discover")
    assert result.files.cleaned_event.name == "wxt_po_cl.evt"
    assert result.files.arf.name == "s1.arf"
    assert result.files.pipeline_source_pha is None



def test_wxt_catalog_excludes_files_from_other_pointings_in_the_same_manifest(tmp_path):
    catalog = _catalog(tmp_path).select_source("s1")
    other_event = tmp_path / "elsewhere_po_cl.evt"
    other_event.write_text("other pointing")
    manifest = catalog.manifests[0]
    cleaned_event = manifest.by_role("cleaned_event")[0]
    manifest.files.append(replace(cleaned_event, path=other_event, detector="CMOS49"))

    job = WXTPointingPipeline(_input(tmp_path), config=WXT(), catalog=catalog)
    assert job.run(until="discover").files.cleaned_event == cleaned_event.path
    assert len(manifest.by_role("cleaned_event")) == 2
