from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest
from astropy.io import fits
from astropy.table import Table

from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle
from jinwu.instruments.config import WXT
from jinwu.workflows.pipeline import PipelineStage, StageResult, pipeline
from jinwu.instruments.ep_reports import render_observation_summary, render_wechat_fit_messages
from jinwu.ep.wxt import WXTPointingInput, WXTPointingPipeline, observation
from jinwu.ep.wxt import pipeline as wxt
from jinwu.workflows.dependencies import code_dependency_files


def _input(tmp_path):
    return WXTPointingInput(
        target_id="cache-check", root=tmp_path, output_root=tmp_path / "results",
        ra_deg=1.0, dec_deg=2.0,
    )


def test_wxt_resume_rechecks_external_regions_and_approval(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("obs.evt", "obs.exp", "obs.rmf", "obs.arf")]
    for path in paths:
        path.touch()
    files = wxt.WXTObservationFiles(*paths, "00000000001", "CMOS48", "s1")
    monkeypatch.setattr(wxt, "discover_wxt_files", lambda *a, **kw: files)
    source, background = tmp_path / "src.reg", tmp_path / "bkg.reg"
    source.write_text("physical\ncircle(10,10,67)\n")
    background.write_text("physical\nannulus(10,10,134,268)\n")
    inputs = replace(_input(tmp_path), source_region=source, background_region=str(background),
                     response_compatible=True)
    job = WXTPointingPipeline(inputs, config=WXT())
    job.run(until="regions")
    for original, name, edited in (
        (source, "source.reg", "physical\ncircle(10,10,48)\n"),
        (background, "background.reg", "physical\nannulus(10,10,134,280)\n"),
    ):
        job.approve_regions()
        job.run(until="regions", resume=True)
        assert job._has_current_region_approval()
        original.write_text(edited)
        job.run(until="regions", resume=True)
        assert (job.workspace / "regions" / name).read_text() == edited
        assert not job._has_current_region_approval()
    background.unlink()
    with pytest.raises(FileNotFoundError):
        job.run(until="regions", resume=True)


@pytest.mark.parametrize("method", ["mle", "bxa"])
def test_wxt_flux_band_change_resumes_upstream_stages(tmp_path, monkeypatch, method):
    executed = []

    def execute(job, stage, context):
        executed.append(stage.name)
        if stage.name == "fit":
            return StageResult(data={"flux_band_keV": list(job._fit_flux_band_keV),
                                     "channel_rule": job.config.spectrum.channel_rule,
                                     "group_channel_range": job.config.spectrum.group_channel_range})
        if stage.name == "fluxcurve":
            return StageResult(data=context["fit"].data)
        return StageResult()

    monkeypatch.setattr(WXTPointingPipeline, "execute_stage", execute)
    monkeypatch.setattr(WXTPointingPipeline, "build_result", lambda job, context: context)

    config = WXT(fitting=replace(WXT().fitting, method=method))
    inputs = _input(tmp_path)
    job = WXTPointingPipeline(inputs, config=config)
    job.run(resume=False)
    executed.clear()

    job.run(resume=True)
    assert executed == []

    new_curve = replace(config.flux_curve, energy_range_keV=(0.8, 3.0))
    changed = WXT(fitting=config.fitting, flux_curve=new_curve)
    result = WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fit", "fluxcurve", "report"]
    assert result["fluxcurve"].data["flux_band_keV"] == [0.8, 3.0]

    executed.clear()
    changed = WXT(fitting=config.fitting, flux_curve=replace(new_curve, build_quicklook=False))
    WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fluxcurve", "report"]

    executed.clear()
    changed.spectrum = replace(changed.spectrum, channel_rule="overlap")
    WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fit", "fluxcurve", "report"]

    executed.clear()
    changed.spectrum = replace(changed.spectrum, group_channel_range=(50, 399))
    WXTPointingPipeline(inputs, config=changed).run(resume=True)
    assert executed == ["fit", "fluxcurve", "report"]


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
    assert fingerprint(bxa, (0.5, 4.0)) != fingerprint(bxa, (0.8, 3.0))


def test_wxt_custom_band_label_uses_fitted_flux_limits(tmp_path):
    curve = replace(WXT().flux_curve, energy_range_keV=(0.8, 3.0))
    inputs = _input(tmp_path)
    mle = WXTPointingPipeline(inputs, config=WXT(flux_curve=curve))
    bxa = WXTPointingPipeline(inputs, config=WXT(
        flux_curve=curve, fitting=replace(WXT().fitting, method="bxa"),
    ))
    assert mle._flux_curve_band_label == "0.8-3 keV"
    assert bxa._flux_curve_band_label == "0.8-3 keV"


def test_wxt_single_block_bxa_uses_requested_cflux_band(tmp_path, monkeypatch):
    from jinwu.spectral import bxa_fit

    config = WXT()
    config.fitting = replace(config.fitting, method="bxa", comparison_intervals=())
    config.flux_curve = replace(config.flux_curve, energy_range_keV=(0.8, 3.0))
    config.bxa = replace(config.bxa, flux_erange="1.0 2.0")
    job = WXTPointingPipeline(_input(tmp_path), config=config)
    calls = []

    def fit(prepared, **kwargs):
        calls.append(kwargs)
        return {"best_fit": {"parameters": {"cflux.lg10Flux": {"value": -10.0}}}}

    monkeypatch.setattr(wxt.fitting.WXTFitter, "_prepare_one", lambda *args: object())
    monkeypatch.setattr(bxa_fit, "fit_xray_models_bxa", fit)
    segment = {"index": 2, "source_pha": "s.pha", "fit_eligible": True}
    result = job._stage_fit({
        "galactic_absorption": StageResult(data={"tbabs_nh_1e22": 0.01}),
        "ogip_finalize": StageResult(),
        "bayesian_block_spectra": StageResult(data={"segments": [segment]}),
    })
    options, = calls
    assert options["flux_band_keV"] == (0.8, 3.0)
    assert options["flux_erange"] == "1.0 2.0"
    assert result.data["fits"]["bb002"]["parameters"]["cflux.lg10Flux"]["value"] == -10.0


def test_wxt_bxa_native_flux_uses_best_fit_and_real_counts(tmp_path):
    config = WXT()
    config.fitting = replace(config.fitting, method="bxa")
    config.flux_curve = replace(config.flux_curve, energy_range_keV=(0.8, 3.0))
    config.plotting = replace(config.plotting, enabled=False)
    job = WXTPointingPipeline(_input(tmp_path), config=config)
    params = {"cflux.lg10Flux": {"value": -10.0}, "cflux.Emin": {"value": 0.8},
              "cflux.Emax": {"value": 3.0}}
    fit = {"best_fit": {"parameters": params}, "posterior": [[-9.0]]}
    native = {"start_met": 1.0, "stop_met": 4.0}
    context = {"fit": StageResult(data={"fits": {"pipeline": fit}}),
               "pipeline_spectrum": StageResult(data=native), "duration": StageResult(),
               "bayesian_block_spectra": StageResult(), "ogip_finalize": StageResult()}
    for significance, detected in [(None, False), (0.0, False), (3.0, False), (4.2, True)]:
        native["count_checks"] = {"significance": significance}
        stage = job._stage_fluxcurve(context)
        point, = stage.data["aggregate_points"]
        assert point["flux"] == 1e-10
        assert point["is_detection"] is detected and point["is_upper_limit"] is False
        assert point["significance"] == significance
        assert json.loads(Path(stage.outputs["manifest"]).read_text())["aggregate_points"] == [point]
        table = Table.read(stage.outputs["ecsv"])
        assert (table["energy_min_keV"][0], table["energy_max_keV"][0]) == (0.8, 3.0)
        assert (table["count_energy_min_keV"][0], table["count_energy_max_keV"][0]) == (0.5, 4.0)
        assert bool(table["is_detection"][0]) is detected
        assert "significance" in table.colnames
    params["cflux.Emin"]["value"] = 0.5
    with pytest.raises(ValueError, match="band"):
        job._stage_fluxcurve(context)


def test_wxt_fit_eligibility_does_not_decide_detection(tmp_path):
    config = WXT()
    config.flux_curve = replace(config.flux_curve, detection_sigma=4.0, build_quicklook=False)
    config.plotting = replace(config.plotting, enabled=False)
    job = WXTPointingPipeline(_input(tmp_path), config=config)
    fit = {"parameters": {"cflux.lg10Flux": {"value": -10.0}}}
    values = [-4.5, 0.0, 3.5, 4.0, 4.5, None, float("nan")]
    segments = [dict(index=i, start=i, stop=i+1, fit_eligible=True, significance=s)
                for i, s in enumerate(values)]
    fits = {f"bb{i:03d}": fit for i in range(len(values))}
    context = {
        "fit": StageResult(data={"fits": dict(fits, t90=fit)}),
        "pipeline_spectrum": StageResult(),
        "duration": StageResult(data={"t90_tstart": 0.0, "t90_tstop": 7.0}),
        "bayesian_block_spectra": StageResult(data={"segments": segments}),
        "ogip_finalize": StageResult(data={"count_checks": {"significance": 5.1}}),
    }
    result = job._stage_fluxcurve(context)
    points = result.data["science_points"]
    assert [p["is_detection"] for p in points] == [False, False, False, False, True, False, False]
    assert points[-1]["significance"] is None
    assert all(p["is_upper_limit"] is False for p in points)
    t90, = result.data["aggregate_points"]
    assert t90["significance"] == 5.1 and t90["is_detection"]


def test_wxt_groups_only_complete_ebounds_channels_before_fitting():
    from jinwu.ogip.grouping import channel_mask_for_band

    assert WXT().spectrum.group_channel_range == "fit"
    assert WXT().spectrum.channel_rule == "contained"
    ebounds = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="I", array=[10, 11, 12, 13, 14]),
        fits.Column(name="E_MIN", format="E", unit="keV", array=[0.4, 0.5, 0.7, 3.9, 4.0]),
        fits.Column(name="E_MAX", format="E", unit="keV", array=[0.5, 0.7, 3.9, 4.0, 4.1]),
    ], name="EBOUNDS")
    for band, expected in (((0.5, 4.0), [11, 12, 13]), ((0.6, 3.95), [12]), ((0.7, 4.0), [12, 13])):
        mask = channel_mask_for_band(ebounds, band)
        assert ebounds.data["CHANNEL"][mask].tolist() == expected
    for band in ((0.5, 4.0), (0.6, 3.95)):
        mask = channel_mask_for_band(ebounds, band, rule="overlap")
        assert ebounds.data["CHANNEL"][mask].tolist() == [11, 12, 13]
    with pytest.raises(ValueError, match="channel_rule"):
        replace(WXT().spectrum, channel_rule="typo")
    with pytest.raises(ValueError, match="No complete"):
        channel_mask_for_band(ebounds, (0.51, 0.66))


def test_pi_bands_partition_the_grid_at_single_precision(tmp_path):
    import numpy as np
    from jinwu.ep.wxt.spectra import event_pi_ranges

    rmf = tmp_path / "grid.rmf"
    pi = np.arange(401)
    edges = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="I", array=pi),
        fits.Column(name="E_MIN", format="E", unit="keV", array=pi / 100),
        fits.Column(name="E_MAX", format="E", unit="keV", array=(pi + 1) / 100),
    ], name="EBOUNDS")
    edges.writeto(rmf)
    config = WXT().extraction
    assert event_pi_ranges(rmf, config) == {"full": (50, 399), "soft": (50, 139), "hard": (140, 399)}
    old = replace(config.bands["soft"], pi_range=(50, 140))
    with pytest.raises(ValueError, match="disagrees with EBOUNDS"):
        event_pi_ranges(rmf, replace(config, bands={**config.bands, "soft": old}))


def test_wxt_analysis_modules_do_not_invalidate_reduction(tmp_path):
    from jinwu.workflows import flux as common_flux

    job = WXTPointingPipeline(_input(tmp_path), config=WXT())
    deps = {stage.name: set(code_dependency_files(job.stage_code_dependencies(stage)))
            for stage in job.stages}
    for module, expected in ((wxt.fitting, {"fit"}), (wxt.flux, {"fluxcurve"}),
                             (common_flux, {"fluxcurve", "report"}), (wxt.report, {"report"})):
        assert {name for name, files in deps.items() if Path(module.__file__) in files} == expected
    assert Path(wxt.geometry.__file__) in deps["regions"] & deps["exposure_arm_qc"]
    assert Path(wxt.exposure.__file__) in deps["exposure_arm_qc"] - deps["regions"]
    assert Path(wxt.regions.__file__) in deps["regions"] - deps["exposure_arm_qc"]
    assert Path(wxt.spectra.__file__) in deps["pipeline_spectrum"] & deps["ogip_finalize"]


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
    obsid = "00000000001"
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
    job = pipeline(config, catalog, target_name="EP-example",
                   source_label="s1", **coordinates)
    legacy = WXTPointingPipeline.from_catalog(
        catalog, config=config, target_id="EP-example", source_id="s1", **coordinates,
    )
    both = WXTPointingPipeline.from_catalog(
        catalog, config=config, target_name="EP-example", target_id="EP-example",
        source_label="s1", source_id="s1", **coordinates,
    )

    assert job.input.target_name == job.input.target_id == "EP-example"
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
    monkeypatch.setattr(observation, "scan", rescan)

    def run(source_label):
        job = WXTPointingPipeline.from_catalog(
            catalog.select_source(source_label), config=WXT(detector="CMOS48"),
            target_name="same-target", ra_deg=1, dec_deg=2, obsid="00000000001",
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
    ("none", {"detector": "CMOS49"}, "00000000001/CMOS48"),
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

    monkeypatch.setattr(observation, "scan", scan)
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
