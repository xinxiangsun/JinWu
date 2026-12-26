"""Regression checks for GBM continuous data supplied as a selected Catalog."""
from __future__ import annotations

import json

import pytest

import jinwu.fermi.gbm.pipeline as gbm
from jinwu.instruments import Catalog, DataFile, Manifest, instrument
from jinwu.workflows.pipeline import PipelineStage, StageResult, pipeline


def _forbid(*args, **kwargs):
    raise AssertionError("Catalog execution must not search archive folders")


def _files(tmp_path):
    data = tmp_path / "archive"
    data.mkdir()
    poshist = data / "glg_poshist_all_260109_v00.fit"
    tte = data / "glg_tte_n9_260109_23z_v00.fit.gz"
    cspec = data / "glg_cspec_n9_260109_v00.pha"
    for path in (poshist, tte, cspec):
        path.write_text(path.name)
    products = [
        DataFile(poshist, "poshist", "archive", "Fermi", "GBM"),
        DataFile(tte, "tte", "archive", "Fermi", "GBM", detector="n9"),
        DataFile(cspec, "cspec", "archive", "Fermi", "GBM", detector="n9"),
    ]
    manifest = Manifest(data, "Fermi", "GBM", "gbm_archive", files=products, scan_mode="gbm")
    return Catalog(data, [manifest]), poshist, tte, cspec


def _runner(catalog, tmp_path, *, config=None, **kwargs):
    return pipeline(config or instrument("GBMContinuous"), catalog, target_name="Mrk 421",
                    ra_deg=166.1138, dec_deg=38.2088, start_utc="2026-01-09T23:24:19.175",
                    stop_utc="2026-01-09T23:25:20.500", output_root=tmp_path / "analysis",
                    background_windows_met=((789692763.0, 789693854.175), (789693935.50005, 789695735.50005)),
                    **kwargs)


@pytest.fixture
def stages(monkeypatch):
    checked = {"poshist": [], "tte": []}
    monkeypatch.setattr(gbm.GBMPipeline, "_search_roots", _forbid)
    monkeypatch.setattr(gbm.GBMPipeline, "_find_poshist_files", _forbid)
    monkeypatch.setattr(gbm.GBMPipeline, "_find_product_files", _forbid)
    monkeypatch.setattr(gbm.GBMPipeline, "_stage_preflight", lambda *args: StageResult())

    def coverage(interval, poshist):
        checked["poshist"].append(poshist)
        return gbm.GBMCoverageResult(
            "full" if poshist else "data_missing", interval, 1.0 if poshist else 0.0,
            interval.duration_s if poshist else 0.0,
            ((interval.start_met, interval.stop_met),) if poshist else (),
            () if poshist else ("poshist_missing",),
            {"n9": 20.0} if poshist else {}, str(poshist) if poshist else None, False, 1.0,
        )

    def gti(paths, intervals):
        checked["tte"].append(tuple(paths))
        return {"required_intervals_met": intervals, "missing_intervals_met": [] if paths else [intervals[0]]}

    monkeypatch.setattr(gbm, "check_gbm_coverage", coverage)
    monkeypatch.setattr(gbm, "_tte_gti_coverage", gti)
    return checked


def test_catalog_uses_selected_files_and_cache_tracks_content(tmp_path, stages, monkeypatch):
    catalog, poshist, tte, cspec = _files(tmp_path)
    flow = _runner(catalog, tmp_path)
    # A caller can edit their Catalog later without changing a constructed run.
    extra_path = catalog.root / "decoy.pha"
    extra_path.write_text("not selected")
    extra = DataFile(extra_path, "cspec", "test", "Fermi", "GBM", detector="n9")
    catalog.manifests[0].files.append(extra)
    monkeypatch.setattr(gbm, "fetch_gbm_continuous_products", _forbid)
    monkeypatch.setattr(gbm, "fetch_gbm_products_for_interval", _forbid)
    result = flow.run(until="download")
    assert result.stages["download"] == "completed"
    assert flow.input.target_name == flow.input.target_id == result.source_name == "Mrk 421"
    payload = json.loads((flow.workspace / "data_manifest.json").read_text())
    assert payload["tte"] == {"n9": [str(tte)]}
    assert payload["cspec"] == {"n9": [str(cspec)]}
    assert payload["poshist_path"] == str(poshist)
    assert payload["data_origins"] == {str(tte): "catalog", str(cspec): "catalog"}
    assert stages == {"poshist": [poshist], "tte": [(tte,)]}
    catalog.manifests[0].files.pop()

    fit_only_change = instrument("GBMContinuous", significance_threshold_sigma=4.0,
                                 photon_index_sensitivity=(1.4, 2.6))
    fit_only_flow = _runner(catalog, tmp_path, config=fit_only_change)
    assert fit_only_flow._stage_config_fingerprint(PipelineStage("fit")) != flow._stage_config_fingerprint(PipelineStage("fit"))
    assert fit_only_flow.run(until="download", resume=True).stages["download"] == "completed"
    assert stages == {"poshist": [poshist], "tte": [(tte,)]}

    tte.write_text("replacement event data")
    fit_only_flow.run(until="download", resume=True)
    assert stages == {"poshist": [poshist], "tte": [(tte,), (tte,)]}
    poshist.write_text("replacement position history")
    fit_only_flow.run(until="download", resume=True)
    assert stages["poshist"] == [poshist, poshist]
    assert catalog.manifests[0].files[0].path == poshist


def test_catalog_does_not_substitute_missing_selected_detector(tmp_path, stages):
    catalog, _, _, _ = _files(tmp_path)
    for item in catalog.manifests[0].files[1:]:
        item.detector = "na"
    flow = _runner(catalog, tmp_path)
    result = flow.run(until="download")
    assert result.science_status == "needs_review"
    assert "n9" in result.message
    assert "na" not in json.loads((flow.workspace / "data_manifest.json").read_text())["tte"]


def test_catalog_download_registers_only_returned_paths_and_survives_restart(tmp_path, stages, monkeypatch):
    catalog, _, tte, cspec = _files(tmp_path)
    catalog.manifests[0].files[:] = catalog.manifests[0].files[1:2]
    calls = []

    def fetch_poshist(interval, *, destination, products):
        assert products == ("poshist",)
        destination.mkdir(exist_ok=True)
        path = destination / "glg_poshist_all_260109_v00.fit"
        path.write_text("selected position history")
        calls.append(path)
        return gbm.GBMDataManifest(destination, poshist_paths=(path,), downloaded_paths=(path,))

    def fetch_data(start, stop, *, destination, detectors, products):
        assert detectors == ("n9",)
        assert products == ("tte", "cspec")
        path = destination / cspec.name
        path.write_text("selected cspec")
        calls.append(path)
        return gbm.GBMDataManifest(destination, cspec_paths=(path, cspec), downloaded_paths=(path,))

    monkeypatch.setattr(gbm, "fetch_gbm_continuous_products", fetch_poshist)
    monkeypatch.setattr(gbm, "fetch_gbm_products_for_interval", fetch_data)
    flow = _runner(catalog, tmp_path, download=True)
    flow._cache_dir.mkdir(parents=True)
    (flow._cache_dir / "glg_cspec_n9_260109_v01.pha").write_text("unlisted cache file")
    result = flow.run(until="download")
    assert result.stages["download"] == "completed"
    coverage = json.loads((flow.workspace / "coverage.json").read_text())
    inventory = json.loads((flow.workspace / "data_manifest.json").read_text())
    assert len(calls) == 2 and coverage["poshist_origin"] == "fetch"
    assert inventory["cspec"] == {"n9": [str(calls[1])]}
    assert inventory["data_origins"] == {str(tte): "catalog", str(calls[1]): "fetch"}
    assert len(catalog.manifests[0].files) == 1

    # The same inventory is available to a fresh process without a broad cache search or fetch.
    restarted = _runner(catalog, tmp_path, download=True)
    assert restarted.run(until="download", resume=False).stages["download"] == "completed"
    assert len(calls) == 2
    offline = _runner(catalog, tmp_path, download=False)
    stopped = offline.run(until="download", resume=True)
    assert stopped.stages["coverage"] == "needs_review"
    assert len(calls) == 2


def test_catalog_rejects_foreign_mode_and_unscanned_poshist(tmp_path):
    catalog, _, _, _ = _files(tmp_path)
    with pytest.raises(ValueError, match="position history must be present"):
        _runner(catalog, tmp_path, poshist_paths=(tmp_path / "outside.fit",))
    with pytest.raises(ValueError, match="target_name and source_name"):
        _runner(catalog, tmp_path, source_name="different source")
    catalog.manifests[0].scan_mode = "gbm-spectra"
    with pytest.raises(ValueError, match="continuous analysis requires an archive catalog"):
        _runner(catalog, tmp_path)
    catalog.manifests[0].scan_mode = "gbm"
    catalog.manifests[0].layout = "gbm_spectra"
    with pytest.raises(ValueError, match="continuous analysis requires an archive catalog"):
        _runner(catalog, tmp_path)


def test_gbm_configuration_and_report_code_are_stage_local(tmp_path):
    catalog, *_ = _files(tmp_path)
    job = _runner(catalog, tmp_path)
    other = _runner(catalog, tmp_path, config=instrument("GBMContinuous", lc_bin_s=2.0))
    assert [stage.name for stage in job.stages
            if job._stage_config_fingerprint(stage) != other._stage_config_fingerprint(stage)] == ["lightcurve"]
    assert set(job.implementation_hashes()[1]) == {stage.name for stage in job.stages}
    assert [stage.name for stage in job.stages if any(
        path.name == "report.py" for path in job.stage_code_dependencies(stage)
    )] == ["report"]
