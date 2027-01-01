"""
Tests for pipeline stage_code_dependencies（AUD-01 回归）
==========================================================

--- 中文说明 ---
阶段缓存的代码指纹依赖各管线声明的 ``stage_code_dependencies``。本文件验证：
  Part 1: 各管线（ep.wxt / swift.grb / swift.bat survey / gw）声明的依赖文件都存在
  Part 2: WXT fit 阶段登记完整算法链（含延迟导入的 spectrum_prep/bxa_fit），
          duration 阶段登记 timescale 和 binning
  Part 3: 指纹对文件内容变化敏感
  Part 4: 声明了但不存在的依赖必须显式报错（基类不再静默 sha256=None）

--- English ---
Validates that every pipeline stage declares existing code dependencies,
that WXT declares the full algorithm chain, and that the base-class
fingerprint is content-sensitive and fails loudly on missing files.

运行方式 / Run:
    python -m pytest test/test_stage_code_deps.py -v
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from jinwu.settings import ExecutionConfig
from jinwu.instruments.config import WXT
from jinwu.workflows.dependencies import code_dependency_files, stage_source_hashes
from jinwu.workflows.pipeline import (
    InstrumentPipeline, PipelineInput, PipelineStage, StageResult, pipeline, register_pipeline,
)
from jinwu.ep.wxt.pipeline import WXTPointingInput, WXTPointingPipeline
from jinwu.swift.bat.survey import BATSurveyPipeline
from jinwu.swift.grb.pipeline import SwiftGRBPipeline

try:
    from jinwu.gw.pipeline import GWPipeline
except ImportError:  # pragma: no cover - jinwu-gw 是独立发行包，可选安装
    GWPipeline = None

_PIPELINE_CLASSES = [WXTPointingPipeline, SwiftGRBPipeline, BATSurveyPipeline]
if GWPipeline is not None:
    _PIPELINE_CLASSES.append(GWPipeline)


# =============================================================================
# Part 1 — 声明的依赖文件必须真实存在
# =============================================================================

@pytest.mark.parametrize("cls", _PIPELINE_CLASSES)
def test_all_declared_code_dependencies_exist(cls):
    """每条管线的每个阶段，其声明的代码依赖文件都必须真实存在（AUD-01）。"""
    for stage in cls.stages:
        deps = code_dependency_files(cls.stage_code_dependencies(None, stage))
        for path in deps:
            assert path.is_file(), (
                f"{cls.__name__} stage {stage.name!r}: 缺失依赖 {path}"
            )


# =============================================================================
# Part 2 — WXT 声明完整性
# =============================================================================

def test_wxt_factory_constructs_pointing_pipeline(tmp_path):
    inputs = WXTPointingInput(root=tmp_path, target_id="test", ra_deg=1.0, dec_deg=2.0)

    assert isinstance(pipeline(WXT(), inputs), WXTPointingPipeline)


def test_wxt_fit_stage_declares_full_algorithm_chain():
    """fit 阶段必须登记实际执行路径上的核心模块（含延迟导入）。"""
    deps = {
        stage.name: WXTPointingPipeline.stage_code_dependencies(None, stage)
        for stage in WXTPointingPipeline.stages
    }
    fit_names = {p.name for p in deps["fit"]}
    assert {"fit.py", "spectrum_prep.py", "bxa_fit.py", "config.py"} <= fit_names


def test_wxt_duration_stage_declares_timescale():
    """duration 跟踪时标估计与时间分箱实现。"""
    deps = {
        stage.name: WXTPointingPipeline.stage_code_dependencies(None, stage)
        for stage in WXTPointingPipeline.stages
    }
    sources = {path.parts[-2:] for path in code_dependency_files(deps["duration"])}
    assert {
        ("timing", "timescale.py"), ("timing", "binning.py"), ("timing", "duration.py"),
        ("ogip", "xselect.py"), ("ogip", "rebin.py"), ("integrations", "libxselect.py"),
        ("io", "events.py"), ("io", "lightcurve.py"),
    } <= sources


# =============================================================================
# Part 3/4 — 基类指纹行为
# =============================================================================

def test_handler_edit_is_local_and_unknown_dispatch_is_conservative():
    source = b"""class Example:
    def _stage_fit(self):
        return 1

    def _stage_report(self):
        return 'A'

    def shared(self):
        return 2
"""
    stages = ("fit", "report")
    shared, before = stage_source_hashes(source, "Example", stages)
    edited = source.replace(b"return 'A'", b"title = 'B'\n        return title")
    same, after = stage_source_hashes(edited, "Example", stages)
    assert same == shared
    assert before["fit"] == after["fit"] and before["report"] != after["report"]
    assert stage_source_hashes(source.replace(b"return 2", b"return 3"), "Example", stages)[0] != shared
    from hashlib import sha256

    for text in (source, edited):
        fallback, handlers = stage_source_hashes(text, "Example", (*stages, "unknown"))
        assert not handlers and fallback == sha256(text).hexdigest()


def test_stage_code_fingerprint_is_content_sensitive(tmp_path):
    """依赖文件内容变化必须改变指纹。"""
    f = tmp_path / "dep.py"
    f.write_text("x = 1\n")
    ns = SimpleNamespace(stage_code_dependencies=lambda stage: (f,))
    stage = PipelineStage("any")
    h1 = InstrumentPipeline._stage_code_fingerprint(ns, stage)
    f.write_text("x = 2\n")
    h2 = InstrumentPipeline._stage_code_fingerprint(ns, stage)
    assert h1 != h2


def test_stage_code_fingerprint_raises_on_missing_dependency(tmp_path):
    """声明了但不存在的依赖必须显式报错，而不是静默写 sha256=None。"""
    missing = tmp_path / "does_not_exist.py"
    ns = SimpleNamespace(stage_code_dependencies=lambda stage: (missing,))
    stage = PipelineStage("any")
    with pytest.raises(RuntimeError, match="声明的代码依赖不存在"):
        InstrumentPipeline._stage_code_fingerprint(ns, stage)


@dataclass
class _Config:
    name: str = "test"
    pipeline: str = "test"
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)


class _Pipeline(InstrumentPipeline):
    stages = (PipelineStage("first"), PipelineStage("second", ("first",)))

    def __init__(self, root):
        super().__init__(PipelineInput("test", root, root / "analysis"), config=_Config())
        self.executed = []

    def validate_input(self):
        pass

    def execute_stage(self, stage, context):
        self.executed.append(stage.name)
        products = self.workspace / "products"
        products.mkdir(exist_ok=True)
        if stage.name == "first":
            (products / "first.fits").write_text("required")
            return StageResult(outputs={"products": str(products)})
        summary = products / "summary.txt"
        summary.write_text("added by the next stage")
        return StageResult(outputs={"summary": str(summary)})

    def build_result(self, context):
        return context


def test_plan_checks_the_real_cache_without_writing_or_advancing_state(tmp_path):
    job = _Pipeline(tmp_path)
    assert list(job.plan()["action"]) == ["RERUN", "PENDING"]
    assert not job.workspace.exists() and not job.executed
    job.run()
    before = job.status()
    manifests = {p: p.stat().st_mtime_ns for p in job.workspace.rglob("*.json")}
    assert list(job.plan()["action"]) == ["REUSE", "REUSE"]
    assert list(job.plan(until="first", resume=False)["action"]) == ["RERUN"]
    (job.workspace / "products" / "first.fits").write_text("changed")
    plan = job.plan()
    assert list(plan["action"]) == ["RERUN", "PENDING"]
    assert "output" in plan["reason"][0]
    assert before == job.status() and job.executed == ["first", "second"]
    assert manifests == {p: p.stat().st_mtime_ns for p in job.workspace.rglob("*.json")}


def test_directory_snapshot_detects_missing_members_and_allows_downstream_additions(tmp_path):
    job = _Pipeline(tmp_path)
    job.run()
    job.executed.clear()
    job.run(resume=True)
    assert job.executed == []

    (job.workspace / "products" / "first.fits").unlink()
    job.run(resume=True)
    assert job.executed[0] == "first"
    assert (job.workspace / "products" / "first.fits").read_text() == "required"


@pytest.mark.parametrize("payload", ["{", [], {"schema_version": 77}, {"result": {"outputs": []}}])
def test_malformed_manifest_becomes_cache_miss(tmp_path, payload):
    job = _Pipeline(tmp_path)
    job.run()
    manifest = job.workspace / ".pipeline" / "first.json"
    if isinstance(payload, dict):
        payload = {**json.loads(manifest.read_text()), **payload}
    manifest.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    job.executed.clear()
    job.run(resume=True)
    assert job.executed[0] == "first"


def test_legacy_file_manifest_can_be_reused(tmp_path):
    job = _Pipeline(tmp_path)
    job.stages = (PipelineStage("second"),)
    job.run()
    manifest = job.workspace / ".pipeline" / "second.json"
    saved = json.loads(manifest.read_text())
    saved["schema_version"] = 2
    manifest.write_text(json.dumps(saved))
    job.executed.clear()
    job.run(resume=True)
    assert job.executed == []


@pytest.mark.parametrize("stages, until, error", [
    ((PipelineStage("first"), PipelineStage("last", ("second",)), PipelineStage("second")), None, RuntimeError),
    ((PipelineStage("first"), PipelineStage("first")), None, ValueError),
    ((PipelineStage("first"),), "second", ValueError),
])
def test_invalid_stage_graph_fails_before_outputs(tmp_path, stages, until, error):
    job = _Pipeline(tmp_path)
    job.stages = stages
    with pytest.raises(error):
        job.run(until=until)
    assert not job.workspace.exists()
    assert job.executed == []


def test_factory_registry_rejects_non_pipeline():
    with pytest.raises(TypeError, match="class with a run method"):
        register_pipeline("test.manifest_helper")(lambda: None)


def test_catalog_requires_explicit_pipeline_support(tmp_path):
    from jinwu.instruments import Catalog

    config = _Config(pipeline="test.input_only")
    register_pipeline(config.pipeline)(_Pipeline)
    with pytest.raises(TypeError, match="does not accept a Catalog"):
        pipeline(config, Catalog(tmp_path))


def test_spectral_stage_tracks_shared_xspec_implementation(tmp_path, monkeypatch):
    from jinwu.workflows import dependencies

    monkeypatch.setattr(dependencies, "_PACKAGE", tmp_path)
    fit = tmp_path / "spectral" / "fit.py"
    io = tmp_path / "io" / "__init__.py"
    prepare = tmp_path / "integrations" / "xspec" / "prepare.py"
    sources = dependencies.code_dependency_files([fit, io])
    assert prepare in sources
    for source in sources:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("version = 1\n")

    def fingerprint(path):
        job = SimpleNamespace(stage_code_dependencies=lambda stage: [path])
        return InstrumentPipeline._stage_code_fingerprint(job, PipelineStage("check"))

    before_fit, before_io = fingerprint(fit), fingerprint(io)
    prepare.write_text("version = 2\n")
    assert fingerprint(fit) != before_fit
    assert fingerprint(io) == before_io


def test_wxt_hashes_bin_geometry_and_keeps_background_fit_out_of_discovery():
    sources = {
        stage.name: {path.parts[-2:] for path in code_dependency_files(
            WXTPointingPipeline.stage_code_dependencies(None, stage)
        )}
        for stage in WXTPointingPipeline.stages
    }
    assert {("io", "fits.py"), ("ogip", "bins.py"), ("timing", "blocks.py")} <= sources["duration"]
    assert {("integrations", "heasoft_grouping.py"), ("io", "spectrum.py"),
            ("io", "response.py"), ("xspec", "prepare.py")} <= sources["fit"]
    assert ("xspec", "prepare.py") not in sources["discover"]


def test_response_analyses_track_shared_numerics_in_cache_keys():
    from jinwu.spectral import profiles, upperlimit

    for module in (profiles, upperlimit):
        files = code_dependency_files([Path(module.__file__)])
        names = {path.parts[-2:] for path in files}
        assert all(path.is_file() for path in files)
        assert {("spectral", "count_data.py"), ("spectral", "folding.py"),
                ("statistics", "_counts.py"), ("statistics", "count_profile.py")} <= names


@pytest.mark.parametrize(("pipeline_cls", "stage_name", "expected"), [
    (SwiftGRBPipeline, "bblocks", ("statistics", "significance.py")),
    (SwiftGRBPipeline, "fit", ("xspec", "prepare.py")),
    (BATSurveyPipeline, "fit", ("statistics", "upperlimit.py")),
    *[
        pytest.param(GWPipeline, stage_name, module,
                     marks=pytest.mark.skipif(GWPipeline is None, reason="jinwu-gw is not installed"))
        for stage_name, module in [
            ("load_skymap", ("localization", "skymap.py")),
            ("crossmatch", ("localization", "regions.py")),
            ("plot", ("plotting", "sky.py")),
            ("gbm_coverage", ("gbm", "coverage.py")),
            ("gbm_coverage", ("gbm", "poshist.py")),
            ("gbm_coverage", ("gbm", "pipeline.py")),
        ]
    ],
])
def test_plugin_stages_hash_shared_implementation(pipeline_cls, stage_name, expected):
    stage = next(stage for stage in pipeline_cls.stages if stage.name == stage_name)
    files = code_dependency_files(pipeline_cls.stage_code_dependencies(None, stage))
    assert expected in {path.parts[-2:] for path in files}


def test_wxt_tracks_native_time_gti_and_galactic_without_lf():
    from jinwu import gti, time
    from jinwu.ogip import selection
    from jinwu.spectral import galactic

    sources = {
        stage.name: set(code_dependency_files(WXTPointingPipeline.stage_code_dependencies(None, stage)))
        for stage in WXTPointingPipeline.stages
    }
    assert {Path(time.__file__), Path(gti.__file__)} <= sources["duration"]
    assert {Path(gti.__file__), Path(selection.__file__)} <= sources["t100_spectra"]
    assert Path(galactic.__file__) in sources["galactic_absorption"]
    assert all("lf" not in p.parts and p.name != "trigger.py" for paths in sources.values() for p in paths)


def test_wxt_tracks_packaged_and_override_xselect_mdb(tmp_path, monkeypatch):
    from jinwu.ftools import xselect_mdb

    bundled = Path(xselect_mdb.__file__).with_name("xselect.mdb")
    job = object.__new__(WXTPointingPipeline)
    extraction = PipelineStage("provisional_events")
    discovery = PipelineStage("discover")
    assert bundled in code_dependency_files(job.stage_code_dependencies(extraction))
    assert bundled not in code_dependency_files(job.stage_code_dependencies(discovery))

    override = tmp_path / "custom.mdb"
    monkeypatch.setenv("XSELECT_MDB", str(override))
    override.write_text("version one")
    first = job._stage_input_fingerprint(extraction)
    unrelated = job._stage_input_fingerprint(discovery)
    override.write_text("version two")
    assert job._stage_input_fingerprint(extraction) != first
    assert job._stage_input_fingerprint(discovery) == unrelated
