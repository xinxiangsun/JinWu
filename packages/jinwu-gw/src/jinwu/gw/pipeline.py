"""Resumable single-event GW coverage workflow."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.utils import iers
from jinwu.settings import ExecutionConfig
from jinwu.utils.provenance import (
    jsonable,
    safe_filename_token,
    sha256_file,
    write_json,
)
from jinwu.workflows.pipeline import (
    InstrumentPipeline,
    PipelineInput,
    PipelineStage,
    StageResult,
    _fingerprint,
    module_source_path,
    register_pipeline,
)

from ._inputs import prepare_layers
from .alert import fetch_skymap_url, fetch_superevent, read_notice, skymap_from_notice
from .archive import (
    migrate_flat,
    newer_product,
    publish,
    restore_coverage,
    restore_geometry,
    reusable_geometry,
    revision,
    sealed,
)
from .coverage import gbm_coverage_for_skymap
from .earth import _epedge, _wxt_frame, plot_earthmap, saa_status
from .gracedb import normalize_superevent_id
from .instruments import areas_deg2, select_instruments
from .layers import integrate_layers, layer_role, load_layers
from .models import CoverageResult, GWEvent, GWRunResult, SkyFootprint, scalar_time
from .plot import _report_overlays, plot_allsky, plot_gbm_diagnostic
from .public_data import GW_NAME, CatalogEvent
from .report import coverage_table
from .skymap import credible_region_stats, load_skymap


@dataclass(frozen=True, slots=True)
class GWPipelineInput(PipelineInput):
    """CLI-level input for one GW sky-coverage report."""

    notice: Path | str | None = None
    event: str | None = None
    notice_version: str | None = None
    skymap: Path | str | None = None
    time: str | None = None
    at: str | None = None
    layers: Path | str | None = None
    gbm_cache: Path | str | None = None
    gbm_mode: str = "auto"
    no_download: bool = False
    formats: tuple[str, ...] = ("png", "pdf")
    offline: bool = False
    allow_proxy_dns: bool = False
    ep_caldb: Path | str | None = None
    ep_archive: Path | str | None = None
    ep_cache: Path | str | None = None
    ep_index: Path | str | None = None
    ep_obs_id: str | None = None
    instruments: tuple[str, ...] | None = None
    svom_afst: Path | str | dict | None = None
    svom_tle: Path | str | dict | None = None
    svom_alignment: str = "nominal"
    svom_iers: Path | str | None = None
    gbm_detectors: bool | str | tuple[str, ...] = False
    ep: str = "observed"
    ep_plan: Path | str | None = None
    edge: Path | str | None = None


@dataclass(frozen=True, slots=True)
class GWConfig:
    """Configuration kept intentionally independent of instrument configs."""

    name: str = "GW"
    pipeline: str = "gw"
    moc_order: int = 10
    max_moc_order: int = 13
    probability_tolerance: float = 1e-3
    execution: ExecutionConfig = field(default_factory=lambda: ExecutionConfig(resume=False))
    max_interpolation_gap: u.Quantity = field(default_factory=lambda: 5 * u.s)


@dataclass(slots=True)
class _GWContext:
    event: GWEvent | None = None
    selection: Any = None
    svom: Any = None
    masks: dict[str, Any] = field(default_factory=dict)
    localizations: list[dict] = field(default_factory=list)
    skymap_path: Path | None = None
    skymap: Any = None
    layers: list[SkyFootprint] = field(default_factory=list)
    coverages: list[CoverageResult] = field(default_factory=list)
    probabilities: dict[str, float | None] = field(default_factory=dict)
    credible_regions: dict[str, Any] = field(default_factory=dict)
    moc_refinement: dict[str, Any] = field(default_factory=dict)
    area_deg2: dict[str, float | None] = field(default_factory=dict)
    output_paths: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


@register_pipeline("gw")
class GWPipeline(InstrumentPipeline[GWPipelineInput, GWRunResult]):
    """Single-event workflow using the shared jinwu pipeline machinery."""

    stages = (
        PipelineStage("load_alert"),
        PipelineStage("load_skymap", ("load_alert",)),
        PipelineStage("gbm_coverage", ("load_skymap",)),
        PipelineStage("crossmatch", ("gbm_coverage",)),
        PipelineStage("plot", ("crossmatch",)),
        PipelineStage("report", ("plot",)),
    )

    def __init__(self, input_data: GWPipelineInput, *, config: GWConfig | None = None):
        super().__init__(input_data, config=config or GWConfig())
        from jinwu.fermi.detectors import gbm_detector_names

        self._gbm_detectors = gbm_detector_names(input_data.gbm_detectors)
        self._root = self.workspace
        self._context = _GWContext()
        self._identity = {}
        self.instruments = select_instruments(input_data.instruments) if input_data.instruments is not None else ()
        if input_data.instruments is not None:
            # Old callers retain the previous cache/ep_caldb selection rules.
            self.input = replace(input_data, instruments=self.instruments,
                                 gbm_mode=input_data.gbm_mode if "GBM" in self.instruments else "none")
        self._uses_svom = bool({"GRM", "ECLAIRs"}.intersection(self.instruments))

    @property
    def skymap(self):
        """In-memory sky map for the last execution, or None without a localization."""
        if self._context.skymap is None and self._context.skymap_path is not None:
            self._context.skymap = load_skymap(self._context.skymap_path)
        return self._context.skymap

    def validate_input(self) -> None:
        selected = sum(value is not None for value in (self.input.notice, self.input.event, self.input.skymap))
        if selected != 1:
            raise ValueError("provide exactly one of notice, event, or skymap")
        if self.input.gbm_mode not in {"auto", "observed", "predicted", "none"}:
            raise ValueError("gbm_mode must be auto, observed, predicted, or none")

        job = self.input
        if job.svom_alignment not in ("nominal", "sstomp"):
            raise ValueError("svom_alignment must be nominal or sstomp")
        if job.ep not in ("auto", "observed", "planned"):
            raise ValueError("ep must be auto, observed or planned")
        if job.ep == "observed" and job.ep_plan is not None:
            raise ValueError("use ep='auto' or 'planned' with an EP plan")
        if job.ep_caldb is None and job.ep_cache is None and job.ep_archive is None and (
                job.ep_index is not None or job.ep_obs_id is not None):
            raise ValueError("supply an EP archive or cache for the specified observation")
        if job.ep_obs_id is not None and job.ep_index is not None:
            raise ValueError("choose only one of --ep-index and --ep-obs-id")
        if self.input.notice_version and not self.input.event:
            raise ValueError("--notice-version requires --event")
        if (self.input.offline and self.input.event and not self.input.notice_version
                and not GW_NAME.fullmatch(str(self.input.event))):
            raise ValueError("offline --event requires --notice-version filename,version")
        if self.input.skymap is not None and self.input.time is None:
            raise ValueError("--time is required with --skymap")
        if self.input.offline and str(self.input.skymap).lower().startswith(("http://", "https://")):
            raise ValueError("offline mode requires a local FITS or pinned GraceDB revision")
        if not self.input.formats or not set(self.input.formats) <= {"png", "pdf"}:
            raise ValueError("expected PNG or PDF output")
        gap = float(self.config.max_interpolation_gap.to_value(u.s))
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError("require a finite, positive max_interpolation_gap")
        tolerance = self.config.probability_tolerance
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("require positive finite probability_tolerance")
        if not 0 <= self.config.moc_order <= self.config.max_moc_order <= 29:
            raise ValueError("invalid MOC order range")

    def stage_code_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Hash the module files behind each stage so code edits invalidate caches.

        The mapping must stay a superset of each stage's real imports: the
        publish wheel-gate and ``test/test_stage_code_deps.py`` rely on these
        paths resolving to real installed files (AUD-01).
        """
        from jinwu import time
        from jinwu.localization import regions, skymap
        from jinwu.plotting import plotstyle
        from jinwu.utils import http, provenance

        module_dir = Path(__file__).resolve().parent
        files: dict[str, tuple[str, ...]] = {
            "load_alert": ("alert.py", "gracedb.py", "models.py", "public_data.py"),
            "load_skymap": ("skymap.py", "models.py", "alert.py"),
            "gbm_coverage": ("coverage.py", "skymap.py", "models.py", "archive.py"),
            "crossmatch": ("_inputs.py", "layers.py", "skymap.py", "models.py", "instruments.py"),
            "plot": ("plot.py", "models.py", "report.py", "instruments.py", "earth.py"),
            "report": ("report.py", "models.py", "gracedb.py", "archive.py", "earth.py"),
        }
        dependencies = [module_dir / name for name in files.get(stage.name, ())]
        if stage.name in files:
            dependencies.extend([module_source_path(time), module_source_path(InstrumentPipeline), module_dir / "pipeline.py"])
        if stage.name in {"load_alert", "gbm_coverage", "report"}:
            dependencies += [module_source_path(provenance), module_source_path(http)]
        if stage.name in {"load_skymap", "gbm_coverage", "crossmatch", "plot"}:
            dependencies += [module_source_path(skymap), module_source_path(regions)]
        if stage.name == "crossmatch":
            from jinwu.coordination import coverage as coordination
            from jinwu.coordination import gti
            from jinwu.fermi.gbm import coverage as gbm_masks
            from jinwu.io import fits, gti as clocks
            dependencies.extend(module_source_path(m) for m in (coordination, gti, clocks, fits, gbm_masks))
        if stage.name in {"crossmatch", "plot"} and getattr(self, "_wxt_files_used", False):
            from jinwu.ep import attitude
            from jinwu.ep.wxt import archive, fov
            from jinwu.ep import observation

            dependencies.extend(module_source_path(m) for m in (attitude, fov, archive, observation))
        elif stage.name in {"plot", "report"} and getattr(self, "input", None) and self.input.edge is not None:
            from jinwu.ep import attitude

            dependencies.append(module_source_path(attitude))
        if stage.name == "crossmatch" and getattr(self, "_plan", None) is not None:
            from jinwu.ep.wxt import plan

            dependencies.append(module_source_path(plan))
        if stage.name in {"crossmatch", "plot", "report"} and getattr(self, "_uses_svom", False):
            from jinwu.coordination import svom

            dependencies.extend((module_source_path(svom), module_dir / "_svom.py"))
        if stage.name == "plot":
            from jinwu.fermi import detectors
            from jinwu.plotting import sky
            dependencies += [module_source_path(sky), module_source_path(plotstyle), module_source_path(detectors)]
            if self is None or (self.input.gbm_mode != "none" and self.input.gbm_cache is not None):
                from jinwu.fermi.gbm import plot as gbm_plot

                dependencies.append(module_source_path(gbm_plot))
        if stage.name == "gbm_coverage" and (
            self is None or (self.input.gbm_mode != "none" and self.input.gbm_cache is not None)
        ):
            # GBM coverage delegates attitude selection and geometry to the
            # Fermi package; cache manifests must therefore track the actual
            # imported implementation instead of only the GW wrapper.
            from jinwu.fermi.gbm import archive, coverage, poshist, products, urls
            from jinwu.fermi.gbm import pipeline as gbm_pipeline
            dependencies.extend(module_source_path(m) for m in (archive, coverage, gbm_pipeline, poshist, products, urls))
        return tuple(dependencies)

    def input_fingerprint_data(self):
        # The same notice may arrive at a different path. Keep paths only in provenance.
        files = dict(self._identity.get("files", {}))
        for key in ("notice.json", "sky.fits", "wxt-plan.json"):
            if key in files:
                files[key] = {"sha256": files[key]["sha256"]}
        if self._identity.get("notice_content"):
            files["notice.json"] = {"content": self._identity["notice_content"]}
        return dict(self._identity, files=files)

    def include_config_in_input_fingerprint(self):
        # Execution settings (notably resume) do not change a sky integral.
        return False

    def stage_config_dependencies(self, stage):
        return self._identity.get("settings", {})

    def _resolve(self, directory):
        """Resolve an alert once before inspecting any cached stage."""
        job = self.input
        if job.event and GW_NAME.fullmatch(str(job.event)):
            if job.notice_version:
                raise ValueError("notice versions apply only to GraceDB events")
            catalog = CatalogEvent(job.event, self._root, offline=job.offline, allow_proxy_dns=job.allow_proxy_dns)
            path, label = catalog.skymap_path()
            meta = dict(catalog=catalog.info["catalog"], grace_id=catalog.info["grace_id"],
                        analysis=label, instruments=catalog.info["detectors"], doi=catalog.info["doi"])
            event = GWEvent(job.event, catalog.time, alert_type="GWTC", notice_version=catalog.version, metadata=meta)
            return event, path, dict(selection="catalog", map_version=label, source=str(path),
                                     sha256=sha256_file(path), catalog=catalog.info)
        if job.event:
            sid = normalize_superevent_id(job.event)
            return fetch_superevent(
                sid, directory, notice_version=job.notice_version, allow_proxy_dns=job.allow_proxy_dns,
                cache=self._root / sid / "notices", offline=job.offline,
            )
        if job.notice:
            path = Path(job.notice).expanduser().resolve()
            event, payload = read_notice(path)
            info = dict(notice_path=str(path), notice_sha256=event.metadata["sha256"],
                        notice_filename=path.name, selection="local_notice")
            # Defer map acquisition until the event lock has excluded stale deliveries.
            return event, None, dict(info, payload=payload)
        value = str(job.skymap)
        if value.lower().startswith(("http://", "https://")):
            path, info = fetch_skymap_url(value, directory, filename="local_skymap.fits",
                                          allow_proxy_dns=job.allow_proxy_dns)
        else:
            path = Path(value).expanduser().resolve()
            info = {"source": str(path), "sha256": sha256_file(path)}
        return GWEvent("local", scalar_time(job.time), alert_type="LOCAL"), path, info

    def _prepare(self, directory, until, resolved):
        job, cfg, ctx = self.input, self.config, self._context
        event, sky, info = resolved
        if (payload := info.pop("payload", None)) is not None:
            info["notice_content"] = _fingerprint(payload)
            if event.status != "retracted":
                sky, source = skymap_from_notice(event, payload, directory, download=not job.offline,
                                                 allow_proxy_dns=job.allow_proxy_dns)
                if sky is None:
                    raise FileNotFoundError("this notice has no available sky map; use --skymap with --time")
                info.update(source)
        if event.status == "retracted" and event.event_time is None:
            prior = self._root / event.superevent_id / "runs_history.json"
            if prior.is_file():
                history = json.loads(prior.read_bytes())
                known = [r for r in history if r.get("event_time_utc") and r.get("notice_created")
                         and r.get("status") == "active"]
                if stamp := event.metadata.get("time_created"):
                    known = [r for r in known if scalar_time(r["notice_created"]) <= scalar_time(stamp)]
                if known:
                    last = max(known, key=revision)
                    event = replace(event, event_time=scalar_time(last["event_time_utc"]),
                                    metadata=dict(event.metadata, event_time_source=last["coverage_json"]))
        files = {}
        if original := info.pop("notice_path", None):
            files["notice.json"] = Path(original)
        active = event.status != "retracted"
        when = scalar_time(job.at if job.at is not None else event.event_time) if active else None
        if active:
            files["sky.fits"] = sky
        else:
            ctx.warnings.append("Alert withdrawn. No map, coverage or spectra were computed.")
        if active and until not in ("load_alert", "load_skymap") and job.gbm_cache and job.gbm_mode != "none":
            from jinwu.fermi.gbm import find_gbm_poshist

            ctx.selection = find_gbm_poshist(
                when, job.gbm_cache, mode=job.gbm_mode, download=not (job.offline or job.no_download),
                allow_proxy_dns=job.allow_proxy_dns, max_interpolation_gap=cfg.max_interpolation_gap,
            )
            selection = ctx.selection
            info["poshist"] = selection.to_dict()
            for src in [selection.path, *selection.period_paths]:
                if src:
                    files["poshist/" + src.name] = src
        ep_data = job.ep_caldb is not None or job.ep_cache is not None or job.ep_archive is not None
        want_wxt = "WXT" in self.instruments or (job.instruments is None and (job.ep != "observed" or ep_data))
        automatic = ep_data and job.ep != "planned" and want_wxt
        crossmatch = active and until not in ("load_alert", "load_skymap", "gbm_coverage")
        self._uses_wxt = crossmatch and (automatic or want_wxt)
        self._layer_inputs = []
        self._plan = None
        if active:
            self._layer_inputs = prepare_layers(
                job, when, directory, self._root, files, info, ctx.warnings,
                automatic=crossmatch and automatic, want_wxt=crossmatch and want_wxt,
            )
        if (crossmatch and want_wxt and job.ep != "observed"
                and info.get("ep", {}).get("status") != "observed"):
            from ._inputs import prepare_plan

            self._plan = prepare_plan(job, when, self._root, files, info, ctx.warnings)
        if crossmatch and self._uses_svom:
            from ._svom import resolve_svom

            ctx.svom, info["svom"], selected = resolve_svom(job, when, self.instruments, directory)
            files.update(selected)
            ctx.warnings.extend(info["svom"]["warnings"])
        sources = {}
        for key, src in files.items():
            # POSHIST, exposure and event files live in user-owned mission caches.
            # Keep their paths and hashes. Snapshot the alert, map and layer JSON.
            sources[key] = {"sha256": sha256_file(src)}
            if key.startswith("poshist/"):
                from jinwu.fermi.gbm.urls import generate_download_url
                from jinwu.time import Time

                # HEASARC location can be reconstructed for conventionally named
                # cache files, regardless of whether this run downloaded them.
                match = re.fullmatch(r"glg_poshist_all_(\d{6})_v\d+\.fit(?:s)?(?:\.gz)?", src.name)
                if match:
                    day = Time.strptime(match[1], "%y%m%d")
                    sources[key]["archive_url"] = generate_download_url(day) + "/" + src.name
            if not src.is_relative_to(directory):
                sources[key]["path"] = str(src)
        if active and sources["sky.fits"]["sha256"] != info["sha256"]:
            raise RuntimeError("map changed during acquisition")
        if "wxt-plan.json" in sources and info["ep_plan"]["sha256"] != sources["wxt-plan.json"]["sha256"]:
            raise RuntimeError("WXT plan changed during acquisition")
        if original and sources["notice.json"]["sha256"] != info["notice_sha256"]:
            raise RuntimeError("notice changed during acquisition")
        if info.get("ep", {}).get("status") in {"observed", "telemetry_only"}:
            prefix = "layers/wxt/0/" if info["ep"]["status"] == "observed" else "ep-telemetry/"
            for key, digest in info["ep"]["sha256"].items():
                if sources[prefix + key]["sha256"] != digest:
                    raise RuntimeError("EP telemetry changed after validation")
        if self._layer_inputs:
            info["layers_fingerprint"] = _fingerprint({k: v for k, v in sources.items()
                                                       if k.startswith(("layers", "ep-"))})
        from jinwu.plotting.plotstyle import get_style

        settings = dict(theme=get_style()["name"], order_start=cfg.moc_order, order_max=cfg.max_moc_order, tolerance=cfg.probability_tolerance,
                        max_gap_s=float(cfg.max_interpolation_gap.to_value(u.s)), formats=job.formats,
                        gbm_mode=job.gbm_mode, instruments=job.instruments,
                        gbm_detectors=self._gbm_detectors, ep=job.ep)
        if job.edge is not None and crossmatch:
            if job.instruments is not None and not want_wxt:
                raise ValueError("an EP reference requires WXT in the instrument selection")
            settings["edge"] = _epedge(job.edge, when)
        versions = {name: version(name) for name in (
            "astropy", "astropy-healpix", "mocpy", "ligo.skymap", "ligo-gracedb", "numpy", "scipy",
            "matplotlib", "healpy", "astro-gdt", "astro-gdt-fermi", "astropy-iers-data", "reproject", "cartopy",
        )}
        self._wxt_files_used = any(k.startswith(("layers/wxt/", "ep-telemetry/")) for k in sources)
        self._uses_wxt = self._uses_wxt or self._wxt_files_used
        if self._uses_svom and active:
            from importlib.metadata import PackageNotFoundError
            try:
                versions["sgp4"] = version("sgp4")
            except PackageNotFoundError:
                versions["sgp4"] = None
        code = {stage.name: self._stage_code_fingerprint(stage) for stage in self.stages}
        identity = dict(files=sources, event=event.superevent_id, notice_version=event.notice_version,
                        event_gps=float(event.event_time.gps) if event.event_time is not None else None,
                        target_gps=float(when.gps) if active else None, map_url=info.get("source_url"),
                        notice_url=info.get("notice_url"), map_version=info.get("map_version"),
                        selection=info.get("selection"), settings=settings, versions=versions, code=code)
        if "notice_content" in info:
            identity["notice_content"] = info["notice_content"]
        if "ep" in info:
            identity["ep"] = info["ep"]
        if "ep_plan" in info:
            identity["ep_plan"] = {k: v for k, v in info["ep_plan"].items() if k != "downloaded_at"}
        if ctx.selection:
            identity["poshist"] = {k: v for k, v in info["poshist"].items() if k not in {"diagnostics", "downloaded"}}
        self._identity = identity
        ctx.event = event
        ctx.provenance.update(info, inputs=sources, stage_code=code, versions=versions, settings=settings,
                              display_time_utc=when.utc.isot if active else None, offline=job.offline)
        return files

    def run(self, *, until=None, resume=None, skip_older=False):
        """Refresh sources and reuse verified runs. skip_older ignores out-of-order deliveries."""
        import fcntl
        from contextlib import nullcontext

        self.validate_input()
        self._context = _GWContext()
        self._root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self._root) as folder:
            resolved = self._resolve(Path(folder))
            root = self._root / resolved[0].superevent_id
            root.mkdir(parents=True, exist_ok=True)
            with (root / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                migrate_flat(self._root, root)
                if skip_older and until is None and self.input.notice_version is None:
                    latest = newer_product(root, resolved[0])
                    if latest is not None:
                        self._context.skymap_path = Path(latest.skymap_source) if latest.skymap_source else None
                        return latest
                files = self._prepare(Path(folder), until, resolved)
                self._open_run(root, files, self.config.execution.resume if resume is None else resume)
                # Do not let coordinate conversions silently reach IERS in offline mode.
                iers_context = iers.conf.set_temp("auto_download", False) if self.input.offline else nullcontext()
                with iers_context:
                    result = super().run(until=until, resume=self._reuse)
                if "coverage_json" in result.output_paths:
                    if not self._sealed:
                        sums = {str(p.relative_to(self.workspace)): sha256_file(p)
                                for p in self.workspace.rglob("*") if p.is_file()}
                        write_json(self.workspace / "checksums.json", sums)
                    current, changed = publish(root, result)
                    result = replace(result, current_run_id=current, changed=changed, reused=self._sealed)
                return result

    def _open_run(self, root, files, resume):
        digest = self._input_fingerprint()
        runs = root / "runs"
        folder = runs / digest[:20]
        self._sealed = False
        # A damaged historical result is evidence too. Never overwrite it.
        for attempt in range(1, 10000):
            seal = folder / "checksums.json"
            if not folder.exists():
                break
            if seal.exists():
                if sealed(folder):
                    self._sealed = True
                    break
            elif resume and not (folder / "coverage.json").exists():
                break
            folder = runs / f"{digest[:20]}-{attempt}"
        else:
            raise RuntimeError("no available GW run directory")
        self._reuse = self._sealed or resume
        self._previous_gbm = self._previous = None
        if not self._sealed and resume and self._context.event.status == "active":
            self._previous_gbm, self._previous = reusable_geometry(root, self._identity)
        self.workspace = folder
        self._manifest_dir = folder / ".pipeline"
        inputs = folder / "inputs"
        ctx = self._context
        if not self._sealed:
            inputs.mkdir(parents=True, exist_ok=True)
            for key, src in files.items():
                if "/" not in key:
                    shutil.copyfile(src, inputs / key)
                    if sha256_file(inputs / key) != ctx.provenance["inputs"][key]["sha256"]:
                        raise RuntimeError(f"input changed while archiving {src}")
            write_json(inputs / "sources.json", self._identity)
        ctx.provenance["run_id"] = folder.name
        ctx.provenance["fingerprint"] = digest
        if ctx.event.status != "retracted":
            ctx.skymap_path = inputs / "sky.fits"
            ctx.event = replace(ctx.event, skymap_source=str(ctx.skymap_path))

    def execute_stage(self, stage, context):
        if self._sealed:
            raise RuntimeError(f"archived {stage.name} manifest failed validation; refusing to overwrite")
        self._hydrate_context(context)
        return getattr(self, f"_stage_{stage.name}")()

    def _stage_load_alert(self):
        ctx = self._context
        return StageResult(outputs={"inputs": str(self.workspace / "inputs")},
                           data={"event": ctx.event.to_dict(), "provenance": ctx.provenance.copy()})

    def _stage_load_skymap(self) -> StageResult:
        if self._context.skymap_path is None:
            if self._context.event is not None and self._context.event.status == "retracted":
                return StageResult(data={"source": None, "credible_regions": {}, "status": "retracted_no_skymap"})
            raise FileNotFoundError("no sky map was resolved from the alert")
        self._context.skymap = load_skymap(self._context.skymap_path)
        if self._context.event is not None:
            self._context.event = replace(self._context.event, skymap_source=str(self._context.skymap_path))
        self._context.provenance["skymap"] = {
            "source": str(self._context.skymap_path),
            "ordering": self._context.skymap.ordering,
            "pixel_count": int(len(self._context.skymap.pixel_probability)),
            "max_level": self._context.skymap.max_level,
            "raw_total_probability": self._context.skymap.raw_total_probability,
            "normalized_total_probability": self._context.skymap.total_probability,
        }
        stats_with_moc = {str(level): credible_region_stats(self._context.skymap, level) for level in (0.5, 0.9)}
        for key, item in stats_with_moc.items():
            self._context.masks[f"GW_{round(100 * float(key))}"] = item["moc"]
        stats = {key: {name: value for name, value in item.items() if name != "moc"} for key, item in stats_with_moc.items()}
        self._context.credible_regions = stats
        return StageResult(data={"source": str(self._context.skymap_path), "total_probability": self._context.skymap.total_probability, "credible_regions": stats})

    def _stage_gbm_coverage(self) -> StageResult:
        assert self._context.event is not None
        if self._context.event.status == "retracted":
            coverage = CoverageResult(
                "GBM", "not_run", None, reasons=("alert_retracted",),
                metadata={"coverage_basis": "not_executed"},
            )
            self._context.coverages = [coverage]
            self._context.probabilities["GBM"] = None
            self._context.probabilities["GBM_geometric"] = None
            self._context.probabilities["GBM_state"] = None
            return StageResult(data=coverage.to_dict())
        when = scalar_time(self.input.at if self.input.at is not None else self._context.event.event_time)
        if self._previous_gbm is not None:
            folder = self._previous_gbm
            row = json.loads((folder / ".pipeline/gbm_coverage.json").read_bytes())["result"]["data"]["coverages"][0]
            coverage = restore_coverage(row, folder)
            self._context.provenance["gbm_reused_from"] = folder.name
        elif self._context.skymap is None:
            coverage = CoverageResult("GBM", "unknown", None, target_time=when, reasons=("skymap_unavailable",))
        elif self.input.gbm_mode == "none":
            coverage = CoverageResult("GBM", "unknown", None, target_time=when, reasons=("disabled",))
        elif self.input.gbm_cache is None:
            coverage = CoverageResult("GBM", "unknown", None, target_time=when, reasons=("gbm_cache_not_configured",))
        else:
            coverage = gbm_coverage_for_skymap(
                self._context.skymap, when, self.input.gbm_cache,
                mode=self.input.gbm_mode, download=False, selection=self._context.selection,
                max_interpolation_gap=self.config.max_interpolation_gap,
                order_start=self.config.moc_order,
                order_max=self.config.max_moc_order,
                tolerance=self.config.probability_tolerance,
            )
        self._context.coverages = [coverage]
        self._context.probabilities["GBM"] = coverage.probability
        self._context.probabilities["GBM_geometric"] = coverage.geometric_probability
        self._context.probabilities["GBM_state"] = coverage.state_probability
        return self._snapshot_regions("gbm")

    def _stage_crossmatch(self):
        ctx = self._context
        if ctx.skymap is None:
            return StageResult(data={"status": "skipped_retraction"})
        if self._previous is None:
            self._integrate_fields(ctx)
        else:
            restore_geometry(ctx, self._previous)
        if self._uses_wxt:
            ctx.probabilities.setdefault("WXT", None)
            ctx.probabilities.setdefault("GBM_and_WXT", None)
        if ctx.probabilities.get("WXT") is not None:
            if self.input.ep == "planned":
                raise ValueError("choose measured WXT fields or a scheduled field at the display time")
            ctx.provenance.pop("ep_plan", None)
        elif self._plan is not None:
            from .skymap import probability_in_footprint

            ctx.masks["WXT_plan"] = self._plan.as_moc()
            ctx.provenance["ep_plan"]["probability"] = probability_in_footprint(ctx.skymap, self._plan)
        if ctx.svom is not None:
            from ._svom import integrate_svom

            integrate_svom(ctx, self.instruments, self.config)
        for key, item in ctx.moc_refinement.items():
            if item["converged"] is False:
                message = f"{key}: not converged at MOC order {item['order']}"
                if message not in ctx.warnings:
                    ctx.warnings.append(message)
        return self._snapshot_regions("masks")

    def _integrate_fields(self, ctx):
        when = scalar_time(self.input.at if self.input.at is not None else ctx.event.event_time)
        if self._layer_inputs:
            ctx.layers = [field for path in self._layer_inputs
                          for field in load_layers(path, max_depth=self.config.moc_order,
                                                   at=when, warnings=ctx.warnings)]
            if len({field.name for field in ctx.layers}) != len(ctx.layers):
                raise ValueError("duplicate manual and automatic layer names")
            for key, source in ctx.provenance["inputs"].items():
                if key.startswith("layers") and sha256_file(source["path"]) != source["sha256"]:
                    raise RuntimeError(f"layer input changed during integration: {key}")
        roles = [layer_role(layer, when) for layer in ctx.layers]
        fields = [layer for layer, (status, _) in zip(ctx.layers, roles) if status == "provided"]
        gbm = ctx.coverages[0]
        if fields:
            if self._uses_svom and any(f.instrument.upper() in {"GRM", "ECLAIRS"} for f in fields):
                raise ValueError("choose automatic SVOM or supplied SVOM footprints, not both")
            masks, sums, gbm = integrate_layers(
                ctx.skymap, fields, gbm, order_start=self.config.moc_order,
                order_max=self.config.max_moc_order, tolerance=self.config.probability_tolerance,
            )
            ctx.coverages[0] = gbm
            ctx.masks.update(masks)
            for name, integral in sums.items():
                ctx.moc_refinement[name] = integral.to_dict()
                if not name.startswith("field:"):
                    ctx.probabilities[name] = integral.value
                    if gbm.probability is None:
                        ctx.probabilities[f"GBM_and_{name}"] = None
        ctx.probabilities.setdefault("EP", None)
        ctx.probabilities.setdefault("GBM_and_EP", None)
        for name, attr, tag in (("GBM", "footprint", "detector"), ("GBM_state", "state_footprint", "state"),
                                ("GBM_geometric", "geometry_footprint", "geometry")):
            region = getattr(gbm, attr)
            if region is not None:
                ctx.masks[name] = region.as_moc()
                ctx.moc_refinement[name] = gbm.metadata[f"{tag}_integral"]
        for index, (layer, (status, reason)) in enumerate(zip(ctx.layers, roles)):
            value = None
            if status == "provided":
                key = "field:" + layer.name
                value = ctx.moc_refinement[key]["value"]
                method = ctx.moc_refinement[key].get("geometry_method")
                meta = dict(layer.metadata, geometry_method=method) if method else layer.metadata
                layer = replace(layer, moc=ctx.masks[key], metadata=meta)
                ctx.layers[index] = layer
                # Only provide backward-compatible per-field aliases if they
                # cannot replace an instrument or a joint probability.
                if layer.name not in ctx.probabilities:
                    ctx.probabilities[layer.name] = value
                    ctx.masks[layer.name] = layer.moc
            elif status == "localization":
                ctx.localizations.append(layer.to_dict())
                ctx.masks["localization:" + layer.name] = layer.as_moc()
            ctx.coverages.append(CoverageResult(
                layer.name, status, value, layer, source=layer.source, target_time=when,
                reasons=(reason,) if reason else (), metadata={"instrument": layer.instrument},
            ))

    def _snapshot_regions(self, stage):
        """Save the actual region objects as FITS, including empty masks."""
        ctx = self._context
        folder = self.workspace / ("masks" if stage == "masks" else ".pipeline/gbm")
        folder.mkdir(parents=True, exist_ok=True)
        saved, paths = {}, {}

        def store(key, moc):
            if id(moc) not in saved:
                path = folder / f"{len(saved):02d}_{safe_filename_token(key)}.fits"
                moc.save(path, format="fits", overwrite=True)
                saved[id(moc)] = str(path)
            paths[key] = saved[id(moc)]
            return str(Path(paths[key]).relative_to(self.workspace))

        if stage == "masks":
            for key, moc in ctx.masks.items():
                store(key, moc)
        rows = []
        for i, result in enumerate(ctx.coverages):
            row = result.to_dict()
            for attr in ("footprint", "geometry_footprint", "state_footprint"):
                region = getattr(result, attr)
                if region is not None:
                    row[attr]["file"] = store(f"{attr}_{i}", region.as_moc())
            rows.append(row)
        if stage == "masks":
            ctx.area_deg2 = areas_deg2(ctx.probabilities, ctx.masks)
            ctx.provenance["masks"] = {k: str(Path(v).relative_to(self.workspace)) for k, v in paths.items()}
        return StageResult(outputs={str(i): path for i, path in enumerate(saved.values())},
                           data=jsonable(dict(coverages=rows, probabilities=ctx.probabilities.copy(),
                                             warnings=ctx.warnings, localizations=ctx.localizations,
                                             svom=ctx.provenance.get("svom"),
                                             ep_plan=ctx.provenance.get("ep_plan"),
                                             gbm_reused_from=ctx.provenance.get("gbm_reused_from"),
                                             geometry_reused_from=ctx.provenance.get("geometry_reused_from"),
                                             area_deg2=ctx.area_deg2,
                                             moc_refinement=ctx.moc_refinement, masks=ctx.provenance.get("masks", {}))))

    def _hydrate_context(self, context):
        """Restore snapshots on resume without downloading or recomputing geometry."""
        ctx = self._context
        if "load_skymap" in context and ctx.skymap is None and ctx.skymap_path is not None:
            if "report" in context:
                ctx.credible_regions = context["report"].data["credible_regions"]
            else:
                self._stage_load_skymap()
        stage = "crossmatch" if "crossmatch" in context else "gbm_coverage"
        if stage in context and not ctx.coverages:
            data = context[stage].data
            if ctx.event.status == "retracted":
                self._stage_gbm_coverage()
            else:
                loaded = {}
                ctx.coverages = [restore_coverage(row, self.workspace, masks=loaded) for row in data["coverages"]]
                if data.get("gbm_reused_from"):
                    ctx.provenance["gbm_reused_from"] = data["gbm_reused_from"]
                ctx.layers = [c.footprint for c in ctx.coverages[1:]]
                ctx.probabilities = dict(data["probabilities"])
                ctx.moc_refinement = dict(data["moc_refinement"])
                ctx.area_deg2 = dict(data["area_deg2"])
                ctx.localizations = data["localizations"]
                ctx.warnings = data["warnings"]
                if stage == "crossmatch":
                    if data.get("geometry_reused_from"):
                        ctx.provenance["geometry_reused_from"] = data["geometry_reused_from"]
                    ctx.provenance["masks"] = data["masks"]
                    if data.get("ep_plan") is not None:
                        ctx.provenance["ep_plan"] = data["ep_plan"]
                        if self._plan is not None:
                            ctx.masks["WXT_plan"] = self._plan.as_moc()
                    else:
                        ctx.provenance.pop("ep_plan", None)
                    if ctx.svom is not None:
                        from mocpy import MOC

                        ctx.provenance["svom"] = data["svom"]
                        for key in ("ECLAIRs", "ECLAIRs_fov", "ECLAIRs_fully_coded_fov"):
                            if key in data["masks"]:
                                ctx.masks[key] = MOC.from_fits(self.workspace / data["masks"][key])
        for key in ("plot", "report"):
            if key in context:
                ctx.output_paths.update(context[key].outputs)
        if "report" in context:
            report = context["report"].data
            ctx.provenance = report["provenance"]
            ctx.event = replace(ctx.event, notice_source=report["event"].get("notice_source"),
                                metadata=report["event"]["metadata"])

    def _stage_plot(self) -> StageResult:
        assert self._context.event is not None
        if self._context.skymap is None:
            return StageResult(data={"status": "skipped_no_skymap"})
        ctx = self._context
        result = self._result_from_context()
        overlays = _report_overlays(result, ctx.masks)
        plots = plot_allsky(
            ctx.skymap, output=self.workspace / "sky_map", formats=self.input.formats,
            gbm_detectors=self._gbm_detectors, **overlays,
        )
        from .report import _save_png

        tracks = dict(ctx.svom.tracks) if ctx.svom is not None else {}
        wxt = [f for f in overlays["footprints"] if f.kind == "wxt_geometry"]
        if wxt:
            from jinwu.ep.wxt import plot_wxt_fields

            for n, source in enumerate(dict.fromkeys(f.source for f in wxt), start=1):
                selected = [f for f in wxt if f.source == source]
                fig, _ = plot_wxt_fields(selected, skymap=self._context.skymap, event_label=overlays["event_label"])
                stem = "wxt_pointing" if n == 1 else f"wxt_pointing_{n}"
                plots[stem + "_png"] = _save_png(fig, self.workspace / stem)
        gbm = next((item for item in self._context.coverages if item.instrument == "GBM"), None)
        if gbm is not None and (self.input.instruments is None or "GBM" in self.instruments):
            plots.update(
                plot_gbm_diagnostic(
                    self._context.skymap, gbm, output=self.workspace / "gbm_diagnostic",
                    event_label=overlays["event_label"], formats=self.input.formats,
                    footprints=[f for f in overlays["footprints"] if f.kind == "credible"],
                )
            )
            if gbm.status in {"observed", "predicted_30_orbit"}:
                from jinwu.fermi.gbm import plot_gbm_earth

                fig, _, tracks["GBM"] = plot_gbm_earth(gbm, return_track=True)
                plots["gbm_earth_png"] = _save_png(fig, self.workspace / "gbm_earth")
        rows = saa_status(result)
        if "WXT" in rows:
            frame = _wxt_frame(result) or {}
            mkf = frame.get("sources", {}).get("mkf", {}).get("path")
            if not mkf and ctx.provenance.get("ep", {}).get("status") == "telemetry_only":
                mkf = ctx.provenance["inputs"]["ep-telemetry/mkf"]["path"]
            if mkf:
                from jinwu.ep.attitude import mkf_ground_track

                tracks["WXT"] = mkf_ground_track(mkf, ctx.provenance["display_time_utc"])
        tracks = {k: v for k, v in tracks.items() if k in rows and len(v)}
        if tracks:
            import numpy as np

            path = self.workspace / "ground_tracks.npz"
            np.savez_compressed(path, **tracks)
            plots["ground_tracks"] = str(path)
        if tracks or any(row["reference_utc"] for row in rows.values()):
            fig, _ = plot_earthmap(result, tracks=tracks)
            plots["earthmap_png"] = _save_png(fig, self.workspace / "earthmap")
        self._context.output_paths.update(plots)
        return StageResult(outputs=plots, data=plots)

    def _result_from_context(self) -> GWRunResult:
        """Build the immutable run result from the hydrated context."""
        assert self._context.event is not None
        return GWRunResult(
            self._context.event,
            str(self._context.skymap_path) if self._context.skymap_path else None,
            dict(self._context.output_paths),
            tuple(self._context.coverages),
            self._context.probabilities,
            warnings=tuple(self._context.warnings),
            provenance=self._context.provenance,
            credible_regions=self._context.credible_regions,
            moc_refinement=self._context.moc_refinement,
            area_deg2=self._context.area_deg2,
            localizations=tuple(self._context.localizations),
        )

    def _stage_report(self):
        ctx = self._context
        for item in ctx.provenance["inputs"].values():
            if "path" in item and sha256_file(item["path"]) != item["sha256"]:
                raise RuntimeError(f"input changed mid-run: {item['path']}")
        json_path = self.workspace / "coverage.json"
        ecsv_path = self.workspace / "coverage.ecsv"
        ctx.output_paths.update(coverage_ecsv=str(ecsv_path), coverage_json=str(json_path))
        result = self._result_from_context()
        ctx.provenance["saa"] = saa_status(result)
        coverage_table(result).write(ecsv_path, format="ascii.ecsv", overwrite=True)
        payload = jsonable(result.to_dict())
        write_json(json_path, payload)
        return StageResult(outputs=dict(ctx.output_paths), data=payload)

    def build_result(self, context):
        self._hydrate_context(context)
        return self._result_from_context()


def run_gw_pipeline(input_data: GWPipelineInput, *, config: GWConfig | None = None) -> GWRunResult:
    """Resolve sources and run one event using the supplied execution settings."""
    return GWPipeline(input_data, config=config).run()
