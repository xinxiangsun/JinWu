"""Standard Einstein Probe observation products and their transient-analysis handoff."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from jinwu.instruments import DataFile, Manifest, SpectrumBundle
from jinwu.instruments.config import FXT, InstrumentConfig, WXT
from jinwu.utils.provenance import write_json

from .daily_common import load_event_config, observation_spectrum, resolve_path, target_config
from .daily_observation import prepare_observation
from .daily_state import observation_lock
from .remote_config import RemoteConfigInput
from .fxt import FXTInput, FXTPipeline, FXTResult
from .wxt import WXTPointingInput, WXTPointingPipeline, WXTPointingResult
from .wxt.spectra import build_wxt_spectrum_manifest


@dataclass(frozen=True, slots=True, kw_only=True)
class EPInput:
    """One target and explicit instrument inputs, with an independent output tree.

    Coordinates are degrees and T0 is ISO UTC. ``redshift=None`` means unknown:
    additional absorption is fitted at z=0, without a host-column interpretation.
    Each WXT input identifies one observation/CMOS/source. FXT can contain many
    observations, with explicit shorter intervals for early autonomous followup.
    """
    target_id: str
    ra_deg: float
    dec_deg: float
    output_root: Path | str
    wxt: tuple[WXTPointingInput, ...] = ()
    fxt: FXTInput | None = None
    trigger_time_utc: str | None = None
    redshift: float | None = None


def observation_input(config, target, base, output) -> EPInput:
    """Resolve local product roots and region paths against the owning configuration."""
    name = target["name"]
    coordinates = {"ra_deg": target["ra_deg"], "dec_deg": target["dec_deg"]}
    wxt = []
    for item in config.get("wxt", ()):
        values = dict(item)
        root = resolve_path(values.pop("root"), base)
        for key in ("source_region", "background_region"):
            if values.get(key) is not None:
                values[key] = resolve_path(values[key], base)
        wxt.append(WXTPointingInput(target_id=name, root=root, **coordinates, **values))
    fxt_fields = config.get("fxt")
    fxt = None
    if fxt_fields is not None:
        values = dict(fxt_fields)
        root = resolve_path(values.pop("root"), base)
        for field in ("event_files", "source_regions", "background_regions"):
            if field in values:
                values[field] = {key: resolve_path(value, root) for key, value in values[field].items()}
        fxt = FXTInput(target_id=name, root=root, **coordinates, **values)
    return EPInput(target_id=name, output_root=output, **coordinates, wxt=tuple(wxt), fxt=fxt,
                   trigger_time_utc=target.get("trigger_time_utc"), redshift=target.get("redshift"))


@dataclass
class EPProducts:
    """Standard products with instrument identities and the paths needed for TA."""

    input: EPInput
    status: str
    wxt: list[WXTPointingResult] = field(default_factory=list)
    fxt: FXTResult | None = None
    pending: tuple = ()
    larry: Path | None = None
    larry_input: Path | None = None
    report: Path | None = None
    observation: dict[str, Any] = field(default_factory=dict)
    manifests: list[Manifest] = field(default_factory=list)


class EPPipeline:
    """Prepare WXT/FXT products without a spectral fit or a catalog query."""

    def __init__(
        self,
        input_data: EPInput | Mapping[str, Any] | str | Path,
        *,
        output: str | Path | None = None,
        wxt_config: InstrumentConfig | None = None,
        wxt_options: Mapping[str, Any] | None = None,
        fxt_options: Mapping[str, Any] | None = None,
    ):
        self.input = input_data
        self.output = output
        self.wxt_config = wxt_config or WXT()
        if wxt_config is None:
            self.wxt_config.plotting = replace(self.wxt_config.plotting, formats=("png",))
        self.wxt_options = dict(wxt_options or {})
        self.fxt_options = {"curve_plot_formats": ("png",), **(fxt_options or {})}
        self.wxt_pipelines: dict[int, WXTPointingPipeline] = {}

    @classmethod
    def for_target(cls, *, name, ra_deg, dec_deg, output, wxt_obsids=(), fxt_obsids=(),
                   wxt_cmos=None, data_root=None, wxt_data_root=None, fxt_data_root=None,
                   trigger_time_utc=None, redshift=None, wxt_spectrum=None, fxt_spectrum=None):
        """Select local observations by 11-digit observation ID and ICRS degrees."""
        config = target_config(name=name, ra_deg=ra_deg, dec_deg=dec_deg, wxt_obsids=wxt_obsids,
                               fxt_obsids=fxt_obsids, wxt_cmos=wxt_cmos, data_root=data_root,
                               wxt_data_root=wxt_data_root, fxt_data_root=fxt_data_root,
                               trigger_time_utc=trigger_time_utc, redshift=redshift,
                               wxt_spectrum=wxt_spectrum, fxt_spectrum=fxt_spectrum)
        return cls(config, output=output)

    def _wxt_pipeline(self, inputs: EPInput, source: WXTPointingInput, workspace: Path, *, trigger=None, spectrum=None):
        selected = replace(source, target_id=inputs.target_id, ra_deg=inputs.ra_deg,
                           dec_deg=inputs.dec_deg, redshift=inputs.redshift or 0.0,
                           trigger_time_utc=trigger or inputs.trigger_time_utc or source.trigger_time_utc,
                           output_root=workspace)
        config = copy.copy(self.wxt_config)
        if spectrum is not None:
            config.spectrum = spectrum
        config.execution = replace(config.execution, workspace=workspace)
        return WXTPointingPipeline(selected, config=config, **self.wxt_options)

    def run(
        self, *, resume: bool = False, cloud: bool = False, wait: bool = True,
        remote_config: RemoteConfigInput | None = None,
    ) -> EPProducts:
        """Write the standard-product index and return the reusable instrument results.

        Use the original output directory with ``resume=True`` after approving
        a WXT region. Cloud acquisition is available for observation-ID requests.
        """
        if isinstance(self.input, EPInput):
            base, config, inputs = Path.cwd(), None, self.input
            destination = self.output if self.output is not None else inputs.output_root
            output = Path(destination).expanduser().resolve()
        else:
            base = Path.cwd()
            if isinstance(self.input, Mapping):
                config = dict(self.input)
            else:
                path = Path(self.input).expanduser().resolve()
                base, config = path.parent, load_event_config(path)
            target = config["target"]
            if self.output is None and not target.get("output"):
                raise ValueError("Supply output or target.output")
            output = (Path(self.output).expanduser().resolve() if self.output is not None
                      else resolve_path(target["output"], base))
            for key in ("data_root", "wxt_data_root", "fxt_data_root"):
                if (root := config.get("observation", {}).get(key)) is not None and output.is_relative_to(resolve_path(root, base)):
                    raise ValueError("Select a standard-product workspace outside the input tree")
            inputs = observation_input(config, target, base, output)
        for child in (*inputs.wxt, *((inputs.fxt,) if inputs.fxt else ())):
            if output.is_relative_to(child.resolved_root()):
                raise ValueError("Select a standard-product workspace outside the input tree")
        with observation_lock(output):
            return self._run(inputs, config, base, output, resume=resume, cloud=cloud,
                             wait=wait, remote_config=remote_config)

    def _run(self, inputs, config, base, output, *, resume, cloud, wait, remote_config):
        report = output / "ep_products.json"
        if report.exists() and not resume:
            raise FileExistsError(f"Use resume=True or select a new output: {report}")
        pending, larry, observation = (), None, {}
        if config is not None and "observation" in config:
            if "events" in config or config.get("wxt_events"):
                raise ValueError("Use the TA or CLI event-interval entry for explicitly region-filtered events")
            observation = dict(config["observation"])
            for key in ("data_root", "wxt_data_root", "fxt_data_root"):
                if key in observation:
                    observation[key] = str(resolve_path(observation[key], base))
            acquired = prepare_observation(config, config["target"], base, output, submit_missing=cloud,
                                           local_only=not cloud, wait=wait, resume=resume, remote_config=remote_config)
            inputs = observation_input(acquired["config"], acquired["target"], base, output)
            pending, larry = acquired["pending"], acquired["larry"]
        if not (inputs.wxt or inputs.fxt or larry or pending):
            raise ValueError("Select at least one WXT or FXT observation")
        inputs = replace(inputs, output_root=output)
        wxt_spectrum = observation_spectrum(observation, self.wxt_config)
        fxt_config = copy.copy(self.fxt_options.get("config") or FXT())
        fxt_config.spectrum = observation_spectrum(observation, fxt_config)
        # Keep the active settings on handoff even for EPInput supplied directly.
        if inputs.wxt or larry:
            observation["wxt_spectrum"] = asdict(wxt_spectrum)
        if inputs.fxt:
            observation["fxt_spectrum"] = asdict(fxt_config.spectrum)
        result = EPProducts(inputs, "completed", pending=pending, larry=larry, report=report, observation=observation)
        if larry:
            from .daily_archive import stage_larry_archive
            from .daily_products import check_larry_spectrum, load_larry_products

            check_larry_spectrum(wxt_spectrum)

            result.larry_input = Path(larry)
            result.larry = stage_larry_archive(larry, output / ".observation" / "larry")
            _, _, _, curve, _, paths, audit, _, _ = load_larry_products(
                result.larry, inputs.target_id, channel_rule=wxt_spectrum.channel_rule,
            )
            manifest = build_wxt_spectrum_manifest(
                source=paths["source_pha"], background=paths["background_pha"], arf=paths["arf"], rmf=paths["rmf"],
                obsid=audit["obsid"], detector=audit["detnam"]["source_pha"], source_id=inputs.target_id,
                layout="Larry T100", provenance=str(result.larry_input),
            )
            manifest.bundles[0].spectrum_config = wxt_spectrum
            manifest.files.append(DataFile(curve, "count_lightcurve", str(result.larry_input), "EP", "WXT",
                                           obsid=audit["obsid"]))
            result.manifests.append(manifest)
        statuses = []
        self.wxt_pipelines.clear()
        for index, source in enumerate(inputs.wxt):
            job = self._wxt_pipeline(inputs, source, output / "wxt" / f"obs{index:03d}", spectrum=wxt_spectrum)
            self.wxt_pipelines[index] = job
            child = job.run(until="standard_products", resume=resume)
            result.wxt.append(child)
            paths = child.standard_products
            if child.files and paths.get("source_pha"):
                manifest = build_wxt_spectrum_manifest(
                    **{role.removesuffix("_pha"): Path(paths[role])
                       for role in ("source_pha", "background_pha", "arf", "rmf")},
                    obsid=child.files.obsid, detector=child.files.detector, source_id=child.files.source_id,
                    layout="standard products", provenance="EP standard product",
                    datafile_detector=child.files.detector,
                )
                manifest.bundles[0].spectrum_config = job.config.spectrum_for_detector(child.files.detector)
                manifest.files.extend(
                    DataFile(Path(path), role, "EP standard product", "EP", "WXT", obsid=child.files.obsid,
                             detector=child.files.detector, source_id=child.files.source_id)
                    for role, path in paths.items()
                    if role.endswith(("_event", "_lc", "_net_ecsv"))
                )
                result.manifests.append(manifest)
            statuses.append("needs_review" if child.status == "needs_review" else
                            "completed" if paths.get("source_pha") else "partial")
        if inputs.fxt:
            source = replace(inputs.fxt, output_root=output / "fxt", target_id=inputs.target_id,
                             ra_deg=inputs.ra_deg, dec_deg=inputs.dec_deg, redshift=inputs.redshift or 0,
                             trigger_time_utc=inputs.trigger_time_utc or inputs.fxt.trigger_time_utc)
            options = {**self.fxt_options, "config": fxt_config}
            result.fxt = FXTPipeline(source, **options).standard_products(overwrite=resume)
            for epoch in result.fxt.epoch_results:
                for spectrum in epoch.get("spectra", ()):
                    identities = dict(obsid=spectrum.obsid, module=spectrum.module, source_id=spectrum.source_id)
                    source_pha = spectrum.source_pha or spectrum.grouped_pha
                    paths = dict(source_pha=source_pha, background_pha=spectrum.background_pha,
                                 arf=spectrum.arf, rmf=spectrum.rmf)
                    files = {role: DataFile(Path(path), role, "EP standard product", "EP", "FXT", **identities)
                             for role, path in paths.items() if path is not None}
                    bundle = SpectrumBundle(**{role: files.get(role) for role in paths}, **identities,
                                            spectrum_config=fxt_config.spectrum_for_detector(spectrum.module))
                    result.manifests.append(Manifest(root=Path(source_pha).parent, mission="EP", instrument="FXT",
                                                     layout=epoch["segment"], files=list(files.values()),
                                                     bundles=[bundle], **{key: identities[key] for key in ("obsid", "module")}))
            statuses.append(result.fxt.status)
        if pending:
            result.status = "waiting_for_input"
        elif "needs_review" in statuses:
            result.status = "needs_review"
        elif any(status != "completed" for status in statuses):
            result.status = "partial"
        write_json(report, result)
        return result
