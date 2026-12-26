"""Identify the pointing observation, detector, source and native products."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re

from jinwu.instruments import Catalog, Manifest, WXTScanner, scan
from jinwu.instruments.config import InstrumentConfig
from jinwu.instruments.ep import resolve_wxt_response
from jinwu.utils.provenance import safe_filename_token, sha256_file
from jinwu.workflows.pipeline import PipelineInput


@dataclass(frozen=True, slots=True, kw_only=True)
class WXTPointingInput(PipelineInput):
    """Inputs that identify one normal-pointing WXT source analysis."""

    ra_deg: float
    dec_deg: float
    source_id: str | None = None
    obsid: str | None = None
    detector: str | None = None
    source_region: Path | str | None = None
    background_region: Path | str | None = None
    response_compatible: bool = False
    auto_approve_regions: bool = False
    trigger_time_utc: str | None = None
    redshift: float = 0.0
    confirmed_cosmic_ray_frames: tuple[int, ...] = ()
    cosmic_ray_frame_count_threshold: int = 5
    time_range_met: tuple[float, float] | None = None

    @property
    def target_name(self) -> str:
        """Name of the astronomical target."""
        return self.target_id

    @property
    def source_label(self) -> str | None:
        """Label of a source in the observation products, such as ``s1``."""
        return self.source_id

    def external_regions(self) -> tuple[Path | None, Path | None]:
        """Resolve user DS9 inputs identically for the cache and extraction."""
        source = Path(self.source_region).expanduser().resolve() if self.source_region else None
        background = Path(self.background_region).expanduser().resolve() if self.background_region else None
        return source, background


@dataclass(frozen=True, slots=True)
class WXTObservationFiles:
    cleaned_event: Path | None
    exposure_map: Path | None
    rmf: Path
    arf: Path
    obsid: str
    detector: str
    source_id: str | None
    exposure_correction: Path | None = None
    image: Path | None = None
    arm_region: Path | None = None
    gti: Path | None = None
    source_region: Path | None = None
    background_region: Path | None = None
    source_catalog: Path | None = None
    pipeline_source_pha: Path | None = None
    pipeline_background_pha: Path | None = None
    unfiltered_event: Path | None = None

    @property
    def source_label(self) -> str | None:
        """Label linking these files to a source in this observation."""
        return self.source_id


def _safe_token(value: str) -> str:
    token = safe_filename_token(value)
    if not token or token == "unnamed":
        raise ValueError("target_id must contain a filename-safe character")
    return token


def _candidate_id(obsid: str, detector: str, source_label: str | None) -> str:
    detector_numbers = "".join(re.findall(r"\d+", detector))
    detector_token = detector_numbers or _safe_token(detector).lower()
    return f"ep{obsid}wxt{detector_token}{source_label or ''}".lower()


def _single_file(
    manifest: Manifest,
    role: str,
    *,
    required: bool,
    source_label: str | None = None,
) -> Path | None:
    candidates = manifest.by_role(role)
    if role == "exposure":
        processed = [item for item in candidates if "rawinstr" not in item.path.name.lower()]
        if processed:
            candidates = processed
    if role == "gti":
        pointed = [item for item in candidates if "po_clgti" in item.path.name.lower()]
        if pointed:
            candidates = pointed
    if role == "source_region" and source_label is not None:
        canonical_suffix = f"{source_label.lower()}.reg"
        canonical = [item for item in candidates if item.path.name.lower().endswith(canonical_suffix)]
        if canonical:
            candidates = canonical
    if source_label is not None:
        exact = [item for item in candidates if item.source_label == source_label]
        if exact:
            candidates = exact
        else:
            candidates = [item for item in candidates if item.source_label is None]
    if len(candidates) > 1:
        # WXT work directories often contain copied fit products below the
        # official L2/L3 root. Prefer the shallowest canonical product, while
        # preserving an ambiguity error for multiple peers at the same depth.
        depths = {
            item.path: len(item.path.relative_to(manifest.root).parts)
            for item in candidates
        }
        minimum_depth = min(depths.values())
        shallow = [item for item in candidates if depths[item.path] == minimum_depth]
        if len(shallow) == 1:
            candidates = shallow
        else:
            hashes = {sha256_file(item.path) for item in shallow}
            if len(hashes) == 1:
                candidates = [sorted(shallow, key=lambda item: item.path.name)[0]]
            else:
                names = ", ".join(str(item.path.relative_to(manifest.root)) for item in shallow)
                raise ValueError(f"Ambiguous WXT {role}: {names}")
    if not candidates:
        if required:
            raise ValueError(f"WXT directory is missing required role: {role}")
        return None
    return candidates[0].path.resolve()


def _choose_manifest(
    catalog: Catalog, input_data: WXTPointingInput, config: InstrumentConfig | None = None,
) -> Manifest:
    candidates = [manifest for manifest in catalog.manifests if manifest.instrument.upper() == "WXT"]
    available = candidates
    if config is not None:
        scanner = WXTScanner.for_config(config)
        candidates = [
            manifest for manifest in candidates
            if (scanner.detector is None or (manifest.detector or "").upper() == scanner.detector)
            and (scanner.detector_pattern is None
                 or scanner.detector_pattern.fullmatch(manifest.detector or "") is not None)
        ]
    if input_data.obsid is not None:
        candidates = [manifest for manifest in candidates if manifest.obsid == input_data.obsid]
    if input_data.detector is not None:
        detector = input_data.detector.upper()
        candidates = [
            manifest for manifest in candidates if (manifest.detector or "").upper() == detector
        ]
    if len(candidates) != 1:
        labels = ", ".join(
            f"{item.obsid}/{item.detector}" for item in (candidates or available)
        ) or "none"
        raise ValueError(
            "WXT input must resolve to exactly one observation/detector manifest; "
            f"candidates: {labels}"
        )
    return candidates[0]


def _restrict_scanned_manifest(manifest: Manifest) -> Manifest:
    """Keep only products of the selected pointing, including shared files."""
    detector = manifest.detector
    if not manifest.obsid or not detector:
        raise ValueError("WXT manifest lacks obsid or detector identity")
    files = [
        item for item in manifest.files
        if item.instrument.upper() == "WXT"
        and item.obsid in {None, manifest.obsid}
        and (item.detector is None or item.detector.upper() == detector.upper())
    ]
    paths = {item.path for item in files}
    bundles = [
        bundle for bundle in manifest.bundles
        if all(item is None or item.path in paths for item in (
            bundle.source_pha, bundle.background_pha, bundle.arf, bundle.rmf, bundle.rsp,
        ))
    ]
    return replace(manifest, files=files, bundles=bundles)


def _resolve_source_label(manifest: Manifest, requested: str | None) -> str | None:
    source_labels = sorted(
        {
            item.source_label
            for item in manifest.files
            if item.source_label is not None
            and item.role in {"arf", "source_region", "background_region", "source_pha"}
        }
    )
    if requested is not None:
        normalized = requested.lower()
        if source_labels and normalized not in {item.lower() for item in source_labels}:
            raise ValueError(
                f"WXT source label {requested!r} not found; available: {', '.join(source_labels)}"
            )
        return next((item for item in source_labels if item.lower() == normalized), requested)
    if len(source_labels) > 1:
        raise ValueError(f"WXT directory has multiple sources; choose one of: {', '.join(source_labels)}")
    return source_labels[0] if source_labels else None


def discover_wxt_files(
    input_data: WXTPointingInput, *,
    config: InstrumentConfig | None = None, catalog: Catalog | None = None,
) -> WXTObservationFiles:
    """Resolve one pointing source using a supplied catalog or a directory scan."""
    data_root = input_data.resolved_root()
    supplied = catalog is not None
    if catalog is None:
        catalog = scan(data_root, mode="wxt") if config is None else scan(data_root, config=config)
    else:
        if catalog.root.expanduser().resolve() != data_root:
            raise ValueError("WXT input root must match the supplied catalog root")
        other = sorted({item.instrument for item in catalog.manifests if item.instrument.upper() != "WXT"})
        if other:
            raise ValueError(f"WXT catalog contains other instruments: {', '.join(other)}")
    manifest = _choose_manifest(catalog, input_data, config if supplied else None)
    if supplied:
        manifest = _restrict_scanned_manifest(manifest)
    source_label = _resolve_source_label(manifest, input_data.source_label)

    # 只有 slew（`*_sl_uf.evt`）事件产品、没有指向观测事件时，给出
    # 明确的语义化报错，而不是下游 "missing required role: arf"。
    event_names = [item.path.name.lower() for item in manifest.files]
    has_pointing_event = any(
        name.endswith(("po_cl.evt", "po_uf.evt")) for name in event_names
    )
    has_slew_event = any(name.endswith("sl_uf.evt") for name in event_names)
    if has_slew_event and not has_pointing_event:
        slew_names = ", ".join(
            item.path.name for item in manifest.files
            if item.path.name.lower().endswith("sl_uf.evt")
        )
        raise ValueError(
            "WXT pointing pipeline does not support slew observations "
            f"(found slew event product(s): {slew_names}); "
            "provide a nominal-pointing (po_cl/po_uf) observation instead"
        )

    bundle = next(
        (item for item in manifest.bundles if item.source_label == source_label and item.ready),
        None,
    )
    arf = resolve_wxt_response(manifest, "arf", source_id=source_label)
    rmf = resolve_wxt_response(manifest, "rmf", source_id=source_label)

    cleaned_event = _single_file(manifest, "cleaned_event", required=False)
    exposure = _single_file(manifest, "exposure", required=False)
    if not manifest.obsid or not manifest.detector:
        raise ValueError("WXT manifest lacks obsid or detector identity")

    return WXTObservationFiles(
        cleaned_event=cleaned_event,
        exposure_map=exposure,
        exposure_correction=_single_file(manifest, "exposure_correction", required=False),
        image=_single_file(manifest, "image", required=False),
        arm_region=_single_file(manifest, "arm_region", required=False),
        rmf=rmf,
        arf=arf,
        gti=_single_file(manifest, "gti", required=False),
        source_region=_single_file(
            manifest, "source_region", required=False, source_label=source_label
        ),
        background_region=_single_file(
            manifest, "background_region", required=False, source_label=source_label
        ),
        source_catalog=_single_file(manifest, "source_catalog", required=False),
        pipeline_source_pha=(
            bundle.source_pha.path.resolve() if bundle and bundle.source_pha else None
        ),
        pipeline_background_pha=(
            bundle.background_pha.path.resolve() if bundle and bundle.background_pha else None
        ),
        unfiltered_event=next((item.path.resolve() for item in manifest.files
                              if item.path.name.lower().endswith("po_uf.evt")), None),
        obsid=manifest.obsid,
        detector=manifest.detector,
        source_id=source_label,
    )
