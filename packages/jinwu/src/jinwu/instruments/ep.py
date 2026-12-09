"""Einstein Probe product layouts and FXT module association rules."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable

from jinwu.utils.provenance import sha256_file

from .base import (
    DataFile,
    JointSpectrumBundle,
    LayoutScanner,
    Manifest,
    SpectrumBundle,
    read_scan_header,
    register_scanner,
)
from .config import InstrumentConfig

_HEADER_KEYS = (
    "TELESCOP",
    "INSTRUME",
    "DETNAM",
    "OBS_ID",
    "DATAMODE",
    "FILTER",
    "BACKFILE",
    "RESPFILE",
    "ANCRFILE",
)
_FITS_SUFFIXES = {".arf", ".fits", ".fit", ".pha", ".rmf", ".evt"}


def _header(path: Path) -> dict[str, str]:
    if path.suffix.lower() not in _FITS_SUFFIXES:
        return {}
    return {k: v for k, v in read_scan_header(path).items() if k in _HEADER_KEYS}


def _identity_warnings(
    header: dict[str, str],
    *,
    instrument: str,
    obsid: str | None = None,
    detector: str | None = None,
) -> list[str]:
    warnings: list[str] = []
    telescope = header.get("TELESCOP")
    if telescope and telescope.upper() != "EP":
        warnings.append(f"TELESCOP={telescope} is not EP")
    header_instrument = header.get("INSTRUME")
    if header_instrument and header_instrument.upper() != instrument.upper():
        warnings.append(f"INSTRUME={header_instrument} is not {instrument}")
    header_obsid = header.get("OBS_ID")
    if obsid and header_obsid and header_obsid != obsid:
        warnings.append(f"OBS_ID={header_obsid} does not match {obsid}")
    header_detector = header.get("DETNAM")
    if detector and header_detector and header_detector.upper() != detector.upper():
        warnings.append(f"DETNAM={header_detector} does not match {detector}")
    return warnings


def _identity_ok(
    header: dict[str, str],
    *,
    instrument: str,
    obsid: str | None = None,
    detector: str | None = None,
) -> bool:
    return bool(header) and not _identity_warnings(
        header,
        instrument=instrument,
        obsid=obsid,
        detector=detector,
    )


def _module_name(short_name: str) -> str:
    return f"FXT{short_name.upper()}"


def _data_file(
    path: Path,
    *,
    role: str,
    provenance: str,
    instrument: str,
    obsid: str | None = None,
    module: str | None = None,
    detector: str | None = None,
    source_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> DataFile:
    return DataFile(
        path=path,
        role=role,
        provenance=provenance,
        mission="EP",
        instrument=instrument,
        obsid=obsid,
        module=module,
        detector=detector,
        source_id=source_id,
        header=_header(path),
        meta=meta or {},
    )


def _append_identity_warnings(
    manifest: Manifest,
    data_file: DataFile,
    *,
    require_header: bool = False,
) -> None:
    if require_header and not data_file.header:
        manifest.warnings.append(f"{data_file.path.name}: FITS header could not be read")
        return
    detector = data_file.module or data_file.detector
    for warning in _identity_warnings(
        data_file.header,
        instrument=data_file.instrument,
        obsid=data_file.obsid,
        detector=detector,
    ):
        manifest.warnings.append(f"{data_file.path.name}: {warning}")


def _candidate_by_basename(candidates: Iterable[DataFile], name: str | None) -> list[DataFile]:
    if not name or name.strip().upper() in {"NONE", "NULL"}:
        return []
    basename = Path(name.strip()).name
    candidates = tuple(candidates)
    matches = [candidate for candidate in candidates if candidate.path.name == basename]
    if matches:
        return matches
    # A staged archive may expose a scanner-compatible symlink while the
    # source PHA still links the original response or background basename.
    return [candidate for candidate in candidates if candidate.path.is_symlink()
            and candidate.path.resolve().name == basename]


def _prefer_wxt_products(files: list[DataFile], root: Path) -> list[DataFile]:
    """Prefer canonical shallow products and collapse identical peers."""
    if len(files) < 2:
        return files
    minimum_depth = min(len(item.path.relative_to(root).parts) for item in files)
    shallow = [item for item in files if len(item.path.relative_to(root).parts) == minimum_depth]
    if len(shallow) > 1 and len({sha256_file(item.path) for item in shallow}) == 1:
        return [min(shallow, key=lambda item: item.path)]
    return shallow


def _choose_related(
    source: DataFile,
    candidates: list[DataFile],
    *,
    relation: str,
    label: str,
    diagnostics: list[str],
    wxt_root: Path | None = None,
) -> DataFile | None:
    value = source.header.get(relation)
    if value and value.strip().upper() not in {"NONE", "NULL"}:
        reference = Path(value).expanduser()
        expected = (source.path.parent / reference).resolve()
        exact = [item for item in candidates if item.path.resolve() == expected]
        # Archive layouts can relocate the response or expose a symlink to it.
        related = exact or _candidate_by_basename(candidates, value)
        if not related:
            diagnostics.append(f"{source.path.name} references missing {label} file {value}")
            return None
        candidates = related
    elif wxt_root is not None:
        exact_source = [item for item in candidates if item.source_id == source.source_id]
        candidates = exact_source or candidates
        siblings = [item for item in candidates if item.path.parent == source.path.parent]
        candidates = siblings or candidates
    if wxt_root is not None:
        candidates = _prefer_wxt_products(candidates, wxt_root)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        diagnostics.append(f"missing {label} for {source.path.name}")
    else:
        names = ", ".join(str(item.path) for item in candidates)
        diagnostics.append(f"ambiguous {label} for {source.path.name}: {names}")
    return None


def _compatible_identity(
    item: DataFile, *, instrument: str, obsid: str | None, detector: str | None,
) -> bool:
    item_detector = item.module or item.detector
    return (
        (obsid is None or item.obsid in {None, obsid})
        and (detector is None or item_detector in {None, detector})
        and not _identity_warnings(item.header, instrument=instrument, obsid=obsid, detector=detector)
    )


def _bundle_from_fxt_files(files: list[DataFile], *, obsid: str | None, module: str | None) -> SpectrumBundle:
    diagnostics: list[str] = []
    sources = [data_file for data_file in files if data_file.role == "source_pha"]
    valid_sources = [
        source
        for source in sources
        if _identity_ok(source.header, instrument="FXT", obsid=obsid, detector=module)
    ]
    source = valid_sources[0] if len(valid_sources) == 1 else None
    if not source:
        if not valid_sources:
            diagnostics.append(f"missing validated source PHA for {module or 'FXT'}")
        else:
            names = ", ".join(candidate.path.name for candidate in valid_sources)
            diagnostics.append(f"ambiguous source PHA for {module or 'FXT'}: {names}")
        return SpectrumBundle(None, None, None, None, module, obsid, diagnostics, "partial")

    candidates = [
        item for item in files
        if item.path.parent == source.path.parent and item.source_id == source.source_id
        and _compatible_identity(item, instrument="FXT", obsid=obsid, detector=module)
        and (source.source_id is not None or all(
            item.meta.get(key) == source.meta.get(key)
            for key in ("datamode", "filter", "pointing", "version", "release")
        ))
    ]
    background = _choose_related(
        source,
        [data_file for data_file in candidates if data_file.role == "background_pha"],
        relation="BACKFILE",
        label="background PHA",
        diagnostics=diagnostics,
    )
    arf = _choose_related(
        source,
        [data_file for data_file in candidates if data_file.role == "arf"],
        relation="ANCRFILE",
        label="ARF",
        diagnostics=diagnostics,
    )
    rmf = _choose_related(
        source,
        [data_file for data_file in candidates if data_file.role == "rmf"],
        relation="RESPFILE",
        label="RMF",
        diagnostics=diagnostics,
    )
    status = "ready" if background and arf and rmf else "partial"
    return SpectrumBundle(source, background, arf, rmf, module, obsid, diagnostics, status,
                          source_id=source.source_id)


def _wxt_bundle_candidates(
    files: list[DataFile],
    *,
    role: str,
    source_id: str | None = None,
    shared: bool = False,
) -> list[DataFile]:
    return [
        data_file
        for data_file in files
        if data_file.role == role
        and (
            source_id is None
            or data_file.source_id == source_id
            or (shared and data_file.source_id is None)
        )
    ]


def _wxt_response(
    manifest: Manifest,
    role: str,
    *,
    source_id: str | None,
    source: DataFile | None,
    diagnostics: list[str],
) -> DataFile | None:
    files = [
        item for item in _wxt_bundle_candidates(manifest.files, role=role, source_id=source_id, shared=True)
        if _compatible_identity(item, instrument="WXT", obsid=manifest.obsid, detector=manifest.detector)
    ]
    if source is not None:
        return _choose_related(
            source, files,
            relation={"arf": "ANCRFILE", "rmf": "RESPFILE"}[role],
            label=role.upper(), diagnostics=diagnostics, wxt_root=manifest.root,
        )

    exact_source = [item for item in files if item.source_id == source_id]
    files = _prefer_wxt_products(exact_source or files, manifest.root)
    if len(files) == 1:
        return files[0]
    if not files:
        diagnostics.append(f"WXT directory is missing required role: {role}")
    else:
        names = ", ".join(str(item.path) for item in files)
        diagnostics.append(f"Ambiguous WXT {role}: {names}")
    return None


def resolve_wxt_response(manifest: Manifest, role: str, *, source_id: str | None) -> Path:
    """Resolve a scanned ARF/RMF using the same rules as WXT spectrum bundles."""
    bundle = next((item for item in manifest.bundles if item.source_id == source_id), None)
    candidate = (bundle.arf if role == "arf" else bundle.rmf) if bundle else None
    if candidate is None:
        diagnostics: list[str] = []
        candidate = _wxt_response(
            manifest, role,
            source_id=source_id, source=bundle.source_pha if bundle else None,
            diagnostics=diagnostics,
        )
        if candidate is None:
            raise ValueError("; ".join(diagnostics))
    return candidate.path.resolve()


def _bundles_from_wxt_files(manifest: Manifest) -> list[SpectrumBundle]:
    files = [
        item for item in manifest.files
        if _compatible_identity(item, instrument="WXT", obsid=manifest.obsid, detector=manifest.detector)
    ]
    source_ids = sorted({item.source_id for item in files if item.role == "source_pha" and item.source_id is not None})
    bundles: list[SpectrumBundle] = []
    for source_id in source_ids:
        diagnostics: list[str] = []
        sources = _prefer_wxt_products([
            item for item in _wxt_bundle_candidates(files, role="source_pha", source_id=source_id)
            if item.header
        ], manifest.root)
        if len(sources) != 1:
            label = f"{manifest.detector or 'WXT'} {source_id}"
            if not sources:
                diagnostics.append(f"missing validated source PHA for {label}")
            else:
                names = ", ".join(str(item.path) for item in sources)
                diagnostics.append(f"ambiguous source PHA for {label}: {names}")
            bundles.append(
                SpectrumBundle(None, None, None, None, None, manifest.obsid, diagnostics, "partial",
                               detector=manifest.detector, source_id=source_id),
            )
            continue

        source = sources[0]
        background = _choose_related(
            source,
            _wxt_bundle_candidates(files, role="background_pha", source_id=source_id),
            relation="BACKFILE", label="background PHA", diagnostics=diagnostics, wxt_root=manifest.root,
        )
        arf = _wxt_response(manifest, "arf", source=source, source_id=source_id, diagnostics=diagnostics)
        rmf = _wxt_response(manifest, "rmf", source=source, source_id=source_id, diagnostics=diagnostics)
        status = "ready" if background and arf and rmf else "partial"
        bundles.append(
            SpectrumBundle(source, background, arf, rmf, None, manifest.obsid, diagnostics, status,
                           detector=manifest.detector, source_id=source_id)
        )
    return bundles


@register_scanner
class FXTScanner(LayoutScanner):
    aliases = ("ep/fxt", "ep_fxt")
    key = "fxt"
    instrument = "FXT"

    def __init__(self, modules: tuple[str, ...] = ()) -> None:
        self.modules = modules

    @classmethod
    def for_config(cls, config: InstrumentConfig) -> FXTScanner:
        enabled = tuple(dict.fromkeys(module.upper() for module in config.modules))
        if set(enabled) - {"FXTA", "FXTB"}:
            raise ValueError(f"Unsupported FXT modules: {enabled!r}")
        if config.detector:
            detector = config.detector.upper()
            if detector not in (enabled or ("FXTA", "FXTB")):
                raise ValueError(f"FXT detector {detector!r} is excluded by the configured modules")
            enabled = (detector,)
        return cls(enabled)

    _flat_root = re.compile(
        r"^ep(?P<obsid>\d{11})_FXT(?P<module>[AB])(?:_[A-Za-z0-9]+)+$",
        re.IGNORECASE,
    )
    _raw_event = re.compile(
        r"^fxt_(?P<module>[ab])_(?P<obsid>\d{11})_(?P<mode>ff|pw|tm)_"
        r"(?P<filter>0[123])_(?P<pointing>po|sl)_uf_(?P<event_type>evt|fsaevt)_"
        r"(?P<version>[A-Za-z0-9]+)\.fits$",
        re.IGNORECASE,
    )
    _clean_event = re.compile(
        r"^fxt_(?P<module>[ab])_(?P<obsid>\d{11})_(?P<mode>ff|pw|tm)_"
        r"(?P<filter>0[123])_(?P<pointing>po|sl)_cl_(?P<version>[A-Za-z0-9]+)\.fits$",
        re.IGNORECASE,
    )
    _auxiliary = re.compile(
        r"^ep_(?P<obsid>\d{11})_(?P<role>att|orb)_(?P<version>[A-Za-z0-9]+)\.fits$",
        re.IGNORECASE,
    )
    _housekeeping = re.compile(
        r"^fxt_(?P<obsid>\d{11})_(?P<role>mkf|hk)_(?P<version>[A-Za-z0-9]+)\.fits$",
        re.IGNORECASE,
    )
    _flat_pha_response = re.compile(
        r"^fxt_(?P<module>[ab])_(?P<obsid>\d{11})_(?P<mode>ff|pw|tm)_"
        r"(?P<filter>0[123])_(?P<pointing>po|sl)_(?P<region>src|bkg)_"
        r"(?:(?P<source_id>\d+)_)?(?:(?P<grouped>grp)_)?(?P<version>[A-Za-z0-9]+)"
        r"(?:_(?P<release>[A-Za-z0-9]+))?\.(?P<suffix>pha|arf|rmf)$",
        re.IGNORECASE,
    )
    _flat_extracted_event = re.compile(
        r"^fxt_(?P<module>[ab])_(?P<obsid>\d{11})_(?P<mode>ff|pw|tm)_"
        r"(?P<filter>0[123])_(?P<pointing>po|sl)_"
        r"(?:(?P<region>src|bkg)_(?P<source_id>\d+)_cl|cl_(?P<reprocessed_region>src|bkg))_"
        r"(?P<version>[A-Za-z0-9]+)"
        r"(?:_(?P<release>[A-Za-z0-9]+))?\.fits$",
        re.IGNORECASE,
    )
    _flat_lightcurve = re.compile(
        r"^fxt_(?P<module>[ab])_(?P<obsid>\d{11})_(?P<mode>ff|pw|tm)_"
        r"(?P<filter>0[123])_(?P<pointing>po|sl)_(?P<region>src|bkg)_"
        r"(?:(?P<source_id>\d+)_w_(?P<binsize>[A-Za-z0-9]+)_)?"
        r"(?P<version>[A-Za-z0-9]+)(?:_(?P<release>[A-Za-z0-9]+))?\.lc$",
        re.IGNORECASE,
    )

    @classmethod
    def joint_bundles(cls, bundles: Iterable[SpectrumBundle]) -> list[JointSpectrumBundle]:
        """Pair ready A/B bundles per observation, keeping the last ready duplicate."""
        return cls._pair_modules(bundles, ("FXTA", "FXTB"))

    def select_joint_bundles(self, bundles: Iterable[SpectrumBundle]) -> list[JointSpectrumBundle]:
        modules = self.modules or ("FXTA", "FXTB")
        return self._pair_modules(bundles, modules) if len(modules) > 1 else []

    @classmethod
    def _pair_modules(
        cls, bundles: Iterable[SpectrumBundle], modules: tuple[str, ...],
    ) -> list[JointSpectrumBundle]:
        by_obsid: dict[str, dict[str, SpectrumBundle]] = {}
        for bundle in bundles:
            if not bundle.ready or not bundle.obsid or bundle.module not in modules:
                continue
            if bundle.source_pha is not None and bundle.source_pha.instrument.upper() != cls.instrument:
                continue
            by_obsid.setdefault(bundle.obsid, {})[bundle.module] = bundle

        return [
            JointSpectrumBundle(tuple(members[name] for name in modules), obsid, modules)
            for obsid, members in by_obsid.items()
            if all(name in members for name in modules)
        ]

    @classmethod
    def matches(cls, root: Path) -> bool:
        if (root / "auxil").is_dir() and (root / "fxt" / "event").is_dir():
            return True
        if cls._flat_root.match(root.name):
            return True
        return any(cls._flat_pha_response.match(path.name) for path in root.glob("fxt_*"))

    def scan(self, root: Path) -> Manifest:
        if (root / "auxil").is_dir() and (root / "fxt" / "event").is_dir():
            return self._scan_level1(root)
        return self._scan_flat(root)

    def _scan_level1(self, root: Path) -> Manifest:
        obsid = root.name if root.name.isdigit() else None
        manifest = Manifest(root=root, mission="EP", instrument="FXT", layout="fxt_level1", obsid=obsid)

        for path in sorted((root / "auxil").glob("*.fits")):
            match = self._auxiliary.match(path.name)
            if not match:
                continue
            role = "attitude" if match.group("role").lower() == "att" else "orbit"
            data_file = _data_file(
                path,
                role=role,
                provenance="level1",
                instrument="FXT",
                obsid=match.group("obsid"),
                meta={"version": match.group("version")},
            )
            manifest.files.append(data_file)
            _append_identity_warnings(manifest, data_file)

        hk_dir = root / "fxt" / "hk"
        for path in sorted(hk_dir.glob("*.fits")) if hk_dir.is_dir() else []:
            match = self._housekeeping.match(path.name)
            if not match:
                continue
            role = "mkf" if match.group("role").lower() == "mkf" else "housekeeping"
            data_file = _data_file(
                path,
                role=role,
                provenance="level1",
                instrument="FXT",
                obsid=match.group("obsid"),
                meta={"version": match.group("version")},
            )
            manifest.files.append(data_file)
            _append_identity_warnings(manifest, data_file)

        for path in sorted((root / "fxt" / "event").glob("*.fits")):
            match = self._raw_event.match(path.name)
            if not match:
                continue
            module = _module_name(match.group("module"))
            if self.modules and module not in self.modules:
                continue
            event_type = match.group("event_type").lower()
            role = "unfiltered_event" if event_type == "evt" else "frame_store_event"
            data_file = _data_file(
                path,
                role=role,
                provenance="level1",
                instrument="FXT",
                obsid=match.group("obsid"),
                module=module,
                meta={
                    "datamode": match.group("mode").upper(),
                    "filter": match.group("filter"),
                    "pointing": match.group("pointing").lower(),
                    "event_type": event_type,
                    "version": match.group("version"),
                },
            )
            manifest.files.append(data_file)
            _append_identity_warnings(manifest, data_file, require_header=True)

        products = root / "fxt" / "products"
        for path in sorted(products.glob("*.fits")) if products.is_dir() else []:
            match = self._clean_event.match(path.name)
            if not match:
                continue
            module = _module_name(match.group("module"))
            if self.modules and module not in self.modules:
                continue
            data_file = _data_file(
                path,
                role="cleaned_event",
                provenance="pipeline",
                instrument="FXT",
                obsid=match.group("obsid"),
                module=module,
                meta={
                    "datamode": match.group("mode").upper(),
                    "filter": match.group("filter"),
                    "pointing": match.group("pointing").lower(),
                    "version": match.group("version"),
                },
            )
            manifest.files.append(data_file)
            _append_identity_warnings(manifest, data_file, require_header=True)

        for path in sorted(root.glob("*.reg")):
            lower_name = path.name.lower()
            if "bkg" in lower_name:
                role = "background_region"
            elif "src" in lower_name:
                role = "source_region"
            else:
                role = "region"
            manifest.files.append(
                _data_file(path, role=role, provenance="local", instrument="FXT", obsid=obsid)
            )

        if not manifest.files:
            manifest.status = "partial"
            manifest.diagnostics.append("FXT Level 1 directory has no recognized files")
        return manifest

    def _scan_flat(self, root: Path) -> Manifest:
        root_match = self._flat_root.match(root.name)
        obsid = root_match.group("obsid") if root_match else None
        module = _module_name(root_match.group("module")) if root_match else None
        manifest = Manifest(
            root=root,
            mission="EP",
            instrument="FXT",
            layout="fxt_flat",
            obsid=obsid,
            module=module,
        )

        files_by_scope: dict[tuple[str | None, str | None], list[DataFile]] = {}
        for path in sorted(root.iterdir()):
            if not path.is_file():
                continue
            data_file: DataFile | None
            match = self._flat_pha_response.match(path.name)
            if match:
                data_file = self._flat_pha_or_response(path, match)
            else:
                match = self._flat_extracted_event.match(path.name)
                if match:
                    data_file = self._flat_extracted_data(path, match, role="cleaned_event")
                else:
                    match = self._flat_lightcurve.match(path.name)
                    if match:
                        region = match.group("region").lower()
                        role = "source_lightcurve" if region == "src" else "background_lightcurve"
                        data_file = self._flat_extracted_data(path, match, role=role)
                    elif path.suffix.lower() == ".pha" and re.search(
                        r"(?:group|min|grp)", path.name, re.IGNORECASE
                    ):
                        data_file = _data_file(
                            path,
                            role="local_grouped_pha",
                            provenance="local_grouped",
                            instrument="FXT",
                            obsid=obsid,
                            module=module,
                        )
                    else:
                        data_file = self._flat_ancillary(path, obsid=obsid, module=module)
            if data_file is None:
                continue
            if self.modules and data_file.module and data_file.module not in self.modules:
                continue
            manifest.files.append(data_file)
            _append_identity_warnings(
                manifest,
                data_file,
                require_header=data_file.path.suffix.lower() in _FITS_SUFFIXES,
            )
            if data_file.role in {"source_pha", "background_pha", "arf", "rmf"}:
                files_by_scope.setdefault((data_file.obsid, data_file.module), []).append(data_file)

        observations = {item.obsid for item in manifest.files if item.obsid is not None}
        modules = {item.module for item in manifest.files if item.module is not None}
        manifest.obsid = next(iter(observations)) if len(observations) == 1 else None
        manifest.module = next(iter(modules)) if len(modules) == 1 else None
        for (obsid, module), files in files_by_scope.items():
            if any(item.role == "source_pha" for item in files):
                bundle = _bundle_from_fxt_files(files, obsid=obsid, module=module)
                manifest.bundles.append(bundle)
                manifest.diagnostics.extend(bundle.diagnostics)
        if not manifest.files or manifest.warnings or any(not item.ready for item in manifest.bundles):
            manifest.status = "partial"
        return manifest

    def _flat_pha_or_response(self, path: Path, match: re.Match[str]) -> DataFile:
        region = match.group("region").lower()
        suffix = match.group("suffix").lower()
        grouped = bool(match.group("grouped"))
        if suffix == "pha" and region == "src" and grouped:
            role = "official_grouped_pha"
            provenance = "official_grouped"
        elif suffix == "pha" and region == "src":
            role = "source_pha"
            provenance = "official"
        elif suffix == "pha" and region == "bkg":
            role = "background_pha"
            provenance = "official"
        elif suffix == "arf" and region == "src":
            role = "arf"
            provenance = "official"
        elif suffix == "rmf" and region == "src":
            role = "rmf"
            provenance = "official"
        else:
            role = f"{region}_{suffix}"
            provenance = "official"
        return _data_file(
            path,
            role=role,
            provenance=provenance,
            instrument="FXT",
            obsid=match.group("obsid"),
            module=_module_name(match.group("module")),
            source_id=match.group("source_id"),
            meta={
                "datamode": match.group("mode").upper(),
                "filter": match.group("filter"),
                "pointing": match.group("pointing").lower(),
                "version": match.group("version"),
                "release": match.group("release"),
            },
        )

    def _flat_extracted_data(self, path: Path, match: re.Match[str], *, role: str) -> DataFile:
        meta = {
            "datamode": match.group("mode").upper(),
            "filter": match.group("filter"),
            "pointing": match.group("pointing").lower(),
            "region": (match.group("region") or match.group("reprocessed_region")).lower(),
            "version": match.group("version"),
            "release": match.group("release"),
        }
        if "binsize" in match.groupdict():
            meta["binsize"] = match.group("binsize")
        return _data_file(
            path,
            role=role,
            provenance="official",
            instrument="FXT",
            obsid=match.group("obsid"),
            module=_module_name(match.group("module")),
            source_id=match.group("source_id"),
            meta=meta,
        )

    def _flat_ancillary(self, path: Path, *, obsid: str | None, module: str | None) -> DataFile | None:
        suffix = path.suffix.lower()
        if suffix == ".reg":
            return _data_file(
                path,
                role="region",
                provenance="official",
                instrument="FXT",
                obsid=obsid,
                module=module,
            )
        if suffix in {".gif", ".png", ".pdf", ".log", ".pds"}:
            return _data_file(
                path,
                role="ancillary",
                provenance="official",
                instrument="FXT",
                obsid=obsid,
                module=module,
            )
        return None


@register_scanner
class WXTScanner(LayoutScanner):
    aliases = ("ep/wxt", "ep_wxt")
    key = "wxt"
    instrument = "WXT"

    def __init__(self, detector: str | None = None, detector_pattern: str | None = None) -> None:
        self.detector = detector.upper() if detector else None
        self.detector_pattern = re.compile(detector_pattern, re.IGNORECASE) if detector_pattern else None

    @classmethod
    def for_config(cls, config: InstrumentConfig) -> WXTScanner:
        return cls(config.detector, config.detector_pattern)

    def _selected(self, detector: str | None) -> bool:
        return detector is None or (
            (self.detector is None or detector == self.detector)
            and (self.detector_pattern is None or self.detector_pattern.fullmatch(detector) is not None)
        )

    _flat_root = re.compile(
        r"^ep(?P<obsid>\d{11})wxt(?P<detector>CMOS\d+)(?:[A-Za-z0-9_]+)?$",
        re.IGNORECASE,
    )
    _base = re.compile(r"^ep(?P<obsid>\d{11})wxt(?P<cmos>\d+)(?P<rest>.*)$", re.IGNORECASE)
    _source = re.compile(r"^s(?P<source_id>\d+)", re.IGNORECASE)

    @classmethod
    def matches(cls, root: Path) -> bool:
        if cls._flat_root.match(root.name):
            return True
        return any(cls._base.match(path.name) for path in root.iterdir() if path.is_file())

    def scan(self, root: Path) -> Manifest:
        root_match = self._flat_root.match(root.name)
        obsid = root_match.group("obsid") if root_match else None
        detector = root_match.group("detector").upper() if root_match else None
        if not self._selected(detector):
            raise ValueError(f"WXT directory detector {detector} excluded by the instrument configuration")
        manifest = Manifest(
            root=root,
            mission="EP",
            instrument="WXT",
            layout="wxt_l23_product",
            obsid=obsid,
            detector=detector,
        )

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            match = self._base.match(path.name)
            if not match and path.parent.name != "ProductReport":
                continue
            role = self._role(path.name)
            if not role:
                continue
            path_obsid = match.group("obsid") if match else obsid
            path_detector = f"CMOS{match.group('cmos')}" if match else detector
            if not self._selected(path_detector):
                continue
            source_id = self._source_id(match.group("rest")) if match else None
            data_file = _data_file(
                path,
                role=role,
                provenance="official",
                instrument="WXT",
                obsid=path_obsid,
                detector=path_detector,
                source_id=source_id,
            )
            manifest.files.append(data_file)
            _append_identity_warnings(
                manifest,
                data_file,
                require_header=path.suffix.lower() in _FITS_SUFFIXES,
            )
            obsid = obsid or data_file.header.get("OBS_ID") or data_file.obsid
            detector = detector or data_file.header.get("DETNAM") or data_file.detector

        manifest.obsid = obsid
        manifest.detector = detector
        if any(data_file.role == "source_pha" for data_file in manifest.files):
            manifest.bundles.extend(_bundles_from_wxt_files(manifest))
            for bundle in manifest.bundles:
                manifest.diagnostics.extend(bundle.diagnostics)
        if (
            not manifest.files
            or manifest.warnings
            or any(not bundle.ready for bundle in manifest.bundles)
        ):
            manifest.status = "partial"
        return manifest

    def _role(self, name: str) -> str | None:
        lower_name = name.lower()
        if lower_name.endswith("po_cl.evt"):
            return "cleaned_event"
        if lower_name.endswith(("po_uf.evt", "sl_uf.evt")):
            return "unfiltered_event"
        if lower_name.endswith("clgti.fits"):
            return "gti"
        if re.search(r"s\d+bk\.pha$", lower_name):
            return "background_pha"
        if re.search(r"s\d+\.pha$", lower_name):
            return "source_pha"
        if lower_name.endswith(".arf"):
            return "arf"
        if lower_name.endswith(".rmf"):
            return "rmf"
        if re.search(r"s\d+bk\.lc$", lower_name):
            return "background_lightcurve"
        if re.search(r"s\d+\.lc$", lower_name):
            return "source_lightcurve"
        if re.search(r"s\d+bk\.reg$", lower_name):
            return "background_region"
        if re.search(r"s\d+(?:src)?\.reg$", lower_name):
            return "source_region"
        if lower_name.endswith("arm.reg"):
            return "arm_region"
        if lower_name.endswith(".cat"):
            return "source_catalog"
        if lower_name.endswith(".reg"):
            return "region"
        if lower_name.endswith(".mkf"):
            return "mkf"
        if lower_name.endswith(".expcorr"):
            return "exposure_correction"
        if lower_name.endswith((".exp", ".exp.gz")):
            return "exposure"
        if lower_name.endswith(".img"):
            return "image"
        if lower_name.endswith(
            (".gif", ".pdf", ".conf", ".prefilter", "_ufbp.fits", "_ufhp.fits")
        ):
            return "ancillary"
        return None

    def _source_id(self, rest: str) -> str | None:
        match = self._source.match(rest)
        return f"s{match.group('source_id')}" if match else None
