"""Instrument-independent scan contracts, catalog and directory traversal."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from html import escape
from itertools import chain
from pathlib import Path
import re
from typing import Any, Callable, Iterable, cast

from astropy.io import fits

from jinwu.settings import SpectrumConfig

from .config import InstrumentConfig, ScanRules, _INSTRUMENT_REGISTRY, _SCAN_MODE_CONFIGS, _registry_key

_SCANNERS: dict[str, type["LayoutScanner"]] = {}
_KEY_FILE_ROLES = {
    "arf",
    "rmf",
    "rsp",
    "rsp2",
    "source_pha",
    "background_pha",
    "arm_region",
    "source_region",
    "background_region",
}


def _html(value: Any) -> str:
    return escape(str(value)) if value not in (None, "") else "&mdash;"


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _table(headers: tuple[str, ...], rows: Iterable[Iterable[Any]]) -> str:
    head = "".join(f"<th>{_html(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_html(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        '<table style="border-collapse:collapse;text-align:left">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def _definition_list(items: Iterable[tuple[str, Any]]) -> str:
    entries = "".join(
        f"<dt style='font-weight:600'>{_html(label)}</dt><dd>{_html(value)}</dd>"
        for label, value in items
    )
    return (
        "<dl style='display:grid;grid-template-columns:max-content auto;"
        f"gap:0.2rem 0.8rem;margin:0.4rem 0'>{entries}</dl>"
    )


def _messages_html(label: str, messages: list[str]) -> str:
    if not messages:
        return ""
    rows = ((message,) for message in messages)
    return f"<h4 style='margin-bottom:0.2rem'>{_html(label)}</h4>{_table(('message',), rows)}"


def _file_rows(files: Iterable["DataFile"], root: Path) -> Iterable[tuple[Any, ...]]:
    for data_file in files:
        yield (
            data_file.role,
            data_file.provenance,
            data_file.source_label,
            data_file.module,
            data_file.detector,
            _relative_path(data_file.path, root),
        )


def _key_file_rows(
    manifest: "Manifest",
    *,
    source_label: str | None = None,
    include_shared: bool = True,
) -> Iterable[tuple[Any, ...]]:
    key_files = [data_file for data_file in manifest.files if data_file.role in _KEY_FILE_ROLES]
    if source_label is not None:
        key_files = [
            data_file
            for data_file in key_files
            if data_file.source_label == source_label or (include_shared and data_file.source_label is None)
        ]
    yield from _file_rows(key_files, manifest.root)

    if not any(data_file.role == "source_region" for data_file in key_files):
        yield (
            "source_region",
            None,
            source_label,
            manifest.module,
            manifest.detector,
            "None",
        )


def _key_source_labels(manifest: "Manifest") -> list[str]:
    return sorted(
        {
            data_file.source_label
            for data_file in manifest.files
            if data_file.role in _KEY_FILE_ROLES and data_file.source_label is not None
        }
    )


def _key_files_html(manifest: "Manifest", *, title: str = "Key files") -> str:
    headers = ("role", "provenance", "source_label", "module", "detector", "path")
    source_labels = _key_source_labels(manifest)
    if len(source_labels) <= 1:
        return (
            f"<h4 style='margin-bottom:0.2rem'>{_html(title)}</h4>"
            + _table(headers, _key_file_rows(manifest))
        )

    source_tables = "".join(
        "<details open><summary>Source "
        + _html(source_label)
        + "</summary>"
        + _table(headers, _key_file_rows(manifest, source_label=source_label))
        + "</details>"
        for source_label in source_labels
    )
    return f"<h4 style='margin-bottom:0.2rem'>{_html(title)}</h4>{source_tables}"


def _resolve_source_label(source_label: str | None, source_id: str | None) -> str:
    """Resolve the label argument and its former keyword spelling."""
    if source_label is None:
        if source_id is None:
            raise TypeError("source_label is required")
        return source_id
    if source_id is not None and source_id != source_label:
        raise ValueError("source_label and source_id refer to different labels")
    return source_label


@dataclass(slots=True)
class DataFile:
    path: Path
    role: str
    provenance: str
    mission: str
    instrument: str
    obsid: str | None = None
    module: str | None = None
    detector: str | None = None
    source_id: str | None = None
    header: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def source_label(self) -> str | None:
        """Label assigned to a source in the instrument products."""
        return self.source_id

    def __repr__(self) -> str:
        scope = self.module or self.detector
        fields = [f"role={self.role!r}"]
        if scope:
            fields.append(f"scope={scope!r}")
        if self.source_label:
            fields.append(f"source_label={self.source_label!r}")
        fields.append(f"path={str(self.path)!r}")
        return f"DataFile({', '.join(fields)})"

    def _repr_html_(self) -> str:
        header_keys = ", ".join(f"{key}={value}" for key, value in self.header.items())
        return (
            "<div class='jinwu-data-file'><strong>DataFile</strong>"
            + _definition_list(
                (
                    ("role", self.role),
                    ("provenance", self.provenance),
                    ("path", self.path),
                    ("instrument", f"{self.mission}/{self.instrument}"),
                    ("obsid", self.obsid),
                    ("module", self.module),
                    ("detector", self.detector),
                    ("source_label", self.source_label),
                    ("header", header_keys or None),
                )
            )
            + "</div>"
        )


@dataclass(slots=True)
class SpectrumBundle:
    source_pha: DataFile | None
    background_pha: DataFile | None
    arf: DataFile | None
    rmf: DataFile | None
    module: str | None
    obsid: str | None
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"
    detector: str | None = None
    source_id: str | None = None
    rsp: DataFile | None = field(default=None, kw_only=True)
    rsp2: DataFile | None = field(default=None, kw_only=True)
    spectrum_config: SpectrumConfig | None = field(default=None, kw_only=True, repr=False)

    @property
    def source_label(self) -> str | None:
        """Label shared by the products of this source."""
        return self.source_id

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def __repr__(self) -> str:
        scope = self.module or self.detector
        source_text = f", source_label={self.source_label!r}" if self.source_label else ""
        return f"SpectrumBundle(scope={scope!r}, obsid={self.obsid!r}{source_text}, status={self.status!r})"


@dataclass(slots=True)
class JointSpectrumBundle:
    bundles: tuple[SpectrumBundle, ...]
    obsid: str
    modules: tuple[str, ...]
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def __repr__(self) -> str:
        return (
            f"JointSpectrumBundle(obsid={self.obsid!r}, modules={self.modules!r}, "
            f"status={self.status!r})"
        )


@dataclass(slots=True)
class Manifest:
    root: Path
    mission: str
    instrument: str
    layout: str
    obsid: str | None = None
    module: str | None = None
    detector: str | None = None
    files: list[DataFile] = field(default_factory=list)
    bundles: list[SpectrumBundle] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"

    scan_mode: str | None = field(default=None, kw_only=True)
    scan_identification: str | None = field(default=None, kw_only=True)
    _scanner: LayoutScanner | None = field(default=None, kw_only=True, repr=False, compare=False)

    def by_role(self, role: str) -> list[DataFile]:
        return [data_file for data_file in self.files if data_file.role == role]

    def by_source(
        self, source_label: str | None = None, *, source_id: str | None = None,
    ) -> list[DataFile]:
        """Return files carrying the given source label. Accept the legacy source_id keyword."""
        source_label = _resolve_source_label(source_label, source_id)
        return [data_file for data_file in self.files if data_file.source_label == source_label]

    def __repr__(self) -> str:
        scope = self.module or self.detector
        scope_text = f" scope={scope}" if scope else ""
        return (
            f"Manifest({self.instrument} {self.layout} obsid={self.obsid}"
            f"{scope_text} files={len(self.files)} bundles={len(self.bundles)} "
            f"status={self.status})"
        )

    def _repr_html_(self) -> str:
        roles = Counter(data_file.role for data_file in self.files)
        role_table = _table(("role", "files"), sorted(roles.items()))
        bundle_table = ""
        if self.bundles:
            bundle_table = (
                "<h4 style='margin-bottom:0.2rem'>Spectrum bundles</h4>"
                + _table(
                    ("module", "obsid", "status", "source_pha", "background_pha", "arf", "rmf", "rsp", "rsp2"),
                    (
                        (
                            bundle.module,
                            bundle.obsid,
                            bundle.status,
                            bundle.source_pha.path.name if bundle.source_pha else None,
                            bundle.background_pha.path.name if bundle.background_pha else None,
                            bundle.arf.path.name if bundle.arf else None,
                            bundle.rmf.path.name if bundle.rmf else None,
                            bundle.rsp.path.name if bundle.rsp else None,
                            rsp2.path.name if (rsp2 := getattr(bundle, "rsp2", None)) else None,
                        )
                        for bundle in self.bundles
                    ),
                )
            )
        files_table = (
            "<details><summary>Files "
            f"({len(self.files)})</summary>"
            + _table(
                ("role", "provenance", "source_label", "module", "detector", "path"),
                _file_rows(self.files, self.root),
            )
            + "</details>"
        )
        summary = (
            "<details><summary>Manifest summary</summary>"
            + _definition_list(
                (
                    ("root", self.root),
                    ("scan mode", self.scan_mode),
                    ("identification", self.scan_identification),
                    ("mission/instrument", f"{self.mission}/{self.instrument}"),
                    ("layout", self.layout),
                    ("obsid", self.obsid),
                    ("module", self.module),
                    ("detector", self.detector),
                    ("status", self.status),
                )
            )
            + "<h4 style='margin-bottom:0.2rem'>File roles</h4>"
            + role_table
            + "</details>"
        )
        return (
            "<div class='jinwu-manifest'><strong>Manifest</strong>"
            + summary
            + _key_files_html(self)
            + bundle_table
            + _messages_html("Warnings", self.warnings)
            + _messages_html("Diagnostics", self.diagnostics)
            + files_table
            + "</div>"
        )


@dataclass(slots=True)
class Catalog:
    root: Path
    manifests: list[Manifest] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def bundles(self) -> list[SpectrumBundle]:
        return [bundle for manifest in self.manifests for bundle in manifest.bundles]

    @property
    def joint_bundles(self) -> list[JointSpectrumBundle]:
        """Return the ready member groups selected by each instrument scanner."""
        by_scanner: dict[int, tuple[LayoutScanner, list[SpectrumBundle]]] = {}
        legacy: dict[str, list[SpectrumBundle]] = {}
        for manifest in self.manifests:
            scanner = getattr(manifest, "_scanner", None)
            if scanner is not None:
                _, bundles = by_scanner.setdefault(id(scanner), (scanner, []))
                bundles.extend(manifest.bundles)
            else:
                legacy.setdefault(manifest.instrument.casefold(), []).extend(manifest.bundles)
        joints = [joint for scanner, bundles in by_scanner.values() for joint in scanner.select_joint_bundles(bundles)]
        for scanner_type in _SCANNERS.values():
            if legacy_bundles := legacy.get(scanner_type.instrument.casefold()):
                joints.extend(scanner_type.joint_bundles(legacy_bundles))
        return joints

    def select_source(
        self, source_label: str | None = None, *, source_id: str | None = None,
    ) -> "Catalog":
        """Select a local source label (e.g. ``s1``) and keep shared files.

        Match labels exactly. The legacy ``source_id`` keyword is also accepted.
        """
        source_label = _resolve_source_label(source_label, source_id)
        selected_manifests: list[Manifest] = []
        for manifest in self.manifests:
            bundles = [bundle for bundle in manifest.bundles if bundle.source_label == source_label]
            if not bundles:
                continue
            files = [
                data_file
                for data_file in manifest.files
                if data_file.source_label in {None, source_label}
            ]
            selected_manifests.append(replace(manifest, files=files, bundles=bundles,
                                              warnings=list(manifest.warnings),
                                              diagnostics=list(manifest.diagnostics)))
        if not selected_manifests:
            raise ValueError(f"Catalog has no spectrum source with label {source_label!r}")
        return Catalog(
            root=self.root,
            manifests=selected_manifests,
            warnings=list(self.warnings),
        )

    def __repr__(self) -> str:
        return (
            f"Catalog(root={str(self.root)!r}, manifests={len(self.manifests)}, "
            f"bundles={len(self.bundles)}, joint_bundles={len(self.joint_bundles)}, "
            f"warnings={len(self.warnings)})"
        )

    def _repr_html_(self) -> str:
        manifest_rows = (
            (
                manifest.instrument,
                manifest.layout,
                manifest.obsid,
                manifest.module,
                manifest.detector,
                manifest.status,
                len(manifest.files),
                len(manifest.bundles),
                len(manifest.warnings),
                len(manifest.diagnostics),
            )
            for manifest in self.manifests
        )
        manifest_table = _table(
            (
                "instrument",
                "layout",
                "obsid",
                "module",
                "detector",
                "status",
                "files",
                "bundles",
                "warnings",
                "diagnostics",
            ),
            manifest_rows,
        )
        key_file_sections = "".join(
            _key_files_html(
                manifest,
                title=(
                    f"Key files - {manifest.instrument} {manifest.obsid}"
                    if len(self.manifests) > 1
                    else "Key files"
                ),
            )
            for manifest in self.manifests
        )
        manifest_sections = "".join(
            "<details><summary>Manifest details"
            + (
                f" - {_html(manifest.instrument)} {_html(manifest.obsid)}"
                if len(self.manifests) > 1
                else ""
            )
            + "</summary>"
            + manifest._repr_html_()
            + "</details>"
            for manifest in self.manifests
        )
        return (
            "<div class='jinwu-catalog'><strong>Catalog</strong>"
            + _definition_list(
                (
                    ("root", self.root),
                    ("manifests", len(self.manifests)),
                    ("bundles", len(self.bundles)),
                    ("joint bundles", len(self.joint_bundles)),
                    ("warnings", len(self.warnings)),
                )
            )
            + "<h4 style='margin-bottom:0.2rem'>Manifests</h4>"
            + manifest_table
            + key_file_sections
            + manifest_sections
            + _messages_html("Catalog warnings", self.warnings)
            + "</div>"
        )


class LayoutScanner(ABC):
    """Base class for one instrument layout family."""

    key = ""
    instrument = ""
    aliases: tuple[str, ...] = ()

    @classmethod
    @abstractmethod
    def matches(cls, root: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def scan(self, root: Path) -> Manifest:
        raise NotImplementedError

    @classmethod
    def for_config(cls, config: InstrumentConfig) -> LayoutScanner:
        """Construct a scanner using the supplied instrument configuration."""
        return cls()

    def select_joint_bundles(self, bundles: Iterable[SpectrumBundle]) -> list[JointSpectrumBundle]:
        return self.joint_bundles(bundles)

    @classmethod
    def joint_bundles(cls, bundles: Iterable[SpectrumBundle]) -> list[JointSpectrumBundle]:
        """Select joint members across manifests of this instrument, in fit order."""
        return []


def register_scanner(cls: type[LayoutScanner]) -> type[LayoutScanner]:
    """Register a layout class for automatic and explicitly named scans."""
    if cls.key in _SCANNERS and _SCANNERS[cls.key] is not cls:
        raise ValueError(f"Scanner already registered: {cls.key}")
    _SCANNERS[cls.key] = cls
    return cls


@dataclass(frozen=True)
class _ScanHeader:
    values: dict[str, str]
    hdus: frozenset[str]


_SCAN_HEADERS: ContextVar[dict[Path, _ScanHeader] | None] = ContextVar("scan_headers", default=None)
_SCIENCE_EXTENSIONS = {".fit", ".fits", ".evt", ".pha", ".pi", ".pha2", ".tte", ".cspec"}


def _scan_header(path: Path) -> _ScanHeader:
    cache = _SCAN_HEADERS.get()
    if cache is not None and path in cache:
        return cache[path]
    values: dict[str, str] = {}
    names: set[str] = set()
    try:
        with fits.open(path, memmap=False) as hdus:
            for index, hdu in enumerate(hdus):
                name = hdu.name.upper()
                names.add(name)
                for key, value in hdu.header.items():
                    if (index == 0 or name in {"EVENTS", "SPECTRUM"} or key not in values) and value is not None:
                        text = str(value).strip()
                        if text:
                            values[key] = text
    except (OSError, ValueError, EOFError):
        values.clear()
        names.clear()
    result = _ScanHeader(values, frozenset(names))
    if cache is not None:
        cache[path] = result
    return result


def read_scan_header(path: Path) -> dict[str, str]:
    """Read FITS keywords without loading product arrays."""
    return _scan_header(path).values.copy()


def _nested_rule_files(root: Path, rules: ScanRules) -> Iterable[Path]:
    patterns = tuple(pattern for _, pattern in rules.products if "/" in pattern)
    if not patterns:
        return ()
    return (
        path for path in chain(root.glob("*/*"), root.glob("*/*/*"))
        if any(re.fullmatch(pattern, path.relative_to(root).as_posix(), re.IGNORECASE) for pattern in patterns)
    )


def _science_headers(paths: Iterable[Path]) -> list[tuple[Path, _ScanHeader]]:
    headers = []
    for path in sorted(paths):
        suffixes = path.suffixes
        suffix = suffixes[-2] if len(suffixes) > 1 and suffixes[-1].lower() in {".gz", ".fz"} else path.suffix
        if suffix.lower() in _SCIENCE_EXTENSIONS and path.is_file():
            headers.append((path, _scan_header(path)))
    return headers


def _is_probe(header: _ScanHeader, rules: ScanRules) -> bool:
    return not header.hdus.isdisjoint(name.upper() for name in rules.science_hdus)


def _matches_identity(header: _ScanHeader, rules: ScanRules) -> bool:
    return _is_probe(header, rules) and all(
        key.upper() in header.values and re.fullmatch(pattern, header.values[key.upper()], re.IGNORECASE)
        for key, pattern in rules.identity
    )


def _registered_scanner(key: str) -> type[LayoutScanner] | None:
    return next((cls for cls in _SCANNERS.values() if key == cls.key or key in cls.aliases), None)


def _scanner_implementation(key: str) -> type[LayoutScanner]:
    cls = _registered_scanner(key)
    if cls is not None:
        return cls
    from importlib.metadata import entry_points

    plugins = tuple(entry_points(group="jinwu.scanners", name=key))
    if not plugins:
        raise ValueError(f"No scanner implementation for {key!r}; install the matching instrument plugin")
    if len(plugins) > 1:
        raise ValueError(f"Multiple scanner plugins declare {key!r}")
    cls = plugins[0].load()
    if not isinstance(cls, type) or not issubclass(cls, LayoutScanner) or cls.key != key:
        raise TypeError(f"Scanner plugin {key!r} must expose the matching LayoutScanner class")
    return register_scanner(cls)


def _named_scan(value: str) -> tuple[str, InstrumentConfig | None]:
    key = value.strip().casefold()
    factory = _SCAN_MODE_CONFIGS.get(key) or _INSTRUMENT_REGISTRY.get(_registry_key(value))
    if factory is not None:
        config = cast(Callable[[], InstrumentConfig], factory)()
        if config.scan_rules is not None or config.scanner:
            return _scan_mode(config), config
    cls = _registered_scanner(key)
    if cls is not None:
        return cls.key, None
    choices = ", ".join(sorted(set(_SCAN_MODE_CONFIGS) | set(_SCANNERS)))
    raise ValueError(f"Unsupported scan mode {value!r}. Available: {choices}")


def _scan_mode(config: InstrumentConfig) -> str:
    if config.scan_rules is not None:
        return config.scan_rules.mode
    if config.scanner:
        return config.scanner.strip().casefold()
    raise ValueError(f"{config.name} has no scan rules or scanner implementation")


def _product_identity(path: Path, fields: dict[str, str | None], rules: ScanRules, header: dict[str, str]) -> dict[str, str]:
    identity = {name: value for name, value in fields.items()
                if value is not None and name in {"obsid", "module", "detector", "source_id"}}
    for attr, key in rules.identity_fields:
        value = header.get(key.upper())
        if value is None:
            continue
        if attr in identity and value.casefold() != identity[attr].casefold():
            raise ValueError(f"{path}: {key}={value!r} conflicts with filename {attr}={identity[attr]!r}")
        identity.setdefault(attr, value)
    return identity


def _generic_bundle(source: DataFile, files: list[DataFile], rules: ScanRules, config: InstrumentConfig) -> SpectrumBundle:
    related: dict[str, DataFile] = {}
    diagnostics = []
    required = rules.required_roles
    if not required:
        if config.response_type == "rmf":
            required = ("background_pha", "arf", "rmf")
        elif config.response_type in {"drm", "rsp", "rsp2"}:
            required = ("rsp",)
    for role, key in (("background_pha", "BACKFILE"), ("arf", "ANCRFILE"), ("rmf", "RESPFILE"), ("rsp", "RESPFILE")):
        if (config.response_type in {"drm", "rsp", "rsp2"} and role in {"arf", "rmf"}
                or config.response_type == "rmf" and role == "rsp"):
            continue
        candidates = [
            item for item in files if item.role == role
            and (item.path.parent == source.path.parent or item.obsid is not None)
            and all(
                getattr(item, attr) is None or (
                    getattr(source, attr) is not None and
                    getattr(item, attr).casefold() == getattr(source, attr).casefold()
                )
                for attr in ("obsid", "module", "detector", "source_id")
            )
        ]
        reference = source.header.get(key)
        if reference and reference.upper() in {"NONE", "NULL"}:
            candidates = []
        elif reference:
            candidates = [item for item in candidates if item.path.name == Path(reference).name]
            exact = [item for item in candidates if item.path.resolve() == (source.path.parent / reference).resolve()]
            candidates = exact or candidates
        if len(candidates) == 1:
            related[role] = candidates[0]
        elif len(candidates) > 1:
            diagnostics.append(f"{role} ambiguous for {source.path.name}: " +
                               ", ".join(str(item.path) for item in candidates))
        elif role in required or (role == "background_pha" and reference and reference.upper() not in {"NONE", "NULL"}):
            diagnostics.append(f"{source.path.name}: missing {role}" + (f" ({reference})" if reference else ""))
    if "rsp" in related and ("arf" in related or "rmf" in related):
        diagnostics.append(f"{source.path.name}: both a complete response and RMF/ARF products matched")
    return SpectrumBundle(
        source, related.get("background_pha"), related.get("arf"), related.get("rmf"),
        source.module, source.obsid, diagnostics=diagnostics, status="partial" if diagnostics else "ready",
        detector=source.detector, source_id=source.source_id, rsp=related.get("rsp"),
    )


class _RuleScanner(LayoutScanner):
    def __init__(self, config: InstrumentConfig, rules: ScanRules):
        self.config = config
        self.rules = rules
        self.key = rules.mode
        self.instrument = config.name

    @classmethod
    def matches(cls, root: Path) -> bool:
        return False  # This implementation has no layout detection without its rules.

    def scan(self, root: Path) -> Manifest:
        manifest = Manifest(root, self.config.mission, self.instrument, self.key)
        for path in sorted(set(chain(root.iterdir(), _nested_rule_files(root, self.rules)))):
            if not path.is_file():
                continue
            matches = [
                (role, match) for role, pattern in self.rules.products
                if (match := re.fullmatch(
                    pattern, path.relative_to(root).as_posix() if "/" in pattern else path.name, re.IGNORECASE,
                )) is not None
            ]
            if not matches:
                continue
            if len(matches) > 1:
                manifest.diagnostics.append(f"{path}: multiple product rules match")
                continue
            role, match = matches[0]
            header = read_scan_header(path)
            conflicts = [
                key for key, pattern in self.rules.identity if key.upper() in header
                and not re.fullmatch(pattern, header[key.upper()], re.IGNORECASE)
            ]
            if conflicts:
                detail = ", ".join(f"{key}={header[key.upper()]!r}" for key in conflicts)
                manifest.diagnostics.append(f"{path}: conflicting {self.key} product identity ({detail})")
                continue
            try:
                identity = _product_identity(path, match.groupdict(), self.rules, header)
            except ValueError as exc:
                manifest.diagnostics.append(str(exc))
                continue
            requires_scope = role in {"source_pha", "cleaned_event", "event", "tte", "cspec"}
            detector, module = identity.get("detector"), identity.get("module")
            if self.config.detector and (detector or requires_scope):
                if (detector or "").casefold() != self.config.detector.casefold():
                    continue
            if self.config.modules and (module or requires_scope):
                if (module or "").upper() not in {m.upper() for m in self.config.modules}:
                    continue
            manifest.files.append(DataFile(
                path, role, "scan_rules", self.config.mission, self.instrument,
                obsid=identity.get("obsid"), module=identity.get("module"),
                detector=identity.get("detector"), source_id=identity.get("source_id"), header=header,
            ))
        manifest.bundles = [
            _generic_bundle(item, manifest.files, self.rules, self.config)
            for item in manifest.by_role("source_pha")
        ]
        obsids = {file.obsid for file in manifest.files if file.obsid is not None}
        detectors = {file.detector for file in manifest.files if file.detector is not None}
        manifest.obsid = next(iter(obsids)) if len(obsids) == 1 else None
        manifest.detector = next(iter(detectors)) if len(detectors) == 1 else None
        if manifest.diagnostics or any(not bundle.ready for bundle in manifest.bundles):
            manifest.status = "partial"
        return manifest


def _make_scanner(mode: str, config: InstrumentConfig | None) -> LayoutScanner:
    if config is not None:
        if config.scanner:
            return _scanner_implementation(config.scanner.strip().casefold()).for_config(config)
        if config.scan_rules is not None and config.scan_rules.products:
            return _RuleScanner(config, config.scan_rules)
    return _scanner_implementation(mode)()


class NoScanProductsError(ValueError):
    """No supported products were found in the requested directory tree."""


class _NoLayout(ValueError):
    pass


class _ModeMismatch(_NoLayout):
    pass


def _choose_scanner(
    root: Path,
    requested: tuple[str, InstrumentConfig | None] | None,
    active: dict[str, LayoutScanner],
) -> tuple[str, LayoutScanner, str, InstrumentConfig | None]:
    headers = _science_headers(root.iterdir())

    if requested is not None:
        mode, config = requested
        rules = config.scan_rules if config is not None else None
        if rules is not None:
            headers.extend(_science_headers(_nested_rule_files(root, rules)))
            for path, header in headers:
                if (
                    _is_probe(header, rules)
                    and all(key.upper() in header.values for key, _ in rules.identity)
                    and not _matches_identity(header, rules)
                ):
                    actual = ", ".join(f"{key}={header.values[key.upper()]!r}" for key, _ in rules.identity)
                    raise _ModeMismatch(f"{path} conflicts with scan mode {mode!r}: {actual}")
            if any(_matches_identity(header, rules) for _, header in headers):
                if mode not in active:
                    active[mode] = _make_scanner(mode, config)
                return mode, active[mode], "fits_header", config
        if mode not in active:
            active[mode] = _make_scanner(mode, config)
        scanner = active[mode]
        if scanner.matches(root) or isinstance(scanner, _RuleScanner):
            return mode, scanner, "explicit_mode", config
        raise _NoLayout(f"{root} does not match scan mode {mode!r}")

    matches = {
        mode: factory for mode, factory in _SCAN_MODE_CONFIGS.items()
        if (rules := factory.default_scan_rules) is not None
        and any(_matches_identity(header, rules) for _, header in
                chain(headers, _science_headers(_nested_rule_files(root, rules))))
    }
    if len(matches) > 1:
        raise ValueError(f"{root} contains conflicting FITS scan modes: {', '.join(sorted(matches))}. Scan separate product directories.")
    if matches:
        mode, factory = next(iter(matches.items()))
        return _choose_scanner(root, (mode, cast(Callable[[], InstrumentConfig], factory)()), active)

    # Historical layouts with incomplete FITS identity can still be recognized
    # by their registered scanner. Full but conflicting headers are checked above.
    candidates = [cls for cls in _SCANNERS.values() if cls.matches(root)]
    if len(candidates) != 1:
        keys = ", ".join(cls.key for cls in candidates) or "none"
        if candidates:
            raise ValueError(f"Ambiguous layouts in {root}: {keys}. Specify mode=.")
        raise _NoLayout(f"Could not identify an instrument layout in {root}")
    mode, config = _named_scan(candidates[0].key)
    _, scanner, _, _ = _choose_scanner(root, (mode, config), active)
    return mode, scanner, "layout", config


def scan(
    path: str | Path,
    instrument: str | None = None,
    *,
    mode: str | None = None,
    config: InstrumentConfig | None = None,
) -> Catalog:
    """Find products using an explicit scan mode or FITS product identity.

    The historical instrument argument accepts mode aliases. An explicit
    configuration is passed to the selected implementation. Search at most
    two levels of child directories when the root has no recognized layout.
    Raises NoScanProductsError if the search finds no supported products.
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    named = [_named_scan(value) for value in (mode, instrument) if value is not None]
    requested = (_scan_mode(config), config) if config is not None else next(iter(named), None)
    if requested is not None and any(key != requested[0] for key, _ in named):
        raise ValueError("Conflicting scan mode, instrument or configuration")

    catalog = Catalog(root=root)
    active: dict[str, LayoutScanner] = {}
    pending = deque([(root, 0)])
    token = _SCAN_HEADERS.set({})
    try:
        while pending:
            directory, depth = pending.popleft()
            try:
                selected, scanner, basis, selected_config = _choose_scanner(directory, requested, active)
                manifest = scanner.scan(directory)
                if not manifest.files and not manifest.bundles and not manifest.diagnostics:
                    raise _NoLayout(f"No {selected} products found in {directory}")
            except _ModeMismatch as exc:
                if depth == 0:
                    raise
                catalog.warnings.append(str(exc))
                continue
            except _NoLayout as exc:
                if depth == 0:
                    catalog.warnings.append(str(exc))
                if depth < 2:
                    pending.extend((child, depth + 1) for child in sorted(directory.iterdir()) if child.is_dir())
                continue
            manifest.scan_mode, manifest.scan_identification = selected, basis
            manifest._scanner = scanner
            # Carry only spectral settings through selection and mixed-instrument fits.
            if selected_config is not None:
                for bundle in manifest.bundles:
                    bundle.spectrum_config = selected_config.spectrum_for_detector(bundle.detector)
            catalog.manifests.append(manifest)
    finally:
        _SCAN_HEADERS.reset(token)
    if not catalog.manifests:
        reason = "; ".join(catalog.warnings)
        raise NoScanProductsError(f"No supported data directories found under {root}. {reason}")
    return catalog
