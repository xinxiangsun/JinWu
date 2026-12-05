"""Instrument-independent scan contracts, catalog and directory traversal."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Iterable

_SCANNERS: dict[str, type["LayoutScanner"]] = {}
_KEY_FILE_ROLES = {
    "arf",
    "rmf",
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
            data_file.source_id,
            data_file.module,
            data_file.detector,
            _relative_path(data_file.path, root),
        )


def _key_file_rows(
    manifest: "Manifest",
    *,
    source_id: str | None = None,
    include_shared: bool = True,
) -> Iterable[tuple[Any, ...]]:
    key_files = [data_file for data_file in manifest.files if data_file.role in _KEY_FILE_ROLES]
    if source_id is not None:
        key_files = [
            data_file
            for data_file in key_files
            if data_file.source_id == source_id or (include_shared and data_file.source_id is None)
        ]
    yield from _file_rows(key_files, manifest.root)

    if not any(data_file.role == "source_region" for data_file in key_files):
        yield (
            "source_region",
            None,
            source_id,
            manifest.module,
            manifest.detector,
            "None",
        )


def _key_source_ids(manifest: "Manifest") -> list[str]:
    return sorted(
        {
            data_file.source_id
            for data_file in manifest.files
            if data_file.role in _KEY_FILE_ROLES and data_file.source_id is not None
        }
    )


def _key_files_html(manifest: "Manifest", *, title: str = "Key files") -> str:
    headers = ("role", "provenance", "source_id", "module", "detector", "path")
    source_ids = _key_source_ids(manifest)
    if len(source_ids) <= 1:
        return (
            f"<h4 style='margin-bottom:0.2rem'>{_html(title)}</h4>"
            + _table(headers, _key_file_rows(manifest))
        )

    source_tables = "".join(
        "<details open><summary>Source "
        + _html(source_id)
        + "</summary>"
        + _table(headers, _key_file_rows(manifest, source_id=source_id))
        + "</details>"
        for source_id in source_ids
    )
    return f"<h4 style='margin-bottom:0.2rem'>{_html(title)}</h4>{source_tables}"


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

    def __repr__(self) -> str:
        scope = self.module or self.detector
        fields = [f"role={self.role!r}"]
        if scope:
            fields.append(f"scope={scope!r}")
        if self.source_id:
            fields.append(f"source_id={self.source_id!r}")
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
                    ("source_id", self.source_id),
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

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def __repr__(self) -> str:
        scope = self.module or self.detector
        source_text = f", source_id={self.source_id!r}" if self.source_id else ""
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

    def by_role(self, role: str) -> list[DataFile]:
        return [data_file for data_file in self.files if data_file.role == role]

    def by_source(self, source_id: str) -> list[DataFile]:
        return [data_file for data_file in self.files if data_file.source_id == source_id]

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
                    ("module", "obsid", "status", "source_pha", "background_pha", "arf", "rmf"),
                    (
                        (
                            bundle.module,
                            bundle.obsid,
                            bundle.status,
                            bundle.source_pha.path.name if bundle.source_pha else None,
                            bundle.background_pha.path.name if bundle.background_pha else None,
                            bundle.arf.path.name if bundle.arf else None,
                            bundle.rmf.path.name if bundle.rmf else None,
                        )
                        for bundle in self.bundles
                    ),
                )
            )
        files_table = (
            "<details><summary>Files "
            f"({len(self.files)})</summary>"
            + _table(
                ("role", "provenance", "source_id", "module", "detector", "path"),
                _file_rows(self.files, self.root),
            )
            + "</details>"
        )
        summary = (
            "<details><summary>Manifest summary</summary>"
            + _definition_list(
                (
                    ("root", self.root),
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
        by_instrument: dict[str, list[SpectrumBundle]] = {}
        for manifest in self.manifests:
            by_instrument.setdefault(manifest.instrument.casefold(), []).extend(manifest.bundles)
        joints = []
        for scanner in _SCANNERS.values():
            bundles = by_instrument.get(scanner.instrument.casefold())
            if bundles:
                joints.extend(scanner.joint_bundles(bundles))
        return joints

    def select_source(self, source_id: str) -> "Catalog":
        """Return one source view of a catalog with shared files preserved."""
        selected_manifests: list[Manifest] = []
        for manifest in self.manifests:
            bundles = [bundle for bundle in manifest.bundles if bundle.source_id == source_id]
            if not bundles:
                continue
            files = [
                data_file
                for data_file in manifest.files
                if data_file.source_id in {None, source_id}
            ]
            selected_manifests.append(
                Manifest(
                    root=manifest.root,
                    mission=manifest.mission,
                    instrument=manifest.instrument,
                    layout=manifest.layout,
                    obsid=manifest.obsid,
                    module=manifest.module,
                    detector=manifest.detector,
                    files=files,
                    bundles=bundles,
                    warnings=list(manifest.warnings),
                    diagnostics=list(manifest.diagnostics),
                    status=manifest.status,
                )
            )
        if not selected_manifests:
            raise ValueError(f"Catalog has no spectrum source {source_id!r}")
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
    def joint_bundles(cls, bundles: Iterable[SpectrumBundle]) -> list[JointSpectrumBundle]:
        """Select joint members across manifests of this instrument, in fit order."""
        return []


def register_scanner(cls: type[LayoutScanner]) -> type[LayoutScanner]:
    """Register a layout class for automatic and explicitly named scans."""
    if cls.key in _SCANNERS and _SCANNERS[cls.key] is not cls:
        raise ValueError(f"Scanner already registered: {cls.key}")
    _SCANNERS[cls.key] = cls
    return cls


def _scanner_for(instrument_name: str) -> LayoutScanner:
    key = instrument_name.strip().casefold()
    for scanner in _SCANNERS.values():
        if key == scanner.key or key in scanner.aliases:
            return scanner()
    choices = ", ".join(sorted(_SCANNERS))
    raise ValueError(f"Unsupported instrument scanner: {instrument_name}. Available: {choices}")


def _scan_one(path: str | Path, instrument: str | None = None) -> Manifest:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    if instrument:
        scanner = _scanner_for(instrument)
        if not scanner.matches(root):
            raise ValueError(f"{root} does not match the {instrument} scanner")
        return scanner.scan(root)

    matches = [scanner_cls() for scanner_cls in _SCANNERS.values() if scanner_cls.matches(root)]
    if len(matches) != 1:
        keys = ", ".join(scanner.key for scanner in matches) or "none"
        raise ValueError(f"Could not choose one scanner for {root}. Matches: {keys}")
    return matches[0].scan(root)


def scan(path: str | Path, instrument: str | None = None) -> Catalog:
    """Scan a supported data directory or directory collection into a catalog.

    English
    -------
    ``scan`` is the public entry point. It first tries ``path`` itself as one
    supported data directory. If that does not match, it searches child
    directories up to two levels below ``path`` and collects each successful
    manifest in a :class:`Catalog`. A single data directory therefore returns
    a catalog with one manifest.

    Once a directory is recognized, ``scan`` does not inspect its children;
    instrument scanners own the deeper traversal inside that layout. The
    bounded outer search supports collections such as
    ``target/obsid_detector/products`` without recursively walking arbitrary
    directory trees. Pass ``instrument`` to restrict matching to one scanner
    family.

    中文
    ----
    ``scan`` 是统一扫描入口。它会先尝试把 ``path`` 本身当作一个受支持的
    数据目录处理；若根目录不能直接匹配，则搜索 ``path`` 以下最多两层子目录，
    并将每个成功的 manifest 汇总为 :class:`Catalog`。输入单个数据目录时，
    返回的 catalog 只含一个 manifest。

    某个目录一旦被识别，``scan`` 不再检查其子目录，目录内部的深层遍历由对应
    仪器扫描器负责。这个有界搜索可兼容 ``目标/观测号_探测器/产品`` 目录布局，
    但不会无界遍历任意目录树。传入 ``instrument`` 可将扫描限制到指定仪器扫描器。
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    try:
        return Catalog(root=root, manifests=[_scan_one(root, instrument=instrument)])
    except ValueError as exc:
        catalog = Catalog(root=root, warnings=[str(exc)])

    pending = [
        (child, 1)
        for child in sorted(child for child in root.iterdir() if child.is_dir())
    ]
    while pending:
        child, depth = pending.pop(0)
        try:
            catalog.manifests.append(_scan_one(child, instrument=instrument))
        except ValueError:
            if depth < 2:
                pending.extend(
                    (grandchild, depth + 1)
                    for grandchild in sorted(
                        grandchild for grandchild in child.iterdir() if grandchild.is_dir()
                    )
                )
    if not catalog.manifests:
        raise ValueError(f"No supported EP data directories found under {root}")
    return catalog
