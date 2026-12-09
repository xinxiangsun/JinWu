"""Local Fermi/GBM archive inventory shared by the scanner and pipeline."""

from __future__ import annotations

import math
from os.path import abspath
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Sequence

from astropy.io import fits

from jinwu.instruments.base import DataFile, LayoutScanner, Manifest, SpectrumBundle, read_scan_header
from jinwu.instruments.config import GBMContinuous, InstrumentConfig, ScanRules

from .detectors import BGO_DETECTORS, NAI_DETECTORS, _normalise_detector

_PRODUCT_SUFFIXES = {
    "tte": ("fit", "fit.gz"),
    "cspec": ("fit", "fit.gz", "pha", "pha.gz"),
    "poshist": ("fit", "fit.gz"),
}


def validate_archive_rules(rules: ScanRules | None) -> None:
    """Check that a GBM locator override still supplies supported product roles."""
    if rules is not None:
        unknown = ({role for role, _ in rules.products} | set(rules.required_roles)) - _PRODUCT_SUFFIXES.keys()
        if unknown:
            raise ValueError(f"GBM scan rules support only tte, cspec and poshist roles; got {', '.join(sorted(unknown))}")


def _detector_matches(value: str, detector: str) -> bool:
    try:
        return _normalise_detector(value)[0] == detector
    except ValueError:
        return False


def _archive_candidates(root: Path, kind: str, detector: str | None, rules: ScanRules | None) -> Iterator[Path]:
    if rules is None or not rules.products or (
        kind == "poshist" and all(role != kind for role, _ in rules.products)
    ):
        name = f"glg_{kind}_{detector}_*" if detector is not None else "glg_poshist_all_??????_v*"
        for suffix in _PRODUCT_SUFFIXES[kind]:
            yield from sorted(root.rglob(f"{name}.{suffix}"))
        return
    detector_key = dict(rules.identity_fields).get("detector", "DETNAM").upper()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        matches = [
            (role, match) for role, pattern in rules.products
            if (match := re.fullmatch(
                pattern, path.relative_to(root).as_posix() if "/" in pattern else path.name, re.IGNORECASE,
            )) is not None
        ]
        if not any(role == kind for role, _ in matches):
            continue
        if len(matches) != 1:
            raise ValueError(f"{path}: multiple GBM product patterns match")
        declared = matches[0][1].groupdict().get("detector")
        if declared is None:
            declared = read_scan_header(path.resolve()).get(detector_key)
        if detector is None or (declared and _detector_matches(declared, detector)):
            yield path


def find_product_files(
    kind: str, detector: str | None, roots: Sequence[Path], *, rules: ScanRules | None = None,
) -> list[Path]:
    """Find local GBM archive files in root and suffix order, deduplicating links."""
    found: list[Path] = []
    seen: set[Path] = set()
    custom = rules is not None and rules != GBMContinuous.default_scan_rules
    for root in roots:
        for path in _archive_candidates(root, kind, detector, rules):
            resolved = path.resolve()
            if resolved in seen or not path.is_file() or path.stat().st_size < 2880:
                continue
            if custom and rules is not None:
                header = read_scan_header(resolved)
                if not all(re.fullmatch(pattern, header.get(key.upper(), ""), re.IGNORECASE)
                           for key, pattern in rules.identity):
                    continue
                declared = header.get(dict(rules.identity_fields).get("detector", "DETNAM").upper())
                if detector is not None and declared and not _detector_matches(declared, detector):
                    continue
            seen.add(resolved)
            found.append(resolved)
    return found


class GBMScanner(LayoutScanner):
    """Inventory archival GBM observations or pair their finished spectra."""

    key = "gbm"
    instrument = "GBM"
    aliases = ("fermi_gbm",)

    def __init__(self, detector: str | None = None, *, rules: ScanRules | None = None):
        self.finished = rules is not None and rules.mode == "gbm-spectra"
        if self.finished:
            assert rules is not None
            unknown = ({role for role, _ in rules.products} | set(rules.required_roles)) - _SPECTRUM_ROLES
            if unknown:
                raise ValueError(f"Unsupported GBM spectrum roles: {', '.join(sorted(unknown))}")
        else:
            validate_archive_rules(rules)
        self.rules = rules
        self.detectors = (_normalise_detector(detector)[0],) if detector else NAI_DETECTORS + BGO_DETECTORS

    @classmethod
    def for_config(cls, config: InstrumentConfig | None) -> GBMScanner:
        return cls(config.detector, rules=config.scan_rules) if config is not None else cls()

    @classmethod
    def matches(cls, root: Path) -> bool:
        return any(
            path.is_file() and path.stat().st_size >= 2880
            for kind, suffixes in _PRODUCT_SUFFIXES.items()
            for suffix in suffixes
            for path in root.rglob(f"glg_{kind}_*.{suffix}")
        ) or any(path.is_file() and _prepared_name(path) is not None for path in root.rglob("*"))

    def scan(self, root: Path) -> Manifest:
        if self.finished:
            return self._scan_spectra(root)
        manifest = self._scan_archive(root)
        if not manifest.files and not (self.rules and self.rules.products):
            finished = self._scan_spectra(root)
            if finished.files or finished.diagnostics:
                return finished
        if not manifest.files:
            detail = f"No GBM archive files for {', '.join(self.detectors)} under {root}"
            if manifest.warnings:
                detail += "\n" + "\n".join(manifest.warnings)
            raise ValueError(detail)
        return manifest

    def _scan_archive(self, root: Path) -> Manifest:
        manifest = Manifest(root, "Fermi", self.instrument, "gbm_archive")
        rules = self.rules or GBMContinuous.default_scan_rules
        assert rules is not None
        required = set(rules.required_roles) if rules.required_roles else {"tte", "cspec"}
        detector_key = dict(rules.identity_fields).get("detector", "DETNAM").upper()
        roles = [("poshist", None), *((kind, det) for det in self.detectors for kind in ("tte", "cspec"))]
        for kind, detector in roles:
            for path in find_product_files(kind, detector, (root,), rules=self.rules):
                header = read_scan_header(path)
                if not header:
                    manifest.warnings.append(f"{path}: FITS header could not be read")
                    continue
                if detail := _identity_conflicts(header, rules):
                    manifest.warnings.append(f"{path}: conflicting GBM identity ({detail})")
                    continue
                declared = header.get(detector_key)
                if detector is not None and declared and not _detector_matches(declared, detector):
                    manifest.warnings.append(
                        f"{path}: {detector_key}={declared!r} differs from name detector {detector}"
                    )
                    continue
                if kind == "poshist" and declared and declared.upper() != "ALL":
                    manifest.warnings.append(f"{path}: position history is not shared by all GBM detectors")
                    continue
                manifest.files.append(DataFile(
                    path, kind, "archive", manifest.mission, manifest.instrument,
                    obsid=header.get("OBS_ID"), detector=detector, header=header,
                ))
        if "poshist" in required and not manifest.by_role("poshist"):
            manifest.diagnostics.append("GBM archive missing poshist")
        for detector in self.detectors:
            available = {item.role for item in manifest.files if item.detector == detector}
            if available and (missing := required - {"poshist"} - available):
                manifest.diagnostics.append(f"{detector}: missing {', '.join(sorted(missing))}")
        if len(self.detectors) == 1:
            manifest.detector = self.detectors[0]
        if manifest.diagnostics or manifest.warnings:
            manifest.status = "partial"
        return manifest

    def _scan_spectra(self, root: Path) -> Manifest:
        manifest = Manifest(root, "Fermi", self.instrument, "gbm_spectra")
        rules = self.rules or GBMContinuous.default_scan_rules
        assert rules is not None
        patterns = rules.products if self.finished else ()
        products: dict[Path, DataFile] = {}

        def record(path: Path, role: str, fields: dict[str, str | None]) -> None:
            resolved = path.resolve()
            if resolved in products:
                return
            try:
                product = _read_prepared_product(path, role, fields, rules)
            except (OSError, ValueError, EOFError, KeyError) as error:
                manifest.diagnostics.append(f"{path}: {error}")
                return
            if product.detector in self.detectors:
                products[resolved] = product

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if not patterns:
                if names := _prepared_name(path):
                    record(path, *names)
                continue
            matches = [
                (role, match.groupdict()) for role, pattern in patterns
                if (match := re.fullmatch(
                    pattern, path.relative_to(root).as_posix() if "/" in pattern else path.name, re.IGNORECASE,
                )) is not None
            ]
            if len(matches) == 1:
                record(path, *matches[0])
            elif len(matches) > 1:
                manifest.diagnostics.append(f"{path}: multiple GBM spectrum patterns match")

        sources = [item for item in products.values() if item.role == "source_pha"]
        for source in sources:
            for role, key in (("background_pha", "BACKFILE"), ("rsp", "RESPFILE")):
                if reference := _file_reference(source.header, key):
                    path = Path(abspath(source.path.parent / reference))
                    if path.is_relative_to(root) and path.is_file():
                        # A named reference still has to agree with real detector
                        # identity. With no declared detector it inherits the scope
                        # of the explicit link, not the rest of the directory.
                        fields = {"detector": source.detector}
                        if names := _prepared_name(path):
                            fields = names[1]
                        record(path, role, fields)
        for source in sources:
            background, bkg_issue = _related_product(source, products.values(), {"background_pha"}, "BACKFILE")
            response, rsp_issue = _related_product(source, products.values(), {"rsp", "rsp2"}, "RESPFILE")
            if not source.meta["gbm_identity_verified"] and not any(
                item is not None and item.meta["gbm_identity_verified"] for item in (background, response)
            ):
                manifest.diagnostics.append(f"{source.path}: missing GBM FITS identity and compatible GBM companion")
                products.pop(source.path.resolve())
                continue
            diagnostics = [issue for issue in (bkg_issue, rsp_issue) if issue is not None]
            manifest.bundles.append(SpectrumBundle(
                source, background, None, None, None, source.obsid,
                diagnostics=diagnostics, status="partial" if diagnostics else "ready",
                detector=source.detector, source_id=source.source_id,
                rsp=response if response is not None and response.role == "rsp" else None,
                rsp2=response if response is not None and response.role == "rsp2" else None,
            ))
        manifest.files = list(products.values())
        if manifest.files and not sources:
            manifest.diagnostics.append("No Type I source PHA found in the GBM spectrum directory")
        if manifest.diagnostics or any(not bundle.ready for bundle in manifest.bundles):
            manifest.status = "partial"
        return manifest


_SPECTRUM_ROLES = {"source_pha", "background_pha", "rsp", "rsp2"}
_DETECTOR = r"(?P<detector>n[0-9ab]|b[01])"
_PREPARED_PATTERNS = [
    ("source_pha", r"gbm_" + _DETECTOR + r"_source\.pha(?:\.gz)?"),
    ("background_pha", r"gbm_" + _DETECTOR + r"_background\.(?:bak|pha)(?:\.gz)?"),
    ("rsp", r"gbm_" + _DETECTOR + r"_response\.rsp2?(?:\.gz)?"),
    # FSSC prepared burst spectra share a burst/detector prefix. The
    # glg_cspec_* PHA-II archive products deliberately do not match.
    ("source_pha", r"(?P<obsid>\d{6,}(?:_\d+)?)_" + _DETECTOR + r"\.pha(?:\.gz)?"),
    ("background_pha", r"(?P<obsid>\d{6,}(?:_\d+)?)_" + _DETECTOR + r"_bkg\.(?:pha|bak)(?:\.gz)?"),
    ("rsp", r"(?P<obsid>\d{6,}(?:_\d+)?)_" + _DETECTOR + r"\.rsp2?(?:\.gz)?"),
    ("rsp", r"glg_(?:cspec|ctime|tte)_" + _DETECTOR + r"_(?P<obsid>bn\d{9})_v\d+\.rsp2?(?:\.gz)?"),
]


def _prepared_name(path: Path) -> tuple[str, dict[str, str | None]] | None:
    for role, pattern in _PREPARED_PATTERNS:
        if match := re.fullmatch(pattern, path.name, re.IGNORECASE):
            return role, match.groupdict()
    return None


def _identity_conflicts(header: dict[str, str], rules: ScanRules) -> str:
    return ", ".join(
        f"{key.upper()}={value!r}" for key, pattern in rules.identity
        if (value := header.get(key.upper())) and not re.fullmatch(pattern, value, re.IGNORECASE)
    )


def _file_reference(header: dict[str, str], key: str) -> str | None:
    value = header.get(key)
    return value if value and value.upper() not in {"NONE", "NULL"} else None


def _time_bounds(header: dict[str, str] | fits.Header) -> tuple[float, float] | None:
    try:
        start, stop = float(header["TSTART"]), float(header["TSTOP"])
    except (KeyError, ValueError):
        return None
    return (start, stop) if math.isfinite(start) and math.isfinite(stop) and start < stop else None


def _read_prepared_product(
    path: Path, role: str, fields: dict[str, str | None], rules: ScanRules,
) -> DataFile:
    header = read_scan_header(path)
    if not header:
        raise ValueError("FITS header could not be read")
    if detail := _identity_conflicts(header, rules):
        raise ValueError(f"conflicting GBM identity ({detail})")
    detector_key = dict(rules.identity_fields).get("detector", "DETNAM").upper()
    declared = header.get(detector_key)
    named = fields.get("detector")
    if named and declared and not _detector_matches(declared, _normalise_detector(named)[0]):
        raise ValueError(f"{detector_key}={declared!r} conflicts with filename detector={named!r}")
    detector = _normalise_detector(named or declared or "")[0]
    obsid_key = dict(rules.identity_fields).get("obsid", "OBS_ID").upper()
    named_obsid, declared_obsid = fields.get("obsid"), header.get(obsid_key)
    if named_obsid and declared_obsid and _event_key(named_obsid) != _event_key(declared_obsid):
        raise ValueError(f"{obsid_key}={declared_obsid!r} conflicts with filename obsid={named_obsid!r}")

    response_bounds = None
    with fits.open(path, memmap=False) as hdus:
        tables = [hdu for hdu in hdus if isinstance(hdu, fits.BinTableHDU)]
        bounds = any(
            {"CHANNEL", "E_MIN", "E_MAX"} <= set(table.columns.names)
            for table in tables
        )
        if role in {"rsp", "rsp2"}:
            matrices = [table for table in tables if "MATRIX" in table.columns.names]
            if not matrices or not bounds:
                raise ValueError("GBM response requires EBOUNDS and a MATRIX table")
            is_timed_window = (
                role == "rsp2" or path.name.lower().endswith((".rsp2", ".rsp2.gz"))
            ) and all(key in matrices[0].header for key in ("TSTART", "TSTOP", "TRIGTIME"))
            role = "rsp2" if len(matrices) > 1 or is_timed_window else "rsp"
            if role == "rsp2":
                ranges = [_time_bounds(matrix.header) for matrix in matrices]
                present = [item for item in ranges if item is not None]
                if len(present) == len(ranges):
                    response_bounds = (min(item[0] for item in present), max(item[1] for item in present))
        else:
            spectrum = next((
                table for table in tables if table.name.upper() in {"SPECTRUM", "PHA", "BAK", "BACKGROUND"}
            ), None)
            if spectrum is None:
                raise ValueError("missing GBM SPECTRUM table")
            classification = str(spectrum.header.get("HDUCLAS4", "")).upper().replace(":", "").replace(" ", "")
            columns = spectrum.columns
            height = spectrum.header.get("NAXIS2", 0)
            if classification in {"TYPEII", "PHAII"} or not height or "SPEC_NUM" in columns.names or (
                "CHANNEL" not in columns.names
                or not re.fullmatch(r"1?[BIJK]", str(columns["CHANNEL"].format))
                or not any(
                    column in columns.names and re.fullmatch(r"1?[BIJKED]", str(columns[column].format))
                    for column in ("COUNTS", "RATE")
                )
            ):
                raise ValueError("GBM prepared spectra require a scalar-channel Type I PHA")
            kind = str(spectrum.header.get("HDUCLAS2", "")).upper()
            if (role == "source_pha" and kind in {"BKG", "BACKGROUND", "NET"}) or (
                role == "background_pha" and kind in {"NET", "TOTAL"}
            ):
                raise ValueError(f"HDUCLAS2={kind!r} conflicts with the {role} role")
        intervals = []
        if role == "source_pha" and "GTI" in hdus:
            good_times = hdus["GTI"]
            if not isinstance(good_times, fits.BinTableHDU) or not {"START", "STOP"} <= set(good_times.columns.names):
                raise ValueError("source GTI lacks START or STOP")
            intervals = [(float(start), float(stop)) for start, stop in zip(
                good_times.data["START"], good_times.data["STOP"], strict=True,
            )]
            if not all(math.isfinite(start) and math.isfinite(stop) and start < stop for start, stop in intervals):
                raise ValueError("source GTI contains invalid intervals")

    meta: dict[str, Any] = {"gbm_identity_verified": all(key.upper() in header for key, _ in rules.identity)}
    if intervals:
        meta["source_intervals_met"] = intervals
    if response_bounds is not None:
        meta["response_time_bounds"] = response_bounds
    return DataFile(
        path, role, "prepared", "Fermi", "GBM", obsid=named_obsid or declared_obsid,
        detector=detector, source_id=fields.get("source_id"), header=header, meta=meta,
    )


def _event_key(value: str) -> str:
    value = value.casefold()
    return value[2:] if value.startswith("bn") and value[2:].isdigit() else value


def _target_label(product: DataFile) -> str | None:
    label = product.header.get("OBJECT", "").casefold()
    return label if label not in {"", "transnt", "unknown", "none", "null"} else None


def _related_product(
    source: DataFile, files: Iterable[DataFile], roles: set[str], link: str,
) -> tuple[DataFile | None, str | None]:
    target_time = _time_bounds(source.header)
    reference = _file_reference(source.header, link)
    expected = (source.path.parent / reference).resolve() if reference else None
    candidates = []
    for item in files:
        if item.role not in roles or item.detector != source.detector:
            continue
        if source.obsid and item.obsid and _event_key(source.obsid) != _event_key(item.obsid):
            continue
        if any(
            left is not None and right is not None and left.casefold() != right.casefold()
            for left, right in ((source.source_label, item.source_label), (_target_label(source), _target_label(item)))
        ):
            continue
        if expected is not None and item.path.resolve() != expected:
            continue
        time = item.meta.get("response_time_bounds") or _time_bounds(item.header)
        if target_time is not None and time is not None:
            if link == "BACKFILE" and any(abs(a - b) > 0.01 for a, b in zip(target_time, time)):
                continue
            if link == "RESPFILE":
                # FITS response times can be mission MET or relative to the
                # shared trigger. Coverage is checked again by the reducer.
                try:
                    reference_met = float(item.header.get("TRIGTIME", "0"))
                except ValueError:
                    reference_met = 0.0
                if not any(
                    min(target_time[1], time[1] + offset) > max(target_time[0], time[0] + offset)
                    for offset in (0.0, reference_met)
                ):
                    continue
        elif expected is None and item.path.parent != source.path.parent and source.obsid is None:
            continue
        if expected is None and not item.path.is_relative_to(source.path.parent) and not (
            source.obsid and item.obsid and _event_key(source.obsid) == _event_key(item.obsid)
        ):
            continue
        candidates.append(item)

    if expected is None:
        local = [item for item in candidates if item.path.parent == source.path.parent]
        candidates = local or candidates
    if len(candidates) == 1:
        return candidates[0], None
    if candidates:
        detail = ", ".join(str(item.path) for item in candidates)
        return None, f"{source.path.name}: ambiguous {link} matches {detail}"
    names = f" ({reference})" if reference else ""
    return None, f"{source.path.name}: missing compatible {link}{names}"
