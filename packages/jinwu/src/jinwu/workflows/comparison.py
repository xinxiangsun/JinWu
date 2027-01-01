"""Read-only comparisons of JinWu stage manifests or explicit analysis records."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
import math
from pathlib import Path

from astropy.table import Table
import numpy as np

from jinwu.utils.provenance import jsonable

_MISSING = object()


def _load_run(value):
    if isinstance(value, Mapping):
        return jsonable(value), None
    path = Path(value).expanduser().resolve()
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), None
    folder = path if path.name == ".pipeline" else path / ".pipeline"
    stages = {}
    for file in sorted(folder.glob("*.json")):
        payload = json.loads(file.read_text(encoding="utf-8"))
        if payload.get("stage") != file.stem or "result" not in payload:
            raise ValueError(f"Invalid stage manifest: {file}")
        stages[file.stem] = payload
    if not stages:
        raise ValueError(f"No stage manifests in {folder}")
    return stages, str(folder.parent) + "/"


def _leaves(value, root, path=()):
    if isinstance(value, (dict, list)) and value:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from _leaves(item, root, path+(key,))
    else:
        if root and isinstance(value, str) and value.startswith(root):
            value = "./" + value[len(root):]
        yield path, value


def _category(path):
    keys = [k.lower() for k in path if isinstance(k, str)]
    if any(k in {"config", "configuration", "config_sections", "stage_config_fingerprint"}
           for k in keys):
        return "configuration"
    if any(k in {"status", "analysis_status", "warnings", "message", "error_status"} for k in keys):
        return "status"
    if any(k.endswith("_fingerprint") or k in {"runtime", "schema_version"} for k in keys):
        return "provenance"
    if any(k in {"rsp", "rmf", "arf", "responses", "response"} or k.startswith("response_")
           or k.endswith((".rmf", ".arf", ".rsp", ".rsp2")) for k in keys):
        return "response"
    if "output_fingerprints" in keys or "outputs" in keys:
        return "product"
    if "provenance" in keys:
        return "provenance"
    return "science"


def compare_runs(before, after, *, rtol=0., atol=0., include_unchanged=False):
    """Compare two workspaces, .pipeline folders, JSON summaries or mappings.

    Fields are JSON Pointers. Sequences are compared by position. Values
    are JSON literals to distinguish strings, booleans, null and missing
    fields. Numerical delta is after minus before in the recorded units.
    Check row identity, band, model, units and status before interpreting
    a difference. Numeric tolerances use math.isclose. Status and digest
    comparisons are exact. Signed fractional change uses the original value.

    Inputs must be JSON-compatible. Directory mode reads recorded
    fingerprints and result data only. It
    normalizes local output-root prefixes and never opens paths named by
    a manifest. A configuration hash can flag a change but cannot recover
    its values. Pass the saved configuration mappings for field-level diffs.
    The returned Table includes category counts even for unchanged fields.
    """
    if not all(math.isfinite(x) and x >= 0 for x in (rtol, atol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    left, lroot = _load_run(before)
    right, rroot = _load_run(after)
    if (lroot is None) != (rroot is None):
        raise ValueError("Compare two workspaces or two explicit records")
    lhs, rhs = dict(_leaves(left, lroot)), dict(_leaves(right, rroot))
    counts, rows = Counter(), []

    def literal(v):
        return "" if v is _MISSING else json.dumps(v, ensure_ascii=False, allow_nan=False)

    for path in sorted(lhs.keys() | rhs.keys(), key=lambda p: tuple(map(str, p))):
        a, b = lhs.get(path, _MISSING), rhs.get(path, _MISSING)
        category = _category(path)
        delta = fraction = np.nan
        if a is _MISSING:
            change = "added"
        elif b is _MISSING:
            change = "removed"
        elif type(a) in (int, float) and type(b) in (int, float):
            delta = b-a
            if a != 0:
                fraction = delta/a
            same = a == b or (category != "status" and (rtol or atol)
                              and math.isclose(a, b, rel_tol=rtol, abs_tol=atol))
            change = "same" if same else "changed"
        else:
            change = "same" if type(a) is type(b) and a == b else "changed"
        counts[f"{category}.{change}"] += 1
        if change == "same" and not include_unchanged:
            continue
        pointer = "".join("/"+str(k).replace("~", "~0").replace("/", "~1") for k in path)
        rows.append((category, pointer, change, literal(a), literal(b), delta, fraction))
    return Table(rows=rows, names=["category", "field", "change", "before", "after", "delta",
                                   "fractional_change"], dtype=[str]*5 + [float]*2,
                 meta={"rtol": rtol, "atol": atol, "counts": dict(counts)})
