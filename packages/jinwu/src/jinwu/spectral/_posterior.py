"""Read aligned XSPEC and BXA parameter draws without starting either backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re

from astropy.io import fits
from astropy.table import Table
import numpy as np

_CHAIN_INDEX_RE = re.compile(r"__(\d+)$")


def _chain_parameter_columns(column_names) -> list[str]:
    return [str(name) for name in column_names if str(name) != "FIT_STATISTIC"]


def _column_stem(column_name: str) -> str:
    return _CHAIN_INDEX_RE.sub("", column_name)


def _column_parameter_index(column_name: str) -> int | None:
    match = _CHAIN_INDEX_RE.search(column_name)
    return int(match.group(1)) if match else None


def _matrix(names, samples):
    names = list(names)
    # Preserve missingness until we know which parameters the caller selected.
    data = np.asanyarray(samples, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(names):
        raise ValueError("Expected a sample matrix with one column per parameter name")
    if len(names) != len(set(names)):
        raise ValueError("Repeated BXA parameter names. Use the indexed columns in chain.fits")
    return dict(zip(names, data.T, strict=True))


def _read(source):
    if isinstance(source, Table):
        return dict(source.columns), False
    if isinstance(source, Mapping):
        if "paramnames" in source:
            if "weighted_samples" in source:
                weighted = source["weighted_samples"]
                data = _matrix(source["paramnames"], weighted["points"])
                data["weight"] = weighted["weights"]
                return data, True
            data = _matrix(source["paramnames"], source.get("samples", source.get("posterior")))
            for name in ("weight", "weights"):
                if name in source:
                    data[name] = source[name]
            return data, True
        return source, False
    if getattr(source, "posterior", None) is not None:
        return _matrix(source.paramnames, source.posterior), True
    path = Path(getattr(source, "chain_path", source)).expanduser()
    if path.suffix == ".txt":
        if path.name in {"weighted_post_untransformed.txt", "run.txt"}:
            raise ValueError("Use weighted_post.txt or equal_weighted_post.txt for posterior draws")
        with path.open() as f:
            names = f.readline().lstrip("#").split()
            return _matrix(names, np.loadtxt(f, ndmin=2)), True
    with fits.open(path) as hdus:
        if "CHAIN" not in hdus:
            raise ValueError(f"XSPEC chain file has no CHAIN extension: {path}")
        table = hdus["CHAIN"]
        names = _chain_parameter_columns(table.columns.names)
        return {key: np.asarray(table.data[key]) for key in names}, False


def _parameter_key(name):
    key = _column_stem(name).split(".")[-1].lower()
    return key[4:-1] if key.startswith("log(") and key.endswith(")") else key


def _posterior_columns(source, aliases, columns):
    """Select exact columns or unambiguous stems, preserving the joint row order."""
    raw, sampled = _read(source)
    aliases = {**aliases, "weight": ("weights",)}
    selected = dict(columns or {})
    unknown = selected.keys() - aliases.keys()
    if unknown:
        raise ValueError(f"Unknown posterior fields: {sorted(unknown)}")
    keys = {name: _parameter_key(name) for name in raw}
    for field, names in aliases.items():
        if field in selected or (columns is not None and field != "weight"):
            continue
        matches = [name for name, key in keys.items() if key in (field, *names)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous {field}: {matches}. Select the desired group with columns")
        if matches:
            selected[field] = matches[0]
    data = {}
    for field, name in selected.items():
        if name not in raw:
            raise ValueError(f"Missing posterior column {name!r}. Available: {list(raw)}")
        x = raw[name]
        if np.ma.is_masked(x):
            raise ValueError(f"Missing values in posterior column {name!r}")
        # BXA's loguniform prior samples log10(x). store_chain writes the
        # transformed x to FITS but retains the log(x)__index column name.
        if sampled and name.startswith("log(") and name.endswith(")"):
            x = 10.0**np.asarray(x)
        data[field] = x
    return data, selected
