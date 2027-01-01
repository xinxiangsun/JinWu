"""Share a single numerical parameter table between paper and data products."""
from __future__ import annotations

from collections.abc import Mapping
from io import StringIO
from numbers import Real
from pathlib import Path
import re

import astropy.units as u
from astropy.io import ascii
from astropy.table import MaskedColumn, Table
import numpy as np

from jinwu.utils.provenance import write_ecsv
from .values import _interval, _scalar, _text, format_parameter

_COLUMNS = {
    "parameter": "Parameter name",
    "value": "Estimate or reported bound in the row unit",
    "unit": "Unit of value and errors (--- if unspecified)",
    "minus": "Lower error distance",
    "plus": "Upper error distance",
    "kind": "Point, upper or lower bound",
    "confidence": "Reported interval probability, no rescaling",
    "status": "Parameter or uncertainty status",
}


def _lightcurve_parameters(fit):
    """Map native light-curve results without presenting failed fits as estimates."""
    from jinwu.timing.fit import FitResult
    from jinwu.timing.temporal_fit import BinnedLightcurveFit

    if isinstance(fit, BinnedLightcurveFit):
        if not fit.summary.get("parameters"):
            raise ValueError(f"No fitted parameters: {fit.summary.get('status', 'unavailable')}")
        return fit.summary
    if not isinstance(fit, FitResult):
        raise ValueError("Supply named measurements or a JinWu fit result")
    if not fit.success:
        raise ValueError(f"Cannot tabulate a failed fit: {fit.message}")
    rows = {}
    for i, (name, value) in enumerate(zip(fit.param_names, fit.params, strict=True)):
        error = None
        if fit.errors_lower is not None and fit.errors_upper is not None:
            error = (fit.errors_lower[i], fit.errors_upper[i])
        elif fit.covariance is not None and fit.errors is not None:
            error = fit.errors[i]
        # An unavailable covariance or a fixed parameter can produce zero
        # placeholders. The fit does not identify which parameters were fixed.
        if error is None or not np.all(np.isfinite(error)) or not np.any(error):
            rows[name] = {"value": value, "status": "unavailable"}
        else:
            rows[name] = {"value": value, "error": error,
                          "status": "unit_weights" if fit.data_err is None else "reported"}
    return {"parameters": rows, "model": fit.model_name, "statistic_name": "chi_square"}


def parameter_table(parameters, *, units=None):
    """Return an Astropy table from a JinWu fit record or named measurements.

    Supply a successful light-curve FitResult, a BinnedLightcurveFit or its
    summary, a saved spectral fit including its parameters and settings,
    or a mapping from names to scalars, Quantities or records.
    Records support value, unit, error (symmetric or minus/plus distances),
    limit ('upper' or 'lower'), confidence and status. The units mapping
    sets output units. For XSPEC use the complete fit so failed profiles
    and links are recognized. No limit is inferred from a fit boundary.
    """
    if not isinstance(parameters, Mapping):
        parameters = _lightcurve_parameters(parameters)
    if not parameters:
        raise ValueError("Supply named measurements or a fit dictionary")
    fit = parameters if "parameters" in parameters else {}
    items = fit["parameters"] if fit else parameters
    if not items or not isinstance(items, Mapping):
        raise ValueError("No parameter records to export")
    units = units or {}
    if unknown := set(units) - set(items):
        raise ValueError(f"Units supplied for unknown parameters: {unknown}")
    rows = []
    for name, entry in items.items():
        r = entry if isinstance(entry, Mapping) else {"value": entry}
        value = r["value"]
        original = getattr(value, "unit", None) or r.get("unit") or units.get(name)
        unit = u.Unit(units.get(name, r.get("unit") or original) or "")
        native = u.Unit(original or "")
        kind = r.get("limit") or "point"
        status = r.get("status") or r.get("error_status") or "reported"
        level = r.get("confidence")
        error = r.get("error", r.get("error_1sigma"))
        if r.get("frozen") or r.get("fixed") or r.get("link"):
            status = "linked" if r.get("link") else "fixed"
            error = level = None
        elif "error_status" in r or "error_lo" in r or "error_hi" in r:
            error = _interval(r, fit)
            if error is None:
                status = status if status not in ("ok", "reported") else "unavailable"
                level = None
            elif level is None:
                level = (fit.get("xspec_settings") or {}).get("profile_confidence")
        elif r.get("derived"):
            status = "derived"
        if kind not in ("point", "upper", "lower") or (kind != "point" and error is not None):
            raise ValueError("Use a measurement with errors or an explicit one-sided bound")
        if level is not None and (not 0 < level < 1 or (kind == "point" and error is None)):
            raise ValueError("Confidence requires a probability and an interval or bound")
        val = _scalar(value, unit, native)
        lo = hi = np.nan
        if error is not None:
            if isinstance(error, Real) or getattr(error, "isscalar", False):
                error = (error, error)
            lo, hi = (_scalar(e, unit, native) for e in error)
            if min(lo, hi) < 0:
                raise ValueError("Error distances must be nonnegative")
        unit_name = (unit.to_string() or "1") if original is not None else "---"
        rows.append((str(name), val, unit_name, lo, hi, kind, np.nan if level is None else level, str(status)))
    table = Table(rows=rows, names=list(_COLUMNS))
    for key in ("minus", "plus", "confidence"):
        table[key] = MaskedColumn(table[key], mask=np.isnan(table[key]))
    for key, description in _COLUMNS.items():
        table[key].description = description
    for key in ("model", "model_key", "status", "analysis_status", "statistic_name"):
        if isinstance(fit.get(key), str):
            table.meta[key] = fit[key]
    return table


def _aastex(table, caption, label, digits):
    if not re.fullmatch(r"[A-Za-z0-9:._+-]+", label):
        raise ValueError("Choose a simple AASTeX label")
    lines = [r"\begin{deluxetable*}{lcll}",
             r"\tablecaption{" + _text(caption, "latex") + r"\label{" + label + "}}",
             r"\tablehead{\colhead{Parameter} & \colhead{Value} & \colhead{Unit} & \colhead{Status}}",
             r"\startdata"]
    for row in table:
        error = None if np.ma.is_masked(row["minus"]) else (row["minus"], row["plus"])
        level = None if np.ma.is_masked(row["confidence"]) else row["confidence"]
        limit = None if row["kind"] == "point" else row["kind"]
        value = format_parameter(None, row["value"], error, limit=limit, confidence=level,
                                 digits=digits, fmt="latex")
        unit = row["unit"]
        if unit not in ("---", "1"):
            unit = u.Unit(unit).to_string("latex_inline")
        cells = [_text(row["parameter"], "latex"), value, unit, _text(row["status"], "latex")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\enddata", r"\end{deluxetable*}"]
    return "\n".join(lines) + "\n"


def _mrt(table, caption):
    # Astropy gives an all-masked column zero byte width. Keep those
    # columns in the ECSV but omit them from the fixed-width MRT.
    data = table[[k for k in _COLUMNS if not np.all(np.ma.getmaskarray(table[k]))]]
    stream = StringIO()
    formats = {k: "24.16e" for k in data.colnames if data[k].dtype.kind == "f"}
    ascii.write(data, stream, format="mrt", formats=formats)
    text = stream.getvalue().replace("Table:\n", f"Table: {caption}\n", 1)
    if not text.isascii():
        raise ValueError("Use ASCII text for the byte-addressed MRT or omit mrt from formats")
    return text


def export_parameter_table(parameters, base, *, caption="Fitted parameters", label="tab:parameters",
                           units=None, digits=4, formats=("aastex", "ecsv", "mrt"), overwrite=False):
    """Write AASTeX deluxetable*, full precision ECSV and an AAS MRT.

    Accept parameter_table inputs or its returned table. Base is a path
    stem without extension. Only the printed values use digits. Give
    literal caption text and a LaTeX label. Supply paper title and authors
    in the MRT header at submission. Return a mapping of formats to paths.
    """
    if isinstance(parameters, Table):
        if units or not set(_COLUMNS).issubset(parameters.colnames):
            raise ValueError("Provide a parameter_table result with its units already set")
        table = parameters
    else:
        table = parameter_table(parameters, units=units)
    suffixes = {"aastex": ".tex", "ecsv": ".ecsv", "mrt": ".mrt"}
    if isinstance(formats, str):
        formats = (formats,)
    if not formats or not set(formats).issubset(suffixes) or "\n" in caption or "\r" in caption:
        raise ValueError("Use aastex, ecsv or mrt and a one-line caption")
    paths = {k: Path(str(base)+suffixes[k]).expanduser() for k in formats}
    for path in paths.values():
        if path.exists() and not overwrite:
            raise FileExistsError(path)
    rendered = {}
    if "aastex" in paths:
        rendered["aastex"] = _aastex(table, caption, label, digits)
    if "mrt" in paths:
        rendered["mrt"] = _mrt(table, caption)
    for key, path in paths.items():
        if key == "ecsv":
            write_ecsv(path, table)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered[key], encoding="utf-8")
    return paths
