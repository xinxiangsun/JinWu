"""Composable scalar results for plain text, LaTeX and math-enabled Markdown.

All functions return strings. They do not read files, fit a model, infer a
confidence level or convert a low-significance point into an upper limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import floor, isfinite, log10
from numbers import Integral, Real

from astropy import units as u

__all__ = [
    "format_column_density",
    "format_duration",
    "format_fit_statistic",
    "format_flux",
    "format_luminosity",
    "format_parameter",
    "format_photon_index",
]


def needs_sci(x: float) -> bool:
    """Return True for finite nonzero magnitudes below 0.01 or at least 10000."""
    return isfinite(x) and (0 < abs(x) < 0.01 or abs(x) >= 1e4)


def _scalar(value, unit, original):
    if isinstance(value, u.Quantity):
        value = value.to_value(unit)
    elif original != unit:
        value = original.to(unit, value)
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Expected a finite scalar measurement")
    return float(value)


def _text(value, fmt):
    """Escape literal names from observational metadata outside math mode."""
    if fmt == "txt":
        return str(value)
    if fmt == "md":
        special = r"\`*_[]<>$"
        return "".join("\\" + ch if ch in special else ch for ch in str(value))
    if fmt == "latex":
        escape = {ch: "\\" + ch for ch in "#$%&_{}"}
        escape.update({"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"})
        return "".join(escape.get(ch, ch) for ch in str(value))
    raise ValueError("fmt must be 'txt', 'latex' or 'md'")


def _percent(level, fmt):
    """Keep high-confidence limits distinguishable from 100 percent."""
    value = 100 * float(level)
    digits = 3 if value < 99 else 4
    while value < 100 and float(f"{value:.{digits}g}") == 100:
        digits += 1
    return _text(f"{value:.{digits}g}%", fmt)


def _inline(text, fmt):
    if fmt == "txt":
        return text
    if fmt == "latex":
        return rf"\({text}\)"
    if fmt == "md":
        return f"${text}$"
    raise ValueError("fmt must be 'txt', 'latex' or 'md'")


def _number(value, digits, math):
    """Keep a very small error legible even when far below the common scale."""
    if not isinstance(digits, Integral) or isinstance(digits, bool) or digits < 1:
        raise ValueError("digits must be a positive integer")
    text = f"{value:.{digits}g}"
    if math and "e" in text:
        base, exponent = text.split("e")
        return rf"{base}\times 10^{{{int(exponent)}}}"
    return text


def format_parameter(
    name: str | None,
    value,
    error=None,
    *,
    unit=None,
    fmt="txt",
    digits=3,
    limit=None,
    confidence=None,
    error_digits=2,
) -> str:
    """Format one value and optional uncertainty, or a one-sided limit.

    Parameters
    ----------
    name : str or None
        Symbol (math fragment without delimiters for LaTeX/Markdown). None
        omits the name and equals sign for use in a table or custom sentence.
    value : float or astropy.units.Quantity
        Scalar. Bare numbers are in the specified unit.
    error : scalar or pair, optional
        Nonnegative distances, symmetric or (minus, plus), never endpoints.
        Bare errors use the original unit of value. Quantities are converted.
    unit : unit-like, optional
        Output unit. Defaults to the input unit, otherwise dimensionless.
    fmt : {'txt', 'latex', 'md'}
        Plain Unicode, LaTeX inline math or dollar-delimited Markdown math.
    digits : int
        Significant digits for the value.
    error_digits : int or None
        Significant digits per error. None matches the precision of the
        central value, subject to a minimum of two and a maximum of digits.
    limit : {'upper', 'lower'}, optional
        Print an explicit bound instead of a central value. Excludes error.
    confidence : float, optional
        Probability in (0, 1) for the supplied interval or limit. No rescaling.

    Returns
    -------
    str
        A single inline expression, without punctuation or a trailing newline.
    """
    if limit not in (None, "upper", "lower") or (limit is not None and error is not None):
        raise ValueError("limit must be 'upper' or 'lower' and cannot be combined with error")
    if confidence is not None and (
        not isinstance(confidence, Real) or not 0 < confidence < 1 or (error is None and limit is None)
    ):
        raise ValueError("confidence requires a probability in (0, 1) and an interval or limit")

    original = value.unit if isinstance(value, u.Quantity) else u.Unit("" if unit is None else unit)
    unit = original if unit is None else u.Unit(unit)
    value = _scalar(value, unit, original)
    if error is not None:
        if isinstance(error, Real) or getattr(error, "isscalar", False):
            error = (error, error)
        minus, plus = (_scalar(e, unit, original) for e in error)
        if minus < 0 or plus < 0:
            raise ValueError("error distances must be nonnegative, in (minus, plus) order")

    math = fmt != "txt"
    ref = abs(value) or (max(minus, plus) if error is not None else 0)
    exponent = floor(log10(ref)) if needs_sci(ref) else 0
    scale = 10.0**exponent
    number = _number(value / scale, digits, math)
    if error is not None:

        def error_text(e):
            n = error_digits
            if n is None:
                # Keep 4.13(-0.94/+1.16), but retain tiny resolved errors too.
                shift = floor(log10(e)) - floor(log10(ref)) if e and ref else 0
                n = min(digits, max(2, digits + shift))
            return _number(e / scale, n, math)

        lo, hi = error_text(minus), error_text(plus)
        if minus == plus:
            number += rf" \pm {lo}" if math else f" ± {lo}"
        else:
            number += rf"^{{+{hi}}}_{{-{lo}}}" if math else f"(-{lo}/+{hi})"
        if exponent and (math or minus == plus):
            number = f"({number})"
    if exponent:
        number += rf" \times 10^{{{exponent}}}" if math else f"e{exponent}"
    if unit != u.dimensionless_unscaled:
        number += (
            r"\," + unit.to_string("latex_inline").strip("$")
            if math
            else " " + unit.to_string("unicode", fraction=False)
        )
    relation = {"upper": "<", "lower": ">", None: "="}[limit]
    left = f"{name} {relation} " if name else (f"{relation} " if limit else "")
    result = _inline(left + number, fmt)
    if confidence is not None:
        result += f" ({_percent(confidence, fmt)})"
    return result


def _sentence_value(value, error=None, *, fmt, **options):
    """Keep a measurement together in narrow LaTeX columns, allowing a break before its unit."""
    text = format_parameter(None, value, error, fmt=fmt, **options)
    if fmt == "latex":
        text = text.replace(r"\times ", r"\times\nobreak ").replace(r"\pm ", r"\pm\nobreak ")
        text = text.replace(r"\,\mathrm", r"\allowbreak\,\mathrm", 1)
    return text


def _fit_errors(record, *, strict=True):
    """Only use reported, validated distances from saved JinWu fits."""
    if (
        record.get("error_status") != "ok"
        or record.get("frozen")
        or record.get("link")
        or record.get("error_reasons")
    ):
        return None
    pair = record.get("error_lo"), record.get("error_hi")
    if any(v is None or not isfinite(v) or v < 0 for v in pair):
        if strict:
            raise ValueError("A successful interval needs finite, nonnegative error_lo and error_hi")
        return None
    return pair


def _profile_errors_available(fit):
    settings = fit.get("xspec_settings") or {}
    return (
        not fit.get("bxa")
        and settings.get("calculate_errors") is not False
        and settings.get("profile_errors_succeeded") is not False
        and not any("error calculation failed" in str(w).lower() for w in fit.get("warnings") or ())
    )


def _interval(record, fit):
    """Accept only validated two-sided distances, never hard limits or stale errors."""
    return _fit_errors(record, strict=False) if _profile_errors_available(fit) else None


def format_flux(value, error=None, *, band=None, kind=None, frame=None, name="F", fmt="txt", **options) -> str:
    """Report energy flux in erg cm^-2 s^-1, optionally with a keV band.

    Accept a scalar, Quantity or a saved JinWu flux_abs/flux_unabs mapping.
    For saved fluxes, use the stored band and frame and only valid intervals.
    A supplied kind distinguishes absorbed and unabsorbed flux. It is never
    inferred from a model name. Pass name=None for a bare value with units.
    See format_parameter for error and options.
    """
    missing_interval = fixed = False
    if isinstance(value, Mapping):
        record = value
        if error is not None or band is not None or frame is not None or options.get("limit") is not None:
            raise ValueError("Pass a saved flux or explicit measurement fields, not both")
        value = record["erg_cm2_s"]
        band, frame = record.get("energy_range_keV"), record.get("frame")
        error = _fit_errors(record)
        fixed = record.get("frozen") or record.get("error_status") == "fixed"
        missing_interval = error is None and any(k in record for k in ("error_lo", "error_hi", "error_status"))
    result = format_parameter(name, value, error, unit=u.erg / u.cm**2 / u.s, fmt=fmt, **options)
    if frame not in (None, "observer", "rest") or kind not in (None, "absorbed", "unabsorbed"):
        raise ValueError("Use frame='observer' or 'rest' and kind='absorbed' or 'unabsorbed'")
    details = []
    if band is not None:
        lo, hi = (_scalar(e, u.keV, u.keV) for e in band)
        if not 0 < lo < hi:
            raise ValueError("band requires two increasing positive energies")
        dash = "--" if fmt == "latex" else "–"
        details.append(f"{lo:g}{dash}{hi:g} keV")
    if frame:
        details.append(f"{frame} frame")
    if kind:
        details.append(kind)
    if fixed:
        details.append("fixed")
    elif missing_interval:
        details.append("interval unavailable")
    return result + (" (" + ", ".join(details) + ")" if details else "")


def format_luminosity(value, error=None, *, name="L", fmt="txt", **options) -> str:
    """Report a supplied luminosity in erg/s. No distance or spectral correction is assumed."""
    return format_parameter(name, value, error, unit=u.erg / u.s, fmt=fmt, **options)


def format_photon_index(value, error=None, *, fmt="txt", **options) -> str:
    """Report Gamma from a number or a saved photon-index parameter mapping."""
    note = ""
    if isinstance(value, Mapping):
        if error is not None or options.get("limit") is not None:
            raise ValueError("A saved photon index supplies its own error status")
        if value.get("frozen") or value.get("error_status") == "fixed":
            note = " (fixed)"
        elif value.get("link"):
            note = " (linked)"
        else:
            error = _fit_errors(value)
            if error is None:
                note = " (interval unavailable)"
        value = value["value"]
    return (
        format_parameter(
            "Γ" if fmt == "txt" else r"\Gamma", value, error, unit=u.dimensionless_unscaled, fmt=fmt, **options
        )
        + note
    )


def format_column_density(value, error=None, *, fmt="txt", **options) -> str:
    """Report N_H in cm^-2. Bare values are physical columns, not XSPEC 10^22 units."""
    return format_parameter(
        "N_H" if fmt == "txt" else r"N_{\rm H}", value, error, unit=u.cm**-2, fmt=fmt, **options
    )


def format_duration(value, error=None, *, name="T", fmt="txt", **options) -> str:
    """Report duration in seconds. Use name='T90', 'T50' or 'T100' as appropriate."""
    if fmt != "txt" and name and name.startswith("T") and name[1:].isdigit():
        name = f"T_{{{name[1:]}}}"
    return format_parameter(name, value, error, unit=u.s, fmt=fmt, **options)


def format_fit_statistic(name: str, value, dof: int | None = None, *, fmt="txt", digits=4) -> str:
    """Report the supplied fit statistic and optional dof as a pair, without division."""
    if dof is not None and (not isinstance(dof, Integral) or isinstance(dof, bool)):
        raise ValueError("dof must be an integer")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Specify the statistic used for evaluation")
    name = {"wstat": "W-stat", "cstat": "C-stat", "pgstat": "PG-stat", "chi2": "χ²", "chi": "χ²"}.get(
        name.lower(), name
    )
    if fmt != "txt":
        name = name.replace("_", r"\_").replace("-", r"\!-\!")
        name = r"\chi^2" if name == "χ²" else rf"\mathrm{{{name}}}"
    unit = u.dimensionless_unscaled
    value_text = _number(_scalar(value, unit, unit), digits, fmt != "txt")
    if dof is not None:
        name += "/dof" if fmt == "txt" else r"/\mathrm{dof}"
        value_text += f"/{dof}"
    return _inline(f"{name} = {value_text}", fmt)
