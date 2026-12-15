"""Time-domain reports from completed calculations."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np

from .values import format_duration


def _duration_text(duration, key):
    value = duration.get(key)
    if value is None or not isfinite(value):
        return f"{key.upper()}: N/A"
    status = duration.get(f"{key}_error_status")
    errors = np.asarray(duration.get(f"{key}_err", ()), dtype=float).reshape(-1)
    error = None
    if status in (None, "ok") and errors.size in (1, 2) and np.isfinite(errors).all():
        error = tuple(abs(errors)) if errors.size == 2 else abs(errors[0])
    text = format_duration(value, error, name=key.upper(), digits=4)
    if status == "unresolved_koshut_crossings":
        text += " (Koshut error unresolved)"
    elif status not in (None, "ok"):
        text += f" (error unavailable: {status})"
    return text


def render_duration_summary(
    result: Mapping,
    *,
    timezero_s: float | None = None,
    timezero_utc: str | None = None,
) -> str:
    """Return T100, T90 and T50 measurements with boundaries in seconds.

    Pass a duration analysis mapping. Subtract timezero_s only when supplied
    in the same clock as the boundaries. The optional UTC string labels the
    reference. Missing or unresolved errors are never reported as zero.
    """
    relative = timezero_s is not None and isfinite(timezero_s)
    lines = ["Timescale summary"]
    if timezero_utc is not None:
        lines.append(f"timezero = {timezero_utc}")
    elif relative:
        lines.append(f"timezero = {timezero_s:.6f} s (output uses relative boundaries)")
    for key in ("t100", "t90", "t50"):
        text = _duration_text(result, key)
        start, stop = result.get(f"{key}_tstart"), result.get(f"{key}_tstop")
        if start is not None and stop is not None and isfinite(start) and isfinite(stop):
            if relative:
                start, stop = start - timezero_s, stop - timezero_s
            text += f"  [{start:.1f}, {stop:.1f}] s" + (" rel. timezero" if relative else "")
        lines.append(text)
    return "\n".join(lines)


def render_lightcurve_fit(result) -> str:
    """Return a FitResult text summary with parameter errors in their original units."""
    lines = [
        f"=== Fit Result: {result.model_name} ===",
        f"Success: {result.success}",
        f"Message: {result.message}",
        f"Chi-squared: {result.chisq:.4f}",
        f"DOF: {result.dof}",
        f"Reduced chi-squared: {result.reduced_chisq:.4f}",
        "",
        "Parameters:",
    ]
    for i, name in enumerate(result.param_names):
        val = result.params[i]
        if result.errors_lower is not None and result.errors_upper is not None:
            # 显示非对称误差
            err_str = f" +{result.errors_upper[i]:.4g} -{result.errors_lower[i]:.4g}"
        elif result.errors is not None:
            # 显示对称误差
            err_str = f" ± {result.errors[i]:.4g}"
        else:
            err_str = ""
        lines.append(f"  {name}: {val:.4g}{err_str}")
    return "\n".join(lines)
