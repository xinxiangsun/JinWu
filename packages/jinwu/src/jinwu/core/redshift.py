"""Compatibility wrapper for redshift extrapolation utilities.

New code should import from ``jinwu.lf.redshift``.
"""

from __future__ import annotations

import warnings

from jinwu._lf_compat import alias_lf_module

warnings.warn(
    "jinwu.core.redshift is deprecated and will be removed in 1.0; import from "
    "jinwu.lf.redshift instead",
    DeprecationWarning,
    stacklevel=2,
)

alias_lf_module(__name__, "redshift", allow_missing=True)
