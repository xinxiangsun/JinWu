"""Compatibility wrapper for luminosity-function utilities.

New code should import from ``jinwu.lf`` or ``jinwu.lf.detectability``.
"""

from __future__ import annotations

import warnings

from jinwu._lf_compat import alias_lf_module

warnings.warn(
    "jinwu.core.lf is deprecated and will be removed in 1.0; import from "
    "jinwu.lf.detectability instead",
    DeprecationWarning,
    stacklevel=2,
)

alias_lf_module(__name__, "detectability", allow_missing=True)
