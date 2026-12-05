"""Compatibility wrapper for LF light-curve fake generation.

New code should import from ``jinwu.lf.lcfake``.
"""

from jinwu._lf_compat import alias_lf_module

alias_lf_module(__name__, "lcfake")
