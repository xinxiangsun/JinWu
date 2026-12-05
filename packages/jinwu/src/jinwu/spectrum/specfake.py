"""Compatibility wrapper for LF XSPEC fakeit/K calculations.

New code should import from ``jinwu.lf.specfake``.
"""

from jinwu._lf_compat import alias_lf_module

alias_lf_module(__name__, "specfake")
