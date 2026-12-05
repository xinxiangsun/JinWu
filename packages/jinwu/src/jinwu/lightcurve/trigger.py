"""Compatibility wrapper for trigger decision utilities.

Import trigger tools from ``jinwu.lf.trigger``:

    >>> from jinwu.lf.trigger import BackgroundSimple, TriggerDecider
"""

from jinwu._lf_compat import alias_lf_module

alias_lf_module(__name__, "trigger")
