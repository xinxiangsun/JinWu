"""Compatibility wrapper for trigger decision utilities.

Import trigger tools from ``jinwu.timing.trigger``:

    >>> from jinwu.timing.trigger import BackgroundSimple, TriggerDecider
"""

from __future__ import annotations

from jinwu.timing.trigger import BackgroundSimple, TriggerDecider  # noqa: F401

__all__ = ["BackgroundSimple", "TriggerDecider"]
