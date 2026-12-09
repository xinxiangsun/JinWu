"""Compatibility import for :mod:`jinwu.ogip.xselect`."""

from . import xselect as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return dir(_implementation)
