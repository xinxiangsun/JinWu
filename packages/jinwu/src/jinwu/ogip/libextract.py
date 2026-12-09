"""Compatibility import for :mod:`jinwu.ogip.extract`."""

from . import extract as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return dir(_implementation)
