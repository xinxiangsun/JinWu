"""Compatibility import for :mod:`jinwu.ogip.rebin`."""

from . import rebin as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return dir(_implementation)
