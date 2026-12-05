"""Compatibility import for :mod:`jinwu.spectral.bxa_fit`."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("jinwu.spectral.bxa_fit")
