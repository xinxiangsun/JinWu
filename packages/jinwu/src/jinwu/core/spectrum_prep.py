"""Compatibility import for :mod:`jinwu.spectral.spectrum_prep`."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("jinwu.spectral.spectrum_prep")
