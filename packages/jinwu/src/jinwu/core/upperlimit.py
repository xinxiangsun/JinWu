"""Compatibility alias for :mod:`jinwu.spectral.upperlimit`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.spectral.upperlimit")
