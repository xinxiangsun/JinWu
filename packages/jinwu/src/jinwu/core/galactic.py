"""Compatibility alias for :mod:`jinwu.physics.galactic`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.physics.galactic")
