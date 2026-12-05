"""Compatibility alias for :mod:`jinwu.localization.skymap`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.localization.skymap")
