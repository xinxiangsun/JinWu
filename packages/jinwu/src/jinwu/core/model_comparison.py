"""Compatibility alias for :mod:`jinwu.statistics.model_comparison`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.statistics.model_comparison")
