"""Compatibility alias for :mod:`jinwu.statistics.significance`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.statistics.significance")
