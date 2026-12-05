"""Compatibility alias for :mod:`jinwu.plotting.transient`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.plotting.transient")
