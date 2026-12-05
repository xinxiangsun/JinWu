"""Compatibility alias for :mod:`jinwu.plotting.plotstyle`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.plotting.plotstyle")
