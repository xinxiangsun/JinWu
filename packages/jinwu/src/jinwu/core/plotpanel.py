"""Compatibility alias for :mod:`jinwu.plotting.plotpanel`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.plotting.plotpanel")
