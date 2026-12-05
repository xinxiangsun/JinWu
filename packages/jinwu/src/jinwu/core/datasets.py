"""Compatibility alias for :mod:`jinwu.ogip.datasets`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.ogip.datasets")
