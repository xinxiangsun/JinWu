"""Compatibility alias for :mod:`jinwu.integrations.heasoft_grouping`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.integrations.heasoft_grouping")
