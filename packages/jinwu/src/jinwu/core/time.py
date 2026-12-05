"""Compatibility import for :mod:`jinwu.time`."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("jinwu.time")
