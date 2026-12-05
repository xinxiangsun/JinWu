"""Compatibility import for :mod:`jinwu.settings`."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("jinwu.settings")
