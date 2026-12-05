"""Compatibility import for :mod:`jinwu.integrations.xspec.session`."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("jinwu.integrations.xspec.session")
