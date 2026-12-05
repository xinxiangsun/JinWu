"""Compatibility alias for :mod:`jinwu.integrations.xselect`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.integrations.xselect")
