"""Compatibility alias for :mod:`jinwu.integrations.heasoft`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.integrations.heasoft")
