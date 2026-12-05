"""Compatibility alias for :mod:`jinwu.localization.host`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.localization.host")
