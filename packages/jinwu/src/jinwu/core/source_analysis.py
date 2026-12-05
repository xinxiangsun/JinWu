"""Compatibility alias for :mod:`jinwu.workflows.source_analysis`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.workflows.source_analysis")
