"""Compatibility alias for :mod:`jinwu.workflows.pipeline`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.workflows.pipeline")
