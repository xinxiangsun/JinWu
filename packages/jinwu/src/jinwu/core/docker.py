"""Compatibility alias for :mod:`jinwu.integrations.docker`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("jinwu.integrations.docker")
