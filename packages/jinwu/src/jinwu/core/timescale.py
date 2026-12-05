"""Compatibility import for :mod:`jinwu.timing.timescale`."""

import sys

from jinwu.timing import timescale

sys.modules[__name__] = timescale
