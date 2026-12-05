"""Compatibility alias for Rust lightcurve rebinning."""

import sys
from jinwu.timing import rebin_rs

sys.modules[__name__] = rebin_rs
