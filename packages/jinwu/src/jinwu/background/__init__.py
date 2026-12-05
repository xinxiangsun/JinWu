"""Background modeling and priors for X-ray spectral fitting.

This module provides:
- BackgroundPrior: Prior distributions for background parameters
- BackgroundCountsPosterior: Posterior computation from observed counts
- BackgroundSpectralPrior: Spectral priors for background modeling

Example:
    >>> from jinwu.background import BackgroundPrior
    >>> prior = BackgroundPrior(mean=10.0, std=2.0)
"""

from __future__ import annotations

from jinwu._lf_compat import lf_module

__all__ = [
    'BackgroundPrior',
    'BackgroundCountsPosterior',
    'BackgroundSpectralPrior',
]


def __getattr__(name):
    if name in __all__:
        return getattr(lf_module("backprior"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
