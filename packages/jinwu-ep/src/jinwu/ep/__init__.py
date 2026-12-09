"""Einstein Probe (EP) mission-specific utilities.

This module provides mission-specific helpers for Einstein Probe observations,
including WXT (Wide-field X-ray Telescope) support.

Submodules:
    - wxt: WXT normal-pointing analysis pipeline and data discovery
"""

from __future__ import annotations

from jinwu.instruments.config import FXT, WXT
from jinwu.instruments import FXTScanner, WXTScanner

from . import fxt, wxt
from .docker import FXTDockerRunner, LocalDockerConfig, WXTDockerRunner
from .pipeline import EPInput, EPPipeline, EPProducts
from .observation import observe
from .remote_config import HostProfile, RemoteConfig
from .transient_analysis import analyze_transient
from .epta import TAInput, TApipeline, TAPipeline, TAResult, WXTEventInput, combine_ta_flux_rows, save_ta_flux_curve

__all__ = ['wxt', 'fxt', 'EPInput', 'EPPipeline', 'EPProducts', 'WXT', 'FXT', 'FXTScanner', 'WXTScanner', 'TAInput', 'TApipeline', 'TAPipeline', 'TAResult', 'WXTEventInput',
           'combine_ta_flux_rows', 'save_ta_flux_curve',
           'FXTDockerRunner', 'WXTDockerRunner', 'LocalDockerConfig',
           'observe', 'analyze_transient', 'RemoteConfig', 'HostProfile']
