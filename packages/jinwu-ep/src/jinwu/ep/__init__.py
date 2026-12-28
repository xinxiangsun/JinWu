"""Einstein Probe (EP) mission-specific utilities.

This module provides mission-specific helpers for Einstein Probe observations,
including WXT (Wide-field X-ray Telescope) support.

Submodules:
    - attitude: measured EP orientation and orbit at a specified time
    - wxt: calibrated CMOS fields, normal-pointing pipeline and data discovery
"""

from __future__ import annotations

from jinwu.instruments.config import FXT, WXT
from jinwu.instruments import FXTScanner, WXTScanner

from .attitude import EPAttitude, EPFrame, EPTimeError, saaline
from . import fxt, wxt
from .wxt.archive import WXTAuxiliary, WXTDataUnavailable, fetch_wxt_auxiliary
from .wxt.plan import fetch_wxt_plan, read_wxt_plan
from .docker import FXTDockerRunner, LocalDockerConfig, WXTDockerRunner
from .pipeline import EPInput, EPPipeline, EPProducts
from .observation import observe, pointing_exposure, query_pointings
from .remote_config import HostProfile, RemoteConfig
from .transient_analysis import analyze_transient
from .epta import TAInput, TApipeline, TAPipeline, TAResult, WXTEventInput, combine_ta_flux_rows, save_ta_flux_curve

__all__ = ['EPAttitude', 'EPFrame', 'EPTimeError', 'WXTAuxiliary', 'WXTDataUnavailable', 'fetch_wxt_auxiliary', 'wxt', 'fxt', 'EPInput', 'EPPipeline', 'EPProducts', 'WXT', 'FXT', 'FXTScanner', 'WXTScanner', 'TAInput', 'TApipeline', 'TAPipeline', 'TAResult', 'WXTEventInput',
           'combine_ta_flux_rows', 'save_ta_flux_curve',
           'fetch_wxt_plan', 'read_wxt_plan', 'saaline',
           'FXTDockerRunner', 'WXTDockerRunner', 'LocalDockerConfig',
           'observe', 'pointing_exposure', 'query_pointings', 'analyze_transient', 'RemoteConfig', 'HostProfile']
