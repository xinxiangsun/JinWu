"""Compatibility imports for the OGIP data objects."""

from .events import EventData as EventData, EventLike as EventLike, timescale as timescale
from .lightcurve import LightcurveData as LightcurveData
from .response import (
    ArfData as ArfData,
    RmfData as RmfData,
    RspData as RspData,
    Rsp2Data as Rsp2Data,
)
from .spectrum import PhaData as PhaData

__all__ = [
    'ArfData',
    'RmfData',
    'RspData',
    'Rsp2Data',
    'PhaData',
    'LightcurveData',
    'EventData',
    'timescale',
]
