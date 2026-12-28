"""GWOSC data availability, antenna factors and strain diagnostics."""

from dataclasses import dataclass

import astropy.units as u
import numpy as np
from jinwu.time import Time, scalar_time


def _window(time, window):
    start, stop = scalar_time(time) + window.to(u.s)
    if not start < stop:
        raise ValueError("expected increasing time offsets")
    return start, stop


@dataclass
class GWObservation:
    """GWOSC published flags near UTC/GPS time. Empty data flags cannot establish downtime."""

    time: object
    detectors: tuple = ("H1", "L1", "V1", "K1")

    def check(self, window=(-300, 300) * u.s, *, flags=("DATA",), fetch=None):
        """Return clipped Time pairs by flag. Query errors propagate."""
        if fetch is None:
            from gwosc.timeline import get_segments as fetch
        start, stop = _window(self.time, window)
        result = {}
        for detector in self.detectors:
            for suffix in flags:
                key = f"{detector}_{suffix}"
                segments = fetch(key, int(np.floor(start.gps)), int(np.ceil(stop.gps)))
                result[key] = [
                    (Time(max(a, start.gps), format="gps").utc, Time(min(b, stop.gps), format="gps").utc)
                    for a, b in segments
                    if a < stop.gps and b > start.gps
                ]
        return result

    def antenna(self, position, psi=0 * u.rad):
        """Return LAL plus and cross antenna factors at the trigger for scalar SkyCoord."""
        import lal

        gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(float(scalar_time(self.time).gps)))
        return {
            d: tuple(
                lal.ComputeDetAMResponse(
                    lal.cached_detector_by_prefix[d].response,
                    position.icrs.ra.rad,
                    position.icrs.dec.rad,
                    psi.to_value(u.rad),
                    gmst,
                )
            )
            for d in self.detectors
        }

    def asd(self, detector, window, *, fftlength=4 * u.s, path=None):
        """Welch strain ASD from contiguous public GWpy data, with no gap filling."""
        from gwpy.timeseries import TimeSeries

        a, b = _window(self.time, window)
        if path is None:
            data = TimeSeries.fetch_open_data(detector, a.gps, b.gps)
        else:
            data = TimeSeries.read(str(path), format="hdf5.gwosc")
            if not data.name or data.name.split(":")[0] != detector:
                raise ValueError("GWOSC detector mismatch")
        if data.span[0] > a.gps + data.dt.value or data.span[1] < b.gps - data.dt.value:
            raise ValueError("requested interval exceeds available strain")
        data = data.crop(max(a.gps, data.span[0]), min(b.gps, data.span[1]))
        if not 0 < fftlength.to_value(u.s) <= data.duration.to_value(u.s):
            raise ValueError("invalid Welch interval")
        if not np.isfinite(data.value).all():
            raise ValueError("strain contains gaps")
        return data.asd(fftlength=fftlength.to_value(u.s), method="welch")
