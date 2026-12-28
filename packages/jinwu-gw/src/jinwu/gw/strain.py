"""Calibrated GWOSC strain, per-second quality flags and off-source noise."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np

from jinwu.time import Time, scalar_time
from jinwu.utils.provenance import sha256_file

from .observation import _window

CBC_FLAGS = ("DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3", "NO_CBC_HW_INJ")


def _read_detector(detector, paths, start, stop, flags):
    """Read only the requested native samples and the seconds they intersect."""
    import h5py
    from gwpy.timeseries import TimeSeries

    if isinstance(paths, (str, Path)):
        paths = [paths]
    # Astropy can leave a few picoseconds on mathematically exact GPS edges.
    # Snap sub-ns roundoff only, never a fractional native sample.
    start, stop = round(float(start), 9), round(float(stop), 9)
    chunks = []
    for path in paths:
        path = Path(path).expanduser().resolve()
        with h5py.File(path, "r") as f:
            if f["meta/Detector"][()].decode() != detector:
                raise ValueError(f"GWOSC detector mismatch for {detector}: {path.name}")
            ds = f["strain/Strain"]
            scale = u.Unit(ds.attrs["Xunits"]).to(u.s)
            gps, step = float(ds.attrs["Xstart"]) * scale, float(ds.attrs["Xspacing"]) * scale
            if not np.isfinite([gps, step]).all() or step <= 0:
                raise ValueError(f"invalid {detector} time axis")
            i = max(0, int(np.ceil((start - gps) / step)))
            j = min(len(ds), int(np.ceil((stop - gps) / step)))
            if j <= i:
                continue
            t0 = gps + i * step
            quality = {}
            if flags:
                for group, key in (("simple", "DQ"), ("injections", "Inj")):
                    q = f["quality/" + group]
                    mask = q[key + "mask"]
                    offset = float(mask.attrs["Xstart"])
                    if float(mask.attrs["Xspacing"]) != 1:
                        raise ValueError("GWOSC quality flags must be sampled at 1 Hz")
                    a, b = int(np.floor(t0 - offset)), int(np.ceil(gps + j * step - offset))
                    if a < 0 or b > len(mask):
                        raise ValueError(f"{detector} strain not covered by quality flags")
                    bits = mask[a:b]
                    for bit, name in enumerate(q[key + "Shortnames"].asstr()[:]):
                        if name in flags:
                            quality[name] = int(np.count_nonzero((bits & (1 << bit)) == 0))
                bad = {name: quality.get(name) for name in flags if quality.get(name) != 0}
                if bad:
                    raise ValueError(f"{detector} failed or missing GWOSC flags (bad seconds): {bad}")
            samples = ds[i:j]
            if not np.isfinite(samples).all():
                raise ValueError(f"{detector} strain contains gaps")
        chunks.append((t0, step, samples, path))
    chunks.sort(key=lambda item: item[0])
    if not chunks:
        raise ValueError(f"no {detector} data in requested interval")
    t0, step = chunks[0][:2]
    end = t0
    for when, dt, values, _ in chunks:
        if dt != step or abs(when - end) > 1e-6:
            raise ValueError(f"{detector} sample rate change, gap or overlap")
        end = when + len(values) * dt
    if t0 - start >= step or end < stop:
        raise ValueError(f"requested interval exceeds available {detector} strain")
    series = TimeSeries(np.concatenate([x[2] for x in chunks]), t0=t0, dt=step, name=detector + ":Strain")
    return series, [dict(path=str(x[3]), sha256=sha256_file(x[3])) for x in chunks]


@dataclass(frozen=True)
class StrainData:
    """Synchronized GWpy time series, their reference time and checked input files.

    Samples remain in detector GPS time. No interpolation or gap filling.
    """

    time: Time
    series: dict
    files: dict
    flags: tuple[str, ...]
    name: str = ""

    @classmethod
    def read(cls, time, paths, window=(-128, 128) * u.s, *, flags=CBC_FLAGS, name=""):
        """Read detector -> GWOSC HDF5 file(s) in a half-open window relative to UTC/GPS time.

        By default require CBC quality and no CBC hardware injections at every
        touched second. Explicit flags=() disables flag checks, never gap checks.
        """
        when = scalar_time(time)
        a, b = _window(when, window)
        if not paths:
            raise ValueError("expected at least one GWOSC strain file")
        flags = (flags,) if isinstance(flags, str) else tuple(flags)
        data, files = {}, {}
        for key, paths_for_key in paths.items():
            data[key], files[key] = _read_detector(key, paths_for_key, a.gps, b.gps, flags)
        if len({(s.t0.value, s.dt.value, len(s)) for s in data.values()}) != 1:
            raise ValueError("detectors must share one GPS sample grid")
        return cls(when, data, files, flags, name)

    def asd(self, *, fftlength=4 * u.s, exclude=16 * u.s):
        """Median-Welch ASDs in Hz**-0.5 from pre-event strain ending exclude before T0."""
        seconds, guard = fftlength.to_value(u.s), exclude.to_value(u.s)
        end = self.time.gps - guard
        first = next(iter(self.series.values()))
        if not (guard > 0 and seconds > 0 and first.t0.value + 3 * seconds <= end <= first.span[1]):
            raise ValueError("need at least three FFT lengths before the off-source cutoff")
        return {k: s.crop(end=end).asd(fftlength=seconds, overlap=seconds / 2, method="median")
                for k, s in self.series.items()}

    def q_transform(self, window=(-.6, .2) * u.s, *, band=(20, 768) * u.Hz, asd=None):
        """Return GWpy median-normalized energy spectrograms, keyed by detector.

        The Q-plane is selected near T0. Window is relative to T0, frequency is
        logarithmically sampled. Supply an off-source ASD dictionary or use asd().
        """
        start, end = _window(self.time, window)
        lo, hi = band.to_value(u.Hz)
        spectra = self.asd() if asd is None else asd
        result = {}
        for k, s in self.series.items():
            if not (s.span[0] + 2 <= start.gps <= self.time.gps < end.gps <= s.span[1] - 2):
                raise ValueError("Q window must include T0 and have two seconds of padding on either side")
            if not 0 < lo < hi < .5 * s.sample_rate.value:
                raise ValueError("Q band outside sampled frequencies")
            # Limit interpolation cost and keep filter transients off the plot.
            short = s.crop(max(s.span[0], start.gps - 5), min(s.span[1], end.gps + 5))
            result[k] = short.q_transform(
                frange=(lo, hi), logf=True, fres=300, gps=self.time.gps, search=.25,
                outseg=(start.gps, end.gps), whiten=spectra[k], highpass=lo * .75,
            )
        return result

    def whiten(self, *, asd=None, highpass=15 * u.Hz):
        """Return GWpy high-pass whitened strain with 1 s of filter padding removed at each edge."""
        spectra = self.asd() if asd is None else asd
        whitened = {}
        for detector, series in self.series.items():
            a, b = series.span
            if b - a <= 2 or not 0 < highpass.to_value(u.Hz) < series.sample_rate.value / 2:
                raise ValueError("invalid whitening highpass or insufficient padding")
            whitened[detector] = series.whiten(
                asd=spectra[detector], fduration=2, highpass=highpass.to_value(u.Hz)
            ).crop(a + 1, b - 1)
        return whitened

    def matched_filter(self, posterior, **kwargs):
        """Recover a known BBH signal. See matched_filter for the analysis choices."""
        from .waveform import matched_filter

        return matched_filter(self, posterior, **kwargs)

    def plot(self, window=(-.25, .1) * u.s):
        """Return a raw strain figure. Offsets are relative to this data set's T0."""
        from .strain_plot import plot_strain

        return plot_strain(self, window)

    def plot_asd(self, **kwargs):
        """Return an off-source ASD figure. Options are passed to asd()."""
        from .strain_plot import plot_asd

        return plot_asd(self, self.asd(**kwargs))

    def plot_qtransform(self, window=(-.6, .2) * u.s, **kwargs):
        """Return a time-frequency figure. Options are passed to q_transform()."""
        from .strain_plot import plot_qtransform

        return plot_qtransform(self, self.q_transform(window, **kwargs))
