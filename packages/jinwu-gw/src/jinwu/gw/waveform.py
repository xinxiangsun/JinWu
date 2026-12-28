"""Known-event BBH replay with a fixed, physically projected posterior sample."""

from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np

from jinwu.time import Time

from .posterior import GWPosterior
from .strain import StrainData


@dataclass(frozen=True)
class MatchResult:
    """Time series on a shared geocentric lag grid, with no independent site retiming.

    template is calibrated strain. data_white and model_white are dimensionless,
    identically whitened and band-limited for display only. snr holds the complex
    matched filter in each detector. network is the magnitude of their weighted
    sum for a common complex template scale, quadrature the simultaneous RSS.
    """

    name: str
    time: Time
    reference: Time
    label: str
    sample_index: int
    waveform: dict
    band: u.Quantity
    display_band: u.Quantity
    gates: dict
    search: u.Quantity
    delays: dict
    template: dict
    data_white: dict
    model_white: dict
    lags: u.Quantity
    snr: dict
    norms: dict
    network: np.ndarray
    quadrature: np.ndarray
    peak_index: int

    @property
    def peak_time(self):
        """Geocentric time at the local network maximum, on the native sample grid."""
        return self.reference + self.lags[self.peak_index]

    @property
    def residual(self):
        """Displayed strain minus the projected sample, with no amplitude or lag refit."""
        return {k: d - self.model_white[k] for k, d in self.data_white.items()}

    def summary(self):
        """Dimensionless SNRs at a single common lag and predicted site delays in seconds."""
        i = self.peak_index
        return dict(label=self.label, sample_index=self.sample_index, reference_gps=float(self.reference.gps),
                    trigger_gps=float(self.time.gps), search_half_width_s=float(self.search.to_value(u.s)),
                    filter_band_hz=self.band.to_value(u.Hz).tolist(),
                    display_band_hz=self.display_band.to_value(u.Hz).tolist(),
                    gates_s={k: v.tolist() for k, v in self.gates.items()},
                    peak_gps=float(self.peak_time.gps), lag_s=float(self.lags[i].value),
                    network=float(self.network[i]), quadrature=float(self.quadrature[i]),
                    detectors={k: dict(snr=float(abs(z[i])), delay_s=float(self.delays[k].to_value(u.s)),
                                       optimal=float(self.norms[k])) for k, z in self.snr.items()})

    def plot(self, window=(-.23, .08) * u.s):
        """Return a figure with whitened strain, projected templates and residuals."""
        from .strain_plot import plot_waveforms

        return plot_waveforms(self, window)

    def plot_summary(self, qscans, *, window=(-.20, .07) * u.s):
        """Compare waveforms, GWpy Q scans and network filtering in one Figure.

        Supply the dictionary returned by the same event's StrainData.q_transform().
        Window specifies the time-domain close-up in seconds relative to T0.
        """
        from .strain_plot import plot_summary

        return plot_summary(self, qscans, window)

    def plot_snr(self, window=(-.08, .08) * u.s):
        """Return the network and per-site matched filters versus common time shift."""
        from .strain_plot import plot_snr

        return plot_snr(self, window)


def _project(posterior, index, frequencies, detectors, start, high):
    import lal
    import lalsimulation as lalsim
    from bilby.gw.detector import get_empty_interferometer
    from bilby.gw.source import lal_binary_black_hole

    row = posterior.samples[index]
    # LAL requires the redshifted masses, never the *_source columns.
    source = ("mass_1", "mass_2", "luminosity_distance", "theta_jn", "phase",
              "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl")
    location = ("ra", "dec", "psi", "geocent_time")
    values = {k: float(row[k]) for k in source + location}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("non-finite waveform parameters")
    wave = posterior.waveform
    if wave.get("approximant") != "IMRPhenomXPHM" or not {"f_ref", "f_low"} <= wave.keys():
        raise ValueError("select a single IMRPhenomXPHM analysis with a reference frequency")
    flags = wave["flags"]
    if ("SpinTaylor" in posterior.label and "PhenomXPrecVersion" not in flags) or any(
        not k.startswith("pn_") and not hasattr(lalsim, "SimInspiralWaveformParamsInsert" + k) for k in flags
    ):
        raise ValueError("missing or unsupported waveform flags")
    if high > wave.get("f_final", high):
        raise ValueError("filter ends above the PE high-frequency cutoff")
    # A long chirp may otherwise wrap through the end of the circular FFT.
    chirp = lalsim.SimInspiralChirpTimeBound(
        wave.get("f_start", wave["f_low"]), values["mass_1"] * lal.MSUN_SI, values["mass_2"] * lal.MSUN_SI,
        values["a_1"] * np.cos(values["tilt_1"]), values["a_2"] * np.cos(values["tilt_2"]),
    )
    if chirp + .55 > values["geocent_time"] - start:
        raise ValueError("use a longer analysis duration to contain the inspiral")
    polarizations = lal_binary_black_hole(
        frequencies, **{k: values[k] for k in source}, waveform_approximant=wave["approximant"],
        reference_frequency=wave["f_ref"], minimum_frequency=wave.get("f_start", wave["f_low"]),
        maximum_frequency=high, **wave["flags"],
    )
    projected, delays = {}, {}
    for detector in detectors:
        ifo = get_empty_interferometer(detector)
        ifo.start_time = float(start)
        projected[detector] = ifo.get_detector_response(polarizations, values, frequencies=frequencies)
        delays[detector] = ifo.time_delay_from_geocenter(values["ra"], values["dec"], values["geocent_time"]) * u.s
    return projected, delays


def _conditioning(series, t0, gates):
    """Taper the segment and optionally suppress explicit intervals with cosine shoulders."""
    from scipy.signal.windows import tukey

    times = series.times.value - t0
    weight = tukey(len(series), alpha=1. / series.duration.value)
    for left, right in gates:
        if not (times[0] + .25 < left < right < times[-1] - .25):
            raise ValueError("gate outside padded analysis interval")
        distance = np.maximum(left - times, times - right)
        weight *= np.sin(.5 * np.pi * np.clip(distance / .25, 0, 1)) ** 2
    return weight


def matched_filter(data: StrainData, posterior: GWPosterior, *, sample_index=None,
                   band=(20, 896) * u.Hz, display_band=(30, 350) * u.Hz,
                   duration=16 * u.s, search=.01 * u.s, gates=None, asd=None) -> MatchResult:
    """Project one IMRPhenomXPHM BBH draw and filter all sites at common lags.

    Use the highest stored log-likelihood row by default. No search over masses,
    sky, polarization or site offsets. Maximize the network magnitude only within
    +/- search of that draw. gates maps detector names to (N,2) Quantity offsets
    from data.time, with 0.25 s cosine shoulders. A gate is not glitch subtraction.
    The default off-source noise estimate is StrainData.asd(). A supplied mapping
    must contain GWpy ASDs in 1/sqrt(Hz). No detection FAR is inferred.
    """
    from bilby.gw.utils import optimal_snr_squared
    from gwpy.timeseries import TimeSeries
    from scipy.signal import butter, sosfreqz

    low, high = band.to_value(u.Hz)
    lo, hi = display_band.to_value(u.Hz)
    seconds, radius = duration.to_value(u.s), search.to_value(u.s)
    first = next(iter(data.series.values()))
    rate = first.sample_rate.to_value(u.Hz)
    if not (0 < low <= lo < hi <= high < rate / 2):
        raise ValueError("require positive nested filter and display bands below Nyquist")
    if not (0 < radius <= .5 and seconds >= 4 and (seconds * rate) % 2 == 0):
        raise ValueError("need an even sample count, at least 4 s and 0 < search <= 0.5 s")
    if low < posterior.waveform.get("f_low", low):
        raise ValueError("filter starts below the PE low-frequency cutoff")
    idx = posterior.max_likelihood_index if sample_index is None else sample_index
    if not isinstance(idx, (int, np.integer)) or not 0 <= idx < len(posterior.samples):
        raise ValueError("invalid posterior sample index")
    t0 = data.time.gps
    ref = float(posterior.samples[idx]["geocent_time"])
    if not abs(ref - t0) < .5:
        raise ValueError("posterior and strain refer to different epochs")
    n = int(seconds * rate)
    begin = int(round((t0 - first.t0.value) * rate)) - n // 2
    if begin < 0 or begin + n > len(first):
        raise ValueError("strain does not span the analysis duration")
    start = first.t0.value + begin / rate
    freq = np.fft.rfftfreq(n, 1 / rate)
    use = (freq >= low) & (freq <= high)
    projected, delays = _project(posterior, idx, freq, data.series, start, high)
    spectra = data.asd(exclude=max(16., seconds / 2) * u.s) if asd is None else asd
    gates = {k: np.atleast_2d(v.to_value(u.s)) for k, v in (gates or {}).items()}
    if gates.keys() - data.series.keys():
        raise ValueError("gate for an unknown detector")
    for detector, windows in gates.items():
        arrival = ref - t0 + delays[detector].to_value(u.s)
        if windows.ndim != 2 or windows.shape[1] != 2:
            raise ValueError("gates must be pairs of time offsets")
        if any(a - .25 - radius < arrival < b + .25 + radius for a, b in windows):
            raise ValueError("gate overlaps the arrival search window")
    sos = butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos")
    display = np.abs(sosfreqz(sos, worN=freq, fs=rate)[1]) ** 2
    template, white, model, snr, norms = {}, {}, {}, {}, {}

    for key, series in data.series.items():
        segment = series[begin:begin + n]
        window = _conditioning(segment, t0, gates.get(key, ()))
        d = np.fft.rfft(segment.value * window) / rate
        h = projected[key]
        spectrum = spectra[key]
        noise = np.interp(freq[use], spectrum.frequencies.to_value(u.Hz),
                          spectrum.to_value(u.Hz ** -.5), left=np.nan, right=np.nan)
        if not (np.isfinite(noise) & (noise > 0)).all():
            raise ValueError(f"invalid ASD in the {key} analysis band")
        psd = noise ** 2
        norms[key] = np.sqrt(optimal_snr_squared(h[use], psd, seconds).real)
        if not np.isfinite(norms[key]) or norms[key] <= 0:
            raise ValueError(f"empty or invalid {key} template")
        # Positive frequencies only. ifft supplies exp(+2πifτ) and a 1/N factor.
        # At zero lag this is exactly bilby.gw.utils.matched_filter_snr.
        integrand = np.zeros(n, complex)
        integrand[np.flatnonzero(use)] = h[use].conj() * d[use] / psd
        snr[key] = np.fft.fftshift(np.fft.ifft(integrand)) * (4 * rate / norms[key])
        whiten = np.zeros_like(freq)
        whiten[use] = display[use] * np.sqrt(2 * rate) / noise
        template[key] = TimeSeries(np.fft.irfft(h) * rate, t0=start, sample_rate=rate)
        white[key] = TimeSeries(np.fft.irfft(d * whiten), t0=start, sample_rate=rate)
        model[key] = TimeSeries(np.fft.irfft(h * whiten), t0=start, sample_rate=rate)

    lags = (np.arange(n) - n // 2) / rate
    network = np.abs(sum(norms[k] * z for k, z in snr.items())) / np.linalg.norm(list(norms.values()))
    rss = np.sqrt(sum(np.abs(z) ** 2 for z in snr.values()))
    selected = np.flatnonzero(np.abs(lags) <= radius)
    peak = int(selected[np.argmax(network[selected])])
    return MatchResult(data.name, data.time, Time(ref, format="gps").utc, posterior.label, int(idx),
                       posterior.waveform, band, display_band, gates, search, delays, template, white,
                       model, lags * u.s, snr, norms, network, rss, peak)
