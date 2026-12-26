"""Spectral lags in one Fermi/GBM TTE detector using off-burst time windows."""

from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
from astropy.io import fits
from jinwu.io import read_evt
from jinwu.statistics.significance import li_ma_snr
from jinwu.timing import SpectralLagResult, spectral_lags
from jinwu.timing.lag_events import count_windows, event_windows, resolve_bands


def gbm_spectral_lags(
    tte: str | Path, *, bands: u.Quantity, time_edges: u.Quantity,
    background_intervals: u.Quantity, max_lag: u.Quantity, reference: int | None = 0,
    background: Literal["linear", "constant"] = "linear",
    n_simulations: int = 1000, seed: int = 0,
) -> SpectralLagResult:
    """Measure lags from one triggered GBM TTE with temporal OFF windows.

    Supply disjoint energy bands, uniform time edges relative to TRIGTIME
    and separate OFF windows as (start, stop) pairs on the same time axis.
    Only complete EBOUNDS channels enter each band. Dead time uses every
    event, including overflow. Linear interpolation requires two bracketing
    OFF windows. Constant mode pools the selected OFF exposures. Check
    off_by_window and the live times before interpreting the results.
    See jinwu.timing.spectral_lags
    for the lag convention, choice of reference and resampling settings.
    """
    source = event_windows(time_edges)
    start, stop = source[0, 0], source[-1, 1]
    off = u.Quantity(background_intervals).to_value(u.s)
    if (off.ndim != 2 or off.shape[1] != 2 or not len(off) or not np.isfinite(off).all()
            or np.any(off[:, 0] >= off[:, 1]) or np.any(off[1:, 0] < off[:-1, 1])
            or np.any((off[:, 0] < stop) & (off[:, 1] > start))):
        raise ValueError("Expected sorted, disjoint OFF intervals outside the source window")
    if background == "linear":
        if len(off) != 2 or off[0, 1] > start or off[1, 0] < stop:
            raise ValueError("Linear background requires one OFF interval before and one after the source")
    elif background != "constant":
        raise ValueError("Expected a linear or constant background")
    evt = read_evt(tte)
    h = evt.header
    if h.get("INSTRUME") != "GBM" or "TRIGTIME" not in h:
        raise ValueError("Expected triggered GBM TTE with TRIGTIME")
    t0 = float(h["TRIGTIME"])
    dead = np.array([h.get("EVT_DEAD"), h.get("EVTDEDHI")], dtype=float)
    if not np.isfinite(t0) or not np.isfinite(dead).all() or np.any(dead <= 0):
        raise ValueError("Invalid trigger time or missing GBM event dead times")
    with fits.open(tte) as hdus:
        eb = hdus["EBOUNDS"]
        channels, actual = resolve_bands(eb, bands)
        if not np.array_equal(eb.data["CHANNEL"], np.arange(128)) or np.any(channels[:, 1] == 127):
            raise ValueError("Use native GBM TTE channels 0–126 for the signal, excluding overflow")
    pha = evt.raw_columns["PHA"]
    if np.any((pha < 0) | (pha > 127)):
        raise ValueError("GBM event PHA outside EBOUNDS")

    windows = np.vstack([source, off])
    counts = count_windows(evt, "PHA", [*channels, (0, 126), (127, 127)], windows, t0)
    live = np.diff(windows, axis=1)[:, 0] - dead @ counts[-2:]
    if np.any(live <= 0):
        raise ValueError("Nonpositive GBM live time after dead-time correction")
    n = len(source)
    on, control = counts[:-2, :n], counts[:-2, n:]
    if background == "linear":
        left, right = off.mean(axis=1)
        fraction = (windows[:n].mean(axis=1) - left) / (right - left)
        weights = np.vstack([1 - fraction, fraction]) * live[:n] / live[n:, None]
    else:
        weights = np.broadcast_to(live[:n] / live[n:].sum(), (len(off), n))
    result = spectral_lags(
        on, time_edges=time_edges, bands=actual, exposure=live[:n] * u.s,
        off_counts=control, off_weights=weights,
        max_lag=max_lag, reference=reference, n_simulations=n_simulations, seed=seed,
    )
    result.bands["channels"] = channels
    result.bands["requested"] = u.Quantity(bands).to(u.keV)
    if len(off) == 2:
        result.bands["off_difference_sigma"] = [
            li_ma_snr(a, b, live[n] / live[n + 1]) for a, b in control
        ]
    result.pairs.meta.update(
        instrument="GBM", detector=h["DETNAM"], tte=str(Path(tte).resolve()), t0_met_s=t0,
        dead_times_s=dead.tolist(), off_intervals_s=off.tolist(), off_live_s=live[n:].tolist(),
        background_model=background,
    )
    return result
