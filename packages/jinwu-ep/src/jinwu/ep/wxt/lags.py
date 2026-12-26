"""Measure WXT lags on the approved source and background event selections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.io import fits
from jinwu.io import read_evt
from jinwu.timing import SpectralLagResult, spectral_lags
from jinwu.timing.lag_events import count_windows, event_windows, resolve_bands

if TYPE_CHECKING:
    from .pipeline import WXTPointingResult


def wxt_spectral_lags(
    pointing: WXTPointingResult, *, time_edges: u.Quantity, max_lag: u.Quantity,
    bands: u.Quantity | None = None, reference: int | None = 0,
    n_simulations: int = 1000, seed: int = 0,
) -> SpectralLagResult:
    """Measure lags from a pointing result obtained through at least duration.

    Time edges are relative to the duration T0. By default use the pointing's
    soft and hard channels. Custom energy bands must be disjoint and contained
    in the full range of the extracted events. See jinwu.timing.spectral_lags
    for the sign, reference, Poisson resampling and quality checks.
    """
    products = pointing.standard_products
    ranges = pointing.pi_ranges
    if (not pointing.duration or not pointing.duration.get("t0") or "full" not in ranges
            or not {"rmf", "source_event", "background_event"} <= products.keys()):
        raise ValueError("Run a WXT pointing with events through the duration stage first")
    windows = event_windows(time_edges)
    t0 = float(pointing.duration["t0"]["mission_time_s"])
    source, background = (read_evt(products[k]) for k in ("source_event", "background_event"))
    for key in ("INSTRUME", "DETNAM", "OBS_ID", "TIMESYS", "TIMEREF", "MJDREFI", "MJDREFF"):
        if source.header.get(key) != background.header.get(key):
            raise ValueError(f"WXT source and background differ in {key}")
    with fits.open(products["rmf"]) as response:
        eb = response["EBOUNDS"]
        if (source.header.get("INSTRUME") != "WXT"
                or eb.header.get("DETNAM") != source.header.get("DETNAM")):
            raise ValueError("WXT response and events must use the same detector")
        if bands is None:
            if not {"soft", "hard"} <= ranges.keys():
                raise ValueError("Supply energy bands for this WXT extraction")
            first = int(eb.data["CHANNEL"][0])
            bands = u.Quantity([(eb.data["E_MIN"][ranges[k][0] - first],
                                 eb.data["E_MAX"][ranges[k][1] - first])
                                for k in ("soft", "hard")], u.keV)
        channels, actual = resolve_bands(eb, bands)
    lo, hi = ranges["full"]
    if channels.min() < lo or channels.max() > hi:
        raise ValueError("Requested channels extend outside the extracted WXT event range")
    alpha = pointing.alpha
    if (alpha is None or not np.isclose(source.header["BACKSCAL"], alpha, rtol=1e-7, atol=0)
            or background.header["BACKSCAL"] != 1):
        raise ValueError("WXT event scaling differs from the pointing exposure-map ratio")
    on, off = (count_windows(ev, "PI", channels, windows, t0) for ev in (source, background))
    result = spectral_lags(
        on, time_edges=time_edges, bands=actual, exposure=(windows[:, 1] - windows[:, 0]) * u.s,
        off_counts=off, alpha=alpha, max_lag=max_lag, reference=reference,
        n_simulations=n_simulations, seed=seed,
    )
    result.bands["channels"] = channels
    result.bands["requested"] = u.Quantity(bands).to(u.keV)
    result.pairs.meta.update(
        instrument="WXT", detector=source.header["DETNAM"], obsid=str(source.header["OBS_ID"]),
        t0_met_s=t0, t0_source=pointing.duration["t0"].get("source"),
        **{k: str(products[k]) for k in ("source_event", "background_event", "rmf")},
    )
    return result
