"""Per-pulse measurements on matched time samples. No smoothing or rebinning."""
from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from jinwu.utils._units import _values


def _times(time):
    t = _values(time, u.s, "time")
    if t.ndim != 1 or len(t) < 3 or np.any(np.diff(t) <= 0):
        raise ValueError("Supply at least three finite increasing sample times")
    return t


@dataclass(frozen=True)
class PulseShape:
    """Peak and half-maximum crossings. An unobserved crossing gives None."""
    peak_time: u.Quantity
    peak_value: float | u.Quantity
    rise_time: u.Quantity | None
    decay_time: u.Quantity | None
    fwhm: u.Quantity | None
    asymmetry: float | None
    status: str


def pulse_shape(time, intensity, *, baseline=0., peak_index=None, max_gap=None):
    """Measure an isolated pulse above an explicit constant or sampled baseline.

    Supply sample centers in seconds and rates or fluxes (same units as the
    baseline). Use background-subtracted data for the default zero baseline.
    Locate the nearest half-height crossings by linear interpolation. Times
    are measured from half maximum to the sampled peak and back. Asymmetry
    is (decay - rise) / FWHM, positive for slower decay. The middle of a
    flat top defines its time. Separate equal maxima need a peak_index.
    Set max_gap in seconds to suppress interpolation across gaps. Sampling
    and measurement uncertainties are not included.
    """
    t = _times(time)
    if np.ma.is_masked(intensity) or np.ma.is_masked(baseline):
        raise ValueError("Split the pulse at missing measurements")
    y = u.Quantity(intensity, dtype=float)
    if y.shape != t.shape:
        raise ValueError("Supply one intensity per time")
    net = np.asarray(y) - _values(baseline, y.unit, "baseline")
    if net.shape != t.shape or not np.all(np.isfinite(net)):
        raise ValueError("Expected matching finite measurements and baseline")
    gap = np.inf
    if max_gap is not None:
        gap = u.Quantity(max_gap, u.s).value
        if np.ndim(gap) or not np.isfinite(gap) or gap <= 0:
            raise ValueError("max_gap must be finite and positive")
    i = np.argmax(net) if peak_index is None else peak_index
    if not isinstance(i, (int, np.integer)) or not 0 <= i < len(t) or net[i] <= 0:
        raise ValueError("Choose a positive peak above the baseline")
    left = right = i
    while left > 0 and net[left-1] == net[i]:
        left -= 1
    while right+1 < len(t) and net[right+1] == net[i]:
        right += 1
    if peak_index is None and np.count_nonzero(net == net[i]) > right-left+1:
        raise ValueError("Separate equal maxima. Select one pulse using peak_index")
    if (left and net[left-1] > net[i]) or (right+1 < len(t) and net[right+1] > net[i]):
        raise ValueError("peak_index must specify a local maximum")
    if np.any(np.diff(t[left:right+1]) > gap):
        raise ValueError("The peak spans a gap")
    peak = (t[left] + t[right]) / 2
    half = net[i] / 2

    def crossing(j, direction):
        while 0 <= (k := j + direction) < len(t):
            if abs(t[j]-t[k]) > gap:
                return None
            if net[k] <= half:
                return t[j] + (t[k]-t[j]) * (net[j]-half) / (net[j]-net[k])
            j = k
        return None

    start, stop = crossing(left, -1), crossing(right, 1)
    rise = (peak-start)*u.s if start is not None else None
    decay = (stop-peak)*u.s if stop is not None else None
    width = asymmetry = None
    if rise is not None and decay is not None:
        width = rise + decay
        asymmetry = float((decay-rise)/width)
    value = net[i] * y.unit if getattr(intensity, "unit", None) is not None else float(net[i])
    return PulseShape(peak*u.s, value, rise, decay, width, asymmetry,
                      "measured" if width is not None else "incomplete")


@dataclass(frozen=True)
class SpectralEvolution:
    """Evolution label, median Spearman coefficients and fractions of input draws."""
    label: str
    rho_time: float
    rho_intensity: float
    rho_photon: float | None
    threshold: float
    confidence: float
    fractions: dict[str, float]
    mode: str
    n_bins: int


def classify_spectral_evolution(time, epeak, intensity, *, photon_flux=None,
                                confidence=.95, min_fraction=.8):
    """Screen matched spectral bins for hard-to-soft or intensity tracking.

    Supply ordered times (s), positive spectral peaks (keV), energy flux
    and optionally photon flux. A consistent unit per light curve suffices.
    Use matched detections only. Equal-weight paired draws of shape
    (draw, bin) are also supported. A 1D measurement can be shared across
    draws. Never shuffle Epeak and intensity samples independently.

    With both fluxes the decision follows Yu et al. (2016), section 5.4.
    Require a Spearman magnitude above 0.5 and a two-sided Fisher-z
    interval excluding zero. A single intensity (e.g. a count-rate proxy)
    tests only the available correlation. Fewer than six bins, undefined
    correlations and conflicting trends are ambiguous. For multiple draws,
    require at least min_fraction agreeing labels. This fraction is not a
    significance. The Fisher interval is approximate, especially with ties,
    small samples or correlated time bins.
    """
    t = _times(time)
    if not 0 < confidence < 1 or not .5 < min_fraction <= 1:
        raise ValueError("Use 0 < confidence < 1 and .5 < min_fraction <= 1")
    ep = _values(epeak, u.keV, "epeak", positive=True)
    arrays = [ep, intensity]
    if photon_flux is not None:
        arrays.append(photon_flux)
    for a in arrays:
        if (np.ma.is_masked(a) or np.ndim(a) not in (1, 2) or not np.size(a)
                or np.shape(a)[-1] != len(t) or not np.all(np.isfinite(a))):
            raise ValueError("Expected one finite detection per bin in every draw")

    def ranks(a):
        r = rankdata(np.atleast_2d(np.asarray(a, dtype=float)), axis=1)
        r -= r.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(r, axis=1, keepdims=True)
        return r / np.where(norm == 0, np.nan, norm)

    re = ranks(ep)
    correlations = [np.clip((re * ranks(a)).sum(axis=1), -1., 1.) for a in [t, *arrays[1:]]]
    rt, ri, *ph = np.broadcast_arrays(*correlations)
    strongest = np.maximum(ri, ph[0]) if ph else ri
    # Fisher interval excludes zero iff |rho| > tanh(z_crit / sqrt(n-3)).
    cut = max(.5, np.tanh(-ndtri((1-confidence)/2) / np.sqrt(len(t)-3))) if len(t) >= 6 else 1.
    valid = np.isfinite(rt) & np.isfinite(strongest)
    # Endpoints at the threshold can round a few ulps either way.
    decreasing = rt < -cut - 1e-14
    coupled = strongest > cut + 1e-14
    soft = valid & decreasing & ~coupled
    tracking = valid & coupled & ~decreasing
    fractions = {"hard_to_soft": float(soft.mean()), "intensity_tracking": float(tracking.mean()),
                 "ambiguous": float((~(soft | tracking)).mean())}
    label = max(fractions, key=fractions.get)
    return SpectralEvolution(
        label if fractions[label] >= min_fraction else "ambiguous",
        float(np.median(rt)), float(np.median(ri)), float(np.median(ph[0])) if ph else None,
        float(cut), float(confidence), fractions, "yu2016" if ph else "single_intensity", len(t),
    )
