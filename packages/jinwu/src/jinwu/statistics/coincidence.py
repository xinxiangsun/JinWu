"""Independent trials, empirical background calibration and coincidence statistics."""

import astropy.units as u
import numpy as np
from astropy.table import Table


def fraction_upper_limit(efficiencies, *, confidence=0.9):
    """Uniform-prior fraction quantile for independent nulls and fixed efficiencies.

    Conditional likelihood product(1 - fraction * efficiency). Assumes no
    false positives, known class membership of triggers and no detections.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    e = np.asarray(efficiencies, float)
    if not 0 < confidence < 1 or e.ndim != 1 or not e.size or not np.all((e >= 0) & (e <= 1)):
        raise ValueError("invalid efficiencies or confidence")

    def integral(f):
        return quad(lambda x: np.prod(1 - x * e), 0, f)[0]

    norm = integral(1)
    if not norm > 0:
        raise ValueError("posterior integral underflow")
    return brentq(lambda f: integral(f) / norm - confidence, 0, 1)


def time_slide_test(search, offsets):
    """Global empirical p-value using maximum scores from independent matched trials.

    search(time_shift) reruns the full selection and returns finite scores over
    all targets, templates and windows. Use only comparable live backgrounds.
    """
    shifts = offsets.to_value(u.s)
    if (
        shifts.ndim != 1
        or not shifts.size
        or not np.isfinite(shifts).all()
        or 0 in shifts
        or len(set(shifts)) != len(shifts)
    ):
        raise ValueError("need distinct finite nonzero background offsets")
    scores = []
    for shift in np.r_[0, shifts]:
        values = np.asarray(search(shift * u.s), float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite search score")
        scores.append(values.max(initial=-np.inf))
    return (
        np.count_nonzero(np.array(scores) >= scores[0]) / len(scores),
        Table(dict(shift_s=np.r_[0, shifts], maximum=scores)),
    )


def coincidence_ratio(density, *, delay_pdf, background_pdf, prior_density=None):
    """Point-source common-origin overlap for independent time and position priors.

    Supply GW density per sr or Mpc³ and matching common prior density
    (default isotropic 1/4π per sr). Time PDFs have inverse time units.
    Does not include origin rates or terrestrial noise odds (Ashton et al. 2018).
    """
    if prior_density is None:
        prior_density = 1 / (4 * np.pi * u.sr)
    if not (density.unit.is_equivalent(u.sr**-1) or density.unit.is_equivalent(u.Mpc**-3)):
        raise ValueError("expected angular or volume probability density")
    p, q = delay_pdf.to_value(u.Hz), background_pdf.to_value(u.Hz)
    v, w = density.value, prior_density.to_value(density.unit)
    for x in (p, q, v, w):
        if not np.all(np.isfinite(x) & (x >= 0)):
            raise ValueError("invalid probability density")
    if np.any(q == 0) or np.any(w == 0):
        raise ValueError("zero reference density")
    return (p / q) * (v / w)
