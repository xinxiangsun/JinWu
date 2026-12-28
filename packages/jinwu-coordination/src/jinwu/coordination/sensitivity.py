"""Directional limits and recovered injection summaries for any sky localization."""

import numpy as np
from astropy.table import Table


def limit_map(sky, observations, *, model, instrument_config, interval, energy_band, seed=0):
    """Evaluate JinWu response-aware upper limits for native UNIQ cells.

    observations maps UNIQ to prepared observations with direction-specific
    responses or unit counts. Band in keV, interval in instrument seconds.
    Unprovided cells remain unmeasured. Return a FITS-ready partial table.
    """
    from jinwu.spectral.upperlimit import estimate_upper_limit

    if not np.isclose(sky.total_probability, 1.0):
        raise ValueError("normalized sky map required")
    indices = {int(k): i for i, k in enumerate(sky.uniq) if k in observations}
    if not observations or not set(observations) <= indices.keys():
        raise ValueError("supply observations keyed by native map UNIQ")
    rng = np.random.default_rng(seed)
    rows = []
    for cell, obs in observations.items():
        local_seed = int(rng.integers(2**31))
        result = estimate_upper_limit(
            obs,
            model=model,
            instrument_config=instrument_config,
            interval=interval,
            energy_band=energy_band,
            seed=local_seed,
            plots=False,
        )
        b = result.observed_upper_bound
        if b is None or b.flux_upper is None or not np.isfinite(b.flux_upper) or not b.flux_unit:
            raise ValueError(f"no usable flux conversion at UNIQ {cell}")
        power = result.detection_sensitivity
        rows.append(
            (
                cell,
                sky.pixel_probability[indices[cell]],
                b.flux_upper,
                b.flux_unit,
                b.level.confidence,
                b.construction,
                b.calibration_status,
                b.status,
                local_seed,
                power.flux if power and power.flux is not None else np.nan,
                power.flux_unit if power and power.flux_unit else "",
                power.status if power else "not_run",
                power.target_power if power else np.nan,
                " | ".join(result.warnings),
            )
        )
    t = Table(
        rows=rows,
        names="UNIQ probability flux_ul unit confidence construction calibration status seed sensitivity sensitivity_unit sensitivity_status target_power warnings".split(),
    )
    t.meta.update(
        INSTRUME=result.instrument,
        MODEL=result.model_name,
        EMIN=float(energy_band[0]),
        EMAX=float(energy_band[1]),
        TSTART=float(interval[0]),
        TSTOP=float(interval[1]),
        SKYMAP=str(sky.source),
    )
    return t


def detection_probability(sky, recovered):
    """Average injections over the full GW posterior, returning efficiency and sampled mass.

    Each supplied UNIQ maps to independent boolean recoveries drawn conditionally
    on that pixel (including distance). Omitted cells mean *known zero* efficiency.
    """
    if not np.isclose(sky.total_probability, 1.0):
        raise ValueError("normalized sky map required")
    if not recovered or not np.isin(list(recovered), sky.uniq).all():
        raise ValueError("supply recovery arrays by native UNIQ")
    p = mass = 0.0
    for key, weight in zip(sky.uniq, sky.pixel_probability):
        if key in recovered:
            trials = np.asarray(recovered[key])
            if trials.dtype != bool or trials.ndim != 1 or not trials.size:
                raise ValueError("expected nonempty boolean trials")
            mass += weight
            p += weight * trials.mean()
    return float(p), float(mass)
