"""Fit physical temporal models to independently generated EP light curves."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


LIGHTCURVE_MODELS = ("powerlaw", "broken_powerlaw", "smoothly_broken_powerlaw")


def _read_curve(source, observable, reference_ep_s, reference_utc, band_keV):
    """Read bins as start, stop, value, lower error, upper error and exposure."""
    from jinwu.core.products import load_net_lightcurve

    meta = {"time_reference_utc": reference_utc, "observer_band_keV": band_keV}
    gtis = None
    upper_limits = []
    invalid_profiles = 0
    if source.suffix == ".json":
        if observable != "flux":
            raise ValueError("TA flux JSON requires observable='flux'")
        rows = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("Expected a TA flux row list")
        anchors = {(r["time_reference"], r["t0_utc"]) for r in rows}
        bands = {tuple(r["flux_band_keV"]) for r in rows}
        if len(anchors) > 1 or any(key != "seconds_since_t0" or not utc for key, utc in anchors):
            raise ValueError("TA rows require one shared UTC T0")
        if len(bands) > 1 or any(
            (r["flux_kind"], r["flux_frame"], r["flux_unit"]) !=
            ("unabsorbed", "observer", "erg cm^-2 s^-1") for r in rows
        ):
            raise ValueError("TA rows require a common observer-frame unabsorbed flux band and units")
        if anchors:
            meta["time_reference_utc"] = next(iter(anchors))[1]
            meta["t0_source"] = rows[0].get("t0_source")
        if bands:
            meta["observer_band_keV"] = next(iter(bands))
        bins = []
        for row in rows:
            start, stop, value = (row[key] for key in ("t_start", "t_stop", "flux"))
            if row["is_upper_limit"]:
                upper_limits.append((start, stop, value))
            elif row.get("error_status") not in {None, "ok"}:
                invalid_profiles += 1
            else:
                bins.append((start, stop, value, row["error_minus"], row["error_plus"],
                             row.get("exposure_s", stop - start)))
        meta["measurement_errors"] = "Mean of the reported lower and upper profile errors"
        meta["input_error_confidences"] = sorted({
            r["confidence"] for r in rows if not r["is_upper_limit"] and r.get("confidence") is not None
        })
        meta["input_instruments"] = sorted({row["instrument"] for row in rows})
    elif source.suffix == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or ())
            rows = list(reader)
        if "arf_corrected_net_rate_ct_s" in fields or "unabsorbed_flux_erg_cm2_s" in fields:
            columns = {
                "count_rate": ("arf_corrected_net_rate_ct_s", "approx_counting_error_ct_s"),
                "flux": ("unabsorbed_flux_erg_cm2_s", "approx_counting_error_erg_cm2_s"),
            }
            value, error = columns[observable]
            if not {value, error, "start_s", "stop_s", "exposure_s"} <= fields:
                raise ValueError(f"Missing {observable} columns in {source}")
            bins = [(r["start_s"], r["stop_s"], r[value], r[error], r[error], r["exposure_s"]) for r in rows]
            meta["measurement_errors"] = "Approximate counting errors conditional on the supplied calibration"
            summary_path = source.with_name("products.json")
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                meta.update(time_reference_utc=summary["t0_utc"], t0_source="Larry T100 start",
                            observer_band_keV=summary["observer_band_keV"])
                if observable == "flux":
                    meta["calibration"] = summary["calibration"]
                source_pha = (source.parent / "T100" /
                              Path(summary["t100"]["input_files"]["source_pha"]).name)
                if source_pha.is_file():
                    from astropy.io import fits
                    from jinwu.core.time import Time

                    gti = fits.getdata(source_pha, "GTI")
                    gtis = np.column_stack((gti["START"], gti["STOP"]))
                    gtis -= float(Time(summary["t0_utc"], scale="utc").ep)
                    gtis[np.abs(gtis) < 1e-6] = 0.
                    meta["gti_source"] = str(source_pha)
        elif observable == "count_rate" and {"time", "bin_width", "fractional_exposure",
                                              "net_rate", "net_error"} <= fields:
            if source.with_suffix(".ecsv").is_file():
                return _read_curve(source.with_suffix(".ecsv"), observable,
                                   reference_ep_s, reference_utc, band_keV)
            if reference_ep_s is not None:
                raise ValueError("Use ECSV or FITS to rebase count curves with EP MET and TIMEZERO")
            bins = [(float(r["time"]) - float(r["bin_width"]) / 2,
                     float(r["time"]) + float(r["bin_width"]) / 2,
                     r["net_rate"], r["net_error"], r["net_error"],
                     float(r["fractional_exposure"]) * float(r["bin_width"])) for r in rows]
            meta["measurement_errors"] = "Propagated count-rate errors"
            meta["t0_source"] = "supplied CSV time coordinate"
        else:
            raise ValueError(f"Unsupported {observable} light-curve columns in {source}")
    elif source.suffix in {".ecsv", ".fits"} and observable == "count_rate":
        curve = load_net_lightcurve(source)
        start = curve.time - curve.bin_width / 2
        earliest = float(np.min(start)) + curve.timezero if start.size else 0.0
        if reference_ep_s is None:
            reference_ep_s = curve.timezero or earliest
            meta["t0_source"] = "TIMEZERO" if curve.timezero else "first bin start"
        else:
            meta["t0_source"] = "supplied EP MET"
        meta["time_reference_ep_s"] = reference_ep_s
        start -= reference_ep_s - curve.timezero
        bins = np.column_stack((start, start + curve.bin_width, curve.net_rate, curve.net_error,
                                curve.net_error, curve.bin_width * curve.fractional_exposure))
        meta["measurement_errors"] = "Propagated count-rate errors"
        source_pha = source.with_name("source.pha")
        if source_pha.is_file():
            from astropy.io import fits

            gti = fits.getdata(source_pha, "GTI")
            gtis = np.column_stack((gti["START"], gti["STOP"])) - reference_ep_s
            meta["gti_source"] = str(source_pha)
    else:
        raise ValueError(f"Unsupported {observable} light-curve source {source}")
    meta["input_table"] = str(source)
    if band_keV is not None and not np.allclose(band_keV, meta["observer_band_keV"], rtol=0, atol=1e-6):
        raise ValueError("Requested band disagrees with the light-curve product")
    return np.asarray(bins, dtype=float).reshape(-1, 6), gtis, upper_limits, invalid_profiles, meta


def _power_mean(lo, hi, index, reference):
    """Mean of (t / reference)**index over positive-width intervals."""
    exponent = float(np.asarray(index).item()) + 1
    if abs(exponent) < 1e-8:
        return reference * np.log(hi / lo) / (hi - lo)
    fraction = np.ones_like(lo)
    positive = lo > 0
    fraction[positive] = -np.expm1(exponent * np.log(lo[positive] / hi[positive]))
    return reference * np.power(hi / reference, exponent) * fraction / (exponent * (hi - lo))


def _model_fit(model_name, data, intervals, owners, scale):
    from astropy.modeling import Fittable1DModel, Parameter
    from jinwu.core.fit import (
        BrokenPowerLawModel, LightcurveFitter, PowerLawModel, SmoothlyBrokenPowerLawModel,
    )

    start, stop, value, err_lo, err_hi, _ = data.T
    center = (start + stop) / 2
    lo, hi = intervals.T
    duration = hi - lo
    exposure = np.bincount(owners, weights=duration)
    coords = np.arange(len(value), dtype=float)
    fitter = LightcurveFitter((coords, value / scale, (err_lo + err_hi) / (2 * scale)))
    reference = float(np.exp(np.mean(np.log(center))))
    early_floor = -0.95 if np.any(lo == 0) else -8.0
    norm = float(np.clip(np.median(value / scale), 0.05, 5))

    def combine(values, bins):
        return (np.bincount(owners, weights=values * duration) / exposure)[bins.astype(int)]

    if model_name == "powerlaw":
        class Averaged(Fittable1DModel):
            norm = Parameter(default=1.0)
            index = Parameter(default=-0.5)

            @staticmethod
            def evaluate(bins, norm, index):
                return norm * combine(_power_mean(lo, hi, index, reference), bins)

        lower, upper = [0., early_floor], [np.inf, 8.]
        guesses = [[norm, max(early_floor + 0.01, slope)] for slope in (-2., -0.5, 0.5)]
        continuous = lambda time, norm, index: PowerLawModel.evaluate(time, norm, index, reference)
        formula = "norm * (t / reference_s)**index"
    else:
        breaks = np.unique(center)[[1, -2]]
        lower = [0., early_floor, -8., float(breaks[0])]
        upper = [np.inf, 8., 8., float(breaks[1])]
        slopes = ((-0.4, -2.0), (0.5, -0.4), (-0.8, 0.5), (2.0, -2.0))
        guesses = [[norm, early, late, t_break] for (early, late) in slopes
                   for t_break in np.geomspace(*breaks, num=7)[1:-1]]
        if model_name == "broken_powerlaw":
            class Averaged(Fittable1DModel):
                norm = Parameter(default=1.0)
                index1 = Parameter(default=-0.5)
                index2 = Parameter(default=-2.)
                t_break = Parameter(default=100.)

                @staticmethod
                def evaluate(bins, norm, index1, index2, t_break):
                    left, right = lo < t_break, hi > t_break
                    area = np.zeros_like(lo)
                    end = np.minimum(hi[left], t_break)
                    area[left] = _power_mean(lo[left], end, index1, t_break) * (end - lo[left])
                    begin = np.maximum(lo[right], t_break)
                    area[right] += _power_mean(begin, hi[right], index2, t_break) * (hi[right] - begin)
                    return norm * combine(area / duration, bins)

            continuous = BrokenPowerLawModel.evaluate
            formula = "norm * (t / t_break)**index1 before the break and **index2 after it"
        else:
            # A positive smoothness in the existing JinWu model describes a
            # steepening. Fit a positive slope change to keep the indices ordered.
            nodes, weights = np.polynomial.legendre.leggauss(32)
            unit_nodes = (nodes + 1) / 2
            regular = lo > 0
            logs_lo = np.log(lo[regular])
            log_width = np.log(hi[regular]) - logs_lo
            regular_nodes = np.exp(logs_lo[:, None] + log_width[:, None] * unit_nodes)
            regular_weights = log_width[:, None] * regular_nodes / duration[regular, None]

            class Averaged(Fittable1DModel):
                norm = Parameter(default=1.0)
                index1 = Parameter(default=-0.5)
                steepening = Parameter(default=1.5)
                t_break = Parameter(default=100.)

                @staticmethod
                def evaluate(bins, norm, index1, steepening, t_break):
                    power = 1 / (1 + index1) if not np.all(regular) else 1.0
                    values = np.empty_like(lo)
                    values[regular] = (SmoothlyBrokenPowerLawModel.evaluate(
                        regular_nodes, norm, index1, index1 - steepening, t_break, 1.)
                        * regular_weights) @ (weights / 2)
                    # For an interval touching T0, integrate the early power law
                    # analytically via t = hi*u**(1/(1+index1)).
                    ratio = (hi[~regular, None] / t_break) * unit_nodes**power
                    values[~regular] = (norm * power * (hi[~regular] / t_break)**index1
                                        * ((1. / (1. + ratio**steepening)) @ (weights / 2)))
                    return combine(values, bins)

            lower[2], upper[2] = 0., 16.
            guesses = [[a, b, b - c, d] for a, b, c, d in guesses if b > c]
            continuous = lambda time, norm, index1, steepening, t_break: (
                SmoothlyBrokenPowerLawModel.evaluate(time, norm, index1, index1 - steepening, t_break, 1.))
            formula = "norm / ((t / t_break)**(-index1) + (t / t_break)**(-index2)); index2 = index1 - steepening"

    candidates = [
        fitter.fit(Averaged, p0=guess, bounds=(lower, upper), param_names=Averaged.param_names,
                   fitter_method="trf", absolute_sigma=True, maxiter=500, acc=1e-9)
        for guess in guesses
    ]
    converged = [result for result in candidates if result.success]
    if not converged:
        return None, {"optimizer_messages": sorted({r.message for r in candidates})}, None
    best = min(converged, key=lambda result: result.chisq)
    hit = np.isclose(best.params, lower, rtol=1e-5, atol=1e-7)
    hit |= np.isclose(best.params, upper, rtol=1e-5, atol=1e-7)
    covariance = best.covariance
    uncertainty_ok = covariance is not None and np.all(np.isfinite(covariance)) and np.all(best.errors > 0)
    if uncertainty_ok:
        correlation = covariance / np.outer(best.errors, best.errors)
        uncertainty_ok = np.linalg.matrix_rank(correlation, tol=1e-9) == len(best.params)
    transform = np.eye(len(best.params))
    transform[0, 0] = scale
    names = list(best.param_names)
    if model_name == "smoothly_broken_powerlaw":
        transform[2, 1:3] = [1., -1.]
        names[2] = "index2"
    params = dict(zip(names, transform @ best.params, strict=True))
    params = {name: {"value": float(value), "error_1sigma": None} for name, value in params.items()}
    if uncertainty_ok:
        covariance = transform @ covariance @ transform.T
        for parameter, error in zip(params.values(), np.sqrt(np.diag(covariance)), strict=True):
            parameter["error_1sigma"] = float(error)
    if model_name == "powerlaw":
        params["reference_s"] = {"value": reference, "fixed": True}
    elif model_name == "smoothly_broken_powerlaw":
        params["smoothness"] = {"value": 1.0, "fixed": True}
        params["value_at_break"] = {"value": params["norm"]["value"] / 2, "derived": True}
    result = {
        "parameters": params, "covariance_parameter_order": names,
        "covariance": covariance.tolist() if uncertainty_ok else None,
        "bounds": {name: [float(a), float(b) if np.isfinite(b) else None]
                   for name, a, b in zip(best.param_names, lower, upper, strict=True)},
        "boundary_parameters": [name for name, at_bound in zip(best.param_names, hit) if at_bound],
        "chi_square": float(best.chisq), "dof": int(best.dof),
        "reduced_chi_square": float(best.reduced_chisq), "converged_starts": len(converged),
        "attempted_starts": len(candidates), "optimizer_message": best.message, "formula": formula,
    }
    return best.fitted_curve * scale, result, lambda t: continuous(t, *best.params) * scale


def _write_products(output, data, prediction, limits, result, evaluate):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    start, stop, value, err_lo, err_hi, exposure = data.T
    center = (start + stop) / 2
    sigma = (err_lo + err_hi) / 2
    table = np.column_stack((start, stop, center, exposure, value, err_lo, err_hi, sigma,
                             prediction, value - prediction, (value - prediction) / sigma))
    np.savetxt(output / "predictions.csv", table, delimiter=",", comments="", fmt="%.12g",
               header="start_s,stop_s,time_s,exposure_s,value,error_minus,error_plus,sigma,model_bin_mean,residual,pull")
    figure = Figure(figsize=(8., 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.errorbar(center, value, xerr=(stop - start) / 2, yerr=(err_lo, err_hi), fmt=".",
                color="#146579", alpha=0.75, label="Fitted measurements")
    ax.scatter(center, prediction, marker="_", color="#ad472c", label="Model bin means")
    bounds = np.geomspace(max(center.min() / 4, start.min()), stop.max(), 300)
    ax.plot(bounds, evaluate(bounds), lw=1.25, color="#ad472c", label="Temporal model")
    if limits:
        left, right, upper = np.asarray(limits, dtype=float).T
        center_limits = (left + right) / 2
        valid = np.isfinite(center_limits) & (center_limits > 0) & np.isfinite(upper) & (upper > 0)
        if np.any(valid):
            ax.errorbar(center_limits[valid], upper[valid], yerr=0.22 * upper[valid],
                        uplims=True, fmt="none", color="0.45", label="Upper limits excluded from fit")
    if np.all(value > err_lo):
        ax.set_yscale("log")
    else:
        ax.set_yscale("symlog", linthresh=float(np.median(sigma)))
    reference = result.get("time_reference_utc")
    ax.set(xscale="log", xlabel=f"Observer time since {reference} UTC (s)" if reference else
           "Observer time since fit reference (s)", ylabel=result["unit"])
    ax.legend(frameon=False)
    figure.savefig(output / "fit.png", dpi=180)


def fit_daily_lightcurve(source, output, *, model, observable, time_min_s=None, time_max_s=None,
                         band_keV=None, time_reference_ep_s=None, time_reference_utc=None):
    """Fit a daily EP product and save the JSON result, bin predictions and PNG.

    Time selection is in observer seconds since the product's reference time
    or the supplied EP MET for count tables. Only whole bins enter the fit.
    Band limits, when supplied, are the observer-frame values in keV.
    """
    if model not in LIGHTCURVE_MODELS or observable not in {"count_rate", "flux"}:
        raise ValueError(f"Expected a model in {LIGHTCURVE_MODELS} and observable count_rate or flux")
    for name, value in (("time_min_s", time_min_s), ("time_max_s", time_max_s),
                        ("time_reference_ep_s", time_reference_ep_s)):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if time_min_s is not None and time_max_s is not None and time_min_s >= time_max_s:
        raise ValueError("time_min_s must be smaller than time_max_s")
    if band_keV is not None and (len(band_keV) != 2 or not np.all(np.isfinite(band_keV))
                                 or not 0 < band_keV[0] < band_keV[1]):
        raise ValueError("band_keV requires positive increasing limits")
    source, output = (Path(item).expanduser().resolve() for item in (source, output))
    result = {
        "source": str(source), "model": model, "observable": observable,
        "unit": "ct s^-1" if observable == "count_rate" else "erg cm^-2 s^-1",
        "time_frame": "observer", "time_selection_s": [time_min_s, time_max_s],
        "statistic": "Weighted Gaussian least squares in the supplied linear observable",
        "parameter_error_method": "Local covariance using absolute measurement errors (1 sigma)",
        "index_convention": "Positive index rises, negative index decays",
        "upper_limit_policy": "Excluded from the fit",
        "fit_scope": "Conditional on measured errors, input calibration, and independent bins",
        "products": {"summary": str(output / "fit.json")},
    }
    if not source.is_file():
        result.update(status="source_missing", reason="No light-curve source file")
    else:
        data, gtis, limits, invalid_profiles, meta = _read_curve(
            source, observable, time_reference_ep_s, time_reference_utc, band_keV)
        result.update(meta)
        exclusions = Counter(upper_limits=len(limits), invalid_error_profiles=invalid_profiles)
        selected = []
        for i, (start, stop, value, lo, hi, exposure) in enumerate(data):
            if not np.all(np.isfinite([start, stop, exposure])) or stop <= start or exposure <= 0:
                exclusions["invalid_time_or_no_exposure"] += 1
            elif start < -1e-6 or (time_min_s is not None and start < time_min_s - 1e-6) or (
                time_max_s is not None and stop > time_max_s + 1e-6
            ):
                exclusions["outside_fit_window"] += 1
            elif not np.all(np.isfinite([value, lo, hi])) or min(lo, hi) <= 0:
                exclusions["invalid_measurement_or_error"] += 1
            else:
                selected.append(i)
        data = data[selected]
        data[:, 0] = np.maximum(data[:, 0], 0.0)
        data = data[np.argsort(data[:, 0] + data[:, 1], kind="stable")]
        result.update(excluded_bins=dict(exclusions), fitted_bins=len(data))
        n_params = 2 if model == "powerlaw" else 4
        enough_times = len(np.unique((data[:, 0] + data[:, 1]) / 2)) > n_params
        if not enough_times:
            result.update(status="insufficient_data", reason=f"Model requires at least {n_params + 1} distinct usable bin times")
        elif not np.any(data[:, 2] > 0):
            result.update(status="insufficient_data", reason="No positive measurements to constrain a positive model")
        else:
            intervals, owners, approximated = [], [], 0
            for i, (start, stop, _, _, _, exposure) in enumerate(data):
                live = np.array([[start, stop]])
                if gtis is not None:
                    live = np.column_stack((np.maximum(gtis[:, 0], start), np.minimum(gtis[:, 1], stop)))
                    live = live[live[:, 1] > live[:, 0]]
                    if not np.isclose(np.diff(live).sum(), exposure, rtol=1e-6, atol=5e-6):
                        raise ValueError("Binned exposure disagrees with input good-time intervals")
                elif not np.isclose(stop - start, exposure, rtol=1e-6, atol=5e-6):
                    approximated += 1
                intervals.extend(live)
                owners.extend([i] * len(live))
            scale = float(np.median(np.maximum(np.abs(data[:, 2]), (data[:, 3] + data[:, 4]) / 2)))
            prediction, fit, evaluate = _model_fit(model, data, np.asarray(intervals),
                                                  np.asarray(owners), scale)
            result.update(fit, fitted_window_s=[float(data[:, 0].min()), float(data[:, 1].max())],
                          partial_bins_assuming_uniform_exposure=approximated,
                          prediction_method="Temporal model averaged over live intervals where provided; otherwise over the bin")
            if prediction is None:
                result["status"] = "fit_failed"
            else:
                reasons = []
                if fit["boundary_parameters"]:
                    reasons.append("Parameters reached fitted bounds")
                if fit["covariance"] is None:
                    reasons.append("Local covariance could not constrain all parameters")
                if approximated:
                    reasons.append("Partial-exposure bins lack intra-bin GTIs")
                if observable == "count_rate" or "calibration" in result:
                    reasons.append("Propagated counting errors give a Gaussian approximation")
                if any(not np.isclose(c, 0.682689492137, atol=1e-4)
                       for c in result.get("input_error_confidences", [])):
                    reasons.append("Input flux errors include confidence levels other than 1 sigma")
                if result.get("calibration", {}).get("status") == "requires_review":
                    reasons.append("Input flux calibration requires review")
                result.update(status="requires_review" if reasons else "completed", review_reasons=reasons)
    output.mkdir(parents=True, exist_ok=False)
    if result["status"] in {"completed", "requires_review"}:
        _write_products(output, data, prediction, limits, result, evaluate)
        result["products"].update(predictions=str(output / "predictions.csv"), plot=str(output / "fit.png"))
    (output / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
