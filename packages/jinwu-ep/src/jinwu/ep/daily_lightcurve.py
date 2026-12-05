"""Fit physical temporal models to independently generated EP light curves."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from jinwu.timing.temporal_fit import (
    LIGHTCURVE_MODELS,
    fit_binned_lightcurve,
    save_binned_lightcurve_fit,
)


def _read_curve(source, observable, reference_ep_s, reference_utc, band_keV):
    """Read bins as start, stop, value, lower error, upper error and exposure."""
    from jinwu.workflows.products import load_net_lightcurve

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
                    from jinwu.time import Time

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
        net = curve.as_lightcurve(path=source, reference_time=reference_ep_s)
        bins = np.column_stack((net.bin_lo, net.bin_hi, net.rate, net.rate_err, net.rate_err, net.bin_exposure))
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
        fit = fit_binned_lightcurve(
            data, model=model, time_min_s=time_min_s, time_max_s=time_max_s,
            gtis=gtis, upper_limits=limits, invalid_error_profiles=invalid_profiles,
        )
        result.update(fit.summary)
        if fit.predictions is not None:
            reasons = result["review_reasons"].copy()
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
        reference = result.get("time_reference_utc")
        xlabel = (f"Observer time since {reference} UTC (s)" if reference
                  else "Observer time since fit reference (s)")
        save_binned_lightcurve_fit(
            fit, output, xlabel=xlabel, ylabel=result["unit"], limits=limits, log_axes=observable == "flux",
        )
        result["products"].update(predictions=str(output / "predictions.csv"), plot=str(output / "fit.png"))
    (output / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
