"""Load and configure prepared spectra and linked models in PyXspec."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from jinwu.ogip.channels import energy_channel_mask
from jinwu.spectral.parameters import _prepared_spectrum_key

if TYPE_CHECKING:
    from jinwu.spectral.spectrum_prep import PreparedSpectrum


def _checked_prepared_parameter_value(parameter, value: float, bounds: tuple[float, float] | None = None) -> float:
    """Reject a nonfinite initial value or one outside the XSPEC hard limits."""
    if bounds is None:
        current = parameter.values
        if isinstance(current, (tuple, list, np.ndarray)) and len(current) == 6:
            bounds = current[2], current[5]
    if not math.isfinite(value) or (bounds is not None and not bounds[0] <= value <= bounds[1]):
        limits = f" within [{bounds[0]:g}, {bounds[1]:g}]" if bounds is not None else ""
        raise ValueError(f"XSPEC parameter {parameter.name!r} requires a finite initial value{limits}; got {value:g}")
    return value


def _set_prepared_parameter_bounds(parameter, value: float, lower: float, upper: float) -> None:
    """Set and verify a prepared parameter's initial value and hard/soft limits."""
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError(f"XSPEC parameter {parameter.name!r} requires finite ordered limits; got [{lower:g}, {upper:g}]")
    _checked_prepared_parameter_value(parameter, value, (lower, upper))
    if len(parameter.values) != 6:
        parameter.values[0] = value
        parameter.min = lower
        parameter.max = upper
        return
    parameter.values = f"{value},,{lower},{lower},{upper},{upper}"
    current, _, hard_low, soft_low, soft_high, hard_high = parameter.values
    if not all(math.isclose(actual, expected, rel_tol=1e-6) for actual, expected in (
        (current, value), (hard_low, lower), (soft_low, lower), (soft_high, upper), (hard_high, upper),
    )):
        raise RuntimeError(f"XSPEC did not apply the initial value and limits for {parameter.name!r}")


def _freeze_prepared_parameters(model, frozen_parameters: Mapping[str, float] | None) -> None:
    """Set and freeze named XSPEC parameters on a prepared model.

    Keys use the stable ``component.parameter`` spelling exposed by
    :func:`_xspec_chain_parameters`, for example ``powerlaw.PhoIndex``.  The
    helper deliberately rejects unknown or ambiguous names so an upper-limit
    calculation cannot silently profile the wrong parameter.
    """
    if not frozen_parameters:
        return
    components = {
        str(component_name).lower(): getattr(model, component_name)
        for component_name in getattr(model, "componentNames", ())
    }
    for key, value in frozen_parameters.items():
        name = str(key).strip()
        if "." not in name:
            raise ValueError(
                f"frozen parameter {name!r} must use 'component.parameter' spelling"
            )
        component_name, parameter_name = (part.strip() for part in name.split(".", 1))
        component = components.get(component_name.lower())
        if component is None:
            raise ValueError(f"unknown XSPEC model component in frozen parameter {name!r}")
        parameter_names = {
            str(candidate).lower(): str(candidate)
            for candidate in getattr(component, "parameterNames", ())
        }
        actual_name = parameter_names.get(parameter_name.lower())
        if actual_name is None or not hasattr(component, actual_name):
            raise ValueError(f"unknown XSPEC model parameter {name!r}")
        try:
            resolved = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"frozen parameter {name!r} must be finite") from exc
        if not math.isfinite(resolved):
            raise ValueError(f"frozen parameter {name!r} must be finite")
        parameter = getattr(component, actual_name)
        parameter.values = _checked_prepared_parameter_value(parameter, resolved)
        parameter.frozen = True


def _prepared_ztbabs_components(model) -> list[tuple[str, Any]]:
    """Return every zTBabs component, including XSPEC's suffixed duplicates."""
    names = [
        str(name)
        for name in (getattr(model, "componentNames", None) or ())
        if str(name).lower().startswith("ztbabs")
    ]
    if not names and hasattr(model, "zTBabs"):
        names = ["zTBabs"]
    return [(name, getattr(model, name)) for name in names]


def _prepared_components(model, family: str) -> list[tuple[str, Any]]:
    """Resolve repeated XSPEC components without assuming their numbered names."""
    names = [name for name in getattr(model, "componentNames", ())
             if str(name).lower().split("_")[0] == family.lower()]
    if not names and hasattr(model, family):
        names = [family]
    return [(name, getattr(model, name)) for name in names]


def _cflux_source_components(model, model_name: str) -> list[tuple[str, Any]]:
    """Resolve the additive source of one outer-absorption cflux expression.

    Support ``[foreground factors *] cflux * (source [+ source ...])``.
    Reject internal absorption/convolutions and partial-source fluxes rather
    than label their flux as the total unabsorbed source flux. Source components
    must expose a ``norm`` parameter. No physical quantities are calculated.
    """
    expression = re.sub(r"\s+", "", getattr(model, "expression", model_name))
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
    if sum(token.lower() == "cflux" for token in tokens) != 1:
        raise ValueError("Unabsorbed flux fitting requires exactly one cflux component")
    # XSPEC renders cflux*(a+b) as cflux(a+b).
    parts = re.split(r"\bcflux(?:\*|(?=\())", expression, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        raise ValueError("Use absorption*cflux*(source [+ source ...])")
    prefix, source = parts
    if (not re.fullmatch(r"(?:[A-Za-z_][A-Za-z0-9_]*\*)*", prefix)
            or not re.fullmatch(r"[A-Za-z0-9_()+]+", source)):
        raise ValueError("Use absorption*cflux*(source [+ source ...]); internal absorption "
                         "and cflux applied to only part of the source are not supported")
    depth = 0
    for character in source:
        if character == "+" and depth == 0:
            raise ValueError("Enclose the complete source sum in cflux*(source + source)")
        depth += (character == "(") - (character == ")")
    names = list(getattr(model, "componentNames", ())) or tokens
    first_source = next(i for i, token in enumerate(tokens) if token.lower() == "cflux") + 1
    components = [(name, getattr(model, name)) for name in names[first_source:]]
    if not components or any(not hasattr(component, "norm") for _, component in components):
        raise ValueError("cflux must enclose additive source components with norm; "
                         "keep all absorption to the left of cflux")
    return components


_PREPARED_PHOTON_INDEX_INITIAL = 2.0


def _configure_prepared_model(
    model,
    *,
    model_name: str,
    emin: float,
    emax: float,
    redshift: float,
    redshift_absorbers: Sequence[float] | None = None,
    galactic_nh_1e22: float | None,
    freeze_galactic_nh: bool,
    intrinsic_nh_mode: str = "free",
    flux_band_keV: tuple[float, float] | None = None,
    photon_index_max: float = 9.0,
) -> None:
    if intrinsic_nh_mode not in {"free", "zero"}:
        raise ValueError("intrinsic_nh_mode must be 'free' or 'zero'")
    photon_index_max = float(photon_index_max)
    if not math.isfinite(photon_index_max) or photon_index_max < _PREPARED_PHOTON_INDEX_INITIAL:
        raise ValueError("photon_index_max must be finite and at least 2 (the initial photon index)")
    additive = _cflux_source_components(model, model_name) if hasattr(model, "cflux") else []
    if hasattr(model, "TBabs") and hasattr(model.TBabs, "nH"):
        if galactic_nh_1e22 is not None:
            if not np.isfinite(galactic_nh_1e22) or galactic_nh_1e22 < 0:
                raise ValueError("galactic_nh_1e22 must be finite and non-negative")
            model.TBabs.nH = _checked_prepared_parameter_value(model.TBabs.nH, float(galactic_nh_1e22))
        model.TBabs.nH.frozen = bool(freeze_galactic_nh)

    if "ztbabs" in model_name.lower():
        absorbers = _prepared_ztbabs_components(model)
        absorber_redshifts = (
            tuple(float(value) for value in redshift_absorbers)
            if redshift_absorbers is not None
            else (float(redshift),)
        )
        if len(absorber_redshifts) != len(absorbers):
            raise ValueError(
                "redshift_absorbers must provide exactly one redshift for each "
                f"zTBabs component; got {len(absorber_redshifts)} for {len(absorbers)}"
            )
        if any(not np.isfinite(value) or value < 0 for value in absorber_redshifts):
            raise ValueError("redshift_absorbers must be finite and non-negative")
        for (_, absorber), absorber_redshift in zip(absorbers, absorber_redshifts):
            if hasattr(absorber, "nH"):
                initial_nh = 0.0 if intrinsic_nh_mode == "zero" else 0.5
                _set_prepared_parameter_bounds(absorber.nH, initial_nh, 0.0, 100.0)
                absorber.nH.frozen = intrinsic_nh_mode == "zero"
            if hasattr(absorber, "Redshift"):
                absorber.Redshift = _checked_prepared_parameter_value(absorber.Redshift, absorber_redshift)
                absorber.Redshift.frozen = True

    if hasattr(model, "cflux"):
        flux_emin, flux_emax = flux_band_keV or (emin, emax)
        if hasattr(model.cflux, "Emin"):
            model.cflux.Emin = _checked_prepared_parameter_value(model.cflux.Emin, flux_emin)
            model.cflux.Emin.frozen = True
        if hasattr(model.cflux, "Emax"):
            model.cflux.Emax = _checked_prepared_parameter_value(model.cflux.Emax, flux_emax)
            model.cflux.Emax.frozen = True
        if hasattr(model.cflux, "lg10Flux"):
            _set_prepared_parameter_bounds(model.cflux.lg10Flux, -10.0, -20.0, 10.0)

    for name in ("powerlaw", "zpowerlw"):
        component = getattr(model, name, None)
        if not hasattr(component, "PhoIndex"):
            continue
        _set_prepared_parameter_bounds(component.PhoIndex, _PREPARED_PHOTON_INDEX_INITIAL, 0.0, photon_index_max)

    if hasattr(model, "powerlaw") and hasattr(model.powerlaw, "PhoIndex"):
        if hasattr(model.powerlaw, "norm"):
            if hasattr(model, "cflux"):
                model.powerlaw.norm = _checked_prepared_parameter_value(model.powerlaw.norm, 1.0)
                model.powerlaw.norm.frozen = True
            else:
                _set_prepared_parameter_bounds(model.powerlaw.norm, 1e-3, 0.0, 1e24)
                model.powerlaw.norm.frozen = False

    if hasattr(model, "zpowerlw") and hasattr(model.zpowerlw, "PhoIndex"):
        if redshift > 0 and hasattr(model.zpowerlw, "Redshift"):
            model.zpowerlw.Redshift = _checked_prepared_parameter_value(model.zpowerlw.Redshift, redshift)
            model.zpowerlw.Redshift.frozen = True
        if hasattr(model.zpowerlw, "norm") and hasattr(model, "cflux"):
            model.zpowerlw.norm = _checked_prepared_parameter_value(model.zpowerlw.norm, 1.0)
            model.zpowerlw.norm.frozen = True

    for index, (_, component) in enumerate(_prepared_components(model, "apec")):
        _set_prepared_parameter_bounds(component.kT, 1.0 if index == 0 else 3.0, 0.008, 64.0)
        component.Abundanc = _checked_prepared_parameter_value(component.Abundanc, 1.0)
        component.Abundanc.frozen = True
        component.Redshift = _checked_prepared_parameter_value(component.Redshift, 0.0)
        component.Redshift.frozen = True

    if hasattr(model, "bbody"):
        if hasattr(model.bbody, "kT"):
            initial_kt = min(max(0.3, emin), emax)
            _set_prepared_parameter_bounds(model.bbody.kT, initial_kt, 0.01, max(10.0, emax))

    if hasattr(model, "bknpower"):
        if hasattr(model.bknpower, "PhoIndx1"):
            _set_prepared_parameter_bounds(model.bknpower.PhoIndx1, 1.5, 0.0, 9.0)
        if hasattr(model.bknpower, "BreakE"):
            break_energy = math.sqrt(emin * emax)
            _set_prepared_parameter_bounds(model.bknpower.BreakE, break_energy, emin, emax)
        if hasattr(model.bknpower, "PhoIndx2"):
            _set_prepared_parameter_bounds(model.bknpower.PhoIndx2, 2.5, 0.0, 9.0)
    if hasattr(model, "grbm"):
        # XSPEC's default E0 >= 10 keV cannot explore a soft-X-ray turnover.
        # These are starting values and computational bounds, not priors.
        model.grbm.alpha = _checked_prepared_parameter_value(model.grbm.alpha, -1.0)
        model.grbm.beta = _checked_prepared_parameter_value(model.grbm.beta, -2.5)
        energy = math.sqrt(emin * emax)
        _set_prepared_parameter_bounds(model.grbm.tem, energy, 0.001, 10000.0)
    # cflux supplies the common amplitude. Freeze exactly one additive norm;
    # all other norms describe mixture fractions and must remain independent.
    # Preserve the established reference component in existing mixtures.
    priority = ("powerlaw", "zpowerlw", "bbody", "apec", "bknpower", "grbm", "cutoffpl")
    additive.sort(key=lambda item: priority.index(item[0].lower().split("_")[0])
                  if item[0].lower().split("_")[0] in priority else len(priority))
    for index, (_, component) in enumerate(additive):
        component.norm = _checked_prepared_parameter_value(component.norm, 1.0)
        component.norm.frozen = index == 0


def _prepared_input_dict(prepared) -> dict[str, Any]:
    return {
        "instrument": prepared.instrument,
        "obsid": prepared.obsid or "unknown",
        "module": prepared.module,
        "detector": prepared.detector,
        "source_id": prepared.source_id,
        "source_pha": str(prepared.source_pha) if prepared.source_pha else None,
        "grouped_pha": str(prepared.grouped_pha) if prepared.grouped_pha else None,
        "background_pha": str(prepared.background_pha) if prepared.background_pha else None,
        "arf": str(prepared.arf) if prepared.arf else None,
        "rmf": str(prepared.rmf) if prepared.rmf else None,
        "group_min": prepared.group_min,
        "group_target_bins": getattr(prepared, "group_target_bins", None),
        "grouped_bins": getattr(prepared, "grouped_bins", None),
        "manual_channel_range": getattr(prepared, "manual_channel_range", None),
        "energy_range_keV": prepared.energy_range_keV,
        "group_channel_range": getattr(prepared, "group_channel_range", None),
        "channel_rule": getattr(prepared, "channel_rule", None),
    }


def _prepared_energy_ranges(
    prepared_spectra,
    *,
    emin: float | None,
    emax: float | None,
    energy_ranges: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]]:
    if energy_ranges and (emin is not None or emax is not None):
        raise ValueError("energy_ranges cannot be combined with global emin/emax")

    resolved = {
        _prepared_spectrum_key(spectrum): (
            float(emin if emin is not None else spectrum.energy_range_keV[0]),
            float(emax if emax is not None else spectrum.energy_range_keV[1]),
        )
        for spectrum in prepared_spectra
    }
    if not energy_ranges:
        return resolved

    unknown = set(energy_ranges) - set(resolved)
    if unknown:
        choices = ", ".join(sorted(resolved))
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown prepared energy range keys: {names}. Available: {choices}")
    for key, limits in energy_ranges.items():
        lower, upper = limits
        resolved[key] = (float(lower), float(upper))
    return resolved


def _prepared_data_groups(prepared_spectra, fit_ranges, *, shared_absorption_only=False) -> list[dict[str, Any]]:
    groups: dict[tuple, dict[str, Any]] = {}
    ordered_groups = []
    for spectrum_index, spectrum in enumerate(prepared_spectra, start=1):
        spectrum_key = _prepared_spectrum_key(spectrum)
        emin, emax = fit_ranges[spectrum_key]
        key = (spectrum.instrument, emin, emax, spectrum_index if shared_absorption_only else None)
        group = groups.get(key)
        if group is None:
            group = {
                "group_index": len(ordered_groups) + 1,
                "instrument": spectrum.instrument,
                "energy_range": {"emin": emin, "emax": emax},
                "spectrum_keys": [],
                "spectrum_indices": [],
                "spectra": [],
            }
            groups[key] = group
            ordered_groups.append(group)
        group["spectrum_keys"].append(spectrum_key)
        group["spectrum_indices"].append(spectrum_index)
        group["spectra"].append(spectrum)
    return ordered_groups


def _xspec_model_for_group(xspec, model, group_index: int):
    if group_index == 1:
        return model
    try:
        return xspec.AllModels(group_index)
    except TypeError:
        return xspec.AllModels(group_index, "")


def _link_parameter(parameter, reference) -> None:
    try:
        parameter.link = reference
    except Exception:
        parameter.link = str(getattr(reference, "index", reference))


def _link_default_prepared_model_groups(models, *, shared_absorption_only=False) -> None:
    if len(models) <= 1:
        return
    reference = models[0]
    for model in models[1:]:
        if hasattr(reference, "TBabs") and hasattr(model, "TBabs"):
            _link_parameter(model.TBabs.nH, reference.TBabs.nH)
        reference_absorbers = _prepared_ztbabs_components(reference)
        absorbers = _prepared_ztbabs_components(model)
        if len(reference_absorbers) != len(absorbers):
            raise RuntimeError("Prepared XSPEC model groups have different zTBabs counts")
        for (_, reference_absorber), (_, absorber) in zip(reference_absorbers, absorbers):
            if hasattr(reference_absorber, "nH") and hasattr(absorber, "nH"):
                _link_parameter(absorber.nH, reference_absorber.nH)
        if shared_absorption_only:
            continue
        # Ordinary joint fits share the full source shape, including mixture
        # ratios and every repeated APEC. The flux of each band stays separate.
        for component_name in getattr(reference, "componentNames", ()):
            reference_component = getattr(reference, component_name)
            if not hasattr(reference_component, "norm"):
                continue
            component = getattr(model, component_name)
            for parameter_name in getattr(component, "parameterNames", ()):
                if parameter_name == "norm" and not hasattr(model, "cflux"):
                    continue
                reference_parameter = getattr(reference_component, parameter_name, None)
                parameter = getattr(component, parameter_name, None)
                if reference_parameter is None or parameter is None:
                    continue
                if parameter_name == "norm" or not bool(getattr(parameter, "frozen", False)):
                    _link_parameter(parameter, reference_parameter)


def _set_prepared_xspec_links(spectrum, prepared, *, explicit=False) -> None:
    if explicit:
        spectrum.background = str(Path(prepared.background_pha).resolve()) if prepared.background_pha else None
        spectrum.response = str(Path(prepared.rmf).resolve())
        spectrum.response.arf = str(Path(prepared.arf).resolve()) if prepared.arf else None
        return

    if prepared.background_pha is not None:
        try:
            background = spectrum.background
        except Exception:
            background = None
        if background is None:
            spectrum.background = str(prepared.background_pha)

    try:
        response = spectrum.response
    except Exception:
        response = None
    if prepared.rmf is not None and response is None:
        spectrum.response = str(prepared.rmf)
        try:
            response = spectrum.response
        except Exception:
            response = None

    if prepared.arf is not None:
        if response is not None and hasattr(response, "arf"):
            if not getattr(response, "arf", None):
                response.arf = str(prepared.arf)
        elif hasattr(spectrum, "arf"):
            spectrum.arf = str(prepared.arf)


def _load_prepared_xspec_spectrum(
    xspec,
    prepared,
    *,
    index: int | None = None,
    data_group: int | None = None,
):
    """Load one grouped PHA where XSPEC can resolve its local response links."""
    grouped = Path(prepared.grouped_pha).expanduser().resolve()
    original = Path.cwd()
    os.chdir(grouped.parent)
    try:
        if index is None:
            return xspec.Spectrum(str(grouped))
        xspec.AllData(f"{data_group or 1}:{index} {grouped}")
        return xspec.AllData(index)
    finally:
        os.chdir(original)


def _resolve_prepared_spectra(prepared, *, caller: str) -> list[PreparedSpectrum]:
    """Normalize ``prepared`` into a list of ready ``PreparedSpectrum``."""
    from jinwu.spectral.spectrum_prep import PreparedJointSpectrum, PreparedSpectrum

    if isinstance(prepared, PreparedSpectrum):
        prepared_spectra = [prepared]
    elif isinstance(prepared, PreparedJointSpectrum):
        prepared_spectra = list(prepared.spectra)
    elif isinstance(prepared, Sequence) and not isinstance(prepared, (str, bytes)):
        prepared_spectra = list(prepared)
        if not all(
            isinstance(spectrum, PreparedSpectrum) for spectrum in prepared_spectra
        ):
            raise TypeError("prepared sequences must contain PreparedSpectrum items")
    else:
        raise TypeError(
            "prepared must be PreparedSpectrum, PreparedJointSpectrum, "
            "or a sequence of PreparedSpectrum items"
        )
    if not prepared_spectra or any(
        not spectrum.ready for spectrum in prepared_spectra
    ):
        raise RuntimeError(f"{caller} requires ready prepared spectra")
    if any(spectrum.grouped_pha is None for spectrum in prepared_spectra):
        raise RuntimeError(f"{caller} requires grouped PHA paths")
    return prepared_spectra


def _notice_band(loaded, spectrum, band):
    """Restrict whole XSPEC groups, using their indices after ignore bad."""
    rule = getattr(spectrum, "channel_rule", None)
    masked = getattr(spectrum, "group_channel_range", None) is not None
    if masked and rule is not None and band == tuple(spectrum.energy_range_keV):
        # A second energy ignore can lose the entire last group at an exact
        # EBOUNDS boundary. Check the live result of the original QUALITY cut.
        expected = getattr(spectrum, "grouped_bins", None)
        if expected is not None and len(loaded.noticed) != expected:
            raise ValueError(f"XSPEC noticed {len(loaded.noticed)} groups, expected {expected}")
        return
    if rule is None and not masked:
        # Legacy full-grid mode explicitly opts into XSPEC's energy filter.
        loaded.ignore(f"**-{float(band[0])} {float(band[1])}-**")
        return
    if not loaded.noticed:
        return
    # PyXspec converts FITS single-precision edges to Python doubles.
    # Restore the column precision when testing a narrower or native grid.
    from astropy.io import fits

    with fits.open(spectrum.rmf) as hdus:
        columns = hdus["EBOUNDS"].columns
        low, high = np.asarray(loaded.energies).T
        if columns["E_MIN"].format.endswith("E"):
            low = low.astype(np.float32)
        if columns["E_MAX"].format.endswith("E"):
            high = high.astype(np.float32)
    keep = energy_channel_mask(low, high, band, rule=rule or "contained")
    excluded = np.asarray(loaded.noticed)[~keep]
    if len(excluded):
        loaded.ignore(" ".join(map(str, excluded)))


def _prepare_xspec_fit(
    xspec,
    prepared_spectra: Sequence[PreparedSpectrum],
    fit_ranges: Mapping[str, tuple[float, float]],
    *,
    model_name: str,
    redshift: float,
    redshift_absorbers: Sequence[float] | None,
    galactic_nh_1e22: float | None,
    freeze_galactic_nh: bool,
    intrinsic_nh_mode: str,
    frozen_parameters: Mapping[str, float] | None,
    clear_implicit_links: bool,
    require_noticed: bool,
    explicit_bindings: bool = False,
    shared_absorption_only: bool = False,
    joint_normalization: str = "independent",
    flux_band_keV: tuple[float, float] | None = None,
    photon_index_max: float = 9.0,
    configure_statistics: Callable[[list[Any]], None] | None = None,
    configure_grid: Callable[[Any, list[Any], dict[int, int]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[Any], Any, list[Any]]:
    """Build live XSPEC spectra and linked models while the caller holds xspec_session().

    Fit ranges and the optional flux band are in keV. Apply any per-spectrum
    statistic after binding responses, and any custom grid after creating the
    model. Return data groups, loaded spectra, the first model and group models
    in input/group order. The caller owns fitting and session cleanup.
    """
    data_groups = _prepared_data_groups(
        prepared_spectra, fit_ranges,
        shared_absorption_only=(shared_absorption_only or joint_normalization != "independent"),
    )
    group_for_index = {
        index: group["group_index"] for group in data_groups for index in group["spectrum_indices"]
    }
    xspec_spectra = []
    for index, spectrum in enumerate(prepared_spectra, start=1):
        if len(prepared_spectra) == 1:
            loaded = _load_prepared_xspec_spectrum(xspec, spectrum)
        else:
            loaded = _load_prepared_xspec_spectrum(
                xspec, spectrum, index=index, data_group=group_for_index[index],
            )
        _set_prepared_xspec_links(loaded, spectrum, explicit=explicit_bindings)
        xspec_spectra.append(loaded)

    if configure_statistics is not None:
        configure_statistics(xspec_spectra)
    xspec.AllData.ignore("bad")
    for loaded, spectrum in zip(xspec_spectra, prepared_spectra):
        key = _prepared_spectrum_key(spectrum)
        _notice_band(loaded, spectrum, fit_ranges[key])
        if require_noticed and not loaded.noticed:
            raise ValueError(f"{key}: no usable channels in the requested fit band")

    model = xspec.Model(model_name)
    if configure_grid is not None:
        configure_grid(model, xspec_spectra, group_for_index)
    group_models = []
    for group in data_groups:
        group_model = _xspec_model_for_group(xspec, model, group["group_index"])
        group_models.append(group_model)
        # XSPEC initially links later data-group parameters to group 1. Clear
        # these implicit links before applying this call's explicit strategy.
        if clear_implicit_links and group["group_index"] > 1:
            for component_name in group_model.componentNames:
                component = getattr(group_model, component_name)
                for name in component.parameterNames:
                    getattr(component, name).link = ""
        _configure_prepared_model(
            group_model,
            model_name=model_name,
            emin=group["energy_range"]["emin"],
            emax=group["energy_range"]["emax"],
            redshift=redshift,
            redshift_absorbers=redshift_absorbers,
            galactic_nh_1e22=galactic_nh_1e22,
            freeze_galactic_nh=freeze_galactic_nh,
            intrinsic_nh_mode=intrinsic_nh_mode,
            flux_band_keV=flux_band_keV,
            photon_index_max=photon_index_max,
        )
        _freeze_prepared_parameters(group_model, frozen_parameters)
    if joint_normalization == "independent":
        _link_default_prepared_model_groups(group_models, shared_absorption_only=shared_absorption_only)
    else:
        reference = group_models[0]
        if joint_normalization == "cross_calibration":
            reference.constant.factor = _checked_prepared_parameter_value(reference.constant.factor, 1.0)
            reference.constant.factor.frozen = True
        for group_model in group_models[1:]:
            for component_name in reference.componentNames:
                component = getattr(group_model, component_name)
                if component_name == "constant" and joint_normalization == "cross_calibration":
                    component.factor = _checked_prepared_parameter_value(component.factor, 1.0)
                    component.factor.frozen = False
                    continue
                for name in component.parameterNames:
                    parameter = getattr(component, name)
                    if not parameter.frozen:
                        _link_parameter(parameter, getattr(getattr(reference, component_name), name))
    return data_groups, xspec_spectra, model, group_models
