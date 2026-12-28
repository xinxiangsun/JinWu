"""Fermi/GBM detector names and numbers from archive and FITS conventions."""

NAI_DETECTORS = tuple(f"n{index}" for index in range(10)) + ("na", "nb")
BGO_DETECTORS = ("b0", "b1")
_DETECTOR_NUMBERS = {name: number for number, name in enumerate(NAI_DETECTORS + BGO_DETECTORS)}


def _normalise_detector(detector: str | int) -> tuple[str, int]:
    if isinstance(detector, int):
        if detector not in range(14):
            raise ValueError("GBM detector number must be in [0, 13]")
        name = next(name for name, number in _DETECTOR_NUMBERS.items() if number == detector)
        return name, detector
    name = str(detector).strip().lower()
    if name.startswith("nai_"):
        number = int(name.split('_', 1)[1])
        if number not in range(12):
            raise ValueError("NaI FITS detector number must be in [0, 11]")
        name = f"n{number:x}"
    elif name.startswith("bgo_"):
        name = f"b{int(name.split('_', 1)[1])}"
    if name not in _DETECTOR_NUMBERS:
        choices = ", ".join(_DETECTOR_NUMBERS)
        raise ValueError(f"Unknown GBM detector {detector!r}; expected one of {choices}")
    return name, _DETECTOR_NUMBERS[name]


def gbm_detector_names(selection) -> tuple[str, ...]:
    """Expand True/all, NaI, BGO or individual GBM names in instrument order.

    False or an empty collection selects no detectors. A string may contain
    comma-separated names. This selects labels only, with no angle or GTI cut.
    """
    if selection is True:
        return NAI_DETECTORS + BGO_DETECTORS
    if selection is False or selection is None:
        return ()
    if isinstance(selection, str):
        selection = selection.split(",")
    groups = {"nai": NAI_DETECTORS, "bgo": BGO_DETECTORS, "all": NAI_DETECTORS + BGO_DETECTORS}
    chosen = set()
    for item in selection:
        key = str(item).strip().lower()
        if key in groups:
            chosen.update(groups[key])
        else:
            chosen.add(_normalise_detector(item)[0])
    return tuple(name for name in NAI_DETECTORS + BGO_DETECTORS if name in chosen)
