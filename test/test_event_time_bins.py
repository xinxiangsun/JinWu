from dataclasses import dataclass

import numpy as np
import pytest
from astropy.io import fits

from jinwu.io import read_evt, write_evt
from jinwu.ogip.events import EventData, extract_curve, extract_lightcurve
from jinwu.ogip.extract import _verified_replay
from jinwu.timing import rebin_events_to_lightcurve


@dataclass(eq=False)
class SpecialEvents(EventData):
    tag: str = "instrument-specific"


def _events(times, **kwargs):
    samples = np.asarray(times, dtype=float)
    return SpecialEvents(
        path=None, time=samples, time_raw=samples.copy(), time_rel=samples.copy(),
        timezero=123456789.5, header={"TIMEDEL": 0.1, "TIMEUNIT": "s"},
        meta=None, headers_dump=None, **kwargs,
    )


def test_event_rebin_keeps_rows_and_round_trips_window(tmp_path):
    original = _events(
        [12, 2, 0, 1.75, 3, 5, 8, 9, 12.9995, 13, np.nan],
        gti_start=np.array([8., 0.]), gti_stop=np.array([13., 3.]),
        raw_columns={"MARKER": np.arange(11)}, columns=("TIME", "MARKER"),
    )
    with pytest.warns(RuntimeWarning, match="TIME_BIN") as found:
        binned = original.rebin(2)
    assert len(found) == 1
    assert type(binned) is SpecialEvents and binned.tag == original.tag
    assert binned is not original
    assert "TIME_BIN" not in original.raw_columns and "BINZERO" not in original.header
    expected = [6, 1, 0, 0, -1, -1, 4, 4, 6, -1, -1]
    np.testing.assert_array_equal(binned.raw_columns["TIME_BIN"], expected)
    np.testing.assert_array_equal(binned.time_raw, original.time_raw)
    np.testing.assert_array_equal(binned.gti_start, original.gti_start)
    assert binned.header["BINSTOP"] == 13.0 and binned.header["BINSTART"] == 0.0

    path = write_evt(binned, tmp_path / "binned.evt")
    loaded = read_evt(path)
    np.testing.assert_array_equal(loaded.raw_columns["TIME_BIN"], expected)
    np.testing.assert_array_equal(loaded.raw_columns["MARKER"], original.raw_columns["MARKER"])
    np.testing.assert_array_equal(loaded.absolute_time, original.absolute_time)
    np.testing.assert_array_equal(loaded.gti_stop + loaded.timezero, original.gti_stop + original.timezero)
    with fits.open(path) as hdus:
        header = hdus["EVENTS"].header
        assert header["BINZERO"] == original.timezero
        assert header["BINSTART"] == 0.0 and header["BINSTOP"] == 13.0
        assert header["BINSIZE"] == 2.0 and header["TIMEDEL"] == 0.1

    with pytest.warns(RuntimeWarning, match="TIME_BIN"):
        rebinned = binned.rebin(4., tmin=0., tmax=12.)
    np.testing.assert_array_equal(rebinned.raw_columns["TIME_BIN"], [-1, 0, 0, 0, -1, -1, 2, 2, -1, -1, -1])


def test_event_rebin_ignores_activity_unless_called_on_selection():
    original = _events(
        [0., 1., 2., 3.], pi=np.array([10, 20, 30, 40]),
        gti_start=np.array([0.]), gti_stop=np.array([4.]),
    )
    session = original.xselect()
    session.apply_energy(pi_min=30)
    with pytest.warns(RuntimeWarning, match="TIME_BIN"):
        full = original.rebin(1.0)
    with pytest.warns(RuntimeWarning, match="TIME_BIN"):
        selected = session.current.rebin(1.0)
    np.testing.assert_array_equal(full.raw_columns["TIME_BIN"], [0, 1, 2, 3])
    np.testing.assert_array_equal(selected.raw_columns["TIME_BIN"], [2, 3])
    np.testing.assert_array_equal(selected.pi, [30, 40])
    assert original.xselect() is session
    assert getattr(selected, "_xselect_session", None) is None
    source, filters, replayable, _ = _verified_replay(EventData, selected, selected._extraction_selection())
    assert replayable and source is original and filters["pi_min"] == 30
    assert EventData.extract_curve is EventData.extract_lightcurve
    assert type(session).extract_curve is type(session).extract_lightcurve
    assert extract_curve is extract_lightcurve
    assert callable(rebin_events_to_lightcurve)


def test_event_rebin_with_missing_gti_and_float_edges():
    edge = 3 * 0.1
    original = _events([0., np.nextafter(edge, -np.inf), edge, 1.])
    with pytest.warns(RuntimeWarning, match="TIME_BIN"):
        binned = original.rebin(0.1)
    np.testing.assert_array_equal(binned.raw_columns["TIME_BIN"], [0, 2, 3, 10])
