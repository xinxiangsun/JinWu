from astropy.io import fits
import numpy as np
import pytest

from jinwu.coordination import read_gti
from jinwu.time import Time


def _gti(name="GTI", starts=(0,), stops=(1,), unit="s", **keywords):
    columns = [
        fits.Column(name=column, format="D", unit=unit, array=values)
        for column, values in (("START", starts), ("STOP", stops))
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name=name)
    hdu.header.update(keywords)
    return hdu


def _write(tmp_path, *extensions, **keywords):
    path = tmp_path / "observation.fits.gz"
    primary = fits.PrimaryHDU()
    primary.header.update(keywords)
    fits.HDUList([primary, *extensions]).writeto(path)
    return path


def test_gti_header_override_and_column_units(tmp_path):
    good = _gti("STDGTI", starts=(0, 7), stops=(1, 9), unit="min",
                MJDREFI=58849, MJDREFF=0.00080074074074, TIMEZERI=100, TIMEZERF=0.25)
    path = _write(tmp_path, _gti("BTI", HDUCLAS1="GTI", HDUCLAS2="BAD"), good,
                  MJDREF=50100, TIMESYS="TT", TIMEUNIT="s", TIMEOFFS=1234)
    epoch = Time("2020-01-01T00:00:00", scale="utc")
    actual = [[(time - epoch).sec for time in pair] for pair in read_gti(path)]
    np.testing.assert_allclose(actual, [[100.25, 160.25], [520.25, 640.25]], atol=1e-8, rtol=0)


def test_wxt_legacy_sec_columns_and_offset(tmp_path):
    path = _write(tmp_path, _gti("STDGTI", unit="sec", starts=(3,), stops=(7,), TIMEZERO=-1),
                  TELESCOP="EP", TIMESYS="TT", TIMEUNIT="sec", MJDREFI=58849, MJDREFF=0.00080074074)
    (start, stop), = read_gti(path)
    np.testing.assert_allclose([start.ep, stop.ep], [2, 6], rtol=0, atol=1e-6)


def test_standard_and_legacy_time_offsets_are_not_added_twice(tmp_path):
    path = _write(tmp_path, _gti(TIMEOFFS=37, TIMEZERO=37), MJDREF=58849)
    (start, stop), = read_gti(path)
    epoch = Time(58849, format="mjd", scale="utc")
    np.testing.assert_allclose([(start - epoch).sec, (stop - epoch).sec], [37, 38],
                               atol=1e-9, rtol=0)


@pytest.mark.parametrize("clockapp", [False, True])
def test_swift_uses_existing_met_conversion_only_for_raw_clock(tmp_path, monkeypatch, clockapp):
    monkeypatch.setattr("jinwu.time._utcf_correction", lambda _: -36.5)
    path = _write(
        tmp_path, _gti(starts=(790474478,), stops=(790474863,), CLOCKAPP=clockapp, TIMEZERO=3),
        TELESCOP="SWIFT", INSTRUME="BAT", MJDREFI=51910, MJDREFF=0.00074287037037,
        TIMESYS="TT",
    )
    reference = Time("2026-01-19T00:14:33", scale="utc")
    (start, stop), = read_gti(path)
    assert (start - reference).sec == pytest.approx(3 if clockapp else -28.5, abs=1e-7)
    assert (stop - start).sec == pytest.approx(385)


def test_grm_without_mjdref_needs_known_time_format(tmp_path):
    path = _write(tmp_path, _gti(starts=(285552795.8716,), stops=(285552922.7309,)),
                  TELESCOP="SVOM", INSTRUME="GRM")
    with pytest.raises(ValueError, match="missing MJDREF"):
        read_gti(path)
    (start, stop), = read_gti(path, time_format="svom")
    expected = Time("2026-01-19T00:13:15.8716", scale="utc")
    assert (start - expected).sec == pytest.approx(0, abs=1e-7)
    assert (stop - start).sec == pytest.approx(126.8593, abs=1e-7)


def test_gti_selection_requires_disambiguation(tmp_path):
    path = _write(tmp_path, _gti(), _gti(starts=(), stops=()), MJDREF=58849)
    with pytest.raises(ValueError, match="multiple GTI extensions"):
        read_gti(path)
    with pytest.raises(ValueError, match="select ext by index or version"):
        read_gti(path, ext="GTI")
    assert read_gti(path, ext=2) == []
    assert len(read_gti(path, ext=1)) == 1


def test_no_gti_does_not_use_header_extent(tmp_path):
    path = _write(tmp_path, _gti("BTI"), MJDREF=58849, TSTART=0, TSTOP=1)
    with pytest.raises(ValueError, match="no GTI table"):
        read_gti(path)
