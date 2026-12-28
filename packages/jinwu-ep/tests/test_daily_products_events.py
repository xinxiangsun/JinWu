"""Exercise Larry and explicit-event workflows with small synthetic FITS data."""

import json
from pathlib import Path
import tomllib
from types import SimpleNamespace
from zipfile import ZipFile

from astropy.io import fits
import numpy as np
import pytest

from jinwu.workflows.products import load_net_lightcurve
from jinwu.time import Time
from jinwu.ep import daily_products
from jinwu.ep.daily import main
from jinwu.ftools import ftgrouppha


CHANNELS = [1, 2, 3, 4]
ENERGY_EDGES = [0.2, 0.5, 1.0, 4.0, 6.0]
IDENTITY = {"TELESCOP": "EP", "INSTRUME": "WXT", "DETNAM": "CMOS1", "OBS_ID": "00000000001"}
SOURCE_LINKS = {"BACKFILE": "background.pha", "RESPFILE": "response.rmf", "ANCRFILE": "area.arf"}


def _write_fits(path, *extensions, primary_header=None):
    primary = fits.PrimaryHDU(header=fits.Header(primary_header or {}))
    fits.HDUList([primary, *extensions]).writeto(path)


def _table(name, columns, **header):
    hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name=key, format=form, array=values, unit=unit) for key, form, values, unit in columns],
        name=name,
    )
    hdu.header.update(header)
    return hdu


def _gti(start, stop, **header):
    return _table("GTI", [("START", "D", start, "s"), ("STOP", "D", stop, "s")], **header)


def _write_responses(directory):
    ebounds = _table("EBOUNDS", [
        ("CHANNEL", "J", CHANNELS, None),
        ("E_MIN", "E", ENERGY_EDGES[:-1], "keV"),
        ("E_MAX", "E", ENERGY_EDGES[1:], "keV"),
    ])
    incident_grid = [("ENERG_LO", "E", [0.5], "keV"), ("ENERG_HI", "E", [4.0], "keV")]
    # Supply the input-audit grids. The external spectral fitter is stubbed.
    _write_fits(directory / "response.rmf", ebounds, _table("MATRIX", incident_grid, **IDENTITY))
    _write_fits(directory / "area.arf", _table(
        "SPECRESP", [*incident_grid, ("SPECRESP", "E", [10.0], "cm**2")], **IDENTITY,
    ))


def _write_pha(path, counts, backscal, gti, *, links=None, quality=(0, 0, 0, 0), areascal=1.0):
    exposure = float(np.sum(np.asarray(gti[1]) - gti[0]))
    spectrum = _table("SPECTRUM", [
        ("CHANNEL", "J", CHANNELS, None),
        ("COUNTS", "J", counts, None),
        ("QUALITY", "I", quality, None),
    ], **IDENTITY, **(links or {}), EXPOSURE=exposure, BACKSCAL=backscal,
        AREASCAL=areascal, POISSERR=True, TIMESYS="TT")
    _write_fits(path, spectrum, _gti(*gti))


@pytest.fixture
def larry_zip(tmp_path):
    tree = tmp_path / "tree"
    spectra = tree / "case/spec_new/EP-test/all"
    spectra.mkdir(parents=True)
    curves = tree / "case/lc_data_new"
    curves.mkdir()
    results = tree / "case/results"
    results.mkdir()
    t0_utc, t100_utc = "2024-01-02T00:00:00.000", "2024-01-02T00:00:10.000"
    (results / "results.csv").write_text(
        ",T0,T100,alpha,nH_Galactic,z,auto_obs\n"
        f"EP-test,{t0_utc},{t100_utc},0.2,0.03,0.5,1\n"
        "Other,,,,,,0\n",
        encoding="utf-8-sig",
    )
    t0, t100 = Time([t0_utc, t100_utc], format="isot", scale="utc").ep
    gti = ([t0], [t100])
    _write_pha(spectra / "src.pha", [25, 5, 4, 80], 0.2, gti, links=SOURCE_LINKS)
    _write_pha(spectra / "background.pha", [20, 1, 2, 50], 1.0, gti)
    _write_responses(spectra)
    times = t0 + np.array([2.5, 7.5])
    np.savez(curves / "EP-test_lc_sample_auto_obs.npz",
             T0_T100=[t0, t100], time_series=times, raw_time_series=times,
             raw_corrected_counts=[4.8, 3.6], corrected_counts_src=[6.0, 5.0],
             corrected_counts_back=[2.0, 3.0], corrected_counts=[5.6, 4.4],
             valid_intervals=[[t0, t100]])
    (curves / "EP-test_lc_sample.npz").write_bytes(b"wrong pointing-mode light curve")

    archive = tmp_path / "larry.zip"
    with ZipFile(archive, "w") as zipped:
        for file in sorted(tree.rglob("*")):
            if file.is_file():
                zipped.write(file, file.relative_to(tree))
    return archive


@pytest.fixture
def fake_larry_fit(monkeypatch):
    observed = {"noticed_channels": 2}

    def group(source, grouped, min_counts, *, channel_range, bkg, rmf, arf, clobber, target_bins):
        assert min_counts == 4
        assert target_bins is None
        assert channel_range == (2, 3)
        assert all(path.is_file() for path in (bkg, rmf, arf))
        assert not clobber
        with fits.open(source) as hdus:
            spectrum = hdus["SPECTRUM"]
            spectrum.data["QUALITY"] = [5, 0, 0, 5]
            grouping = fits.Column(name="GROUPING", format="I", array=[0, 1, 1, 0])
            hdus["SPECTRUM"] = fits.BinTableHDU.from_columns(
                spectrum.columns + fits.ColDefs([grouping]), header=spectrum.header,
            )
            hdus.writeto(grouped)
        return {"success": True}

    def fit(prepared, *, outdir, reference_model, **options):
        assert prepared.grouped_pha.is_file()
        assert prepared.energy_range_keV == (0.5, 4.0)
        assert options["flux_band_keV"] == (0.5, 4.0)
        assert options["stat_method"] == "cstat"
        assert options["galactic_nh_1e22"] == 0.03
        assert options["redshift"] == 0.5
        model_dir = outdir / "models" / reference_model
        model_dir.mkdir(parents=True)
        model = {
            "effective_statistic": "wstat", "effective_statistic_verified": True,
            "noticed_channel_count": observed["noticed_channels"],
            "conversion": {"counts": 8.4},
            "noticed_energy_ranges": {"1": [0.5, 4.0]},
            "statistics": {"value": 7.0, "dof": 1},
            "model": "TBabs*powerlaw", "shape_status": {"problems": []},
            "parameters": {"powerlaw.PhoIndex": {"value": 2.0}},
            "flux_unabs": {"erg_cm2_s": 2e-12, "error_status": "ok"},
            "fit_products": {"xcm": model_dir / "fit.xcm", "result_json": model_dir / "fit.json"},
        }
        return SimpleNamespace(
            reference_fit=model, reference_key=reference_model, candidates={reference_model: model},
            failures={}, comparison_json=outdir / "models.json", comparison_txt=outdir / "models.txt",
            adopted_key=reference_model, adopted_reason="only candidate", selection_metric="aic",
        )

    monkeypatch.setattr(ftgrouppha, "ftgrouppha", group)
    monkeypatch.setattr(daily_products, "fit_daily_models", fit)
    monkeypatch.setattr(daily_products, "_plot_fit", lambda result, path, *args: path.touch())
    return observed


def _run_larry(archive, output):
    return daily_products.run_products(
        archive, output, target="EP-test", min_counts=4, flux_bin_width=5.0,
        models="powerlaw_fixed_gal",
    )


def test_larry_zip_audits_groups_and_calibrates_light_curve(tmp_path, larry_zip, fake_larry_fit):
    output = tmp_path / "products"
    result = _run_larry(larry_zip, output)
    report = json.loads((output / "products.json").read_text())
    assert report["target"] == result["target"] == "EP-test"
    assert report["light_curve_input"] == "case/lc_data_new/EP-test_lc_sample_auto_obs.npz"
    t100 = report["t100"]
    assert t100["input_files"]["source_pha"] == "case/spec_new/EP-test/all/src.pha"
    assert t100["native_channel_range"] == [2, 3]
    assert (t100["fit_band_on"], t100["fit_band_off"], t100["fit_band_groups"]) == (9, 3, 2)
    assert t100["effective_statistic"] == "wstat"
    assert report["calibration"]["mean_corrected_rate_ct_s"] == pytest.approx(1.0)
    with np.load(output / "native_light_curve.npz") as native:
        np.testing.assert_array_equal(native["on"], [5, 4])
        np.testing.assert_array_equal(native["off"], [1, 2])
    flux = np.genfromtxt(output / "flux_curve.csv", names=True, delimiter=",")
    np.testing.assert_allclose(flux["unabsorbed_flux_erg_cm2_s"], [2.24e-12, 1.76e-12], atol=0)
    assert (output / "flux_curve.png").stat().st_size > 0


def test_larry_zip_requires_an_unambiguous_target(tmp_path, larry_zip):
    output = tmp_path / "products"
    with pytest.raises(ValueError, match=r"Use --target to select one"):
        daily_products.run_products(larry_zip, output)
    assert not output.exists()


def test_larry_rejects_fit_that_noticed_the_wrong_number_of_groups(tmp_path, larry_zip, fake_larry_fit):
    output = tmp_path / "products"
    fake_larry_fit["noticed_channels"] = 1
    with pytest.raises(RuntimeError, match="did not use the selected W-stat groups"):
        _run_larry(larry_zip, output)
    assert not (output / "products.json").exists()
    assert not (output / "flux_curve.csv").exists()


def test_archive_keeps_only_supported_safe_members(tmp_path):
    from jinwu.ep.daily_archive import open_archive

    archive = tmp_path / "test.zip"
    escaped_name = f"{tmp_path.name}-escaped.csv"
    with ZipFile(archive, "w") as zipped:
        for name in ("real/results.csv", ".hidden.csv", "__MACOSX/results.csv", "ignore.txt"):
            zipped.writestr(name, "payload")
        zipped.writestr("../" + escaped_name, "payload")
    with open_archive(archive) as root:
        assert {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()} == {
            "real/results.csv",
        }
        assert not (root.parent / escaped_name).exists()
    assert not root.exists()


@pytest.mark.parametrize("invalid_member", ["absolute", "backslash", "duplicate"])
def test_archive_rejects_unsafe_members(tmp_path, invalid_member):
    from jinwu.ep.daily_archive import open_archive

    archive = tmp_path / "test.zip"
    outside = tmp_path / "outside.csv"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("case/results.csv", "first")
        if invalid_member == "absolute":
            zipped.writestr(str(outside), "payload")
        elif invalid_member == "backslash":
            zipped.writestr(r"case\results.csv", "payload")
        else:
            with pytest.warns(UserWarning, match="Duplicate name"):
                zipped.writestr("case/results.csv", "second")
    with pytest.raises((ValueError, FileExistsError)):
        with open_archive(archive):
            pytest.fail("Unsafe archive was extracted")
    assert not outside.exists()


def _write_events(path, times, pi):
    epoch = Time(0, format="ep").tt.to_value("mjd", subfmt="long")
    fraction, day = np.modf(epoch)
    gti = _gti([98.5, 102.5], [101.5, 109.5], TIMEZERI=1, TIMEZERF=0.5)
    events = _table("EVENTS", [("TIME", "D", np.asarray(times) - 2.0, "s"),
                               ("PI", "J", pi, None)], TIMEZERO=2.0, EXPOSURE=10.0)
    _write_fits(path, events, gti, primary_header={
        **IDENTITY, "OBJECT": "EP-test", "TIMEUNIT": "s", "TIMESYS": "TT",
        "MJDREFI": int(day), "MJDREFF": float(fraction), "TIMEZERI": 100,
    })


@pytest.mark.parametrize("config_format", ["json", "toml"])
def test_explicit_events_write_ogip_spectra_and_clipped_gti(tmp_path, config_format):
    _write_events(tmp_path / "source.evt", [
        100.25, 100.5, 101.5, 102.5, 103.5, 104.5, 105, 108, 110.5, 110.75, 111.5,
    ], [2, 2, 1, 3, 2, 4, 2, 2, 3, 2, 2])
    _write_events(tmp_path / "background.evt",
                  [100.5, 101, 103.5, 104.5, 105, 106, 110.5], [2, 3, 2, 2, 4, 2, 1])
    quality = (0, 0, 5, 0)
    for role, backscal, areascal in (("source", 0.2, 0.9), ("background", 1.0, 1.0)):
        _write_pha(tmp_path / f"{role}.pha", [0] * 4, backscal, ([100, 104], [103, 111]),
                   quality=quality, areascal=areascal)
    _write_responses(tmp_path)
    config = tmp_path / f"events.{config_format}"
    contents = (
        '[target]\nname = "EP-test"\noutput = "products"\n'
        '[events]\nsource_event = "source.evt"\nbackground_event = "background.evt"\n'
        'source_pha = "source.pha"\nbackground_pha = "background.pha"\n'
        'rmf = "response.rmf"\narf = "area.arf"\n'
        'response_compatible = true\nenergy_band_keV = [0.5, 4.0]\nbin_seconds = 1.5\n'
        '[events.intervals]\nfirst = [100.5, 105.0]\nsecond = [105.0, 110.5]\n'
    )
    if config_format == "json":
        settings = tomllib.loads(contents)
        settings["events"].update(channel_rule="overlap", energy_band_keV=[0.6, 3.8], flux_band_keV=[0.5, 4.0])
        contents = json.dumps(settings)
    config.write_text(contents, encoding="utf-8")

    output = tmp_path / "products"
    assert main(["run", str(config)]) == 0
    report = json.loads((output / "event_result.json").read_text())
    assert report["status"] == "completed"
    assert report["alpha"] == pytest.approx(0.2)
    assert report["group_channel_range"] == [2, 3]
    assert report["flux_band_keV"] == [0.5, 4.0]
    assert report["channel_rule"] == ("overlap" if config_format == "json" else "contained")
    expected = {
        "first": ([100.5, 105], [[100.5, 103], [104, 105]], [1, 1, 1, 1], [0, 2, 1, 0], [1, 2], False),
        "second": ([105, 110.5], [[105, 110.5]], [0, 2, 1, 0], [1, 1, 0, 1], [2, 1], True),
    }
    for name, (interval, gti, source, background, band_counts, stop_included) in expected.items():
        segment = report["segments"][name]
        exposure = np.diff(gti).sum()
        assert segment["interval_met_s"] == interval
        assert segment["stop_included"] is stop_included
        assert segment["exposure_s"] == exposure
        assert segment["counts_full_pi"] == {"source": sum(source), "background": sum(background)}
        assert segment["counts_in_band"] == dict(zip(("source", "background"), band_counts))
        assert segment["fit_status"] == "not_requested"
        for role, counts, backscal, areascal in (("source", source, 0.2, 0.9), ("background", background, 1.0, 1.0)):
            pha = Path(segment[f"{role}_pha"])
            with fits.open(pha) as hdus:
                spectrum, good_time = hdus["SPECTRUM"], hdus["GTI"]
                assert spectrum.columns["COUNTS"].format == "J"
                assert good_time.columns["START"].unit == good_time.columns["STOP"].unit == "s"
                np.testing.assert_array_equal(spectrum.data["CHANNEL"], CHANNELS)
                np.testing.assert_array_equal(spectrum.data["COUNTS"], counts)
                np.testing.assert_array_equal(spectrum.data["QUALITY"], quality)
                np.testing.assert_array_equal(np.column_stack([good_time.data[key] for key in ("START", "STOP")]), gti)
                header = spectrum.header
                assert all(header[key] == value for key, value in IDENTITY.items())
                assert tuple(header[key] for key in ("HDUCLASS", "HDUCLAS1", "HDUCLAS3", "HDUCLAS4")) == (
                    "OGIP", "SPECTRUM", "COUNT", "TYPE:I",
                )
                assert (header["CHANTYPE"], header["DETCHANS"], header["TLMIN1"], header["TLMAX1"]) == (
                    "PI", 4, 1, 4,
                )
                assert header["POISSERR"] and header["GROUPING"] == 0
                assert (header["BACKSCAL"], header["AREASCAL"]) == (backscal, areascal)
                assert (header["TSTART"], header["TSTOP"], header["EXPOSURE"]) == (*interval, exposure)
                assert (header["TIMESYS"], header["TIMEUNIT"], header["TIMEZERO"]) == ("TT", "s", 0)
                for key in ("MJDREFI", "MJDREFF", "TIMESYS", "TIMEUNIT", "TIMEZERO", "EXPOSURE"):
                    assert header[key] == good_time.header[key]
                for key, filename in {"BACKFILE": "background.pha", "RESPFILE": "../response.rmf",
                                      "ANCRFILE": "../effective_area.arf"}.items():
                    assert header[key] == (filename if role == "source" else "NONE")
                    if role == "source":
                        assert (pha.parent / header[key]).is_file()
                assert all(hdu.verify_checksum() == 1 for hdu in hdus)

    curve = load_net_lightcurve(report["segments"]["first"]["lightcurve"]["net_ecsv"])
    np.testing.assert_allclose(curve.fractional_exposure, [1, 2 / 3, 2 / 3])
    np.testing.assert_allclose(curve.net_rate, [8 / 15, 0, -0.2])
    assert curve.timezero == 100.5
