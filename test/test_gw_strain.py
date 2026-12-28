"""Offline regression cases for public GWTC files and coherent replay."""

import json
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

from jinwu.gw import GW, StrainData, read_posterior
from jinwu.gw import public_data


def test_gwtc_identity_and_offline_reuse(tmp_path, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if "/catalogs/" in url:
            obj = {"results": [dict(gps=1000., shortName="GW240930_035959-v1")]}
        elif "/event-versions/" in url:
            obj = dict(name="GW240930_035959", version=1, run="O4b", gps=1000.,
                       grace_id="S240930aa", detectors=["H1"])
        else:
            raise AssertionError(url)
        return json.dumps(obj).encode(), url

    monkeypatch.setattr(public_data, "fetch_http_bytes", get)
    monkeypatch.setattr(public_data, "GraceDBClient", lambda **kw: SimpleNamespace(
        metadata=lambda key: dict(t_0=999.963257, superevent_id=key)))
    candidates = [GW(key, output=tmp_path) for key in ("S240930aa", "GW240930_035959")]
    assert not calls
    for gw in candidates:
        assert gw.catalog.time.gps == pytest.approx(999.963257, abs=1e-7)
    # Loading a millisecond alert must not round the independently pinned strain reference.
    notice = tmp_path / "notice.json"
    notice.write_text(json.dumps(dict(superevent_id="S240930aa", alert_type="INITIAL",
                                     event={"time": 999.963})))
    assert GW(notice=notice, output=tmp_path, offline=True).catalog.time == candidates[0].catalog.time
    offline = GW("GW240930_035959-v1", output=tmp_path, offline=True)
    assert offline.catalog.time == candidates[0].catalog.time
    with pytest.raises(FileNotFoundError, match="offline|missing"):
        offline.strain()
    with pytest.raises(LookupError, match="no public"):
        GW("S240930bb", output=tmp_path).catalog
    with pytest.raises(ValueError):
        GW("GW240930_035959/../bad", output=tmp_path).catalog


def test_posterior_label_units_and_mode(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "pe.hdf5"
    with h5py.File(path, "w") as f:
        samples = np.array([(20., -1.), (12., 7.), (16., np.nan)],
                           dtype=[("mass_1_source", "f8"), ("log_likelihood", "f8")])
        for name in ("C00:IMRPhenomXPHM-SpinTaylor", "C00:Mixed"):
            f.create_dataset(name + "/posterior_samples", data=samples)
        f.create_dataset("C00:IMRPhenomXPHM-SpinTaylor/meta_data/meta_data/approximant_flags/PhenomXPrecVersion",
                         data=[320])
    p = read_posterior(path)
    assert p.label.endswith("SpinTaylor") and p.max_likelihood_index == 1
    assert p.waveform["flags"]["PhenomXPrecVersion"] == 320
    row = p.summary("mass_1_source")[0]
    assert row["unit"] == "solMass" and row["median"] == 16
    assert row["lower"] == pytest.approx(12.4) and row["upper"] == pytest.approx(19.6)
    assert read_posterior(path, label="C00:Mixed").label == "C00:Mixed"
    with pytest.raises(ValueError, match="label"):
        read_posterior(path, label="unknown")


def test_strain_files_join_quality_and_holes(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("gwpy")
    paths = [tmp_path / f"{i}.hdf5" for i in (0, 1)]
    for i, path in enumerate(paths):
        with h5py.File(path, "w") as f:
            f["meta/Detector"] = np.bytes_("H1")
            ds = f.create_dataset("strain/Strain", data=np.arange(16, dtype=float) + 16 * i)
            ds.attrs.update(Xunits="second", Xstart=100 + 2 * i, Xspacing=1 / 8)
            for name, kind, flags in (("simple", "DQ", ["DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3"]),
                                      ("injections", "Inj", ["NO_CBC_HW_INJ"])):
                q = f.create_group("quality/" + name)
                q[kind + "Shortnames"] = np.array(flags, dtype="S")
                ds = q.create_dataset(kind + "mask", data=[15, 15])
                ds.attrs.update(Xstart=100 + 2 * i, Xspacing=1.)
    window = [-1, 1] * u.s
    data = StrainData.read(102, {"H1": paths[::-1]}, window)
    np.testing.assert_array_equal(data.series["H1"].value, np.arange(8, 24))
    with pytest.raises(ValueError, match="mismatch"):
        StrainData.read(102, {"L1": paths}, window)
    with pytest.raises(ValueError, match="exceeds"):
        StrainData.read(102, {"H1": paths[0]}, window)
    with h5py.File(paths[1], "r+") as f:
        f["quality/injections/Injmask"][0] = 0
    with pytest.raises(ValueError, match="NO_CBC_HW_INJ"):
        StrainData.read(102, {"H1": paths}, window)
    with h5py.File(paths[1], "r+") as f:
        f["strain/Strain"][0] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        StrainData.read(102, {"H1": paths}, window, flags=())


def test_filter_recovers_injected_delay_and_snr(monkeypatch):
    pytest.importorskip("bilby")
    pytest.importorskip("gwpy")
    from gwpy.timeseries import TimeSeries
    from gwpy.frequencyseries import FrequencySeries
    from jinwu.gw import waveform
    from jinwu.time import scalar_time

    rate, duration, lag = 1024, 8, 4
    n = rate * duration
    times = np.arange(n) / rate - duration / 2
    pulse = np.cos(2 * np.pi * 90 * times) * np.exp(-.5 * (times / .04)**2)
    h = np.fft.rfft(pulse) / rate
    projections = {"H1": h, "L1": -.5 * h}
    monkeypatch.setattr(waveform, "_project", lambda *a: (projections, {k: 0*u.s for k in projections}))
    series = {k: TimeSeries(np.roll(np.fft.irfft(x) * rate, lag), sample_rate=rate, t0=96.)
              for k, x in projections.items()}
    data = StrainData(scalar_time(100), series, {}, ())
    asd = {k: FrequencySeries(np.ones(513), unit="Hz**(-0.5)", df=1.) for k in series}
    pe = SimpleNamespace(samples=np.array([(100.,)], dtype=[("geocent_time", "f8")]),
                         max_likelihood_index=0, label="test", waveform={})
    result = data.matched_filter(pe, duration=duration*u.s, band=[20, 400]*u.Hz, asd=asd)
    assert result.lags[result.peak_index].value == pytest.approx(lag / rate)
    expected = np.sqrt(2 * 1.25 * np.sum(pulse**2) / rate)
    assert result.summary()["network"] == pytest.approx(expected, rel=1e-9)
    assert result.summary()["quadrature"] == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError, match="gate"):
        data.matched_filter(pe, duration=duration*u.s, band=[20, 400]*u.Hz, asd=asd,
                            gates={"H1": [-.1, .1] * u.s})


def test_local_archive_isolated_and_checked(tmp_path):
    import hashlib
    import io
    import tarfile

    key = "GW240930_035959-v1"
    cache = tmp_path / "gwtc"
    files = cache / "files"
    files.mkdir(parents=True)
    event = cache / key
    event.mkdir()
    (cache / (key + ".json")).write_text(json.dumps(dict(
        name=key.split("-")[0], version=1, gps=1000, trigger_gps=999.963257, run="O4b",
    )))
    archive = files / "Archived_Skymaps.tar.gz"
    url = f"https://zenodo.org/api/records/1/files/{archive.name}/content"
    with tarfile.open(archive, "w:gz") as t:
        for label in ("IMRPhenomXPHM_SpinTaylor", "SEOBNRv5PHM"):
            member = tarfile.TarInfo(f"inner/file-GW240930_035959-{label}_Skymap_PEDataRelease.fits.gz")
            member.size = len(label)
            t.addfile(member, io.BytesIO(label.encode()))
    raw = archive.read_bytes()
    md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()
    (files / (archive.name + ".json")).write_text(json.dumps(dict(
        url=url, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), md5=md5,
    )))
    (event / "release.json").write_text(json.dumps(dict(
        pe={"waveform_family": "C00:IMRPhenomXPHM-SpinTaylor"},
        files=[dict(key=archive.name, links={"self": url}, size=len(raw), checksum="md5:" + md5)],
    )))
    gw = GW(key, output=tmp_path, offline=True)
    assert gw.catalog_skymap().read_text() == "IMRPhenomXPHM_SpinTaylor"
    assert gw.catalog_skymap(label="C00:SEOBNRv5PHM").read_text() == "SEOBNRv5PHM"
    with pytest.raises(LookupError):
        gw.catalog_skymap(label="C01:SEOBNRv5PHM")
    archive.write_bytes(b"broken")
    with pytest.raises(ValueError, match="cached release mismatch"):
        gw.catalog_skymap()
