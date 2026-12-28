"""Opt-in real-data checks. See docs/usage/gw_coverage.rst for input layout.

JINWU_GW_REPLAY points to a dedicated output folder. Tests never change the
mission cache. The network test also works in an empty directory.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.utils import iers
from jinwu.fermi.gbm import fetch_poshist_for_time, read_gbm_geometry
from jinwu.gw import (
    GraceDBClient,
    GWPipeline,
    GWPipelineInput,
    load_skymap,
    probability_in_footprint,
)
from jinwu.time import scalar_time
from jinwu.utils.provenance import sha256_file, write_json
from mocpy import MOC

pytestmark = pytest.mark.real_data
SID = "S251014cn"
UPDATE = "S251014cn-update.json,0"
BILBY = "Bilby.multiorder.fits,0"
MAP_SHA = "0d5a983d2f829f19a174863f5d589f7d6a0e0c42609525eadf05cfc65e96ed07"


@pytest.fixture
def replay(tmp_path):
    root = Path(os.environ.get("JINWU_GW_REPLAY", tmp_path)).resolve()
    root.mkdir(exist_ok=True, parents=True)
    with iers.conf.set_temp("auto_download", False):
        yield root


def _check(report):
    """Cross-check the exported files against the input and the saved final masks."""
    path = Path(report.output_paths["coverage_json"])
    payload = json.loads(path.read_bytes())
    assert payload["event_processing"] == payload["spectral_analysis"] == "not_run"
    assert payload["probabilities"] == report.probabilities
    sky = load_skymap(report.skymap_source)
    assert sha256_file(report.skymap_source) == report.provenance["sha256"]
    table = Table.read(report.output_paths["coverage_ecsv"])
    assert set(table["instrument"]) == set(report.probabilities)
    assert table.meta["credible_regions"] == report.credible_regions
    assert table.meta["map_sha256"] == report.provenance["sha256"]
    assert table.meta["gbm_status"] == report.coverages[0].status
    for level, stats in report.credible_regions.items():
        key = "GW_" + str(round(100 * float(level)))
        region = MOC.from_fits(path.parent / report.provenance["masks"][key])
        assert abs(probability_in_footprint(sky, region) - stats["probability"]) < 1e-12
        assert region.sky_fraction * 4 * np.pi * (180 / np.pi)**2 == pytest.approx(stats["area_deg2"])
    for row in table:
        p = report.probabilities[row["instrument"]]
        if p is None:
            assert np.ma.is_masked(row["probability"])
        else:
            moc = MOC.from_fits(path.parent / row["mask"])
            key = row["instrument"]
            entry = report.moc_refinement.get(key, report.moc_refinement.get("field:" + key))
            assert row["moc_order"] == entry["order"]
            assert row["convergence"] == {True: "converged", False: "limit", None: "native"}[entry["converged"]]
            if key == "GBM":
                assert row["geometric_probability"] == report.probabilities["GBM_geometric"]
                assert row["state_probability"] == report.probabilities["GBM_state"]
            assert abs(p - row["probability"]) < 1e-12
            assert abs(p - probability_in_footprint(sky, moc)) < 1e-12
    for key in ("allsky_png", "allsky_pdf", "gbm_png", "gbm_pdf", "gbm_earth_png"):
        artifact = Path(report.output_paths[key])
        assert artifact.stat().st_size > 10000 and artifact.parent == path.parent
    assert len(list((path.parent / ".pipeline").glob("*.json"))) == 6
    return path


def _verify_seal(path):
    hashes = json.loads((path.parent / "checksums.json").read_bytes())
    assert all(sha256_file(path.parent / relative) == digest for relative, digest in hashes.items())


@pytest.mark.network
def test_public_versions_and_three_entry_points(replay):
    from ligo.skymap.postprocess import crossmatch

    proxy = os.getenv("JINWU_GW_ALLOW_PROXY_DNS") == "1"
    output = replay / "public"
    cache = replay / "data/gbm"
    client = GraceDBClient(allow_proxy_dns=proxy)
    assert client.metadata(SID)["superevent_id"] == SID
    assert client.search(SID, max_results=1)[0]["superevent_id"] == SID
    listing = client.files(SID)
    names = [SID + "-" + k for k in ("preliminary.json,0", "preliminary.json,1", "initial.json,0", "update.json,0")]
    assert set(names + [BILBY]) <= listing.keys()

    def run(**kwargs):
        job = GWPipelineInput(SID, output, output, gbm_cache=cache, allow_proxy_dns=proxy, **kwargs)
        report = GWPipeline(job).run(resume=True)
        _check(report)
        assert report.probabilities["EP"] is None
        return report

    revisions = []
    for name in names:
        report = run(event=SID, notice_version=name)
        assert report.event.notice_version == name
        assert report.coverages[0].status == "observed"
        revisions.append(report)
    latest = run(event=f"https://gracedb.ligo.org/superevents/{SID}/view/")
    assert latest.event.notice_version == UPDATE
    assert latest.provenance["map_version"] == BILBY
    assert latest.provenance["sha256"] == MAP_SHA
    archived = Path(latest.output_paths["coverage_json"]).parent / "inputs/notice.json"
    assert sha256_file(archived) == latest.provenance["notice_sha256"]
    fits_report = run(skymap=listing[BILBY], time=latest.event.event_time.utc.isot)
    local = run(notice=archived, offline=True)
    pinned = run(event=SID, notice_version=UPDATE, offline=True)
    for item in (fits_report, local, pinned):
        assert item.provenance["sha256"] == MAP_SHA
        assert item.probabilities == latest.probabilities
        assert item.credible_regions == latest.credible_regions
    assert pinned.provenance["selection"] == "offline_pinned"
    assert run(event=SID, notice_version=names[0]).event.notice_version == names[0]
    assert json.loads((output / SID / "current.json").read_bytes())["alert_type"] == "UPDATE"
    summary = []
    for report in revisions:
        sky = load_skymap(report.skymap_source)
        t = sky.to_multiorder_table().copy()
        t.replace_column("UNIQ", t["UNIQ"].astype("i8"))
        interpolated = crossmatch(t, contours=[.5, .9]).contour_areas
        order = np.lexsort((sky.uniq, -sky.prob_density_sr))
        sizes = np.searchsorted(np.cumsum(sky.pixel_probability[order]), [.5, .9])
        for k, level in enumerate(("0.5", "0.9")):
            stats = report.credible_regions[level]
            cell = order[sizes[k]]
            assert 0 <= stats["probability"] - float(level) <= sky.pixel_probability[cell] + 1e-12
            assert abs(stats["area_deg2"] - interpolated[k]) <= sky.pixel_area_sr[cell] * (180 / np.pi)**2 + 1e-8
        summary.append(dict(notice=report.event.notice_version, map=report.provenance.get("map_version"),
                            t0=report.event.event_time.utc.isot, sha256=report.provenance["sha256"],
                            whole_cells=report.credible_regions, interpolated_deg2=list(interpolated),
                            probabilities=report.probabilities, report=report.output_paths["coverage_json"]))
        _verify_seal(Path(report.output_paths["coverage_json"]))
    write_json(replay / "notice-comparison.json", dict(revisions=summary, latest=latest.output_paths,
               local=local.output_paths, fits_url=fits_report.output_paths, offline=pinned.output_paths))
    for day in ("12", "13"):
        fetch_poshist_for_time("2025-10-" + day, cache, allow_proxy_dns=proxy)


def _update_notice(replay):
    notice = replay / "data" / SID / UPDATE
    if not notice.is_file():
        pointer = replay / "public" / SID / "current.json"
        if not pointer.is_file():
            pytest.skip("run the public revision replay first")
        notice = Path(json.loads(pointer.read_bytes())["coverage_json"]).parent / "inputs/notice.json"
    return notice


def test_simulated_ep_crosses_real_earth_limb(replay):
    """Test overlap arithmetic with explicitly synthetic WXT fields, never as event evidence."""
    notice = _update_notice(replay)
    output = replay / "simulated"
    output.mkdir(exist_ok=True)
    layer = dict(instrument="WXT", time="2025-10-14T11:33:23.373", source="SIMULATION, no EP observation", simulated=True,
                 ra_deg=358.6, dec_deg=-25.6, radius_deg=8.)
    fields = [dict(layer, name="SIM WXT A"), dict(layer, name="SIM WXT B"),
              dict(layer, name="SIM candidate", ra_deg=307.66, dec_deg=-20.58, error_radius_deg=.3, confidence=.9)]
    layers = output / "simulated-fields.json"
    if not layers.exists():
        write_json(layers, fields)
    assert json.loads(layers.read_bytes()) == fields
    result = GWPipeline(GWPipelineInput(SID, output, output, notice=notice, offline=True,
                        gbm_cache=replay/"data/gbm", layers=layers)).run(resume=True)
    _check(result)
    p = result.probabilities
    assert p["EP"] == p["WXT"] == p["SIM WXT A"] == p["SIM WXT B"]
    assert 0 < p["GBM_and_EP"] < min(p["GBM"], p["EP"])
    assert p["GBM_and_EP"] == p["GBM_and_WXT"]
    assert "SIM candidate" not in p and len(result.localizations) == 1


def test_prediction_then_observed(replay):
    from gdt.missions.fermi.gbm.poshist import GbmPosHist
    from jinwu.fermi.gbm import (
        GBMFlareInterval,
        check_gbm_coverage,
        select_gbm_detectors,
    )

    cache = (replay / "data/gbm").resolve()
    notice = _update_notice(replay)
    if not cache.is_dir():
        pytest.skip("supply 12–14 October 2025 POSHIST")
    import tempfile

    output = Path(tempfile.mkdtemp(prefix="orbit-", dir=replay))
    isolated = output / "isolated"

    def add(day):
        src = fetch_poshist_for_time(f"2025-10-{day}", cache, download=False)
        target = isolated / src.relative_to(cache)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    add(12)
    add(13)
    inputs = GWPipelineInput(SID, output, output, notice=notice, offline=True, gbm_cache=isolated)
    pipe = GWPipeline(inputs)
    estimate = pipe.run(resume=True)
    before = _check(estimate)
    assert estimate.coverages[0].status == "predicted_30_orbit"
    add(14)
    observed = pipe.run(resume=True)
    after = _check(observed)
    assert before != after and observed.coverages[0].status == "observed"
    assert pipe.run(resume=True).output_paths == observed.output_paths
    assert json.loads((output / SID / "current.json").read_bytes())["coverage_json"] == str(after)
    _verify_seal(before)
    _verify_seal(after)
    predicted, real = estimate.coverages[0], observed.coverages[0]
    for run in (estimate, observed):
        status = run.provenance["saa"]["GBM"]
        assert status["basis"] == run.coverages[0].status
        assert status["reference_utc"] == run.coverages[0].reference_time.utc.isot
        with np.load(run.output_paths["ground_tracks"]) as tracks:
            dt, lon, lat, flag = tracks["GBM"].T
            assert status["in_saa"] is bool(flag[np.argmin(abs(dt))])
            assert abs(status["offset_s"]) <= .6
            assert len(lon) == len(lat) > 1000
    assert observed.provenance["sha256"] == MAP_SHA
    assert predicted.metadata["poshist"]["period_s"] == pytest.approx(5673.95244, abs=.001)
    assert not predicted.metadata["poshist"]["degraded"]
    assert abs((predicted.reference_time - scalar_time("2025-10-12T12:16:24.800")).sec) < .001
    sky = load_skymap(observed.skymap_source)
    with GbmPosHist.open(real.source) as history:
        frame = history.get_spacecraft_frame().at(real.reference_time)
        state = read_gbm_geometry(history, real.reference_time)
        loc = sky.skycoord
        visible = frame.location_visible(loc)
        np.testing.assert_array_equal(visible, state.nadir.separation(loc).deg > state.earth_angular_radius_deg)
        # The older interval API samples the native cadence. Compare the two
        # sides of the limb and its median pointing angles over a short window.
        t = real.reference_time
        def interval(direction):
            return check_gbm_coverage(GBMFlareInterval(SID, direction, t - 1*u.s, t + 1*u.s), history)

        hidden, clear = interval(state.nadir), interval(state.zenith)
        assert hidden.status == "none" and "earth_occulted" in hidden.reasons
        assert clear.coverage_fraction > 0 and clear.cadence_s < 1.1
        chosen = select_gbm_detectors(clear)
        offsets = {name: abs(SkyCoord(ra, dec, unit="deg").separation(state.zenith).deg
                             - clear.detector_angles_deg[name]) for name, ra, dec in state.detector_pointings}
        assert len(offsets) == 14 and max(offsets.values()) < .2
        assert set(chosen.nai) == {"n0", "n6", "n9"} and chosen.bgo == ("b1",)
    assert len(loc) == 21504
    assert abs(sky.pixel_probability[visible].sum() - real.geometric_probability) < 2e-5
    assert real.geometric_probability == pytest.approx(.00145, abs=2e-5)

    def separation(a, b):
        return SkyCoord(*a, unit="deg").separation(SkyCoord(*b, unit="deg")).deg

    a, b = [item.metadata["geometry_state"] for item in (predicted, real)]
    errors = {name: separation(a["detector_pointings"][name], direction)
              for name, direction in b["detector_pointings"].items()}
    assert len(errors) == 14
    earth = separation([a["nadir_ra_deg"], a["nadir_dec_deg"]], [b["nadir_ra_deg"], b["nadir_dec_deg"]])
    assert earth == pytest.approx(8.059, abs=.002)
    write_json(output / "prediction-comparison.json", dict(
        event=SID, map_sha256=MAP_SHA, prediction=before, measured=after, pixel_centers_checked=len(loc),
        legacy_window_s=[-1, 1], legacy_nadir=hidden.status, legacy_zenith=clear.status,
        legacy_detector_angle_offsets_deg=offsets, zenith_nai=chosen.nai, zenith_bgo=chosen.bgo,
        earth_deg=earth, detector_deg=errors, saa_agrees=a["saa"] == b["saa"],
        predicted=predicted.to_dict(), observed=real.to_dict(),
        delta_probability=predicted.probability - real.probability,
        delta_geometric=predicted.geometric_probability - real.geometric_probability,
        tolerance_meaning="absolute numerical MOC integral change, not attitude prediction error",
    ))


@pytest.mark.network
def test_public_comparison_inputs(replay):
    """Populate the optional ESA, GraceDB and GBM comparison datasets in an empty replay."""
    from datetime import datetime, timezone

    from astropy.io import fits
    from jinwu.gw.alert import fetch_http_bytes

    data = replay / "data"
    proxy = os.getenv("JINWU_GW_ALLOW_PROXY_DNS") == "1"

    def download(url, path, event=None):
        origin = path.with_name(path.name + ".source.json")
        if not path.is_file():
            body, final = fetch_http_bytes(url, allow_proxy_dns=proxy, timeout=60.)
            if event:
                assert json.loads(body)["superevent_id"] == event
            else:
                assert body.startswith(b"SIMPLE")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(body)
            write_json(origin, dict(url=url, final=final, utc=datetime.now(timezone.utc).isoformat(),
                                    sha256=sha256_file(path)))
        if origin.is_file():
            assert sha256_file(path) == json.loads(origin.read_bytes())["sha256"]
        if event:
            assert json.loads(path.read_bytes())["superevent_id"] == event
        else:
            header = fits.getheader(path, "EVENTS" if path.suffix == ".fits" else 0)
            assert header["OBS_ID"] == path.name.split("_")[2]
            assert header["DETNAM"] == "FXT" + path.name.split("_")[1].upper()

    for event, version, day in (("S240924aq", "preliminary.json,1", "2024-09-24"),
                                ("S240925n", "update.json,1", "2024-09-25"),
                                ("S251112cm", "initial.json,0", "2025-11-12")):
        name = f"{event}-{version}"
        download(f"https://gracedb.ligo.org/api/v2/superevents/{event}/files/{name}", data/event/name, event)
        fetch_poshist_for_time(day, data/"gbm", allow_proxy_dns=proxy)

    base = ("https://emds.esac.esa.int/service/data?retrieval_type=PRODUCT&QUERY="
            "SELECT+filepath,filename+from+einsteinprobe.fxt_product+WHERE+filename=")
    for stem in ("a_11900008267_ff", "b_11900008267_ff", "b_06800000123_pw"):
        for suffix in ("cl_3ac.fits", "3ac.expo"):
            name = f"fxt_{stem}_01_po_{suffix}"
            download(f"{base}'{name}'", data/"ep"/name)


def test_archive_fxt_and_gti_gap(replay):
    """ESA EMDS fixed pointing versus an observation containing a GTI gap."""
    from jinwu.ep.observation import pointing_exposure

    data = replay / "data"
    for sid, version, obs, modules in [
        ("S240924aq", "preliminary.json,1", "11900008267", "ab"),
        ("S240925n", "update.json,1", "06800000123", "b"),
    ]:
        notice = data / sid / f"{sid}-{version}"
        if not notice.is_file():
            pytest.skip("supply the two ESA/GraceDB replay datasets")
        fields = []
        for module in modules:
            event, = (data / "ep").glob(f"fxt_{module}_{obs}_*po_cl_3ac.fits")
            fields.append(dict(instrument="FXT", name="FXT-" + module.upper(), events=str(event),
                               exposure=str(pointing_exposure(event)), source=f"ESA EMDS {obs}",
                               fixed_pointing=True))
        output = replay / "ep"
        layers = output / sid / "fxt-layers.json"
        layers.parent.mkdir(parents=True, exist_ok=True)
        if not layers.exists():
            write_json(layers, fields)
        assert json.loads(layers.read_bytes()) == fields
        result = GWPipeline(GWPipelineInput(sid, output, output, notice=notice, offline=True,
                            gbm_cache=data / "gbm", layers=layers)).run(resume=True)
        path = _check(result)
        if sid == "S240924aq":
            assert [item.status for item in result.coverages[1:]] == ["provided", "provided"]
            assert result.probabilities["EP"] == result.probabilities["GBM_and_EP"] == 0
            ep = MOC.from_fits(path.parent / result.provenance["masks"]["EP"])
            assert ep.sky_fraction > 0 and ep.intersection(result.coverages[0].footprint.moc) == ep
        else:
            assert result.coverages[1].reasons == ("outside_gti",)
            assert result.probabilities["EP"] is result.probabilities["GBM_and_EP"] is None


def test_initial_s251112cm(replay):
    """Independent pixel-center comparison with the 68.6% quoted in GCN 42655."""
    root = replay / "data"
    name = "S251112cm"
    notice = root / name / (name + "-initial.json,0")
    if not notice.exists():
        pytest.skip("supply S251112cm INITIAL and its daily POSHIST")
    result = GWPipeline(GWPipelineInput(name, replay, replay / "control", notice=notice,
                        gbm_cache=root / "gbm", offline=True)).run(resume=True)
    _check(result)
    c = result.coverages[0]
    assert round(100 * c.metadata["mask_probabilities"]["geometry"], 1) == 68.6
    assert abs(c.geometric_probability - c.metadata["mask_probabilities"]["geometry"]) < .001
