from dataclasses import asdict, replace
from math import inf, nextafter

import pytest

from jinwu.instruments.config import FXT
from jinwu.ep.fxt import FXTInput, FXTPipeline, FXTResult
from jinwu.utils.provenance import write_json


@pytest.mark.parametrize(
    ("configured_band", "explicit_band", "expected_band"),
    [
        ((0.3, 10.0), None, (0.3, 10.0)),
        ((0.5, 10.0), None, (0.5, 10.0)),
        ((0.3, 10.0), (0.7, 8.0), (0.7, 8.0)),
        (None, None, (0.4, 9.0)),
    ],
)
def test_fxt_fit_band_precedence(tmp_path, configured_band, explicit_band, expected_band):
    config = FXT(energy_range_keV=(0.4, 9.0))
    config.spectrum = replace(config.spectrum, fit_energy_range_keV=configured_band)
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20)

    pipeline = FXTPipeline(data, config=config, fit_energy_range=explicit_band)

    assert pipeline.fit_band == expected_band
    assert config.spectrum.fit_energy_range_keV == configured_band


def test_fxt_default_fit_band_is_owned_by_the_preset(tmp_path):
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20)
    pipeline = FXTPipeline(data)

    assert data.target_name == data.target_id == "test"
    assert pipeline.config.energy_range_keV == (0.3, 10.0)
    assert pipeline.fit_band == pipeline.config.spectrum.fit_energy_range_keV == (0.3, 10.0)


def test_fxt_rejects_wrong_standard_products_before_fitting(tmp_path):
    root = tmp_path / "raw"
    workspace = tmp_path / "prepared"
    obsid = "00000000001"
    source = FXTInput(target_id="target", root=root, ra_deg=1.0, dec_deg=2.0, obsids=(obsid,),
                      intervals={obsid: [(60, 70)]}, response_compatible=True, output_root=tmp_path / "fit")
    report = write_json(workspace / "fxt_products.json", {
        "stage": "standard_products", "input": source, "spectrum": FXT.default_spectrum,
    })
    standard = FXTResult(workspace, "completed", epoch_results=[{"obsid": obsid}],
                         count_band_keV=(0.3, 10.0), products={"report": str(report)})
    for changes, reason in [
        ({"output_root": root / "results"}, "outside the input product directory"),
        ({"obsids": ("00000000002",)}, "requested observation IDs"),
        ({"target_id": "other"}, "requested source"),
        ({"trigger_time_utc": "2026-01-19T00:13:48"}, "intervals changed in mission time"),
    ]:
        with pytest.raises(ValueError, match=reason):
            FXTPipeline(replace(source, **changes)).run(standard=standard)
    assert not root.exists()


def test_fxt_legacy_standard_products_require_explicit_full_grid(tmp_path):
    data = FXTInput(target_id="target", root=tmp_path / "raw", ra_deg=1.0, dec_deg=2.0)
    report = write_json(tmp_path / "fxt_products.json", {"stage": "standard_products", "input": data})
    standard = FXTResult(tmp_path, "completed", count_band_keV=(0.3, 10.0), products={"report": str(report)})
    with pytest.raises(ValueError, match="spectral settings changed"):
        FXTPipeline(data)._validate_standard(standard, 0.0)
    legacy = FXT(spectrum=replace(FXT.default_spectrum, group_channel_range=None))
    FXTPipeline(data, config=legacy)._validate_standard(standard, 0.0)


def test_fxt_reanchors_prepared_count_plots_without_changing_the_extraction(tmp_path, monkeypatch):
    from astropy.table import Table
    from jinwu.ep.fxt import pipeline as module
    from jinwu.time import Time

    obsid = "00000000001"
    trigger = "2026-01-19T00:13:48"
    t0 = float(Time(trigger, scale="utc").ep)
    workspace = tmp_path / "prepared"
    source = FXTInput(target_id="target", root=tmp_path / "raw", ra_deg=1.0, dec_deg=2.0, obsids=(obsid,),
                      intervals={obsid: [(nextafter(t0 + 60, inf), t0 + 70)]}, response_compatible=True)
    report = write_json(workspace / "fxt_products.json", {
        "stage": "standard_products", "input": source, "spectrum": FXT.default_spectrum,
    })
    prefix = f"{obsid}:seg000:FXTA:epoch_count"
    curve = workspace / "counts.ecsv"
    original_plot = workspace / "counts.png"
    table = Table({"time": [t0 + 65], "bin_width": [10.0], "fractional_exposure": [1.0],
                   "source_rate": [1.0], "source_error": [0.1], "background_rate": [0.2],
                   "background_error": [0.1], "net_rate": [0.8], "net_error": [0.14]}, meta={"alpha": 1.0})
    table.write(curve, format="ascii.ecsv")
    original_plot.write_text("absolute MET")
    row = {"obsid": obsid, "segment": "seg000", "t_start": t0 + 60, "t_stop": t0 + 70,
           "t_center": t0 + 65, "t0_utc": None}
    standard = FXTResult(workspace, "partial", epoch_results=[{"obsid": obsid, "segment": "seg000", "status": "failed"}],
                         count_rows=[row], count_band_keV=(0.3, 10.0), products={"report": str(report),
                         f"{prefix}_net_ecsv": str(curve), f"{prefix}_plot_png": str(original_plot)})

    def plot(curve_data, base, *, timezero, **kwargs):
        assert curve_data.time[0] - timezero == 65
        base.parent.mkdir(parents=True)
        path = base.with_suffix(".png")
        path.write_text("seconds since T0")
        return (path,)

    monkeypatch.setattr(module, "plot_net_lightcurve", plot)
    output = tmp_path / "fit"
    pipeline = FXTPipeline(replace(source, output_root=output, trigger_time_utc=trigger,
                                   intervals={obsid: [(60, 70)]}), galactic_nh_1e22=0.1)
    result = pipeline.run(standard=standard)
    assert result.count_rows[0]["t_center"] == 65
    assert result.count_rows[0]["time_reference"] == "seconds_since_t0"
    assert result.products[f"{prefix}_net_ecsv"] == str(curve)
    assert result.products[f"{prefix}_plot_png"].startswith(str(output))
    assert original_plot.read_text() == "absolute MET"


def test_fxt_discovery_prepares_only_the_requested_observation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle
    from jinwu.ep.fxt import pipeline as module

    obsids = ("00000000001", "00000000002")
    bundles = []
    for obsid in obsids:
        source = DataFile(tmp_path / f"{obsid}.pha", "source_pha", "test", "EP", "FXT",
                          obsid=obsid, module="FXTA", source_id="1")
        bundles.append(SpectrumBundle(source, None, None, None, "FXTA", obsid))
    catalog = Catalog(tmp_path, [Manifest(tmp_path, "EP", "FXT", "test", bundles=bundles)])
    monkeypatch.setattr(module, "scan", lambda *args, **kwargs: catalog)

    def prepare(inputs, **options):
        assert [bundle.obsid for bundle in inputs.bundles] == [obsids[0]]
        return SimpleNamespace(spectra=[SimpleNamespace(source_pha=bundles[0].source_pha.path, source_id=None)])

    monkeypatch.setattr(module, "prepare_spectra", prepare)
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20, obsids=obsids[:1])
    spectra, _ = FXTPipeline(data)._discover(tmp_path / "output", False)
    assert spectra[0].source_id == "1"


def test_automatic_fxt_segments_preserve_common_gti_gaps(tmp_path, monkeypatch):
    from astropy.io import fits
    from jinwu.ep.fxt import pipeline as module

    paths = []
    for index, (start, stop) in enumerate((([0, 20], [10, 30]), ([2, 21], [8, 25]))):
        gti = fits.BinTableHDU.from_columns([
            fits.Column(name="START", format="D", array=start),
            fits.Column(name="STOP", format="D", array=stop),
        ], name="GTI")
        path = tmp_path / f"region-{index}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(name="EVENTS"), gti]).writeto(path)
        paths.append(path)
    monkeypatch.setattr(module, "_time_offset", lambda header: 0.0)
    data = FXTInput(target_id="example", root=tmp_path, ra_deg=1, dec_deg=2,
                    response_compatible=True, segment_seconds=4.0)
    pipeline = FXTPipeline(data)
    monkeypatch.setattr(pipeline, "_region_events", lambda *args: (
        ("src", paths[0], None), ("bkg", paths[1], None),
    ))
    segments, common, _ = pipeline._automatic_intervals([None], [], 0.0)
    assert common == [(2, 8), (21, 25)]
    assert segments == [(2, 6), (6, 8), (21, 25)]


def test_fxt_catalog_selection_preserves_events_and_can_be_reused(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jinwu.ep.fxt import pipeline as module
    from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle

    obsid = "00000000003"
    bundles = []
    files = []
    for detector in ("FXTA", "FXTB"):
        for source_label in ("1", "2"):
            source = DataFile(tmp_path / f"{detector}-{source_label}.pha", "source_pha",
                              "test", "EP", "FXT", obsid=obsid, module=detector, source_id=source_label)
            bundles.append(SpectrumBundle(source, None, None, None, detector, obsid, source_id=source_label))
            files.append(source)
            for region in ("src", "bkg"):
                files.append(DataFile(
                    tmp_path / f"{detector}-{source_label}-{region}.evt", "cleaned_event",
                    "test", "EP", "FXT", obsid=obsid, module=detector, source_id=source_label,
                    meta={"region": region},
                ))
    aux = DataFile(tmp_path / "attitude.fits", "attitude", "test", "EP", "FXT", obsid=obsid)
    manifest = Manifest(tmp_path, "EP", "FXT", "test", files=[*files, aux], bundles=bundles)
    catalog = Catalog(tmp_path, [manifest]).select_source("2")

    def unexpected_scan(*args, **kwargs):
        pytest.fail("An existing FXT catalog must be used without rescanning")

    def prepare(data, **kwargs):
        return SimpleNamespace(spectra=[
            SimpleNamespace(source_pha=item.source_pha.path, source_id=None, module=item.module, obsid=item.obsid)
            for item in data.bundles
        ])

    monkeypatch.setattr(module, "scan", unexpected_scan)
    monkeypatch.setattr(module, "prepare_spectra", prepare)
    from jinwu.workflows.pipeline import pipeline

    for config, expected, name_keyword in (
        (FXT(detector="FXTB"), ["FXTB"], "target_name"),
        (FXT(), ["FXTA", "FXTB"], "target_id"),
    ):
        job = pipeline(
            config, catalog, ra_deg=10, dec_deg=20, obsids=(obsid,),
            output_root=tmp_path.parent / "results", galactic_nh_1e22=0.1,
            **{name_keyword: "EP-example"},
        )
        assert job.input.root == tmp_path and job.galactic_nh == 0.1
        assert job.input.target_name == "EP-example"
        data = asdict(job.input)
        assert data["target_id"] == "EP-example"
        assert "target_name" not in data
        spectra, manifests = job._discover(tmp_path / "results", False)
        assert [item.module for item in spectra] == expected
        assert len(manifests) == 1 and aux in manifests[0].files
        for spectrum in spectra:
            assert [path.name for _, path, _ in job._region_events(spectrum, manifests)] == [
                f"{spectrum.module}-2-src.evt", f"{spectrum.module}-2-bkg.evt",
            ]
    assert [(item.module, item.source_id) for item in catalog.bundles] == [("FXTA", "2"), ("FXTB", "2")]
    assert len(catalog.joint_bundles) == 1
    assert len(catalog.manifests[0].files) == 7
    assert len(manifest.bundles) == 4 and len(manifest.files) == 13


def test_fxt_catalog_rejects_ambiguity_and_conflicting_inputs(tmp_path):
    from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle

    obsid = "00000000003"
    source = DataFile(tmp_path / "source.pha", "source_pha", "test", "EP", "FXT", obsid=obsid)
    bundle = SpectrumBundle(source, None, None, None, "FXTA", obsid)
    manifest = Manifest(tmp_path, "EP", "FXT", "test", bundles=[bundle])
    options = dict(config=FXT(), target_id="test", ra_deg=10, dec_deg=20)

    with pytest.raises(ValueError, match="Ambiguous FXT spectra"):
        FXTPipeline.from_catalog(Catalog(tmp_path, [manifest, manifest]), **options)
    split = replace(manifest, bundles=[replace(bundle, source_id="1"),
                                       replace(bundle, module="FXTB", source_id="2")])
    with pytest.raises(ValueError, match="Ambiguous FXT sources"):
        FXTPipeline.from_catalog(Catalog(tmp_path, [split]), **options)
    with pytest.raises(ValueError, match="found FXT, WXT"):
        foreign = Manifest(tmp_path, "EP", "WXT", "test")
        FXTPipeline.from_catalog(Catalog(tmp_path, [manifest, foreign]), **options)
    with pytest.raises(ValueError, match="requested observations"):
        FXTPipeline.from_catalog(Catalog(tmp_path, [manifest]), obsids=("unavailable",), **options)
    with pytest.raises(ValueError, match="either an FXT catalog or explicit spectra"):
        FXTPipeline.from_catalog(Catalog(tmp_path, [manifest]), spectra=(object(),), **options)


def test_fxt_catalog_requires_consistent_target_names(tmp_path):
    from jinwu.instruments import Catalog

    catalog = Catalog(tmp_path)
    options = dict(config=FXT(), ra_deg=10, dec_deg=20)
    with pytest.raises(TypeError, match="target_name is required"):
        FXTPipeline.from_catalog(catalog, **options)
    with pytest.raises(ValueError, match="target_name and target_id must agree"):
        FXTPipeline.from_catalog(catalog, target_name="EP-example", target_id="other", **options)
