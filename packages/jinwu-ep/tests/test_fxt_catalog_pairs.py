from jinwu.core.instruments import Catalog, DataFile, Manifest, SpectrumBundle
from jinwu.core import spectrum_prep


def test_raw_and_prepared_fxt_pairs_use_last_eligible_member(tmp_path, monkeypatch):
    def bundle(obsid, module, label, *, instrument="FXT", status="ready"):
        source = DataFile(tmp_path / f"{label}.pha", "source_pha", "test", "EP", instrument)
        return SpectrumBundle(source, None, None, None, module, obsid, status=status, source_id=label)

    bundles = [
        bundle("second", "FXTB", "b2"),
        bundle("first", "FXTA", "a1", instrument="fxt"),
        bundle("first", "FXTB", "b1"),
        bundle("second", "FXTA", "a2-ready"),
        bundle("second", "FXTA", "a2-fails-preparation"),
        bundle("second", "FXTA", "a2-partial", status="partial"),
        bundle("wrong-instrument", "FXTA", "a3", instrument="WXT"),
        bundle("wrong-instrument", "FXTB", "b3"),
        bundle("lowercase", "fxta", "lowercase-a"),
        bundle("lowercase", "FXTB", "lowercase-b"),
        bundle(None, "FXTA", "no-obsid-a"),
        bundle(None, "FXTB", "no-obsid-b"),
    ]
    catalog = Catalog(tmp_path, [Manifest(tmp_path, "EP", "FXT", "test", bundles=bundles)])

    def prepare(bundle, **kwargs):
        status = "failed" if bundle.source_id == "a2-fails-preparation" else bundle.status
        return spectrum_prep.PreparedSpectrum(
            instrument=bundle.source_pha.instrument,
            obsid=bundle.obsid,
            module=bundle.module,
            detector=bundle.detector,
            source_id=bundle.source_id,
            source_pha=bundle.source_pha.path,
            grouped_pha=None,
            background_pha=None,
            arf=None,
            rmf=None,
            group_min=3,
            energy_range_keV=(0.3, 10.0),
            status=status,
        )

    monkeypatch.setattr(spectrum_prep, "_prepared_from_bundle", prepare)

    raw = catalog.joint_bundles
    assert [(joint.obsid, joint.modules) for joint in raw] == [
        (obsid, ("FXTA", "FXTB")) for obsid in ("second", "first", "wrong-instrument")
    ]
    assert [tuple(item.source_id for item in joint.bundles) for joint in raw] == [
        ("a2-fails-preparation", "b2"), ("a1", "b1"), ("a3", "b3")
    ]

    prepared = spectrum_prep.prepare_spectra(catalog, outdir=tmp_path / "prepared")
    assert prepared.status == "failed"
    assert [(joint.obsid, joint.modules) for joint in prepared.joint_spectra] == [
        (obsid, ("FXTA", "FXTB")) for obsid in ("second", "first")
    ]
    assert [tuple(item.source_id for item in joint.spectra) for joint in prepared.joint_spectra] == [
        ("a2-ready", "b2"), ("a1", "b1")
    ]
