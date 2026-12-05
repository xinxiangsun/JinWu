from jinwu.core.instruments import Catalog, DataFile, Manifest, SpectrumBundle


def test_catalog_orders_fxt_pairs_and_skips_ineligible_members(tmp_path):
    def bundle(obsid, module, label, *, instrument="FXT", status="ready"):
        source = DataFile(tmp_path / f"{label}.pha", "source_pha", "test", "EP", instrument)
        return SpectrumBundle(source, None, None, None, module, obsid, status=status, source_id=label)

    bundles = [
        bundle("second", "FXTB", "b2"),
        bundle("first", "FXTA", "a1", instrument="fxt"),
        bundle("first", "FXTB", "b1"),
        bundle("second", "FXTA", "a2-ready"),
        bundle("second", "FXTA", "a2-selected"),
        bundle("second", "FXTA", "a2-partial", status="partial"),
        bundle("wrong-instrument", "FXTA", "a3", instrument="WXT"),
        bundle("wrong-instrument", "FXTB", "b3"),
        bundle("lowercase", "fxta", "lowercase-a"),
        bundle("lowercase", "FXTB", "lowercase-b"),
        bundle(None, "FXTA", "no-obsid-a"),
        bundle(None, "FXTB", "no-obsid-b"),
    ]
    catalog = Catalog(tmp_path, [Manifest(tmp_path, "EP", "FXT", "test", bundles=bundles)])

    raw = catalog.joint_bundles
    assert [(joint.obsid, joint.modules) for joint in raw] == [
        (obsid, ("FXTA", "FXTB")) for obsid in ("second", "first")
    ]
    assert [tuple(item.source_id for item in joint.bundles) for joint in raw] == [
        ("a2-selected", "b2"), ("a1", "b1")
    ]
