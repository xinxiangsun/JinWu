"""Regression checks for the optional map boundary and shared sky projections."""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from jinwu.coordination import (
    ExposureField,
    coverage_at,
    coverage_history,
    plot_coverage_timeline,
    plot_sky_coverage,
)
from jinwu.localization import Localization, SkyFootprint
from jinwu.plotting.sky import tangent_wcs
from jinwu.time import Time


def test_analytic_regions_and_localization_without_optional_maps():
    position = SkyCoord(359, 22, unit="deg")
    loc = Localization("source", position, 12 * u.arcmin, confidence=0.995, instrument="A")
    fields = [
        SkyFootprint("A", center=position, radius=5 * u.deg),
        SkyFootprint("B", vertices=SkyCoord([350, 10, 20], [12, 12, 32], unit="deg")),
    ]
    fig, (sky, local) = plot_sky_coverage(
        view="both",
        central_ra=180 * u.deg,
        center=position,
        radius=8 * u.deg,
        localizations=[loc],
        footprints=fields,
        colors={"A": "#AE5522"},
    )
    try:
        fig.canvas.draw()
        assert sky.name == "mollweide" and local.wcs.has_celestial
        assert np.isnan(sky.lines[0].get_xdata()).any()  # No line across the RA seam.
        assert np.rad2deg(sky.lines[-1].get_xdata()[0]) == pytest.approx(-179)
        assert sky.lines[-1].get_color() == "#AE5522"
        assert any("99.5%" in t.get_text() for t in fig.legends[0].texts)
        assert len(local.patches) == 2
        marker = local.lines[-1]
        np.testing.assert_allclose(np.ravel(marker.get_data()), local.wcs.world_to_pixel(position))
        east = position.directional_offset_by(90 * u.deg, 1 * u.deg)
        assert local.wcs.world_to_pixel(east)[0] < marker.get_xdata()[0]
    finally:
        plt.close(fig)


def test_existing_wcs_and_timeline_filter_half_open_gti():
    p = SkyCoord(5, 40, unit="deg")
    t = Time("2025-01-01T00:00:00")
    region = SkyFootprint("B", center=p, radius=1 * u.deg)
    field = ExposureField(region, ((t, t + 1 * u.s),))
    wcs = tangent_wcs(p, 4 * u.deg)
    fig = plt.figure(layout="constrained")
    sky = fig.add_subplot(211, projection=wcs)
    timeline = fig.add_subplot(212)
    colors = {"B": "#ae5522"}
    try:
        assert plot_sky_coverage(
            view="local",
            ax=sky,
            background=(np.zeros((512, 512)), wcs),
            footprints=[field],
            at=t,
            colors=colors,
            legend=False,
        ) == (fig, sky)
        plot_coverage_timeline({"B": field.intervals}, t0=t, colors=colors, ax=timeline)
        fig.canvas.draw()
        np.testing.assert_allclose(sky.patches[0].get_edgecolor(), timeline.collections[0].get_facecolor()[0])
        with pytest.raises(ValueError, match="no sky layers"):
            plot_sky_coverage(footprints=[field], at=t + 1 * u.s)
        with pytest.raises(ValueError, match="Mollweide"):
            plot_sky_coverage(footprints=[field], ax=timeline)
        with pytest.raises(ValueError, match="different WCS"):
            plot_sky_coverage(
                view="local",
                ax=sky,
                footprints=[field],
                background=(np.zeros((512, 512)), tangent_wcs(p, 2 * u.deg)),
            )
        with pytest.raises(ValueError, match="localization"):
            ExposureField(SkyFootprint("A", kind="credible", center=p, radius=4 * u.deg), field.intervals)
    finally:
        plt.close(fig)


def test_area_history_unions_are_independent_of_probability_maps():
    pytest.importorskip("mocpy")
    p = SkyCoord(123, 18, unit="deg")
    t = Time("2025-01-01T00:00:00")
    moc = SkyFootprint("A", center=p, radius=4 * u.deg).as_moc(8)
    f = ExposureField(SkyFootprint("A", moc, kind="integrated_exposure"), ((t, t + 3 * u.s),))
    g = ExposureField(SkyFootprint("B", moc), ((t + 2 * u.s, t + 6 * u.s),))
    with pytest.raises(ValueError, match="GTI"):
        plot_sky_coverage(footprints=[f.footprint], at=t)
    table, union = coverage_history(None, [g, f], time=t)
    assert list(table["instrument"]) == ["A", "B"]
    assert table["cumulative"].mask.all()
    np.testing.assert_allclose(table["cumulative_area_deg2"], table["area_deg2"][0])
    assert union == moc
    forecast = SkyFootprint("Forecast", moc, metadata={"predicted": True})
    with pytest.raises(ValueError, match="predicted"):
        ExposureField(forecast, f.intervals)
    assert coverage_at([f, g], time=t + 6 * u.s) == {}
    assert coverage_at([f, g], time=t + 2 * u.s)["all_active"] == moc
