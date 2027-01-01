"""Regression checks for jointly measured and partially observed source populations."""
from itertools import permutations

import astropy.units as u
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from jinwu.physics.energetics import energetics
from jinwu.physics.relations import GRB_RELATIONS
from jinwu.statistics import LinearRelation, RelationSource, efron_petrosian, partial_correlation


def test_joint_normal_censoring_on_either_axis():
    mu, tau, a, b, s = 1., .9, .2, -.5, .3
    x, y = .3, -.1
    opts = dict(x_population=(mu, tau), x_error=.2, y_error=.4, xy_cov=-.05)
    mx, my = mu, a + b*mu
    vx, vy, c = tau**2 + .04, b*b*tau**2 + .16 + s*s, b*tau**2 - .05
    expected = multivariate_normal.logpdf([x, y], [mx, my], [[vx, c], [c, vy]])
    assert LinearRelation([x], [y], **opts).loglike(a,b,s) == pytest.approx(expected)
    for coord, value, mean, var in [("censor", x, mx, vx), ("x_censor", y, my, vy)]:
        # At any given threshold the two complementary limits integrate
        # over that coordinate, leaving only the other marginal.
        ll = [LinearRelation([x], [y], **opts, **{coord: flag}).loglike(a,b,s)
              for flag in ("upper", "lower")]
        assert np.logaddexp(*ll) == pytest.approx(norm.logpdf(value, mean, np.sqrt(var)))
    cens = LinearRelation([0., 1.], [-30., 30.], censor=["upper", "lower"])
    assert cens.loglike(0.,0.,1.) == pytest.approx(2*norm.logcdf(-30.))
    with pytest.raises(ValueError, match="covariance"):
        LinearRelation([0.], [1.], x_error=.1, y_error=.1, xy_cov=.02)
    with pytest.raises(ValueError, match="detections only"):
        cens.fit("odr")


def test_paired_posterior_prior_removal_and_likelihood_quadrature():
    x, y = np.array([-.6, .3, .9]), np.array([.1, .2, .7])
    w, prior = np.array([.2, .3, .5]), np.array([.3, .1, .4])
    source = RelationSource.from_posterior(x, y, weights=w, log_prior=np.log(prior))
    line = LinearRelation(sources=[source], x_population=(0., 1.))
    summands = w/prior * norm.pdf(x) * norm.pdf(y, .5*x, .25)
    assert line.loglike(0., .5, .25) == pytest.approx(np.log(summands.sum()))
    assert line.effective_samples(0.,.5,.25)[0] == pytest.approx(summands.sum()**2/(summands@summands))
    with pytest.raises(TypeError, match="log_prior"):
        RelationSource.from_posterior(x, y)
    with pytest.raises(ValueError, match="x_population"):
        LinearRelation(sources=[source])
    with pytest.raises(ValueError, match="interim"):
        RelationSource.from_posterior(x, y, log_prior=[1., -np.inf, 0.])
    surface = RelationSource.from_likelihood(
        np.linspace(-3, 3, 151), np.linspace(-4, 4, 161),
        lambda xx, yy: norm.logpdf(xx, .3, .2) + norm.logpdf(yy, .6, .3))
    direct = LinearRelation([.3],[.6],x_error=.2,y_error=.3,x_population=(0.,1.))
    grid = LinearRelation(sources=[surface], x_population=(0., 1.))
    assert grid.loglike(.4, .5, .2) == pytest.approx(direct.loglike(.4, .5, .2), abs=1e-10)


def test_missing_values_cannot_give_a_source_extra_weight():
    prior = np.ma.array([0., -600.], mask=[False, True])
    grid = np.ma.array([[0., 0.], [0., 600.]], mask=[[0, 0], [0, 1]])
    with pytest.raises(ValueError, match="Missing"):
        RelationSource.from_posterior([1, 2], [1, 2], log_prior=prior)
    with pytest.raises(ValueError, match="Missing"):
        RelationSource.from_likelihood([1, 2], [1, 2], grid)
    with pytest.raises(ValueError, match="censor"):
        LinearRelation([1, 2], [1, 2], censor=np.ma.array(["upper", "detected"], mask=[0, 1]))
    assert len(RelationSource.from_likelihood([1, 2], [1, 2], grid.filled(-np.inf)).x) == 3


def test_mle_bces_odr_and_posterior_predictive():
    x = np.linspace(-2, 2, 60)
    y = .2 + .7*x + np.random.default_rng(42).normal(size=x.size)*.3
    line = LinearRelation(x, y, y_error=.1)
    b, a = np.polyfit(x, y, 1)
    estimate = line.fit()
    np.testing.assert_allclose([estimate.intercept, estimate.slope, estimate.scatter],
        [a, b, np.sqrt(np.mean((y-a-b*x)**2)-.01)], atol=1e-6)
    assert line.fit("bces_yx").slope == pytest.approx(b)
    assert line.fit("odr").slope == pytest.approx(b, abs=1e-7)
    yclip = np.maximum(-.5, y)
    limits = LinearRelation(x, yclip, censor=np.where(y < -.5, "upper", "detected"), y_error=.1)
    post = limits.posterior([0.,.1,.2,.3,.4], [.4,.6,.7,.8], [.1,.2,.3,.5])
    assert post.weights.sum() == pytest.approx(1.)
    assert np.all(np.diff(post.summary()["slope"]) >= 0)
    with pytest.raises(ValueError, match="threshold"):
        post.predictive_check()
    ppc = post.predictive_check(detection_floor=-.5, seed=17)
    assert 0 < ppc["tail_fraction"] < 1
    assert post.predict([0., 1.], size=4, seed=17).shape == (4,2)


def test_unidentified_or_unbounded_line_is_not_a_measurement():
    x = np.arange(3.)
    fit = LinearRelation(
        [-1., -.5, 0., .5, 1.], [-.3, -.1, .1, .15, .4],
        x_error=.04, y_error=.1, xy_cov=.001,
        censor=["upper", "detected", "detected", "detected", "lower"],
    ).fit()
    assert fit.scatter_at_bound and fit.scatter == 0.
    with pytest.raises(ValueError, match="zero-scatter"):
        LinearRelation(x, x).fit()
    with pytest.raises(ValueError, match="intercept"):
        LinearRelation(x, x, y_error=.2, censor="upper").fit()
    with pytest.raises(ValueError, match="finite ML slope"):
        LinearRelation(x, x, y_error=.2, censor=["upper", "detected", "lower"]).fit()
    with pytest.raises(ValueError, match="distinct x"):
        LinearRelation(x*0, x, x_error=.1, y_error=.1).fit("odr")


def test_redshift_residuals_and_tied_risk_sets():
    z = np.arange(6)
    x = np.array([1., 2., -1., 0., .5, -2.])
    y = 4*z - x
    assert partial_correlation(x,y,z,method="pearson") == pytest.approx(-1.)
    with pytest.raises(ValueError, match="Degenerate"):
        partial_correlation(x,z,z)
    # Exact conditional permutation distribution under truncation. Two tied
    # groups and repeated z values test both finite-population corrections.
    z, minimum = [0., 0., 1., 2., 3.], [0., 0., 1., 2., 2.]
    tau = [efron_petrosian(z, p, minimum).tau for p in set(permutations([1.,1.,2.,2.,3.]))
           if np.all(np.array(p) >= minimum)]
    np.testing.assert_allclose([np.mean(tau),np.var(tau)], [0.,1.], atol=1e-13)
    with pytest.raises(ValueError, match="threshold"):
        efron_petrosian([.1, .2], [1, 2], [0, 3])


def test_grb_pivots_and_energetics_rows():
    for axes in GRB_RELATIONS.values():
        x = 0. if axes.x_key == "redshift" else axes.x_pivot
        np.testing.assert_allclose(axes.coordinates(x,axes.y_pivot),[0,0])
    amati = GRB_RELATIONS["amati"]
    with pytest.raises(u.UnitConversionError):
        amati.coordinates(1.*u.s, 10*u.keV)
    r = energetics(dict(epeak=[2., 5.], alpha=-1., beta=-2.3, fluence=1e-7, weight=[2, 1]),
                   redshift=2., observer_band=(.5, 4))
    src = amati.posterior_source(r, log_prior=0.)
    np.testing.assert_allclose(src.x, np.log10(r.samples["eiso"].value/1e52))
    np.testing.assert_allclose(src.y, np.log10(np.array([.06,.15])))
    np.testing.assert_allclose(np.exp(src.log_weight), [2/3, 1/3])
