"""时标（T100/T90/T50 等）计算方法。

时标分析模块提供两种方法：

1. :func:`txx` —— EXTraS 背景时间变换定窗 + 有符号累计 + Koshut 误差；
2. :func:`txx_iterbkg` —— 迭代背景自洽的分箱贝叶斯块法（移植自
   HEASoft 6.37 ``burstcube/lib/bayesian_lc.py``），含 Giacomo 技巧、
   循环检测收敛与整条流水线的 Poisson 重采样误差。

``jinwu.timing.timescale`` 保留两种方法的公开入口。
"""

from __future__ import annotations

from pathlib import Path as _Path
from typing import Literal, Optional, Sequence

import numpy as np
from astropy.stats import bayesian_blocks

from jinwu.ogip.base import LightcurveDataBase, EventDataBase
from jinwu.ogip.bins import _positive_scalar_or_none as _txx54_positive_scalar
from jinwu.statistics.significance import li_ma_snr

from .duration_inputs import (
    _duration_fixed_edges, _require_matching_duration_clock,
    _txx54_convert_event_inputs,
    _txx54_event_input_to_dict as _txx54_event_input_to_dict,
    _txx54_read_event_object as _txx54_read_event_object,
    _txx54_read_evt_file as _txx54_read_evt_file,
)
from .duration_quantiles import (
    _crossing_midpoint, _duration_koshut, _duration_plateau, _quantile_interval,
    _signed_cumulative_curve,
    _txx54_asymm_err_from_samples as _txx54_asymm_err_from_samples,
    _txx54_robust_sigma as _txx54_robust_sigma,
)
from .iterative import IterativeBBResult, iterative_bayesian_blocks, txx_iterbkg

__all__ = [
    "txx",
    "IterativeBBResult",
    "iterative_bayesian_blocks",
    "txx_iterbkg",
]


def _duration_event_blocks(times: np.ndarray, start: float, stop: float, p0: float) -> np.ndarray:
    """Event BB edges on a known observing interval (same units as times).

    Astropy uses the first/last event as its outside edges. Replace those two
    edges with the observation boundaries, rather than adding artificial end
    blocks containing only the first or last photon.
    """
    if times.size < 2 or np.unique(times).size < 2:
        return np.asarray([start, stop])
    edges = np.asarray(bayesian_blocks(times, fitness='events', p0=p0), float)
    return np.r_[start, edges[1:-1], stop]


def _duration_reference_boundary_options(overrides: Optional[dict] = None) -> dict:
    """Reference WXT edge-refinement settings; every value is in seconds.

    Defaults reproduce config.json and the two fixed snapping distances in
    wuqinyu/EFXT_WXT_data_processing at dd5a3f55c7c60d56901a2de29860bd8eeceb2d0c.
    The returned fresh dictionary can be recorded with each result.
    """
    options = dict(dt0_threshold=1., next_event_gap=100., short_gap_1=30.,
                   short_diff_1=15., short_gap_2=100., short_diff_2=25.,
                   all_gap=200., src_gap=400., added_edge_distance=25.)
    if overrides is not None:
        unknown = set(overrides) - options.keys()
        if unknown:
            raise ValueError('Unknown reference boundary option(s): ' + ', '.join(sorted(unknown)))
        options.update(overrides)
    for key, value in options.items():
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'Reference boundary option {key} must be finite and nonnegative seconds')
        options[key] = value
    return options


def _duration_reference_edges(on_times: np.ndarray, off_times: np.ndarray,
                              raw_edges: np.ndarray, *, options: dict,
                              additional_edges: Optional[np.ndarray] = None) -> np.ndarray:
    """Refine physical BB edges using the reference WXT event rules.

    All arrays and options are seconds in one common coordinate. Event arrays
    must be sorted. Extra edges are explicit inputs, never read from a file.
    This preserves the reference nearest-event tie policy, two isolated-source
    snapping passes, combined-event endpoint/gap additions and final snap pass.
    It does not add GTI edges or re-optimize the BB fitness after moving edges.

    Reference: wxt_pipeline/lc_analysis.py:34--122, commit
    dd5a3f55c7c60d56901a2de29860bd8eeceb2d0c, wuqinyu/EFXT_WXT_data_processing.
    """
    on = np.asarray(on_times, float)
    off = np.asarray(off_times, float)
    if on.ndim != 1 or off.ndim != 1 or not on.size:
        raise ValueError('Reference edge refinement requires a nonempty ON event array')
    if np.any(~np.isfinite(on)) or np.any(~np.isfinite(off)) or np.any(np.diff(on) < 0) or np.any(np.diff(off) < 0):
        raise ValueError('Reference event times must be finite and sorted')
    edges = np.asarray(raw_edges, float)
    if additional_edges is not None:
        edges = np.r_[edges, np.asarray(additional_edges, float)]
    if edges.ndim != 1 or np.any(~np.isfinite(edges)):
        raise ValueError('Reference block edges must be finite and one-dimensional')
    snapped = []
    for edge in np.sort(edges):
        nearest = on[np.abs(on-edge).argmin()]
        after = np.searchsorted(on, edge)
        next_gap = on[after]-edge if after < on.size else np.inf
        snapped.append(nearest if abs(edge-nearest) <= options['dt0_threshold']
                       or next_gap > options['next_event_gap'] else on[after])
    snapped = np.asarray(snapped, float)

    def isolated(events, gap, *, include_ends=False):
        middle = events[1:-1][(np.diff(events)[:-1] >= gap) | (np.diff(events)[1:] >= gap)]
        return np.r_[events[:1], middle, events[-1:]] if include_ends else middle

    def snap_to_candidates(candidates, distance):
        if not candidates.size:
            return
        for i, edge in enumerate(snapped):
            diffs = np.abs(candidates-edge)
            eligible = np.flatnonzero(diffs <= distance)
            if eligible.size:
                snapped[i] = candidates[eligible[np.argmin(diffs[eligible])]]

    for suffix in ('1', '2'):
        snap_to_candidates(isolated(on, options['short_gap_'+suffix]),
                           options['short_diff_'+suffix])
    combined = np.sort(np.r_[on, off])
    lonely_all = isolated(combined, options['all_gap'], include_ends=True)
    added = np.asarray([on[np.abs(on-edge).argmin()] for edge in lonely_all], float)
    added = np.r_[added, isolated(on, options['src_gap'])]
    snap_to_candidates(added, options['added_edge_distance'])
    return np.unique(np.r_[snapped, added])


def txx(
    lc_src: EventDataBase | LightcurveDataBase | str | _Path,
    background: EventDataBase | LightcurveDataBase | str | _Path | None = None,
    *,
    alpha: Optional[float] = None,
    percent: float | Sequence[float] = (0.5, 0.9),
    nmc: int = 1000,
    p0: float = 0.05,
    burst_tstart: Optional[float] = None,
    burst_tstop: Optional[float] = None,
    seed: Optional[int] = None,
    evt_binsize: float = 1.0,
    cumulative_mode: Literal['adaptive', 'fixed'] = 'adaptive',
    block_snr_threshold: float = 3.0,
    plateau_intervals: Optional[Sequence[Sequence[float]]] = None,
    reference_boundary_options: Optional[dict[str, float]] = None,
    additional_block_edges: Optional[Sequence[float]] = None,
    event_path: str | _Path | None = None,
    background_event_path: str | _Path | None = None,
    **kwargs,
) -> dict:
    """Event window with reference WXT edge rules and signed T50/T90, in seconds.

    OFF-event Bayesian blocks estimate a strictly positive piecewise background
    rate. Source event times are transformed by its integral (De Luca et al.
    2021, Sect. 5.4), segmented, and mapped back. The physical edges are refined
    by the event snapping/isolation rules of EFXT_WXT_data_processing, commit
    dd5a3f55c7c60d56901a2de29860bd8eeceb2d0c. Signed Li & Ma block significance
    greater than or equal to the threshold selects the activity window.
    The reference empirical-CDF transform is not enabled by this version.
    Identical,
    continuous ON/OFF GTIs and constant relative exposure/area alpha are required.
    Fractional exposure or instrument-response changes require a different model.

    T100 is the selected first-to-last significant BB interval (or explicit
    burst_tstart/stop). Signed ON-alpha*OFF cumulative counts are normalized
    from zero at its start to the total net counts at its stop. All nominal
    percentile crossings are searched only inside that same T100, so the
    T50 interval is contained in T90, which is contained in T100. BB segments
    are used in ``adaptive`` mode, or bounded evt_binsize bins in ``fixed`` mode.
    Pre/post cumulative plateaus use uniform evt_binsize samples. Supply two
    emission-free absolute-second intervals via ``plateau_intervals``; otherwise
    the intervals outside the selected BB window are automatic candidates and
    need scientific inspection. Plateau means are diagnostics, not nominal
    fluence levels. The Koshut (1996) Eqs. 8--16 error prescription is adapted
    to these window boundary levels, plateau scatter, and the independent
    measured-OFF variance. It is a conditional error-model approximation,
    with linear interpolation rather than BATSE bin rounding; it is not the
    paper's plateau-mean nominal estimator, a calibrated 68% interval, or a
    total systematic error. Sigma crossings can extend outside T100.

    ``nmc`` controls an additional parametric Poisson bootstrap: fit ON and OFF
    piecewise rates over the full observation, redraw photon arrivals, then
    rerun background fitting, time transform, BB selection, plateaus and the SAME
    cumulative estimator. Quantiles, failures and boundary hits are diagnostics
    under that fitted model, never folded into Koshut errors. nmc=0 skips only
    this bootstrap. Missing sigma crossings/errors remain NaN with status.

    The historical method identifier and array shapes are retained for callers;
    inspect implementation_version/error_method for the changed semantics.

    ``reference_boundary_options`` overrides the reference snapping distances
    and isolation gaps (all in seconds); resolved defaults are saved in output.
    ``additional_block_edges`` provides explicit absolute-second edges, which
    undergo the same refinement as reference user-added edges. No implicit
    user-edge file or reference checkout is read by this function.

    Migration note: the legacy edge/peak/timebin, distribution/window and
    weak-peak/density options are no longer part of the signature. They remain
    accepted at their historical defaults; non-default values raise the same
    errors as before. Use ``plateau_intervals``, ``burst_tstart`` and
    ``burst_tstop`` instead.
    """
    use_edge_bkg = kwargs.pop('use_edge_bkg', False)
    lbkg = kwargs.pop('lbkg', None)
    rbkg = kwargs.pop('rbkg', None)
    tpeak = kwargs.pop('tpeak', None)
    src_dist = kwargs.pop('src_dist', 'poisson')
    bkg_dist = kwargs.pop('bkg_dist', 'poisson')
    timebins = kwargs.pop('timebins', None)
    small_bin_threshold = kwargs.pop('small_bin_threshold', 4.0)
    weak_peak_bins = kwargs.pop('weak_peak_bins', (8.0, 16.0, 32.0))
    weak_peak_weight = kwargs.pop('weak_peak_weight', 0.2)
    window_mode = kwargs.pop('window_mode', 'auto')
    density_quantile = kwargs.pop('density_quantile', 60.0)
    if kwargs:
        raise TypeError('txx() got unexpected keyword argument(s): ' + ', '.join(sorted(kwargs)))
    if use_edge_bkg or any(v is not None for v in (lbkg, rbkg, tpeak, timebins)):
        raise ValueError('Legacy edge/peak/timebins options are unsupported; use plateau_intervals or burst_tstart/stop')
    if src_dist != 'poisson' or bkg_dist != 'poisson' or window_mode != 'auto':
        raise ValueError('Event durations require poisson distributions and window_mode="auto"')
    if (small_bin_threshold != 4.0 or tuple(weak_peak_bins) != (8.0,16.0,32.0)
            or weak_peak_weight != .2 or density_quantile != 60.0):
        raise ValueError('Legacy weak-peak/density tuning is unsupported by this event estimator')
    if not (np.isfinite(p0) and 0 < p0 < 1):
        raise ValueError('p0 must be in (0,1)')
    if not (np.isfinite(block_snr_threshold) and block_snr_threshold > 0):
        raise ValueError('block_snr_threshold must be positive and finite')
    if not (np.isfinite(evt_binsize) and evt_binsize > 0):
        raise ValueError('evt_binsize must be positive and finite')
    if cumulative_mode not in {'adaptive', 'fixed'}:
        raise ValueError('cumulative_mode must be adaptive or fixed')
    boundary_options = _duration_reference_boundary_options(reference_boundary_options)
    if int(nmc) != nmc or nmc < 0:
        raise ValueError('nmc must be a nonnegative integer')
    requested = np.atleast_1d(np.asarray(percent, float))
    if requested.ndim != 1 or requested.size == 0 or np.any(~np.isfinite(requested)) or np.any((requested <= 0) | (requested >= 1)):
        raise ValueError('percent must contain finite fractions in (0,1)')
    perc = np.unique(np.r_[requested, .5, .9])
    fractions = np.column_stack(((1-perc)/2, (1+perc)/2)).ravel()
    src, bkg, alpha = _txx54_convert_event_inputs(
        lc_src, background, alpha, evt_binsize=evt_binsize,
        event_path=event_path, background_event_path=background_event_path,
    )
    from jinwu.gti import merge_gti

    def bounds(evt):
        gs, ge = np.asarray(evt['gti_start'], float), np.asarray(evt['gti_stop'], float)
        if gs.shape != ge.shape or not gs.size or np.any(~np.isfinite(gs)) or np.any(~np.isfinite(ge)) or np.any(ge <= gs):
            raise ValueError('Invalid GTI')
        gs, ge = merge_gti(gs, ge)
        if gs.size != 1:
            raise ValueError('GTI 存在空洞; restrict inputs to one fully observed interval before measuring duration')
        return np.asarray([gs[0], ge[0]])

    limits = bounds(src)
    if bkg is not None:
        if not np.allclose(limits, bounds(bkg), rtol=0, atol=1e-7):
            raise ValueError('ON/OFF GTI coverage differs; explicitly select identical continuous GTIs')
        _require_matching_duration_clock(src['time_reference'], bkg['time_reference'])
        alpha = _txx54_positive_scalar(alpha)
        if alpha is None:
            raise ValueError('background requires alpha or BACKSCAL/region area metadata')
    else:
        alpha = 0.0
    t0, t1 = map(float, limits)
    # Relative internal time improves precision for mission seconds.
    span = t1-t0
    extra_bb_edges = np.array([]) if additional_block_edges is None else np.asarray(additional_block_edges, float)-t0
    if extra_bb_edges.ndim != 1 or np.any(~np.isfinite(extra_bb_edges)) or np.any((extra_bb_edges < 0)|(extra_bb_edges > span)):
        raise ValueError('additional_block_edges must be finite absolute seconds inside the GTI')
    on_times = np.sort(np.asarray(src['time'], float) - t0)
    off_times = np.sort(np.asarray(bkg['time'], float) - t0) if bkg is not None else np.array([])
    on_times = on_times[(on_times >= 0) & (on_times <= span)]
    off_times = off_times[(off_times >= 0) & (off_times <= span)]
    if on_times.size == 0:
        raise ValueError('No source events inside GTI')
    if bkg is not None and off_times.size == 0:
        raise ValueError('No OFF photons; cannot infer a positive background time transform')
    manual_window = None
    if burst_tstart is not None or burst_tstop is not None:
        if burst_tstart is None or burst_tstop is None:
            raise ValueError('Provide both burst_tstart and burst_tstop')
        manual_window = (float(burst_tstart)-t0, float(burst_tstop)-t0)
        if not (0 <= manual_window[0] < manual_window[1] <= span):
            raise ValueError('burst_tstart/stop must lie inside the GTI')
    plateaus = None
    if plateau_intervals is not None:
        plateaus = np.asarray(plateau_intervals, float) - t0
        if plateaus.shape != (2,2) or np.any(~np.isfinite(plateaus)) or np.any(plateaus[:,1] <= plateaus[:,0]) or np.any(plateaus < 0) or np.any(plateaus > span):
            raise ValueError('plateau_intervals requires two valid intervals inside the GTI')

    def estimate(on_t, off_t, *, errors):
        # ML piecewise OFF rate; no zero-rate prior or extrapolated coverage.
        bg_edges = _duration_event_blocks(off_t, 0., span, p0) if bkg is not None else np.array([0., span])
        bg_counts = np.histogram(off_t, bg_edges)[0].astype(float)
        bg_rate = bg_counts / np.diff(bg_edges) if bkg is not None else np.ones(1)
        if np.any(bg_rate <= 0):
            raise ValueError('Background model has a zero-rate block; time transform is not invertible')
        transform_rate = alpha*bg_rate if bkg is not None else bg_rate
        prime_edges = np.r_[0., np.cumsum(transform_rate*np.diff(bg_edges))]
        prime = np.interp(on_t, bg_edges, prime_edges)
        bb_prime = _duration_event_blocks(prime, 0., prime_edges[-1], p0)
        raw_bb = np.interp(bb_prime, prime_edges, bg_edges)
        bb = _duration_reference_edges(on_t, off_t, raw_bb, options=boundary_options,
                                       additional_edges=extra_bb_edges)
        if bb.size < 2:
            if manual_window is None:
                raise RuntimeError('Reference edge refinement has no positive-width block; provide an explicit signal interval')
            bb = np.asarray(manual_window)
        # Reference T100 selection counts every candidate block as [left,right),
        # including the final candidate block. Nominal cumulative policy stays
        # unchanged: only the full observation's final endpoint is right-closed.
        on_bb = np.diff(np.searchsorted(on_t, bb, side='left')).astype(float)
        off_bb = np.diff(np.searchsorted(off_t, bb, side='left')).astype(float)
        if bkg is not None:
            snr = np.array([li_ma_snr(float(n),float(m),alpha) for n,m in zip(on_bb,off_bb)])
            snr = np.where(on_bb < alpha*off_bb, -np.abs(snr), snr)
        else:
            snr = np.sqrt(on_bb)
        sig = np.flatnonzero(snr >= block_snr_threshold)
        if manual_window is None:
            if not sig.size:
                raise RuntimeError('没有任何贝叶斯块的 SNR >= threshold')
            a, z = float(bb[sig[0]]), float(bb[sig[-1]+1])
        else:
            a, z = manual_window
        adaptive_edges = np.unique(np.r_[bb,bg_edges])
        seg = np.r_[a, adaptive_edges[(adaptive_edges>a)&(adaptive_edges<z)], z] if cumulative_mode == 'adaptive' else _duration_fixed_edges(a,z,evt_binsize)
        pi = np.array([[0., a], [z, span]]) if plateaus is None else plateaus
        if pi[0,1] > a or pi[1,0] < z:
            raise ValueError('Plateau intervals must precede/follow the selected activity window')
        # Uniform background samples preserve plateau fluctuations even when
        # adaptive signal segments contain only a single BB.
        pre = _duration_fixed_edges(0., a, evt_binsize) if a > 0 else np.array([0.])
        post = _duration_fixed_edges(z, span, evt_binsize) if z < span else np.array([span])
        extra = pi.ravel() if plateaus is not None else np.array([])
        edges = np.unique(np.r_[pre, seg, post, extra])
        on_c = np.histogram(on_t, edges)[0].astype(float)
        off_c = np.histogram(off_t, edges)[0].astype(float)
        curve_t, cum = _signed_cumulative_curve(edges[:-1], edges[1:], on_c, alpha*off_c, (0.,span))
        lz,vz,nz = _duration_plateau(curve_t,cum,tuple(pi[0]))
        lt,vt,nt = _duration_plateau(curve_t,cum,tuple(pi[1]))
        missing = nz < 2 or nt < 2
        # Reuse the same signed-curve helper as the other duration estimators.
        # Both normalization and crossings must use the returned T100 support.
        signal_t, signal_cum = _signed_cumulative_curve(
            edges[:-1], edges[1:], on_c, alpha*off_c, (a,z))
        total = float(signal_cum[-1])
        if not np.isfinite(total) or total <= 0:
            raise ValueError('Nonpositive signed total fluence inside T100')
        levels = (float(np.interp(a,curve_t,cum)), float(np.interp(z,curve_t,cum)))
        times = np.full(fractions.size,np.nan)
        for i,q in enumerate(fractions):
            try:
                times[i] = _crossing_midpoint(signal_t,signal_cum,q*total)
            except ValueError:
                pass
        pairs = times.reshape(-1,2)
        durations = pairs[:,1]-pairs[:,0]
        durations[durations <= 0] = np.nan
        if not np.any(np.isfinite(durations)):
            raise ValueError('No ordered percentile crossings in the observed cumulative curve')
        ordered = times[np.argsort(fractions)]
        finite = ordered[np.isfinite(ordered)]
        tol = 32*np.finfo(float).eps*max(span,1.)
        if (np.any(finite < a-tol) or np.any(finite > z+tol)
                or np.any(np.diff(finite) < -tol)):
            raise RuntimeError('Percentile intervals are not nested inside T100')
        kh = _duration_koshut(curve_t,cum,on_c,off_c,alpha,levels,(vz,vt),
                              fractions,times,signal_range=(a,z)) if errors else None
        return dict(bb=bb,bb_prime=np.interp(bb,bg_edges,prime_edges),raw_bb=raw_bb,
                    raw_bb_prime=bb_prime,snr=snr,off_bb=off_bb,window=(a,z),seg=seg,
                    bg_edges=bg_edges,bg_rate=bg_rate,edges=edges,on=on_c,off=off_c,
                    curve=cum,levels=levels,signal_curve=signal_cum,
                    plateau_levels=(lz,lt),variances=(vz,vt),plateaus=pi,
                    plateau_missing=missing,durations=durations,pairs=pairs,koshut=kh)

    fit = estimate(on_times,off_times,errors=True)
    kh = fit['koshut']
    widths = kh['crossing_full_width'].reshape(-1,2)
    stat = np.repeat(np.sqrt(np.sum(widths**2,axis=1))[:,None],2,axis=1)
    # Start/stop legacy error pairs each contain Delta-t, i.e. full crossing
    # width, not +/- half-width confidence limits. Raw crossings are in koshut.
    endpoint_stat = np.repeat(widths[:,:,None],2,axis=2)
    nan_err = np.full_like(stat,np.nan)
    mc = dict(requested=int(nmc),valid=0,failed=0,seed=seed,
              method='full_observation_parametric_poisson_bootstrap',
              confidence_status='model_sensitivity_not_calibrated_confidence',failure_reasons={})
    if nmc:
        rng = np.random.default_rng(seed)
        # BB is fitted in transformed time. Preserve that fitted ON intensity
        # when the physical background rate changes within an ON block.
        on_model_edges = np.unique(np.r_[fit['bb'],fit['bg_edges']])
        raw_bg_integral = np.r_[0.,np.cumsum(fit['bg_rate']*np.diff(fit['bg_edges']))]
        on_prime = np.interp(on_model_edges,fit['bg_edges'],raw_bg_integral)
        bb_prime = np.interp(fit['bb'],fit['bg_edges'],raw_bg_integral)
        indices = np.searchsorted(fit['bb'],.5*(on_model_edges[:-1]+on_model_edges[1:]),side='right')-1
        bb_counts = np.histogram(on_times,fit['bb'])[0]
        # Refined reference edges lie at source events, rather than spanning
        # the GTI. Preserve the existing fitted-rate distribution inside them;
        # the photon-free outside intervals have zero ON expectation.
        inside = (indices >= 0)&(indices < bb_counts.size)
        on_model_counts = np.zeros(on_model_edges.size-1)
        on_model_counts[inside] = bb_counts[indices[inside]]*np.diff(on_prime)[inside]/np.diff(bb_prime)[indices[inside]]
        off_model_edges = fit['bg_edges']
        off_model_counts = np.histogram(off_times,off_model_edges)[0]
        mc['generating_model'] = dict(on_edges_time=on_model_edges+t0,on_expected_counts=on_model_counts,
                                     off_edges_time=off_model_edges+t0,off_expected_counts=off_model_counts,
                                     on_model='BB_constant_rate_in_transformed_time')
        def draw(edges,counts):
            ns = rng.poisson(counts)
            return np.sort(np.concatenate([rng.uniform(l,r,int(n)) for l,r,n in zip(edges[:-1],edges[1:],ns)]))
        ds,ws,ps = [],[],[]
        for _ in range(int(nmc)):
            try:
                sample = estimate(draw(on_model_edges,on_model_counts),draw(off_model_edges,off_model_counts) if bkg is not None else np.array([]),errors=False)
                ds.append(sample['durations']); ws.append(sample['window']); ps.append(sample['pairs'])
            except (ValueError,RuntimeError) as exc:
                reason = str(exc)
                mc['failure_reasons'][reason] = mc['failure_reasons'].get(reason,0)+1
        mc['valid'] = len(ds); mc['failed'] = int(nmc)-len(ds)
        if ds:
            ds,ws,ps = np.asarray(ds),np.asarray(ws),np.asarray(ps)
            mc.update(percent=perc,duration_samples=ds,window_samples=ws+t0,
                      endpoint_samples=ps+t0,valid_per_percent=np.sum(np.isfinite(ds),axis=0),
                      boundary_hits=int(np.sum((ws[:,0] == 0)|(ws[:,1] == span))))
            quantiles = np.full((3,perc.size),np.nan)
            for j in range(perc.size):
                good = ds[:,j][np.isfinite(ds[:,j])]
                if good.size:
                    quantiles[:,j] = np.percentile(good,[16,50,84])
            mc['duration_quantiles_16_50_84'] = quantiles
            mc['nominal_inside_16_84'] = (fit['durations'] >= quantiles[0])&(fit['durations'] <= quantiles[2])
    # Keep chosen-bin comparisons separate from statistical errors.
    sensitivity = []
    a,z = fit['window']
    for scale in (.5,1.,2.):
        e = _duration_fixed_edges(a,z,evt_binsize*scale)
        e = np.unique(np.r_[fit['edges'][fit['edges'] < a],e,fit['edges'][fit['edges'] > z]])
        on_c = np.histogram(on_times,e)[0]
        off_c = alpha*np.histogram(off_times,e)[0]
        vals = []
        for p in perc:
            try:
                x = _quantile_interval(e[:-1],e[1:],on_c,off_c,(a,z),p)
                vals.append(x[1]-x[0] if x[1] >= x[0] else np.nan)
            except ValueError:
                vals.append(np.nan)
        sensitivity.append(vals)
    pick = np.array([np.flatnonzero(np.isclose(perc,p,rtol=0,atol=1e-12))[0] for p in requested])
    out = dict(method='aanda_2021_sec5_4',implementation_version='extras_timewarp_reference_edges_signed_koshut_onoff_v4',
               method_description='Fitted OFF integral transform + reference WXT refined T100 edges + signed percentiles + Koshut adaptation',
               error_method='koshut_1996_eq8_16_window_onoff_adaptation',error_scope='conditional_on_window_and_plateau_scatter_model',
               confidence_status='not_calibrated_68_percent',systematic_error_status='not_estimated',
               negative_net_policy='signed',crossing_policy='first_last_midpoint_linear',
               alpha=alpha,evt_binsize=evt_binsize,percent=requested,
               t100=z-a,t100_tstart=a+t0,t100_tstop=z+t0,t100_err=np.full(2,np.nan),
               t100_definition='explicit_burst_interval' if manual_window is not None else 'first_last_significant_BB_edges',
               cumulative_search_range=np.asarray([a+t0,z+t0]),
               duration_within_activity_window=((fit['pairs'][:,0] >= a)&(fit['pairs'][:,1] <= z))[pick],
               cumulative_normalization='signed_net_counts_within_t100',
               cumulative_levels=fit['levels'],cumulative_signal_signed_counts=fit['signal_curve'],
               signal_total_net_counts=float(fit['signal_curve'][-1]),
               plateau_means_used_for_nominal=False,
               histogram_endpoint_policy='left_closed_right_open_except_GTI_stop',
               burst_tstart=a+t0,burst_tstop=z+t0,
               bb_edges_time=fit['bb']+t0,bb_edges_tprime=fit['bb_prime'],
               raw_bb_edges_time=fit['raw_bb']+t0,raw_bb_edges_tprime=fit['raw_bb_prime'],
               block_boundary_policy='reference_wxt_event_snapping_and_lonely_edges',
               block_boundary_reference='wuqinyu/EFXT_WXT_data_processing@dd5a3f55c7c60d56901a2de29860bd8eeceb2d0c',
               reference_boundary_options=boundary_options,
               additional_block_edges=extra_bb_edges+t0,
               block_snr_comparison='greater_equal',
               block_snr_endpoint_policy='left_closed_right_open_including_last_candidate',
               bb_block_snr=fit['snr'],bb_snr_threshold=block_snr_threshold,
               bb_block_bkg_model_counts=alpha*fit['off_bb'],
               background_time_model_edges=fit['bg_edges']+t0,
               background_time_model_rate=alpha*fit['bg_rate'] if bkg is not None else np.zeros(1),
               time_transform='integral_scaled_off_rate' if bkg is not None else 'identity_no_background',
               time_transform_units='expected_background_counts_in_on_region' if bkg is not None else 's',
               exposure_status='continuous_common_gti_constant_relative_exposure_assumed',
               input_time_reference=dict(source=src['time_reference'],off=bkg['time_reference'] if bkg is not None else None),
               cumulative_mode=cumulative_mode,cumulative_edges_time=fit['seg']+t0,
               cumulative_curve_time=fit['edges']+t0,cumulative_signed_counts=fit['curve'],
               cumulative_on_counts=fit['on'],cumulative_off_counts=fit['off'],
               plateau_intervals=fit['plateaus']+t0,plateau_levels=fit['plateau_levels'],
               plateau_variances=fit['variances'],plateau_source='explicit' if plateaus is not None else 'automatic_outside_BB_window',
               plateau_status='missing_no_koshut_error' if fit['plateau_missing'] else 'requires_emission_free_inspection',
               bootstrap=mc,binning_sensitivity=dict(percent=perc,widths=evt_binsize*np.array([.5,1,2]),
                                                    durations=np.asarray(sensitivity),confidence_status='diagnostic_only'))
    # Select full-observation histogram bins so an event at the internal T100
    # stop is not counted again as if it were the final observation endpoint.
    use=(fit['edges'][:-1] >= a)&(fit['edges'][1:] <= z)
    seg_on=fit['on'][use]
    seg_off=alpha*fit['off'][use]
    out.update(signal_on_counts=seg_on,signal_off_counts=fit['off'][use],
               background_model_counts=seg_off,background_rate=seg_off/np.diff(fit['seg']))
    kh['crossing_times'] += t0
    kh['tau0'] += t0
    kh['signal_range'] = np.asarray(kh['signal_range'])+t0
    kh['crossing_search_range'] += t0
    out['koshut'] = kh
    for key,values,err in [('txx',fit['durations'],stat),('txx1',fit['pairs'][:,0]+t0,endpoint_stat[:,0]),('txx2',fit['pairs'][:,1]+t0,endpoint_stat[:,1])]:
        out[key]=values[pick];out[key+'_err']=err[pick];out[key+'_err_stat']=err[pick];out[key+'_err_sys']=nan_err[pick]
    for name,p in [('t50',.5),('t90',.9)]:
        i=int(np.flatnonzero(np.isclose(perc,p,rtol=0,atol=1e-12))[0])
        out[name]=float(fit['durations'][i])
        out[name+'_err']=stat[i];out[name+'_err_stat']=stat[i];out[name+'_err_sys']=nan_err[i]
        for j,suffix in enumerate(('tstart','tstop')):
            key=name+'_'+suffix
            out[key]=float(fit['pairs'][i,j]+t0)
            out[key+'_err']=endpoint_stat[i,j];out[key+'_err_stat']=endpoint_stat[i,j];out[key+'_err_sys']=nan_err[i]
        out[name+'_error_status']='ok' if np.all(np.isfinite(stat[i])) else 'unresolved_koshut_crossings'
    return out
