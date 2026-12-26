BXA / UltraNest 贝叶斯能谱拟合
==============================

统一接口可选择 MLE、XSPEC chain 与 BXA nested sampling。
BXA 输出后验、logZ 与诊断；先验、响应与背景假设需要随结果记录，不能仅用 logZ 作最终科学判断。

JinWu can infer X-ray spectra either by maximum likelihood (MLE), by an
XSPEC MCMC chain, or by **Bayesian nested sampling** through
`BXA <https://bxagroup.github.io/bxa/>`_ (Bayesian X-ray Analysis, built on
UltraNest).  The BXA path lives in :mod:`jinwu.spectral.bxa_fit` and produces a
log-evidence (``logZ``) per model, enabling rigorous Bayesian model comparison
in addition to posterior sampling.

The whole BXA surface is **lazily imported**: ``import jinwu.spectral`` never
requires ``bxa`` or HEASoft/PyXspec to be installed.  Dependencies are only
touched when you actually run a ``method="bxa"`` fit.

.. note::

   BXA and :func:`jinwu.integrations.xspec.fit.fit_prepared` share the PyXspec
   spectrum-loading and model-preparation code. BXA configures its fit statistic,
   warm start, priors and posterior sampling.


Environment & Prerequisites
~~~~~~~~~~~~~~~~~~~~~~~~~~~

JinWu's BXA fitting needs three things at run time: ``jinwu`` itself, the
``bxa`` extra (``bxa`` + ``ultranest``), and an importable HEASoft/PyXspec.
Use the environment that provides the required PyXspec runtime:

.. code-block:: bash

    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate <env>

    # BXA + UltraNest (xspec is provided by HEASoft, not by pip)
    python -m pip install "jinwu[bxa]"

Two conda environments are set up for this project.  **Pick by purpose**:

``hea`` -- development & mock unit tests (HEASoft **6.36**)
    The only environment with ``jinwu`` installed *editable* (pointing at the
    workspace source, so code edits take effect immediately) **and** ``pytest``.
    Use it for anything that does not touch a real ``xspec`` session:

    .. code-block:: bash

        conda activate hea
        python -m pytest test/ -q

    ``xspec`` (12.15.1) is present but **not** auto-initialized; initialize it
    manually before any real BXA/XSPEC run:

    .. code-block:: bash

        export HEADAS=$CONDA_PREFIX/heasoft
        source $HEADAS/BUILD_DIR/headas-init.sh

``jiasui`` -- real-machine XSPEC/BXA end-to-end on HEASoft **6.37**
    Activating it auto-initializes ``xspec`` 13.0.0 (no manual ``headas-init``).
    It ships ``bxa``/``ultranest`` but **lacks ``jinwu`` and ``pytest``**, so
    install them first:

    .. code-block:: bash

        conda activate jiasui
        pip install -e packages/jinwu -e packages/jinwu-ep \
            -e packages/jinwu-fermi -e packages/jinwu-swift
        pip install pytest pytest-mock

**Rule of thumb:** mock unit tests / development -> ``hea``.  Real XSPEC/BXA
end-to-end on HEASoft 6.37 -> ``jiasui`` (after the ``pip install -e`` step).
If HEASoft 6.36 is acceptable, ``hea`` with the manual ``headas-init`` is the
least-effort route since ``jinwu`` + ``pytest`` + ``bxa`` + ``xspec`` are all
already present.


``method`` vs ``backend``
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`jinwu.settings.FitConfig` carries two orthogonal selectors:

``method`` -- *how* the spectrum is inferred
    One of ``"mle"`` (maximum likelihood), ``"chain"`` (XSPEC MCMC), or
    ``"bxa"`` (UltraNest nested sampling).  This is the switch you change to
    run a Bayesian fit.

``backend`` -- *which likelihood engine* evaluates the model
    Currently only ``"xspec"``. A native ``jinwu.model`` engine is a future
    feature (see `jinwu.model placeholder`_ below). You normally never change
    this.

Both fields are validated on construction: an unknown ``method`` or ``backend``
raises ``ValueError``.


Choosing the fit method (four ways)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Select the method for one call, through process-wide defaults, through an
instrument config, or with a temporary context manager.
:func:`jinwu.spectral.fit.fit_spectral` resolves an explicit ``method=`` first,
then ``settings.method`` when a settings snapshot is supplied, and otherwise
uses the process-wide fit settings. Its packaged default is ``"mle"``.

The WXT pointing pipeline always uses its own ``config.fitting.method``,
including the default ``"mle"``. Process-wide ``set_fit_method("bxa")`` does
not change WXT routing or its configuration fingerprint. To run WXT with BXA,
set ``config.fitting.method="bxa"`` on the instrument config, as shown below.
This replaces the previous default-MLE fallback to process-wide settings,
which could also override an explicitly selected ``"mle"``. Other pipelines
may resolve defaults differently; consult their documentation.

**(1) Single call** (highest priority, temporary) -- affects only this call:

.. code-block:: python

    from jinwu.spectral import fit_spectral

    result = fit_spectral(prepared, outdir="fit/bxa", method="bxa")
    # -> a BXAFitResult

**(2) Process-wide** (persistent) -- set once at the top of a script/notebook;
every subsequent bare ``fit_spectral`` call defaults to BXA until you reset it:

.. code-block:: python

    from jinwu.settings import set_fit_method, set_fit_settings, reset_fit_settings

    set_fit_method("bxa")                       # shortcut for method only
    # BXA also reads global defaults for its unspecified fitting settings:
    set_fit_settings(method="bxa", statistic="cstat")

    result = fit_spectral(prepared, outdir="fit/bxa")   # routes to BXA

    reset_fit_settings()                        # restore packaged defaults

**(3) Context manager** (locally temporary) -- overrides inside the ``with``
block and restores the previous settings on exit, even if the block raises.
Run the fit on the same thread as the context manager. Other JinWu fits in
the process wait for the block to exit.

.. code-block:: python

    from jinwu.settings import fit_settings
    from jinwu.spectral import fit_spectral

    with fit_settings(method="bxa"):
        result = fit_spectral(prepared, outdir="fit/bxa")
    # settings are back to whatever they were before the block

**(4) Pipeline level** -- pass a :class:`jinwu.settings.FitConfig` into the
instrument config. WXT uses its instrument default when no method is supplied:

.. code-block:: python

    from jinwu.settings import FitConfig
    from jinwu.instruments.config import WXT

    cfg = WXT(fitting=FitConfig(method="bxa"))
    # cfg.fitting.method == "bxa" -> the pipeline routes its fit stage to BXA

.. note::

   ``model_name`` is deliberately **not** resolved from the global settings:
   the packaged :class:`jinwu.settings.FitConfig` default (``"tbabs*powerlaw"``)
   differs from ``fit_prepared``'s own hard-coded default, so pulling it from
   the global singleton would silently change existing behaviour.  Set
   ``model_name`` explicitly per call (or via ``fit_spectral``/pipeline config)
   when you need a non-default model.


Scope of the global settings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The process-wide settings are **process-level and cross-call-site**. A bare
:func:`jinwu.spectral.fit.fit_spectral` call reads the global default for ``method``.
For MLE and chain, unspecified ``stat_method``, ``abundance`` and
``cross_section`` retain :func:`jinwu.integrations.xspec.fit.fit_prepared` defaults
(``cstat``, ``wilm`` and ``vern``). When ``settings=`` is supplied explicitly,
``fit_spectral`` uses that snapshot for those three defaults as well.

BXA differs: :func:`jinwu.spectral.bxa_fit.fit_prepared_bxa` resolves unspecified
statistic, abundance and cross-section from the process-wide settings, whether
called directly or through ``fit_spectral``. Explicit call arguments take
precedence. Direct :func:`jinwu.integrations.xspec.fit.fit_prepared` and
:func:`jinwu.spectral.fit.fit_xray_models` calls use their own function defaults;
the WXT pipeline passes its instrument settings explicitly for either backend.

Two ways to keep a change from leaking across call sites:

* **Isolate it** with the :func:`jinwu.settings.fit_settings` context manager,
  which restores the previous settings on exit (even if the block raises).
* **Override at the call site** -- passing ``stat_method=`` / ``abundance=`` /
  ``cross_section=`` explicitly takes precedence over the supplied settings
  or backend defaults.

Reserve the persistent :func:`jinwu.settings.set_fit_settings` /
:func:`jinwu.settings.set_fit_method` for when you intend the whole
process/session to adopt the new defaults, and call
:func:`jinwu.settings.reset_fit_settings` to restore the packaged defaults.


Running a BXA fit
~~~~~~~~~~~~~~~~~

Single spectrum / joint spectrum -- :func:`jinwu.spectral.bxa_fit.fit_prepared_bxa`.
The input contract is the *same* ``PreparedSpectrum`` /
``PreparedJointSpectrum`` produced by ``prepare_spectra`` (see
:doc:`spectral`):

.. code-block:: python

    from jinwu.spectral.spectrum_prep import prepare_spectra
    from jinwu.spectral import fit_prepared_bxa, BXAPriorSpec

    catalog = ...                     # built by scan() or by hand
    prepared_catalog = prepare_spectra(catalog, outdir="fit/prepared")
    prepared = prepared_catalog.spectra[0]

    result = fit_prepared_bxa(
        prepared,
        outdir="fit/bxa",
        model_name="tbabs*ztbabs*cflux*powerlaw",
        galactic_nh_1e22=0.05,
        stat_method="cstat",          # must be cash / cstat / pstat
        flux_band_keV=(0.8, 3.0),     # observer-frame cflux integration band
        # --- BXA / UltraNest tuning (BXAConfig contract) ---
        n_live_points=400,            # "publication"; use fewer to screen fast
        evidence_tolerance=0.5,
        speed="safe",
        resume=False,                 # True -> continue from the cached run
        calculate_flux_chain=True,
        flux_erange=None,            # use the explicit flux_band_keV above
    )

    print(result.logz, result.logzerr)     # Bayesian log-evidence
    print(result.summary())                # compact, human-facing surface
    print(result.chain_path)               # <outdir>/chains/chain.fits
    payload = result.to_dict()             # JSON-safe (ndarray -> list)

``fit_prepared_bxa`` creates ``outdir`` and its ``chains/`` sub-directory up
front (BXA's ``outputfiles_basename`` must already exist), runs a
maximum-likelihood warm start, samples the posterior with
``vectorized=False``, and writes ``bxa_summary.json`` plus the standard XSPEC
session products (result JSON / report / ``.xcm`` / transcript).  The
``chains/chain.fits`` it produces can be read back by
:meth:`jinwu.spectral.upperlimit.UpperLimit.from_chain`.

The fitted channels, cflux integration band, and optional full-model flux
chain answer separate questions. ``flux_band_keV`` sets the frozen cflux
limits. Without it, cflux uses each group's fit band. For the absorbed
power law above, ``best_fit["flux_unabs"]`` records the unabsorbed flux at
the maximum-likelihood sample. The optional XSPEC ``calcFlux`` chain
includes absorption. Its ``flux_erange`` defaults to the explicit cflux band,
or to the historical 2–10 keV when no flux band was supplied. A separate
explicit ``flux_erange`` changes only this diagnostic chain.


Posterior predictive count checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    from jinwu.spectral import fit_prepared_bxa

    result = fit_prepared_bxa(
        prepared, outdir="fit/check", model_name="cflux*powerlaw",
        flux_band_keV=(0.5, 4.0), stat_method="cstat",
        predictive_draws=256, predictive_seed=42,
    )
    print(result.best_fit["posterior_predictive"]["spectra"])

The standalone API defaults to zero draws. The WXT BXA preset requests 256.
Each draw sets the same UltraNest posterior parameters for every member.
PyXspec folds the source through each member's response on the noticed
groups. The diagnostic simulates Poisson ON counts and, for W-stat, OFF
counts. It then restores the maximum-likelihood point before saving XSPEC.

For W-stat the background is profiled separately at every source draw.
This conditional calculation omits posterior uncertainty in the nuisance
background. P-stat holds the supplied background fixed. Source-only C-stat
has no added background. All three keep the original grouping and channel
mask. Adaptive bins chosen from the data can reduce observed scatter relative
to simulations. The paired square-root discrepancy tail fraction is descriptive
and cannot be interpreted as a calibrated goodness-of-fit probability.

``predictive.json`` records totals and assumptions. The arrays in
``predictive.npz`` include sampled parameters, group bounds in keV,
expected counts and replicated counts. Each spectrum has its own prefix.
The PNG shows pointwise 90% count intervals, standardized residuals and
cumulative Q–Q. Use ``plot_predictive=False`` for numeric products only.
See the `BXA diagnostics examples <https://johannesbuchner.github.io/BXA/tutorial_usage_plotbxa.html>`_
and `XSPEC statistics manual <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSappendixStatistics.html>`_.

Declaring priors (``BXAPriorSpec``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every thawed, unlinked parameter is sampled.  By default each gets a **uniform**
prior over its existing soft bounds.  Override individual parameters with
:class:`jinwu.spectral.bxa_fit.BXAPriorSpec`, keyed by ``"component.parameter"``:

.. code-block:: python

    from jinwu.spectral import BXAPriorSpec

    priors = {
        # uniform over an explicit range (replaces the parameter's soft bounds)
        "powerlaw.PhoIndex": BXAPriorSpec(kind="uniform", low=0.5, high=4.0),
        # log-uniform (requires low > 0) -- natural for normalization / flux
        "cflux.lg10Flux": BXAPriorSpec(kind="loguniform", low=1e-14, high=1e-6),
        # gaussian with mean / std
        "ztbabs.nH": BXAPriorSpec(kind="gaussian", mean=0.05, std=0.01),
        # custom transform (u in [0,1] -> physical value), optional inverse
        "powerlaw.norm": BXAPriorSpec(
            kind="custom",
            transform=lambda u: 10 ** (u * 4 - 8),
            aftertransform=lambda x: (x + 8) / 4 if x else x,
        ),
    }

    result = fit_prepared_bxa(prepared, outdir="fit/bxa", prior_specs=priors)

Internally :func:`jinwu.spectral.bxa_fit.resolve_priors` selects the thawed,
unlinked parameters and **unifies their soft and hard bounds** so that
``pmin == pbottom`` and ``ptop == pmax``
(a BXA v5 requirement), and builds the transformations.  ``loguniform`` priors
raise if the resolved lower bound is not ``> 0``; ``gaussian`` priors require a
positive ``std``.


Multi-candidate Bayesian comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`jinwu.spectral.bxa_fit.fit_xray_models_bxa` mirrors
:func:`jinwu.spectral.fit.fit_xray_models`: it fits a set of model candidates and
ranks them -- but by **descending ``logZ``** instead of AICc.  It returns the
same :class:`jinwu.spectral.model_comparison.XRayModelComparisonResult`, so downstream pipeline
stages and reports need no changes; only ``selection_metric`` becomes
``"logz"`` and each candidate's :class:`jinwu.spectral.model_comparison.ModelFitMetrics` carries
``logz`` / ``logzerr`` (built by
:func:`jinwu.spectral.model_comparison.calculate_bayesian_model_metrics`, which leaves
AIC/AICc/BIC ``None``).

.. code-block:: python

    from jinwu.spectral import fit_xray_models_bxa

    comparison = fit_xray_models_bxa(
        prepared,
        outdir="fit/bxa_models",
        galactic_nh_1e22=0.05,
        # per-candidate priors: {candidate_key: {parameter: BXAPriorSpec}}
        prior_specs=None,
        # forwarded to fit_prepared_bxa:
        stat_method="cstat",
        n_live_points=400,
    )

    print(comparison.adopted_key)          # highest logZ
    print(comparison.adopted_reason)
    print(comparison.to_dict()["ranking"]) # keys ordered by descending logZ

**logZ vs AICc.**  AICc ranks by goodness-of-fit penalized for the number of
free parameters at the maximum-likelihood point; it is a *frequentist*
information criterion.  ``logZ`` is the log of the Bayesian marginal
likelihood -- the prior-weighted average of the likelihood over the whole
parameter volume -- and automatically applies an Occam penalty to models with
wasted prior volume.  The two can therefore order the same candidates
differently, especially when a more complex model fits marginally better but
spreads its prior thinly.

**Bayes factor.**  To compare two evidences directly, use
:func:`jinwu.statistics.model_comparison.summarize_bayes_factor`, which takes the
natural-log evidences (and optional errors) and returns the Bayes factor
``Z1/Z0`` with an interpretation:

.. code-block:: python

    from jinwu.statistics.model_comparison import summarize_bayes_factor

    bf = summarize_bayes_factor(
        log_evidence_h0=result_a.logz,
        log_evidence_h1=result_b.logz,
        log_evidence_error_h0=result_a.logzerr,
        log_evidence_error_h1=result_b.logzerr,
    )
    print(bf.log_bayes_factor, bf.strength)


Pipeline orchestrator
~~~~~~~~~~~~~~~~~~~~~

:func:`jinwu.spectral.bxa_fit.run_bxa_pipeline` chains prepare -> BXA fit ->
aggregate for a whole scanned dataset.  Pass a ``Catalog``/``Manifest``; each
ready prepared spectrum is fitted with ``fit_prepared_bxa`` and the returned
``dict`` collects per-spectrum ``logz`` / ``logzerr``, product paths and any
failures (also written to ``bxa_pipeline.json``):

.. code-block:: python

    from jinwu.spectral.bxa_fit import run_bxa_pipeline

    summary = run_bxa_pipeline(
        data,                               # Catalog / Manifest from scan()
        outdir="fit/bxa_pipeline",
        group_min=20,
        model_name="tbabs*ztbabs*cflux*powerlaw",
        backend_kwargs={"stat_method": "cstat", "n_live_points": 400},
    )
    print(summary["n_fits"], summary["failures"])


``jinwu.model`` placeholder
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A native (non-XSPEC) ``jinwu.model`` likelihood backend is a future feature.
``JinwuModelBXASolver`` and ``fit_prepared_jinwu_model`` remain available by
explicit import from ``jinwu.spectral.bxa_fit``, but are excluded
from ``__all__``. Calling either immediately raises ``NotImplementedError``
with a "未来实现" message, even without BXA installed.

``JinwuModelBXASolver`` is now an explicit placeholder, not a
``bxa.xspec.BXASolver`` subclass: it no longer imports BXA or constructs a
solver before failing later in ``log_likelihood``. Existing public
``jinwu.model`` component interfaces remain usable for custom ``evaluate``
implementations. Use ``fit_prepared_bxa`` for supported XSPEC-backed fitting.


Key constraints
~~~~~~~~~~~~~~~

Statistic must be Poisson
    ``Fit.statMethod`` must be one of ``cstat`` / ``cash`` / ``pstat`` (BXA's
    allowed statistics).  Any other value raises ``ValueError`` before sampling
    starts.  ``stat_method`` defaults to the global
    :class:`jinwu.settings.FitConfig` ``statistic`` (``"cstat"``) via a ``None``
    sentinel.

No thread / process-shared parallelism
    ``BXASolver.vectorized`` is hard-coded ``False`` and PyXspec is a
    **non-reentrant global singleton** (it holds ``AllData``/``AllModels``
    state).  Therefore thread pools, ``joblib`` threads and
    ``multiprocessing`` sessions that share the XSPEC session are **forbidden**
    -- they corrupt the global state.  ``fit_prepared_bxa`` clears
    ``AllData``/``AllModels`` on entry *and* exit; do not interleave BXA and
    manual XSPEC fitting in the same session.

MPI (optional, advanced)
    The only safe parallel path is **process-level MPI**: UltraNest
    auto-detects ``mpi4py`` and distributes live points across ranks.  Launch
    with ``mpirun -n N python your_script.py``; each rank loads the same
    prepared spectra independently.  The first release defaults to a single
    process.

Resume / caching
    ``resume=True`` passes ``resume='resume'`` to UltraNest, continuing from
    the cached run in ``outputfiles_basename`` (the ``chains/`` directory)
    instead of overwriting it.  The result records ``cache_status``
    (``"resume"`` or ``"overwrite"``).  Keep the ``chains/`` directory between
    runs to benefit from it.

Performance presets
    There is no separate preset object -- tune directly via the ``BXAConfig``
    keyword arguments.  A fast *screening* run uses a low ``n_live_points``
    with an integer ``speed`` (SliceSampler steps); a *publication* run uses
    ``n_live_points >= 400`` with ``speed="safe"``.


See also
~~~~~~~~~~~~

* :doc:`spectral` -- prepare/fit flow, MLE fitting and chain analysis.
* :mod:`jinwu.spectral.bxa_fit` -- BXA nested-sampling implementation.
* :func:`jinwu.spectral.fit.fit_spectral` -- unified method-routing entry point.
* :class:`jinwu.settings.FitConfig` and the process-wide settings API
  (:func:`jinwu.settings.get_fit_settings`,
  :func:`jinwu.settings.set_fit_settings`,
  :func:`jinwu.settings.set_fit_method`,
  :func:`jinwu.settings.fit_settings`).
