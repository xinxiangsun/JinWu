计数实验显著性（SNR）
=============================================

用 ``jw.snr`` 时，第一项始终是源区的原始总计数，第二项取决于背景的来源。
以下三种输入假设不同，选与测量方式一致的一种即可。

.. code-block:: python

   import jinwu as jw

   # 源区 20 个计数，独立背景区 80 个计数，源区与背景区的缩放比为 0.1
   print(jw.snr(20, 80, method="pp", alpha=0.1))
   # 源区 20 个计数，源区背景的期望值已知为 8
   print(jw.snr(20, 8, method="known"))
   # 源区 20 个计数，拟合得到源区背景估计 8，标准差 1.5
   print(jw.snr(20, 8, method="pg", background_error=1.5))

不要先扣背景，也不要给 ``"pp"`` 的背景计数预乘 ``alpha``。
结果默认带符号，描述给定区间的局部显著性。下表列出 Vianello (2018) 和
``gv_significance`` 实现中的背景假设及系统误差选项。

.. list-table:: Background assumptions
   :header-rows: 1

   * - Case
     - Arguments
     - Meaning of ``background``
   * - Exactly known background
     - ``method="known"``
     - Expected ON background counts
   * - Poisson ON/OFF, Li--Ma
     - ``method="pp", alpha=...``
     - Observed OFF counts
   * - Fixed relative background adjustment
     - PP with ``systematic_fraction=k``
     - OFF counts; effective alpha is alpha*(1+k)
   * - Gaussian relative systematic error
     - PP with ``systematic_sigma=...``
     - OFF counts; sigma is dimensionless
   * - Poisson measurement, Gaussian background estimate
     - ``method="pg", background_error=...``
     - Expected ON counts; error is absolute counts

Usage / 调用
------------

.. code-block:: python

   import astropy.units as u
   import jinwu as jw

   # ON/OFF: alpha = ON/OFF area ratio * ON/OFF livetime ratio.
   z_pp = jw.snr(20, 80, method="pp", alpha=0.1)
   z_fixed = jw.snr(20, 80, method="pp", alpha=0.1,
                 systematic_fraction=0.1)
   z_systematic = jw.snr(20, 80, method="pp", alpha=0.1,
                      systematic_sigma=0.1)

   # Gaussian background estimate: observed TOTAL counts, predicted background,
   # and its propagated standard error in that same ON interval/energy band.
   z_pg = jw.snr(120*u.ct, 80*u.ct, method="pg",
              background_error=5.3*u.ct)
   z_known = jw.snr(5, 2, method="known")

Inputs broadcast with NumPy rules. Scalars return ``float``; a one-element
array remains an array. Counts accept bare numbers, count Quantity or
dimensionless Quantity. ``alpha`` and both relative systematic parameters
must be dimensionless. Invalid units, conflicting parameters and nonfinite
inputs raise errors. Positive fixed and Gaussian systematics are mutually
exclusive per element; arrays may mix the three PP cases.

GBM with a polynomial background fit usually uses PG: propagate the full
coefficient covariance into the predicted counts in the chosen ON window.
For a bin-averaged rate basis ``q``, coefficients ``c``, covariance ``C``
and livetime ``t``, background counts are ``t*(q @ c)`` and their variance is
``t**2 * (q @ C @ q)``. For independent detector fits, add expected counts
and variances separately. ``sqrt(background)`` is not the fitted background
standard error. The public SNR function performs no implicit rate, exposure,
energy-band, covariance or deadtime conversion.

Source compatibility / 源码一致性
---------------------------------

The source is pinned to ``946d761a41cc26bda21ead8b5ba7750dd5a389a4``.
``GV_SIGNIFICANCE_PROVENANCE.json`` records source file hashes and
adaptations; the complete BSD 3-Clause license is included in wheel/sdist.
The main source equations are preserved, including the default SciPy
one-dimensional systematic optimization, initial k=0 and tolerance 1e-3.

The existing scalar ``li_ma_snr`` implementation is unchanged and remains
available from ``jinwu.statistics.significance``.
Plain and fixed-adjustment PP reuse it. Its analytic zero-count limits
replace upstream's 1e-25 padding; the tiny numerical differences are recorded
in the source-equivalence evidence. The new ``snr`` API validates inputs more
strictly than the legacy function.

The known-background branch intentionally follows the source's
``-ndtri(pdtrc(n, b))``: **P(N > n)**. The article's text defines **P(N >= n)**;
these differ by one count at the lower summation endpoint. This migration
preserves source results. A correction requires a separate method/change.

``signed=True`` preserves source conventions. PP signs use nominal
``n_on-alpha*background`` even with the fixed adjustment, PG signs use
``n_on-background``, and the known-background branch returns the one-sided
normal quantile directly. ``signed=False`` gives absolute magnitude. The
fixed adjustment is not a profile over a bounded nuisance interval, and its
positive nominal sign does not establish an excess above the adjusted
background. Negative likelihood-root scores are not calibrated deficit
significances in the low-count regime.

PG requires positive ``background_error``. Its zero-error likelihood limit
is different from the known-background exact-tail test and is not silently
substituted. PG permits negative measured background estimates, as in the
paper; the profiled null background is nonnegative.

The original PP Gaussian-systematic optimizer returns a spurious score when
both counts are zero because of its likelihood barrier. That input is
rejected. Failed convergence, negative/nonfinite TS or unrepresentable tail
probabilities raise explicit errors. Extremely small positive systematic
sigma can also cause the frozen optimizer to lose precision; choosing sigma=0
is a distinct explicitly known input, not an automatic fallback.
Large deficits can also fail convergence, for example PP with ``n_on=1``,
``background=1046``, ``alpha=1`` and ``systematic_sigma=0.1``. The error is
preserved; callers must not replace it with a detection significance.

All returned statistics are local. Searching times, bin widths, energy bands
or detectors requires its own trials calibration. Adding this API does not
change the frozen MVT detector selection, Haar statistic or empirical curve.

Validation / 验收
-----------------

Compare the pinned upstream function bodies on identical ON counts, background
and nuisance parameters. Include zero-count boundaries, deficits and optimizer
failures, and inspect intermediate likelihood values as well as final scores.
Real-product checks must preserve the selected interval, energy band, exposure
and fitted-background covariance. For GBM, refit the background from the input
TTE rather than substituting a Poisson error for its propagated uncertainty.
Local scores still require separate trials calibration in a search.

References
------------

* `Vianello (2018), Significance of an excess in a counting experiment:
  assessing the impact of systematic uncertainties and the case with
  Gaussian background <https://arxiv.org/abs/1712.00118>`_
* `Frozen gv_significance source
  <https://github.com/giacomov/gv_significance/tree/946d761a41cc26bda21ead8b5ba7750dd5a389a4>`_
* `SciPy pdtrc definition
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.pdtrc.html>`_
