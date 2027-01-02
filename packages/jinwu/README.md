# JinWu (金乌)

Analyse high-energy transients from arrays or OGIP FITS files. The core package can measure a pulse, fit a light curve, scan spectral parameters and compute GRB energies. Install instrument support separately when needed.

[Quick start](https://jinwu.readthedocs.io/en/stable/quickstart.html) · [Functions by task](https://jinwu.readthedocs.io/en/stable/api.html#daily-api) · [Instrument workflows](https://jinwu.readthedocs.io/en/stable/pipelines.html)

## Fit a pulse with the core package

Use Python 3.11 or later. This example uses simulated net count rates and runs offline without HEASoft.

```bash
python -m pip install "jinwu>=0.7.1"
```

```python
import jinwu as jw

time = range(-5, 6)  # seconds relative to the trigger
rate = [0.2, -0.3, 0.5, 2.6, 5.4, 8, 6.4, 2.4, 1.1, 0.1, -0.4]
pulse = jw.pulse(time, rate)
print(pulse.peak_time, pulse.fwhm)

fit = jw.fit_lc(time, rate, error=0.3, model="gaussian")
print(fit.summary())
ax, residual = fit.plot(ylabel="Net rate (counts/s)")
```

The highest sample occurs at 0 s. Linear interpolation between samples gives a full width at half maximum of 3.1 s. The Gaussian fit uses all the samples with a standard deviation of 0.3 counts/s per point. Its fitted centre is about 0.084 s. Inspect the residuals before using the fitted parameters.

Use the same result to build a parameter table and save the plot.

```python
units = {"amplitude": "ct / s", "mean": "s", "sigma": "s"}
table = jw.table(fit, units=units)
files = jw.export_table(table, "results/parameters")
images = jw.save_figure(ax.figure, "results/pulse")
print(files["ecsv"], images["png"])
```

The table exporter returns paths for AASTeX, ECSV and MRT files and refuses to overwrite them by default. The PNG writer replaces an existing image of the same name.

## Start from your data

- **FITS files** — use [`data = jw.readfits(path)`](https://jinwu.readthedocs.io/en/stable/usage/ogip.html#readfits-guide) as the general reader for OGIP events, light curves, spectra and responses. Check `data.kind` or pass a known type, e.g. `jw.readfits(path, kind="lc")`. The top-level name is available from 0.7.1. On 0.7.0, use `from jinwu.io import readfits`.
- **Light curves** — pass `jw.read_lc(path)` or `jw.net_lc(source, background, alpha=scale)` directly to `jw.fit_lc` or `jw.pulse`. For the latter input, check bin alignment and the OFF-to-ON rate scale.
- **Count spectra** — prepare a local PHA with `jw.spectrum(path, band=(0.5, 4), outdir="prepared")`. Choose your observed band in keV. Reuse the result in `jw.scan` for a spectral grid or `jw.fit_spectrum` for an XSPEC fit with PyXspec installed.
- **GRB measurements** — `jw.rest_epeak(150, redshift=2)` returns 450 keV. Use `jw.energetics` for a band correction and isotropic energy, with a single measurement or paired posterior draws.

Use `help(jw.fit_lc)` to see the arguments. The short names and installed instrument modules load on first use. The existing `jinwu.api` and explicit plugin imports remain supported.

## Instrument packages

Instrument support lives in separate distributions that depend on this one
and contribute to the same `jinwu` import namespace:

- [`jinwu-ep`](https://pypi.org/project/jinwu-ep/) — Einstein Probe (WXT and FXT)
- [`jinwu-swift`](https://pypi.org/project/jinwu-swift/) — Swift/BAT
- [`jinwu-fermi`](https://pypi.org/project/jinwu-fermi/) — Fermi/GBM
- [`jinwu-gecam`](https://pypi.org/project/jinwu-gecam/) — GECAM (install GECAMTools separately)
- [`jinwu-coordination`](https://pypi.org/project/jinwu-coordination/) — observation timelines and sky coverage
- [`jinwu-gw`](https://pypi.org/project/jinwu-gw/) — gravitational-wave alerts and joint coverage

当前源码的 `all` 包含日常分析依赖。Swift 开发暂缓，安装时需显式选择
`[swift]` 或 `[all,swift]`。

```bash
pip install jinwu              # core only
pip install "jinwu[ep]"        # core + Einstein Probe support
pip install "jinwu[swift]"     # core + Swift/BAT support
pip install "jinwu[fermi]"     # core + Fermi/GBM support
pip install "jinwu[crossmatch]"  # host-galaxy cross-matching tools
```

See the [repository root](https://github.com/xinxiangsun/jinwu) for the full
documentation and roadmap.
