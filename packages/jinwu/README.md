# jinwu (core)

Core analysis layer of the jinwu (金乌) toolkit for high-energy transient
light-curve and spectral analysis: OGIP FITS I/O, time/GTI utilities, spectral
fitting helpers, background statistics, response utilities and plotting.

For everyday analysis, use `import jinwu as jw`. Both the short names and
installed instrument modules load on first use. For example, `jw.ep.observe`
is available with `jinwu-ep`. The existing `jinwu.api` and explicit plugin
imports remain supported.

```python
import jinwu as jw

fit = jw.fit_lc([0, 1, 2, 3, 4], [-0.2, 1.1, 1.9, 2.8, 4.1], error=0.2, model="linear")
print(fit.summary())
ax, residual = fit.plot(ylabel="Net rate (counts/s)")
```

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
