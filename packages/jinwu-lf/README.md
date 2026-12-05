# jinwu-lf

`jinwu-lf` 提供 JinWu 的 ON/OFF 背景建模、光变模拟和高红移触发外推。

```sh
pip install 'jinwu[lf]'
```

```python
from jinwu.lf import BackgroundPrior, RedshiftTriggerExtrapolator, TriggerDecider
from jinwu.lf import load_counts_npz, load_on_off_lightcurve
```

读取 NPZ、计算背景后验或评估已有计数光变的触发显著性时，可直接使用上述接口。
使用响应折叠生成光谱或模拟红移光变时，请在已安装 HEASoft/PyXspec 的环境中运行。

EP/WXT 背景模板可通过 `importlib.resources.files("jinwu.lf")` 访问。

从 0.3.x 升级时，将背景先验、模拟、触发与红移外推的旧导入改为 `jinwu.lf`。
