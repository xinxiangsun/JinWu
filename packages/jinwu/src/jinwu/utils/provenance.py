"""Serialize and fingerprint scientific inputs and products."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Mapping
import numpy as np


def sha256_file(path: str | Path) -> str:
    """文件的 SHA256 摘要（分块读取；全库唯一的文件哈希实现）。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_filename_token(value: Any) -> str:
    """把任意值转成可安全入文件名的 token（不改显示标签）。"""
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    token = re.sub(r"_+", "_", token).strip("._-")
    return token or "unnamed"


def jsonable(value: Any, *, stringify_unknown: bool = False) -> Any:
    """递归转为 JSON 安全结构（dataclass/Path/Enum/set/ndarray/NaN→None）。

    这是全库唯一的序列化规范化实现：workflows.pipeline 与各 instrument
    pipeline 的落盘 payload 都应经由它（或 :func:`write_json`）。默认保留
    未知对象原样以暴露序列化错误；``stringify_unknown=True`` 时改为
    ``str(value)``，供必须保证任意对象可序列化的调用点（BXA 结果）使用。
    """
    if is_dataclass(value):
        return jsonable(asdict(value), stringify_unknown=stringify_unknown)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): jsonable(item, stringify_unknown=stringify_unknown)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list, set, frozenset)):
        return [
            jsonable(item, stringify_unknown=stringify_unknown) for item in value
        ]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist(), stringify_unknown=stringify_unknown)
    if isinstance(value, np.generic):
        # Extended-precision floats keep their numpy type after ``item()``;
        # float() also matches the conversion the absorption serializer used.
        item = float(value) if isinstance(value, np.floating) else value.item()
        if isinstance(item, np.generic):
            return str(item) if stringify_unknown else item
        return jsonable(item, stringify_unknown=stringify_unknown)
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist(), stringify_unknown=stringify_unknown)
        except Exception:
            # BXA payloads must never fail ``json.dumps``; other callers keep
            # the error so broken ``tolist`` implementations stay visible.
            if stringify_unknown:
                return str(value)
            raise
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value) if stringify_unknown else value


def write_ecsv(path: str | Path, table) -> Path:
    """Publish an Astropy table atomically, including its units and metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        table.write(pending, format="ascii.ecsv")
        pending.replace(path)
    return path


def write_json(path: str | Path, payload: Any) -> Path:
    """原子写入 JSON（tmp + replace），统一缩进与键排序。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
