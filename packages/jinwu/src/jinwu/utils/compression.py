"""Recursive gzip decompression."""

import gzip
import os
from pathlib import Path
import shutil
from typing import Union

__all__ = ["extract_all_gz_recursive", "gunzip"]


def extract_all_gz_recursive(root_path: Union[str, os.PathLike, Path],
                             remove_gz: bool = True,
                             verbose: bool = True) -> int:
    """递归解压 gzip 文件 / Recursively extract .gz files under a directory.

    root_path 须为存在目录，否则抛 FileNotFoundError/NotADirectoryError。
    输出路径仅移除最后 .gz 后缀，以 wb 写入，已有同名输出会覆盖。
    remove_gz=True（默认）在解压后删除压缩文件；verbose 控制进度打印。
    Require an existing directory, otherwise raise FileNotFoundError or
    NotADirectoryError. Remove the final .gz suffix for output; existing output
    files are overwritten. Default remove_gz=True deletes compressed originals
    after extraction. verbose controls routine progress printing.

    返回成功完成处理的文件数。逐文件异常打印后跳过，不回滚已写文件，
    即使 verbose=False 也会打印错误。不会核验解压后科学产品内容。
    Return successfully processed file count. Per-file failures are printed and
    skipped without rollback, even when verbose=False; partially written outputs
    can remain. Scientific product contents are not validated."""

    # 统一转换为 pathlib.Path 对象
    root = Path(root_path)

    if not root.exists():
        raise FileNotFoundError(f"路径不存在: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"不是目录: {root}")

    count = 0

    # 递归查找所有 .gz 文件
    for gz_file in root.rglob('*.gz'):
        try:
            # 生成输出文件路径（移除 .gz 后缀）
            output_file = gz_file.with_suffix('')

            if verbose:
                print(f"解压: {gz_file} -> {output_file}")

            # 解压
            with gzip.open(gz_file, 'rb') as f_in:
                with open(output_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)

            # 删除原 .gz 文件
            if remove_gz:
                gz_file.unlink()
                if verbose:
                    print(f"  已删除: {gz_file}")

            count += 1

        except Exception as e:
            print(f"❌ 错误处理 {gz_file}: {e}")
            continue

    if verbose:
        print(f"\n✅ 总共解压 {count} 个文件")

    return count


# 便捷别名
def gunzip(root_path, remove_gz=True, verbose=True):
    """递归解压的别名 / Delegate to extract_all_gz_recursive with identical arguments.

    默认删除压缩原件、可覆盖既有输出；返回成功处理数，行为同主函数。
    Defaults delete .gz originals and may overwrite outputs; return the same count."""
    return extract_all_gz_recursive(root_path, remove_gz, verbose)
