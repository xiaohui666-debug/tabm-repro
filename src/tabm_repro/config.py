"""实验配置的读取与校验。

每个实验（E0 冒烟、E1 数据核验、E2 基线、E3 主方法、E4 深入分析）对应
``configs/`` 下的一个 TOML 文件。把配置外置是为了满足"参数不得硬编码为
魔法数字"与"配置采用相对路径"的工程要求。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10 没有标准库 tomllib
    import tomli as tomllib

#: 所有实验配置都必须声明的顶层字段
REQUIRED_KEYS: tuple[str, ...] = ("name", "dataset", "seed")


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 TOML 配置并校验必需的顶层字段。

    Args:
        path: 配置文件路径；相对路径按调用者的当前工作目录解析。

    Returns:
        解析后的配置字典。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 缺少 ``REQUIRED_KEYS`` 中的字段，或文件不是合法 TOML。
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("rb") as f:
        try:
            config = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:  # pragma: no cover - 依赖具体输入
            raise ValueError(f"TOML 解析失败: {config_path}: {exc}") from exc

    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"配置 {config_path} 缺少必需字段: {', '.join(missing)}")
    return config
