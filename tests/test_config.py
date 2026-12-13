"""``tabm_repro.config`` 的单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from tabm_repro.config import REQUIRED_KEYS, load_config

VALID_TOML = """
name = "e1_data_check"
dataset = "california"
seed = 0
"""


def test_load_config_returns_dict(tmp_path: Path) -> None:
    path = tmp_path / "e1.toml"
    path.write_text(VALID_TOML, encoding="utf-8")

    cfg = load_config(path)

    assert set(REQUIRED_KEYS) <= set(cfg)
    assert cfg["dataset"] == "california"
    assert cfg["seed"] == 0


def test_load_config_accepts_str_path(tmp_path: Path) -> None:
    path = tmp_path / "e1.toml"
    path.write_text(VALID_TOML, encoding="utf-8")

    assert load_config(str(path))["name"] == "e1_data_check"


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="配置文件不存在"):
        load_config(tmp_path / "absent.toml")


def test_load_config_missing_required_key(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('name = "x"\ndataset = "california"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="缺少必需字段: seed"):
        load_config(path)
