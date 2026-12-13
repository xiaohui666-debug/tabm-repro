"""``tabm_repro.e1`` 的单元测试（使用合成数据，不依赖真实数据集）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tabm_repro.e1 import check_partition, check_raw_features

SIZES = {"train": 10, "val": 4, "test": 6}
N_FEATURES = 3


def _make_dataset(root: Path, sizes: dict[str, int] | None = None) -> Path:
    """按上游文件布局写一份合成数据。"""
    sizes = sizes or SIZES
    root.mkdir(parents=True, exist_ok=True)
    (root / "info.json").write_text(
        json.dumps(
            {
                "name": "synthetic",
                "task_type": "regression",
                "n_num_features": N_FEATURES,
                "train_size": SIZES["train"],
                "val_size": SIZES["val"],
                "test_size": SIZES["test"],
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(0)
    offset = 0.0
    for part, n in sizes.items():
        # 各划分的取值区间错开，默认不产生重复行；量纲远离 [0, 1] 以模拟原始值
        x = rng.normal(loc=offset, scale=10.0, size=(n, N_FEATURES)).astype(np.float32)
        y = rng.normal(size=n).astype(np.float32)
        np.save(root / f"X_num_{part}.npy", x)
        np.save(root / f"Y_{part}.npy", y)
        offset += 100.0
    return root


def test_check_partition_passes_on_consistent_data(tmp_path: Path) -> None:
    data_dir = _make_dataset(tmp_path / "data")

    result = check_partition(data_dir)

    assert result["passed"] is True
    assert result["sizes"] == SIZES
    assert result["duplicate_rows_across_parts"]["train_test"] == 0


def test_check_partition_detects_size_mismatch(tmp_path: Path) -> None:
    data_dir = _make_dataset(tmp_path / "data")
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    info["train_size"] = SIZES["train"] + 1
    (data_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    assert check_partition(data_dir)["passed"] is False


def test_check_partition_detects_duplicate_row_across_parts(tmp_path: Path) -> None:
    data_dir = _make_dataset(tmp_path / "data")
    x_test = np.load(data_dir / "X_num_test.npy")
    x_train = np.load(data_dir / "X_num_train.npy")
    x_test[0] = x_train[0]  # 人为制造"同一行同时出现在训练与测试"
    np.save(data_dir / "X_num_test.npy", x_test)

    result = check_partition(data_dir)

    assert result["duplicate_rows_across_parts"]["train_test"] == 1
    assert result["passed"] is False


def test_check_raw_features_rejects_unit_range(tmp_path: Path) -> None:
    data_dir = _make_dataset(tmp_path / "data")
    x = np.load(data_dir / "X_num_train.npy")
    np.save(data_dir / "X_num_train.npy", np.clip((x - x.min()) / 20.0, 0, 1))

    assert check_raw_features(data_dir)["passed"] is False


def test_check_raw_features_accepts_raw_values(tmp_path: Path) -> None:
    data_dir = _make_dataset(tmp_path / "data")

    result = check_raw_features(data_dir)

    assert result["passed"] is True
    assert max(result["train_max"]) > 1.0
