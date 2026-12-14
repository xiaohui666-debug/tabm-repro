"""``tabm_repro.e1`` 的单元测试（使用合成数据，不依赖真实数据集）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tabm_repro.e1 import check_metric, check_partition, check_raw_features, run_all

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


# --- 指标复算（含二分类分支） -----------------------------------------------


def _make_binclass_pair(root: Path, official_accuracy: float) -> tuple[Path, Path]:
    """构造"数据集 + 一次运行"，只保留指标复算需要的最小文件集合。

    预测故意设计成 3/4 正确（``probs`` 与 ``labels`` 各错一个），使
    0.75 这一期望值对 round 与 argmax 两种还原方式都成立。
    """
    labels = {
        "train": np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0]),
        "val": np.array([0, 1, 0, 1]),
        "test": np.array([0, 1, 1, 0]),
    }
    data_dir = root / "data" / "churn-synthetic"
    data_dir.mkdir(parents=True)
    (data_dir / "info.json").write_text(
        json.dumps(
            {
                "name": "churn-synthetic",
                "task_type": "binclass",
                "n_num_features": N_FEATURES,
                "train_size": labels["train"].size,
                "val_size": labels["val"].size,
                "test_size": labels["test"].size,
            }
        ),
        encoding="utf-8",
    )
    # train/val 全判对（accuracy=1.0）；test 4 个样本第 3 个判错 → 0.75
    probs = {
        "train": labels["train"].astype(np.float32),
        "val": np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32),
        "test": np.array([0.1, 0.9, 0.2, 0.2], dtype=np.float32),
    }
    for part in SIZES:
        np.save(data_dir / f"Y_{part}.npy", labels[part])
        np.save(
            data_dir / f"X_num_{part}.npy", np.zeros((labels[part].size, N_FEATURES))
        )

    run_dir = root / "run"
    run_dir.mkdir()
    np.savez(run_dir / "predictions.npz", **probs)
    # 只有 test 划分的官方值可被扰动，train/val 恒为 1.0
    official = {"train": 1.0, "val": 1.0, "test": official_accuracy}
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "prediction_type": "probs",
                "metrics": {
                    part: {"accuracy": official[part], "score": official[part]}
                    for part in SIZES
                },
            }
        ),
        encoding="utf-8",
    )
    return data_dir, run_dir


def test_check_metric_recomputes_accuracy_on_binclass(tmp_path: Path) -> None:
    data_dir, run_dir = _make_binclass_pair(tmp_path, official_accuracy=0.75)

    result = check_metric(data_dir, run_dir)

    assert result["passed"] is True
    assert result["task_type"] == "binclass"
    assert result["name"] == "指标口径一致（accuracy 复算）"
    assert result["parts"]["test"]["metric"] == "accuracy"
    assert result["parts"]["test"]["recomputed"] == 0.75
    # 预测分布要能看出没退化成"全判一类"
    assert result["parts"]["test"]["predicted_counts"] == {"0": 3, "1": 1}


def test_check_metric_detects_wrong_official_accuracy(tmp_path: Path) -> None:
    data_dir, run_dir = _make_binclass_pair(tmp_path, official_accuracy=0.76)

    result = check_metric(data_dir, run_dir)

    assert result["passed"] is False
    assert result["parts"]["test"]["abs_diff"] == pytest.approx(0.01)


def test_run_all_reports_dataset_from_dir_name(tmp_path: Path) -> None:
    """``dataset`` 必须来自数据目录名，而不是写死的 california。"""
    data_dir = _make_dataset(tmp_path / "data" / "some-dataset")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.savez(
        run_dir / "predictions.npz",
        train=np.zeros(SIZES["train"]),
        val=np.zeros(SIZES["val"]),
        test=np.zeros(SIZES["test"]),
    )
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "prediction_type": "labels",
                "metrics": {part: {"rmse": 1.0, "score": -1.0} for part in SIZES},
            }
        ),
        encoding="utf-8",
    )

    payload = run_all(data_dir, run_dir)

    assert payload["dataset"] == "some-dataset"
    assert payload["task_type"] == "regression"
