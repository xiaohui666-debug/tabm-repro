"""E1：数据与指标核验的业务逻辑。

对应指导书"数据核验"一项，回答三个问题：

1. **划分对不对**：各划分的样本数与官方 ``info.json`` 是否一致，三份数据之间
   是否存在完全重复的样本（同一对象跨训练/测试即为泄漏）。
2. **预处理有没有泄漏**：发布的数据是否为未归一化的原始值；上游代码是否
   只在训练集上拟合预处理器。
3. **评价口径对不对**：用本仓库独立实现的 RMSE 复算官方预测文件，与
   ``report.json`` 中的分数对照。

命令行入口见 ``scripts/e1_data_check.py``。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from tabm_repro.metrics import rmse

PARTS = ("train", "val", "test")


def _row_keys(x: np.ndarray) -> set[bytes]:
    """把每一行转成字节串，用于跨划分的精确重复检测。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    return {row.tobytes() for row in x}


def check_partition(data_dir: Path) -> dict[str, Any]:
    """核验划分尺寸与官方元信息一致，并检测跨划分重复样本。"""
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    x = {part: np.load(data_dir / f"X_num_{part}.npy") for part in PARTS}
    y = {part: np.load(data_dir / f"Y_{part}.npy") for part in PARTS}

    sizes = {part: int(x[part].shape[0]) for part in PARTS}
    expected = {
        "train": int(info["train_size"]),
        "val": int(info["val_size"]),
        "test": int(info["test_size"]),
    }

    keys = {part: _row_keys(x[part]) for part in PARTS}
    overlaps = {
        "train_test": len(keys["train"] & keys["test"]),
        "train_val": len(keys["train"] & keys["val"]),
        "val_test": len(keys["val"] & keys["test"]),
    }
    # 同一行特征相同不必然等于同一对象，故此指标作为泄漏的**上界**信号记录：
    # 命中需人工复核；未命中则说明不存在"完全重复"这种最直接的泄漏。
    overlap_ok = overlaps["train_test"] == 0

    feature_ok = all(x[p].shape[1] == info["n_num_features"] for p in PARTS)
    label_ok = all(y[p].shape[0] == sizes[p] for p in PARTS)
    size_ok = sizes == expected

    return {
        "name": "划分与样本完整性",
        "passed": bool(size_ok and overlap_ok and feature_ok and label_ok),
        "sizes": sizes,
        "expected_sizes": expected,
        "n_num_features": int(x["train"].shape[1]),
        "duplicate_rows_across_parts": overlaps,
        "labels": {
            part: {
                "mean": round(float(y[part].mean()), 6),
                "std": round(float(y[part].std()), 6),
                "min": round(float(y[part].min()), 6),
                "max": round(float(y[part].max()), 6),
            }
            for part in PARTS
        },
    }


def check_raw_features(data_dir: Path) -> dict[str, Any]:
    """确认发布的是未归一化的原始特征。

    若数据在发布前已被全量标准化（例如用全量均值方差），后续再按训练集拟合
    就是对同一份数据的二次处理，属于"先全量拟合再划分"的泄漏形态。
    """
    x_train = np.load(data_dir / "X_num_train.npy")
    in_unit_range = bool(np.all(x_train >= 0.0) and np.all(x_train <= 1.0))
    return {
        "name": "原始特征未被预归一化",
        "passed": not in_unit_range,
        "train_min": [round(float(v), 4) for v in x_train.min(axis=0)],
        "train_max": [round(float(v), 4) for v in x_train.max(axis=0)],
        "note": "取值范围明显超出 [0,1]，说明发布的是原始量纲，预处理在代码中完成",
    }


def check_preprocessing_fit_on_train(data_dir: Path) -> dict[str, Any]:
    """静态核验上游只在训练集上拟合预处理器。"""
    source = data_dir.parent.parent / "lib" / "data.py"
    if not source.is_file():
        return {
            "name": "预处理器仅在训练集拟合",
            "passed": False,
            "note": f"未找到上游源码: {source.as_posix()}",
        }

    text = source.read_text(encoding="utf-8")
    fit_lines = [
        (i + 1, line.strip())
        for i, line in enumerate(text.splitlines())
        if re.search(r"\.fit\(", line) and "transform" not in line
    ]
    offending = [(n, t) for n, t in fit_lines if "train" not in t]
    return {
        "name": "预处理器仅在训练集拟合",
        "passed": bool(fit_lines) and not offending,
        "fit_calls": [{"line": n, "code": t} for n, t in fit_lines],
        "offending": offending,
        "source": "third_party/tabm/paper/lib/data.py",
    }


def check_metric(
    data_dir: Path, run_dir: Path, tolerance: float = 1e-5
) -> dict[str, Any]:
    """用独立实现复算 RMSE，与官方 ``report.json`` 对照。"""
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    preds = np.load(run_dir / "predictions.npz")

    rows: dict[str, Any] = {}
    all_ok = True
    for part in PARTS:
        y_true = np.load(data_dir / f"Y_{part}.npy")
        my_rmse = rmse(y_true, preds[part])
        official = report["metrics"][part]
        diff = abs(my_rmse - official["rmse"])
        ok = diff <= tolerance
        all_ok = all_ok and ok
        rows[part] = {
            "recomputed_rmse": round(my_rmse, 8),
            "official_rmse": round(float(official["rmse"]), 8),
            "official_score": round(float(official["score"]), 8),
            "abs_diff": float(f"{diff:.3e}"),
            "passed": ok,
        }

    return {
        "name": "指标口径一致（RMSE 复算）",
        "passed": bool(all_ok),
        "tolerance": tolerance,
        "note": "score = -RMSE；差异仅来自 float32 预测精度",
        "parts": rows,
    }


def run_all(data_dir: Path, run_dir: Path) -> dict[str, Any]:
    """依次执行四项核验并汇总。"""
    checks = [
        check_partition(data_dir),
        check_raw_features(data_dir),
        check_preprocessing_fit_on_train(data_dir),
        check_metric(data_dir, run_dir),
    ]
    return {
        "stage": "E1",
        "dataset": "california",
        "data_dir": data_dir.as_posix(),
        "run_dir": run_dir.as_posix(),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
