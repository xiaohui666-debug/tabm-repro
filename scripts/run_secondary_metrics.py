"""次级指标独立复算：R²/MAE（回归）与 ROC-AUC/F1/混淆矩阵（分类）。

指导书 §5.3「指标与统计报告」要求：

- 回归：主指标 RMSE 之外补充 MAE、R²，并给出误差分布或分组误差；
- 分类：主指标 Accuracy 之外补充 Macro-F1、ROC-AUC，并给出每类表现或混淆矩阵。

本脚本不读取上游 ``report.json`` 里的指标字段，而是从每次训练保存的
``predictions.npz``（与主结果严格同源）出发，用 ``src/tabm_repro/metrics.py``
的独立实现重新计算，输出可复核的逐种子数值：

- 单模型：``runs/<tag>/seed<N>/predictions.npz``；
- 显式集成（MLP×5 / TabM×5）：按 ``results/raw/<model>_ensemble__<dataset>.json``
  里记录的成员分组，对成员预测取平均后再算（与 E4 集成口径一致）；
- CatBoost：``runs/catboost__<dataset>/seed<N>/predictions.npz``（由
  ``scripts/run_catboost.py`` 落盘）。

用法（在仓库根执行）::

    python scripts/run_secondary_metrics.py --dataset california
    python scripts/run_secondary_metrics.py --dataset churn

输出：``results/raw/secondary_metrics__<dataset>.json``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tabm_repro.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    macro_f1,
    mae,
    probs_to_labels,
    r2,
    rmse,
    roc_auc,
)

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
DATA_ROOT = PAPER / "data"
RUNS = PAPER / "runs"
RAW = REPO / "results" / "raw"

# (输出键, 运行目录模板, 汇总 JSON 模板 or None, 说明)
# 单模型直接读 seedN/predictions.npz；集成模型读 groups 里的成员列表再平均。
MODELS: list[tuple[str, str, str | None]] = [
    ("mlp", "mlp__{ds}", None),
    ("mlp_ens5", "mlp__{ds}", "mlp_ensemble__{ds}"),
    ("tabm_k1", "tabm__{ds}__k1", None),
    ("tabm_k8", "tabm__{ds}__k8", None),
    ("tabm", "tabm__{ds}", None),
    ("tabm_ens5", "tabm__{ds}", "tabm_ensemble__{ds}"),
    ("catboost", "catboost__{ds}", None),
]

QUARTILES = ("q1", "q2", "q3", "q4")


def aggregate(values: dict[str, float]) -> dict[str, Any]:
    """把逐重复（种子或集成分组）的数值汇总为 mean±std（样本标准差）。"""
    arr = np.array([values[k] for k in values], dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": values,
    }


def load_target(dataset: str) -> np.ndarray:
    return np.load(DATA_ROOT / dataset / "Y_test.npy").reshape(-1)


def load_pred(run_dir: Path) -> np.ndarray:
    with np.load(run_dir / "predictions.npz") as data:
        return np.asarray(data["test"], dtype=np.float64).reshape(-1)


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """回归次级指标：MAE、R²、残差分布与按真实值四分位的分组 RMSE。"""
    out = {
        "rmse": rmse(y, pred),
        "mae": mae(y, pred),
        "r2": r2(y, pred),
    }
    residual = pred - y
    for prob, name in (
        (0.05, "q05"),
        (0.25, "q25"),
        (0.5, "q50"),
        (0.75, "q75"),
        (0.95, "q95"),
    ):
        out[f"residual_{name}"] = float(np.quantile(residual, prob))
    # 分组误差：按测试集真实目标值的四分位切 4 组（边界由全测试集固定，
    # 对所有模型/种子相同），各组内单独算 RMSE。
    edges = np.quantile(y, [0.25, 0.5, 0.75])
    bins = np.digitize(y, edges, right=False)  # 0..3
    for i, name in enumerate(QUARTILES):
        mask = bins == i
        out[f"rmse_{name}"] = rmse(y[mask], pred[mask])
    return out


def classification_metrics(y: np.ndarray, pred_probs: np.ndarray) -> dict[str, float]:
    """分类次级指标：Accuracy、ROC-AUC、Macro-F1、正类 F1、各类召回与混淆矩阵。"""
    labels = probs_to_labels(pred_probs, "binclass")
    cm = confusion_matrix(y, labels)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    out = {
        "accuracy": accuracy(y, labels),
        "roc_auc": roc_auc(y, pred_probs),
        "f1_pos": f1_score(y, labels),
        "macro_f1": macro_f1(y, labels),
        "recall_neg": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "recall_pos": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    return out


def collect(
    dataset: str, key: str, run_tpl: str
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]] | None:
    """读取某模型全部重复（种子/集成分组）的测试预测；缺文件返回 None。"""
    run_root = RUNS / run_tpl.format(ds=dataset)
    ensemble_json = next((tpl for k, _, tpl in MODELS if k == key), None)
    if ensemble_json is None:
        seeds = list(range(15))
        preds: dict[str, np.ndarray] = {}
        for seed in seeds:
            path = run_root / f"seed{seed}" / "predictions.npz"
            if not path.is_file():
                print(f"[skip] {key}: 缺少 {path.relative_to(REPO)}")
                return None
            preds[str(seed)] = load_pred(path.parent)
        return preds, {str(s): [s] for s in seeds}

    raw_path = RAW / f"{ensemble_json.format(ds=dataset)}.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    groups = raw["groups"]
    preds = {}
    members: dict[str, list[int]] = {}
    for gid, info in sorted(groups.items(), key=lambda kv: int(kv[0])):
        member_seeds = [int(s) for s in info["members"]]
        stack = []
        for s in member_seeds:
            path = run_root / f"seed{s}" / "predictions.npz"
            if not path.is_file():
                print(f"[skip] {key}: 缺少 {path.relative_to(REPO)}")
                return None
            stack.append(load_pred(path.parent))
        preds[str(gid)] = np.mean(np.stack(stack), axis=0)
        members[str(gid)] = member_seeds
    return preds, members


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["california", "churn"])
    args = parser.parse_args()

    dataset = args.dataset
    info = json.loads((DATA_ROOT / dataset / "info.json").read_text(encoding="utf-8"))
    task_type = str(info["task_type"])
    y = load_target(dataset)
    use_ensemble_tpl = {k: tpl for k, _, tpl in MODELS}

    models_out: dict[str, Any] = {}
    for key, run_tpl, _ in MODELS:
        collected = collect(dataset, key, run_tpl)
        if collected is None:
            continue
        preds, members = collected
        per_rep: dict[str, dict[str, float]] = {}
        for rid, pred in preds.items():
            if pred.shape != y.shape:
                print(f"[FAIL] {key}/{rid}: 预测长度 {pred.shape} != 标签 {y.shape}")
                return 1
            per_rep[rid] = (
                regression_metrics(y, pred)
                if task_type == "regression"
                else classification_metrics(y, pred)
            )
        metric_names = list(next(iter(per_rep.values())).keys())
        metrics = {
            name: aggregate({rid: per_rep[rid][name] for rid in per_rep})
            for name in metric_names
        }
        models_out[key] = {
            "run_dir": run_tpl.format(ds=dataset),
            "ensemble_source": f"{use_ensemble_tpl[key].format(ds=dataset)}.json"
            if use_ensemble_tpl[key]
            else None,
            "members": members,
            "n": len(per_rep),
            "metrics": metrics,
        }
        primary = "r2" if task_type == "regression" else "roc_auc"
        print(
            f"[ok] {key:10s} n={len(per_rep):2d} "
            f"{primary}={metrics[primary]['mean']:.6f} ± {metrics[primary]['std']:.6f}"
        )

    if not models_out:
        print("[FAIL] 没有任何模型具备可复算的预测文件")
        return 1

    payload = {
        "dataset": dataset,
        "task_type": task_type,
        "primary_metric": "rmse" if task_type == "regression" else "accuracy",
        "source": (
            "由各实验 runs/ 下 predictions.npz（集成按 raw JSON 记录的成员分组"
            "取平均）用 src/tabm_repro/metrics.py 的独立实现复算，"
            "不读取上游 report.json 指标字段"
        ),
        "metrics_note": (
            "分类的 f1_pos 为 churn 正类（流失=1）F1，macro_f1 为两类 F1 算术平均；"
            "tn/fp/fn/tp 为混淆矩阵计数（行=真实、列=预测）；"
            "回归的 residual_qXX 为残差 (pred−true) 分位数，rmse_q1..q4 为按真实目标"
            "四分位分组的 RMSE"
        ),
        "models": models_out,
    }
    out_path = RAW / f"secondary_metrics__{dataset}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] -> {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
