"""CatBoost 基线：照搬 ``tabular-dl-tabr`` 的官方配置复跑 15 个种子。

论文附录 D.17 说明 CatBoost 的结果直接复用于 Gorishniy et al. (2024) 的仓库
``yandex-research/tabular-dl-tabr``。本脚本读取该仓库
``exp/catboost_/<dataset>/2-evaluation/<seed>.toml``（已下载到
``third_party/tabr_catboost/``），在同一份数据、同一组种子上重跑，得到可与
TabM / MLP 逐种子配对的第二个基线族（GBDT）。

对齐官方 ``bin/catboost_.py`` 的实现要点：

- ``merge_num_bin``：``X_bin`` 拼到 ``X_num`` 右侧，列顺序 num → bin → cat；
- ``y_policy="standard"``（仅回归）：y 用训练集均值/标准差标准化，RMSE 再乘回 std；
- 分类用 ``CatBoostClassifier(eval_metric="Accuracy")``，输出 ``predict_proba[:, 1]``，
  按 ``np.round`` 还原标签（阈值 0.5）；
- ``[model]`` 下的全部键原样作为 CatBoost 超参，``random_seed`` 取 toml 顶层 seed。

用法（在仓库根执行）::

    python scripts/run_catboost.py --dataset california --seeds 0
    python scripts/run_catboost.py --dataset california --seeds 0-14
    python scripts/run_catboost.py --dataset churn --seeds 0-14
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tomli
from catboost import CatBoostClassifier, CatBoostRegressor
from run_eval import apply_cpu_affinity, parse_seeds

from tabm_repro.metrics import accuracy, probs_to_labels, rmse

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "third_party" / "tabm" / "paper" / "data"
CONFIG_ROOT = REPO / "third_party" / "tabr_catboost"
RAW = REPO / "results" / "raw"
LOG_ROOT = REPO / "build" / "catboost_logs"

PARTS = ("train", "val", "test")

# 规范 §3.6：正式代码用 logging 记录阶段、参数摘要与指标；print 仅用于
# 面向用户的简短进度提示。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("tabm_repro.run_catboost")


def load_arrays(
    data_dir: Path,
) -> tuple[
    dict[str, np.ndarray] | None, dict[str, np.ndarray] | None, dict[str, np.ndarray]
]:
    """读 ``*.npy`` 并按官方 ``merge_num_bin`` 把二值列拼到数值列右侧。"""

    def load(prefix: str) -> dict[str, np.ndarray] | None:
        if not (data_dir / f"{prefix}_train.npy").exists():
            return None
        return {
            part: np.load(data_dir / f"{prefix}_{part}.npy", allow_pickle=True)
            for part in PARTS
        }

    x_num = load("X_num")
    x_bin = load("X_bin")
    x_cat = load("X_cat")
    y = load("Y")
    assert y is not None
    if x_bin is not None:
        if x_num is None:
            x_num = x_bin
        else:
            x_num = {
                part: np.concatenate([x_num[part], x_bin[part]], axis=1)
                for part in PARTS
            }
    return x_num, x_cat, y


def build_frames(
    x_num: dict[str, np.ndarray] | None, x_cat: dict[str, np.ndarray] | None
) -> tuple[dict[str, pd.DataFrame], list[int] | None]:
    """构造与官方一致的 DataFrame 与 ``cat_features`` 索引。"""
    n_num = 0 if x_num is None else x_num["train"].shape[1]
    n_cat = 0 if x_cat is None else x_cat["train"].shape[1]
    frames: dict[str, pd.DataFrame] = {}
    for part in PARTS:
        if x_cat is None:
            assert x_num is not None
            frames[part] = pd.DataFrame(x_num[part], columns=range(n_num))
        elif x_num is None:
            frames[part] = pd.DataFrame(x_cat[part], columns=range(n_cat))
        else:
            frames[part] = pd.concat(
                [
                    pd.DataFrame(x_num[part], columns=range(n_num)),
                    pd.DataFrame(x_cat[part], columns=range(n_num, n_num + n_cat)),
                ],
                axis=1,
            )
    cat_features = list(range(n_num, n_num + n_cat)) if x_cat is not None else None
    return frames, cat_features


def run_seed(
    config: dict,
    frames: dict[str, pd.DataFrame],
    y: dict[str, np.ndarray],
    task_type: str,
    cat_features: list[int] | None,
    seed: int,
    log_path: Path,
) -> dict:
    """照官方流程训练并评估一个种子，返回分数与计时。"""
    model_cfg = dict(config["model"])
    model_cfg["random_seed"] = seed
    train_dir = tempfile.mkdtemp(prefix="catboost_info_")
    model_cfg["train_dir"] = train_dir
    if cat_features is not None:
        model_cfg["cat_features"] = cat_features

    if task_type == "regression":
        if config.get("data", {}).get("y_policy") == "standard":
            y_mean = float(y["train"].mean())
            y_std = float(y["train"].std())
        else:
            y_mean, y_std = 0.0, 1.0
        y_fit = {part: (y[part] - y_mean) / y_std for part in PARTS}
        model = CatBoostRegressor(**model_cfg)
    else:
        y_mean, y_std = 0.0, 1.0
        y_fit = {part: y[part] for part in PARTS}
        model = CatBoostClassifier(**model_cfg, eval_metric="Accuracy")

    started = time.perf_counter()
    with (
        open(log_path, "w", encoding="utf-8") as log_file,
        contextlib.redirect_stdout(log_file),
    ):
        model.fit(
            frames["train"],
            y_fit["train"],
            eval_set=(frames["val"], y_fit["val"]),
            **config.get("fit", {}),
        )
    wall = time.perf_counter() - started
    shutil.rmtree(train_dir, ignore_errors=True)

    if task_type == "regression":
        preds = {part: model.predict(frames[part]) * y_std + y_mean for part in PARTS}
        value = rmse(y["test"], preds["test"])
        score = -value
        metric = "rmse"
    else:
        preds = {part: model.predict_proba(frames[part])[:, 1] for part in PARTS}
        labels = probs_to_labels(preds["test"], task_type)
        value = accuracy(y["test"], labels)
        score = value
        metric = "accuracy"

    return {
        "seed": seed,
        "value": float(value),
        "score": float(score),
        "metric": metric,
        "wall_seconds": round(wall, 2),
        "best_iteration": int(model.get_best_iteration()),
        # 训练后立即取出各划分的预测，供次级指标独立复算（R²/ROC-AUC/F1）。
        # 不写进汇总 JSON，main() 里落盘为 predictions.npz。
        "predictions": {
            part: np.asarray(arr, dtype=np.float32) for part, arr in preds.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CatBoost 基线复跑（官方 tabular-dl-tabr 配置）"
    )
    parser.add_argument("--dataset", required=True, choices=["california", "churn"])
    parser.add_argument("--seeds", default="0-14")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    mask = apply_cpu_affinity()

    data_dir = DATA_ROOT / args.dataset
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    task_type = info["task_type"]
    # 参数摘要：留档本次运行的完整口径（数据集/任务类型/种子范围）。
    logger.info(
        "启动 run_catboost：dataset=%s task_type=%s seeds=%s",
        args.dataset,
        task_type,
        args.seeds,
    )
    x_num, x_cat, y = load_arrays(data_dir)
    frames, cat_features = build_frames(x_num, x_cat)

    rows = []
    pred_root = (
        REPO / "third_party" / "tabm" / "paper" / "runs" / f"catboost__{args.dataset}"
    )
    for seed in seeds:
        config = tomli.loads(
            (CONFIG_ROOT / args.dataset / f"{seed}.toml").read_text(encoding="utf-8")
        )
        row = run_seed(
            config,
            frames,
            y,
            task_type,
            cat_features,
            seed,
            LOG_ROOT / f"{args.dataset}_seed{seed}.log",
        )
        preds = row.pop("predictions")
        out_dir = pred_root / f"seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "predictions.npz", **preds)
        rows.append(row)
        print(
            f"[{args.dataset}] seed={seed} {row['metric']}={row['value']:.6f} "
            f"time={row['wall_seconds']:.1f}s best_iter={row['best_iteration']}"
        )

    scores = [r["score"] for r in rows]
    out = {
        "n": len(rows),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "scores": {str(r["seed"]): r["score"] for r in rows},
        "values": {str(r["seed"]): r["value"] for r in rows},
        "metric": rows[0]["metric"],
        "tag": f"catboost__{args.dataset}",
        "dataset": args.dataset,
        "model": "catboost",
        "k": None,
        "seeds": seeds,
        "upstream": {
            "path": "third_party/tabr_catboost",
            "source_repo": "github.com/yandex-research/tabular-dl-tabr",
            "source_config": f"exp/catboost_/{args.dataset}/2-evaluation",
            "note": "论文附录 D.17：CatBoost 结果复用于 Gorishniy et al. (2024)",
        },
        "wall_seconds_total": round(sum(r["wall_seconds"] for r in rows), 2),
        "wall_seconds": {str(r["seed"]): r["wall_seconds"] for r in rows},
        "best_iteration": {str(r["seed"]): r["best_iteration"] for r in rows},
        "cpu_affinity_mask": mask,
    }
    out_path = Path(args.out) if args.out else RAW / f"catboost__{args.dataset}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # 指标摘要：以 logging 留档最终统计口径。
    logger.info(
        "完成 catboost__%s: n=%d score=%.6f ± %.6f -> %s",
        args.dataset,
        out["n"],
        out["mean"],
        out["std"],
        out_path,
    )
    print(f"[{args.dataset}] mean={out['mean']:.6f} ± {out['std']:.6f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
