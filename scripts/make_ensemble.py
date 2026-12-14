"""从已训练单模型的预测文件计算深度集成基线。

对应论文附录 E 的 "Ensemble" 列：把 k 个独立训练的同配置模型在每个样本上的
预测取平均，得到集成后的指标。本脚本不重新训练模型，只读取 ``bin/model.py``
在评估阶段写出的 ``predictions.npz``，因此集成结果与单模型结果严格同源。

用法示例::

    python scripts/make_ensemble.py --dataset california --ensemble-size 5
    python scripts/make_ensemble.py --dataset churn --seeds 0-14 --ensemble-size 5

输出写入 ``results/raw/<model>_ensemble__<dataset>.json``，字段与
``scripts/run_eval.py`` 生成的汇总保持一致，便于报告直接引用。
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
RAW = REPO / "results" / "raw"


def parse_seeds(text: str) -> list[int]:
    """解析 ``0-14`` 或 ``0,2,5`` 形式的种子列表。"""
    seeds: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(chunk))
    return seeds


def load_predictions(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="mlp", choices=["mlp", "tabm"])
    parser.add_argument("--seeds", default="0-14")
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    if len(seeds) % args.ensemble_size != 0:
        print(
            f"[ERROR] 种子数 {len(seeds)} 不能被集成规模 {args.ensemble_size} 整除",
            file=sys.stderr,
        )
        return 2

    run_root = PAPER / "runs" / f"{args.model}__{args.dataset}"
    missing = [
        s for s in seeds if not (run_root / f"seed{s}" / "predictions.npz").exists()
    ]
    if missing:
        print(f"[ERROR] 缺少预测文件：seed {missing}", file=sys.stderr)
        return 2

    # lib.data.Task 依赖相对路径 data/<dataset>，故切到 paper/ 目录执行。
    os.chdir(PAPER)
    sys.path.insert(0, str(PAPER))
    import lib  # noqa: E402
    import lib.data  # noqa: E402

    task = lib.data.Task.from_dir(str(Path("data") / args.dataset))
    reference = json.loads(
        (run_root / f"seed{seeds[0]}" / "report.json").read_text("utf-8")
    )
    prediction_type = reference["prediction_type"]
    # 与 scripts/run_eval.py 的「主指标」口径保持一致：
    # 回归看 rmse（越小越好），分类看 accuracy（越大越好）。
    metric_name = "rmse" if task.is_regression else "accuracy"
    higher_is_better = not task.is_regression

    scores: dict[str, float] = {}
    details: dict[str, dict] = {}
    for group_id, start in enumerate(range(0, len(seeds), args.ensemble_size)):
        members = seeds[start : start + args.ensemble_size]
        stacked = {
            part: np.stack(
                [
                    load_predictions(run_root / f"seed{s}" / "predictions.npz")[part]
                    for s in members
                ]
            ).mean(0)
            for part in ("train", "val", "test")
        }
        metrics = task.calculate_metrics(stacked, prediction_type)
        key = str(group_id)
        scores[key] = float(metrics["test"]["score"])
        details[key] = {
            "members": members,
            "test": {
                k: float(v)
                for k, v in metrics["test"].items()
                if isinstance(v, (int, float))
            },
        }
        print(
            f"  组 {group_id} | 成员 {members} | test score = {scores[key]:.6f} "
            f"（{metric_name} = {metrics['test'][metric_name]:.6f}）"
        )

    values = list(scores.values())
    out_path = (
        Path(args.out)
        if args.out
        else RAW / f"{args.model}_ensemble__{args.dataset}.json"
    )
    payload = {
        "dataset": args.dataset,
        "model": args.model,
        "metric": metric_name,
        "higher_is_better": higher_is_better,
        "ensemble_size": args.ensemble_size,
        "seeds": seeds,
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "scores": scores,
        "groups": details,
        "source": "从 bin/model.py 写出的 predictions.npz 取平均，未重新训练",
        "n_parameters_per_member": reference.get("n_parameters"),
        "n_parameters_total": (reference.get("n_parameters") or 0) * args.ensemble_size,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(
        f"\n{args.model} × {args.ensemble_size} 集成（{args.dataset}）："
        f"{payload['metric']} score mean = {payload['mean']:.6f} ± {payload['std']:.6f}"
        f"（n={payload['n']}）"
    )
    print(f"已写入 {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
