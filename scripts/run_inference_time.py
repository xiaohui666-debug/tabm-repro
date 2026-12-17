"""测量推理时间与端到端时间（规范 §5.2 的补充项）。

报告表 9 只记录了**训练**耗时（每种子墙钟），缺少规范 §5.2 要求的
「推理时间」与「端到端时间」两个维度。本脚本补齐这两个量，且**不重新训练**：
复用上游 ``third_party/tabm/paper`` 已训练好的 checkpoint，在 test 集上
计时，得到可与表 9 训练耗时并列的推理成本。

测量三个口径（均绑性能核 ``0xFFF``，与训练耗时一致）：

1. **纯前向（inference）**：test 集一次 ``@torch.inference_mode()`` 前向的墙钟；
2. **完整评估（evaluate）**：前向 + 反标准化/softmax + 指标计算；
3. **端到端（end-to-end）**：从读数据文件到产出指标（含数据加载与预处理）。

每个量重复多次取中位数，以消除 CPU 调度抖动（本机是 6P+8E 混合架构，
见 docs/environment.md）。输出写到
``results/raw/inference_time__<model>__<dataset>[_k<k>].json``。

用法（在仓库根执行，需 conda ``tabm`` 环境）::

    python scripts/run_inference_time.py --dataset california --model tabm --k 32
    python scripts/run_inference_time.py --dataset churn --model tabm --k 8
    python scripts/run_inference_time.py --dataset california --model mlp
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
RAW = REPO / "results" / "raw"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("tabm_repro.run_inference_time")


def _prepare_imports() -> None:
    """把上游 paper/ 加入 sys.path，并复用 run_eval 的绑核函数。"""
    sys.path.insert(0, str(PAPER))
    sys.path.insert(0, str(REPO / "scripts"))
    # 复用 run_eval.apply_cpu_affinity 与 parse_seeds，避免重复实现。
    from run_eval import apply_cpu_affinity  # noqa: F401


def _timeit(fn, repeats: int = 5) -> float:
    """重复执行 ``fn`` 并返回墙钟中位数（秒）。"""
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def _median_forward_only(
    model, x_num, x_cat, device, n_test: int, eval_batch_size: int, repeats: int
) -> float:
    """test 集一次完整前向的墙钟中位数（秒），只计时纯前向。"""
    import torch

    model.eval()

    def run_once() -> None:
        with torch.inference_mode():
            for idx in torch.arange(n_test, device=device).split(eval_batch_size):
                model(
                    x_num["test"][idx] if x_num is not None else None,
                    x_cat["test"][idx] if x_cat is not None else None,
                )

    return _timeit(run_once, repeats=repeats)


def _median_evaluate(
    model,
    x_num,
    x_cat,
    dataset,
    device,
    n_test: int,
    eval_batch_size: int,
    regression_label_stats,
    prediction_type: str,
    repeats: int,
) -> float:
    """完整评估（前向 + 反标准化/softmax + 指标）的墙钟中位数（秒）。"""
    import torch

    model.eval()

    def run_once() -> None:
        with torch.inference_mode():
            head = torch.cat(
                [
                    model(
                        x_num["test"][idx] if x_num is not None else None,
                        x_cat["test"][idx] if x_cat is not None else None,
                    ).float()
                    for idx in torch.arange(n_test, device=device).split(
                        eval_batch_size
                    )
                ]
            )
        head = head.cpu().numpy()
        # 维度处理严格对齐上游 evaluate：
        # 回归 (n,k,1)->squeeze->反标准化->mean(1)->(n,)；
        # 分类 (n,k,C)->softmax->二分类取正类列->mean(1)。
        if dataset.task.is_regression:
            assert regression_label_stats is not None
            head = head.squeeze(-1)
            head = head * regression_label_stats.std + regression_label_stats.mean
            predictions = {"test": head.mean(1)}
        else:
            import scipy.special

            probs = scipy.special.softmax(head, axis=-1)
            if dataset.task.is_binclass:
                probs = probs[..., 1]
            predictions = {"test": probs.mean(1)}
        dataset.task.calculate_metrics(predictions, prediction_type)

    return _timeit(run_once, repeats=repeats)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="推理/端到端时间测量（复用已训练 checkpoint，不重训）"
    )
    parser.add_argument("--dataset", required=True, choices=["california", "churn"])
    parser.add_argument("--model", required=True, choices=["mlp", "tabm"])
    parser.add_argument("--k", type=int, default=None, help="TabM 的 k（mlp 忽略）")
    parser.add_argument("--seed", type=int, default=0, help="使用哪个种子的 checkpoint")
    parser.add_argument("--repeats", type=int, default=5, help="每个量的重复次数")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    _prepare_imports()
    # 上游 lib.env 校验 cwd 必须是 paper/，须在 import lib 之前切目录。
    import os

    from run_eval import apply_cpu_affinity

    os.chdir(PAPER)

    import lib  # noqa: E402
    import lib.data  # noqa: E402

    mask = apply_cpu_affinity()
    logger.info(
        "启动 run_inference_time：dataset=%s model=%s k=%s seed=%d mask=%s",
        args.dataset,
        args.model,
        args.k,
        args.seed,
        f"0x{mask:X}" if mask is not None else None,
    )

    # 复用上游配置与数据加载，与训练完全同源。
    import torch  # noqa: E402
    from bin.model import Model  # noqa: E402

    src_dir = PAPER / "exp" / args.model / args.dataset / "0-evaluation"
    cfg_path = src_dir / f"{args.seed}.toml"
    if not cfg_path.is_file():
        logger.error("缺少官方配置 %s", cfg_path)
        return 1

    config, _ = lib.check(cfg_path, None)
    # TabM 的 k 覆盖（与 run_eval.py 的 rewrite_config 同口径）。
    if args.k is not None and "model" in config:
        config["model"]["k"] = args.k

    # 数据：与训练完全一致的构建流程（含二值特征并入类别、标签标准化）。
    dataset = lib.data.build_dataset(**config["data"])
    if dataset.task.is_regression:
        dataset.data["y"], regression_label_stats = lib.data.standardize_labels(
            dataset.data["y"]
        )
    else:
        regression_label_stats = None
    if dataset.n_bin_features > 0:
        x_bin = dataset.data.pop("x_bin")
        n_bin = x_bin["train"].shape[1]
        good = [i for i in range(n_bin) if len(np.unique(x_bin["train"][:, i])) > 1]
        if len(good) < n_bin:
            x_bin = {k: v[:, good] for k, v in x_bin.items()}
        if dataset.n_cat_features == 0:
            dataset.data["x_cat"] = {
                part: np.zeros((dataset.size(part), 0), dtype=np.int64)
                for part in x_bin
            }
        for part in x_bin:
            dataset.data["x_cat"][part] = np.column_stack(
                [dataset.data["x_cat"][part], x_bin[part].astype(np.int64)]
            )
    device = lib.get_device()
    dataset = dataset.to_torch(device)
    n_test = dataset.size("test")

    # 模型：与训练一致的构造 + 加载 checkpoint 权重。
    if "bins" in config:
        # 与上游 model.py 的 main() 一致：计算分段线性编码的 bins。
        import rtdl_num_embeddings

        y_train = dataset.data["y"]["train"].to(
            torch.long if dataset.task.is_classification else torch.float
        )
        compute_bins_kwargs = (
            {
                "y": y_train,
                "regression": dataset.task.is_regression,
                "verbose": False,
            }
            if "tree_kwargs" in config["bins"]
            else {}
        )
        bin_edges = rtdl_num_embeddings.compute_bins(
            dataset.data["x_num"]["train"], **config["bins"], **compute_bins_kwargs
        )
    else:
        bin_edges = None
    model = Model(
        n_num_features=dataset.n_num_features,
        cat_cardinalities=dataset.compute_cat_cardinalities(),
        n_classes=dataset.task.try_compute_n_classes(),
        bins=bin_edges,
        **config["model"],
    )
    # 找到对应 checkpoint：训练时 tag 可能是 <model>__<dataset>、
    # <model>__<dataset>__k{k}（k 消融）、或带 _timing 后缀。
    base = f"{args.model}__{args.dataset}"
    # 指定 k 时优先用 __k{k} 目录（否则会误命中默认 k=32 的目录）。
    run_candidates = (
        [
            PAPER / "runs" / f"{base}__k{args.k}",
            PAPER / "runs" / base,
        ]
        if args.k is not None
        else [
            PAPER / "runs" / base,
        ]
    ) + [PAPER / "runs" / f"{base}__timing"]
    ckpt = None
    for root in run_candidates:
        if root is None:
            continue
        p = root / f"seed{args.seed}" / "checkpoint.pt"
        if p.is_file():
            ckpt = p
            break
    if ckpt is None:
        logger.error(
            "找不到 checkpoint（seed=%d, k=%s），先跑 scripts/run_eval.py 训练该配置",
            args.seed,
            args.k,
        )
        return 1
    model.load_state_dict(lib.load_checkpoint(ckpt.parent)["model"])
    model.to(device)
    logger.info("已加载 checkpoint：%s", ckpt)
    prediction_type = "labels" if dataset.task.is_regression else "probs"

    x_num = dataset.data.get("x_num")
    x_cat = dataset.data.get("x_cat")
    eval_batch_size = config.get("eval_batch_size", 32768)

    # 计时（端到端需包含数据加载，故单独测一次完整流程）。
    logger.info("开始计时：repeats=%d n_test=%d", args.repeats, n_test)
    fwd = _median_forward_only(
        model, x_num, x_cat, device, n_test, eval_batch_size, args.repeats
    )
    evl = _median_evaluate(
        model,
        x_num,
        x_cat,
        dataset,
        device,
        n_test,
        eval_batch_size,
        regression_label_stats,
        prediction_type,
        args.repeats,
    )

    # 端到端：数据构建（含文件 IO 与预处理）+ 完整评估，仅测一次以控制时长。
    def e2e_once() -> None:
        d = lib.data.build_dataset(**config["data"])
        if d.task.is_regression:
            d.data["y"], _ = lib.data.standardize_labels(d.data["y"])
        if d.n_bin_features > 0:
            xb = d.data.pop("x_bin")
            if d.n_cat_features == 0:
                d.data["x_cat"] = {
                    part: np.zeros((d.size(part), 0), dtype=np.int64) for part in xb
                }
            for part in xb:
                d.data["x_cat"][part] = np.column_stack(
                    [d.data["x_cat"][part], xb[part].astype(np.int64)]
                )
        d = d.to_torch(device)
        xx_num = d.data.get("x_num")
        xx_cat = d.data.get("x_cat")
        model.eval()
        with torch.inference_mode():
            head = torch.cat(
                [
                    model(
                        xx_num["test"][idx] if xx_num is not None else None,
                        xx_cat["test"][idx] if xx_cat is not None else None,
                    ).float()
                    for idx in torch.arange(d.size("test"), device=device).split(
                        eval_batch_size
                    )
                ]
            )
        head = head.cpu().numpy()
        if d.task.is_regression:
            head = head.squeeze(-1)
            head = head * regression_label_stats.std + regression_label_stats.mean
            preds = {"test": head.mean(1)}
        else:
            import scipy.special

            p = scipy.special.softmax(head, axis=-1)
            if d.task.is_binclass:
                p = p[..., 1]
            preds = {"test": p.mean(1)}
        d.task.calculate_metrics(preds, prediction_type)

    e2e = _timeit(e2e_once, repeats=min(args.repeats, 3))

    payload = {
        "dataset": args.dataset,
        "model": args.model,
        "k": args.k,
        "seed": args.seed,
        "n_test": n_test,
        "repeats": args.repeats,
        "cpu_affinity_mask": f"0x{mask:X}" if mask is not None else None,
        "device": str(device),
        "inference_seconds": round(fwd, 4),
        "evaluate_seconds": round(evl, 4),
        "end_to_end_seconds": round(e2e, 4),
        "note": "中位数；checkpoint 复用训练产物，未重新训练；与表 9 同掩码 0xFFF",
    }
    # 输出文件带 k，避免不同 k 互相覆盖。
    k_suffix = f"_k{args.k}" if args.k is not None else ""
    out_path = (
        Path(args.out)
        if args.out
        else RAW / f"inference_time__{args.model}__{args.dataset}{k_suffix}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(
        "完成：inference=%.4fs evaluate=%.4fs e2e=%.4fs -> %s",
        fwd,
        evl,
        e2e,
        out_path,
    )
    print(
        f"[{args.model}__{args.dataset} k={args.k}] "
        f"inference={fwd:.4f}s evaluate={evl:.4f}s e2e={e2e:.4f}s -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
