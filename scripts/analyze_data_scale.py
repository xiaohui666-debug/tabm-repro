"""E5 数据规模扫描：统计分析（配对检验 + 事先判据判定 + best_step 分布）。

输入：``results/raw/data_scale__churn.json``（由 run_data_scale.py 产出）。
输出：打印判定结论，供报告 §5.8 引用。

判据（见 docs/e5_data_scale_design.md）：
- 基线 Δ(1.00) = TabM(f=1.00) − MLP(f=1.00)（配对，同种子）；
- 若 Δ(0.25) ≥ 0.5 × Δ(1.00) 且 ≥4/5 种子配对差与 Δ(1.00) 同号，判「优势仍成立」；
- 否则判「优势随数据减少而减弱」。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _load(data: dict, model: str, frac: float) -> dict[str, float]:
    """取某模型某规模点的 {seed: score}。"""
    key = f"{model}__f{frac:.2f}"
    if key not in data:
        raise KeyError(f"缺少 {key}（先跑 run_data_scale.py）")
    return data[key]["scores"]


def main() -> int:
    parser = argparse.ArgumentParser(description="E5 数据规模扫描统计分析")
    parser.add_argument("--dataset", default="churn")
    parser.add_argument("--fracs", default="0.25,0.50,0.75,1.00")
    parser.add_argument(
        "--higher-is-better", action="store_true", help="指标越大越好（Accuracy）"
    )
    args = parser.parse_args()

    raw = json.loads(
        (Path("results/raw") / f"data_scale__{args.dataset}.json").read_text(
            encoding="utf-8"
        )
    )
    fracs = [float(x) for x in args.fracs.split(",")]

    tabm_full = _load(raw, "tabm", 1.00)
    mlp_full = _load(raw, "mlp", 1.00)
    seeds = sorted(tabm_full.keys(), key=int)
    base_delta = statistics.fmean([tabm_full[s] - mlp_full[s] for s in seeds])

    metric_name = "Accuracy↑" if args.higher_is_better else "score"
    print(f"数据集: {args.dataset} | 指标: {metric_name}")
    print(f"全量基线 Δ(1.00) = TabM − MLP = {base_delta:+.4f}\n")

    print(
        "规模点 | TabM mean±std | MLP mean±std | Δ(f)=TabM−MLP | Δ/Δ(1.00) | 同号种子数"
    )
    print("-" * 78)
    for frac in fracs:
        t = _load(raw, "tabm", frac)
        m = _load(raw, "mlp", frac)
        t_vals = [t[s] for s in seeds]
        m_vals = [m[s] for s in seeds]
        delta = statistics.fmean([t[s] - m[s] for s in seeds])
        ratio = delta / base_delta if base_delta != 0 else float("nan")
        same_sign = sum(1 for s in seeds if (t[s] - m[s]) * base_delta > 0)
        t_mean = statistics.fmean(t_vals)
        m_mean = statistics.fmean(m_vals)
        t_std = statistics.stdev(t_vals) if len(t_vals) > 1 else 0.0
        m_std = statistics.stdev(m_vals) if len(m_vals) > 1 else 0.0
        print(
            f"  {frac:.2f} | {t_mean:.4f}±{t_std:.4f} | {m_mean:.4f}±{m_std:.4f} "
            f"| {delta:+.4f} | {ratio:6.2f} | {same_sign}/{len(seeds)}"
        )

    # 事先判据判定
    t025 = _load(raw, "tabm", 0.25)
    m025 = _load(raw, "mlp", 0.25)
    delta_025 = statistics.fmean([t025[s] - m025[s] for s in seeds])
    same_sign_025 = sum(1 for s in seeds if (t025[s] - m025[s]) * base_delta > 0)
    cond_ratio = (
        delta_025 >= 0.5 * base_delta
        if base_delta > 0
        else delta_025 <= 0.5 * base_delta
    )
    cond_sign = same_sign_025 >= 4

    print("\n=== 事先判据判定（f=0.25）===")
    print(f"  Δ(0.25) = {delta_025:+.4f}（基线 Δ(1.00) = {base_delta:+.4f}）")
    print(f"  判据1: Δ(0.25) ≥ 0.5×Δ(1.00) → {'成立' if cond_ratio else '不成立'}")
    print(
        f"  判据2: ≥4/5 同号 → {same_sign_025}/5 → {'成立' if cond_sign else '不成立'}"
    )
    verdict = "优势仍成立" if (cond_ratio and cond_sign) else "优势随数据减少而减弱"
    print(f"  **结论: {verdict}**")

    # best_step 分布
    print("\n=== best_step 分布（早停噪声观察）===")
    for model in ("mlp", "tabm"):
        print(f"  {model}:")
        for frac in fracs:
            steps = raw[f"{model}__f{frac:.2f}"]["best_steps"]
            vals = [int(v) for v in steps.values()]
            print(
                f"    f={frac:.2f}  median={statistics.median(vals)} "
                f"min={min(vals)} max={max(vals)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
