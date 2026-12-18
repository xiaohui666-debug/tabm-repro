"""由 `results/raw/*.json` 与官方参照结果生成论文图表（不生成任何"示意数据"）。

设计原则：**图上出现的每个数字都能追到文件**。因此本脚本只读两类来源——

1. `results/raw/<tag>.json`：我们复跑的汇总（mean/std/参数量/耗时）；
2. `third_party/tabm/paper/exp/<model>/<dataset>/0-evaluation/<seed>/report.json`：
   作者公开的同配置参照结果，用于"同种子配对"图。

数据不足时对应图表跳过并打印原因，绝不画空柱或占位数字。

用法（在仓库根执行）::

    python scripts/make_figures.py                 # 生成全部可生成的图
    python scripts/make_figures.py --only fig2     # 只生成同种子配对图

输出：`results/figures/*.png`（300 dpi）。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # 无显示环境（CI/服务器）下也能出图
import matplotlib.pyplot as plt  # noqa: E402  (必须在 use("Agg") 之后导入)

# 中文字体回退链：Windows 上优先雅黑/黑体，缺失时退回 DejaVu Sans（英文仍可读）
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "results" / "raw"
FIG = REPO / "results" / "figures"
PAPER = REPO / "third_party" / "tabm" / "paper"

# 数据集 → (指标名, 取值方向, score→报告口径的变换)
# score 是上游的统一输出：回归为 −RMSE，分类为 accuracy。
DATASETS: dict[str, tuple[str, str]] = {
    "california": ("RMSE", "lower"),
    "churn": ("Accuracy", "higher"),
}

# 论文附录 E Table 18 "Single model" 列的参照值（mean ± std），用于对照
PAPER_REF: dict[tuple[str, str], tuple[float, float]] = {
    ("tabm", "california"): (0.4414, 0.0012),
    ("mlp", "california"): (0.4948, 0.0058),
    ("tabm", "churn"): (0.8605, 0.0016),
    ("mlp", "churn"): (0.8553, 0.0029),
}

COLORS = {
    "tabm": "#2F6DB3",
    "mlp": "#B3592F",
    "mlp_ens5": "#5C8A5C",
    "catboost": "#7A4E9E",
}


def to_report_scale(dataset: str, score: float) -> float:
    """把上游 score 换成报告口径（回归取 −score 得 RMSE，分类原样）。"""
    return -score if DATASETS[dataset][1] == "lower" else score


def load_repro() -> dict[str, dict[str, Any]]:
    """读取我们自己的汇总 JSON，键取**文件名主干**。

    不能用 ``<model>__<dataset>`` 作键：``tabm__california.json``、
    ``tabm__california__k1.json``、``tabm__california__timing.json`` 三者的
    ``model``/``dataset`` 字段完全相同，用字段拼键会互相覆盖，导致主结果被
    消融或集成结果顶掉。文件名主干天然唯一，且与 ``--tag`` 一一对应。
    """
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(RAW.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "mean" not in data or "dataset" not in data:
            continue  # 跳过 E1 等非实验汇总
        # 集成的产物是 <model>_ensemble__<dataset>，图里统一叫 <model>_ens5__
        out[path.stem.replace("_ensemble__", "_ens5__")] = data
    return out


def load_official(dataset: str, model: str) -> dict[int, float]:
    """读取作者公开的同配置 15 个种子分数（不存在则返回空）。"""
    base = PAPER / "exp" / model / dataset / "0-evaluation"
    scores: dict[int, float] = {}
    for report in sorted(base.glob("*/report.json")):
        try:
            seed = int(report.parent.name)
        except ValueError:
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        scores[seed] = float(payload["metrics"]["test"]["score"])
    return scores


def fig_main(repro: dict[str, dict[str, Any]]) -> Path | None:
    """图 1：主结果——同一数据集上 TabM / MLP / MLP×5 / CatBoost 的复现值

    与论文参照对照。
    """
    rows = [
        ("tabm", "TabM", COLORS["tabm"]),
        ("mlp", "MLP", COLORS["mlp"]),
        ("mlp_ens5", "MLP×5 集成", COLORS["mlp_ens5"]),
        ("catboost", "CatBoost", COLORS["catboost"]),
    ]
    datasets = [d for d in DATASETS if any(f"{m}__{d}" in repro for m, _, _ in rows)]
    if not datasets:
        print("[skip] fig1：results/raw 尚无任何实验汇总")
        return None

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.0))
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets, strict=True):
        metric, direction = DATASETS[dataset]
        names, means, errs = [], [], []
        for model, label, _ in rows:
            summary = repro.get(f"{model}__{dataset}")
            if summary is None:
                continue
            names.append(label)
            means.append(to_report_scale(dataset, summary["mean"]))
            errs.append(summary["std"])
        positions = range(len(names))
        for pos, (name, mean, err) in enumerate(zip(names, means, errs, strict=True)):
            color = next(c for _, label, c in rows if label == name)
            ax.bar(pos, mean, yerr=err, capsize=4, color=color, width=0.6)
        # 论文参照：同标签的位置画短横线
        for pos, name in enumerate(names):
            key = next((m for m, label, _ in rows if label == name), None)
            ref = PAPER_REF.get((key or "", dataset))
            if ref is None:
                continue
            ref_value = ref[0]
            ax.hlines(
                ref_value,
                pos - 0.32,
                pos + 0.32,
                colors="black",
                linestyles="--",
                linewidth=1.2,
                label="论文 Table 18" if pos == 0 else None,
            )
        ax.set_xticks(list(positions))
        ax.set_xticklabels(names)
        ax.set_title(f"{dataset}（{metric} {'↓' if direction == 'lower' else '↑'}）")
        ax.set_ylabel(metric)
        if direction == "lower":
            ax.set_ylim(min(means) * 0.9, max(means) * 1.05)
        else:
            ax.set_ylim(min(means) * 0.98, 1.0)
        ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        # 图例放图外底部：单数据集时子图内没有足够空白，避免压住柱子
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(labels),
            frameon=False,
        )
    fig.tight_layout()
    out = FIG / "fig1_main_scores.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok  ] {out.relative_to(REPO)}")
    return out


def fig_pairing(repro: dict[str, dict[str, Any]]) -> Path | None:
    """图 2：同种子配对——复现 vs 作者公开结果，点应落在 y=x 附近。"""
    pairs: list[tuple[str, list[float], list[float]]] = []
    for dataset in DATASETS:
        # 只认主结果文件 tabm__<dataset>；k=1/8、timing 等混跑批次的种子集不同，
        # 与官方 0-evaluation 的 15 个种子不能逐号配对，必须排除。
        summary = repro.get(f"tabm__{dataset}")
        if summary is None:
            continue
        official = load_official(dataset, "tabm")
        ours = {int(s): float(v) for s, v in summary["scores"].items()}
        common = sorted(set(ours) & set(official))
        if len(common) < 2:
            continue
        xs = [to_report_scale(dataset, official[s]) for s in common]
        ys = [to_report_scale(dataset, ours[s]) for s in common]
        pairs.append((dataset, xs, ys))

    if not pairs:
        print("[skip] fig2：尚无 ≥2 个种子的复现结果可与官方配对")
        return None

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2))
    if len(pairs) == 1:
        axes = [axes]

    for ax, (dataset, xs, ys) in zip(axes, pairs, strict=True):
        ax.scatter(xs, ys, s=48, color=COLORS["tabm"], zorder=3)
        lo, hi = min(xs + ys), max(xs + ys)
        pad = (hi - lo) * 0.1 or 0.001
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
        ax.set_xlabel("官方同配置结果")
        ax.set_ylabel("本复现")
        ax.set_title(f"{dataset}（{len(xs)} 个同种子）")
        ax.grid(alpha=0.3)
        mae = statistics.fmean(abs(x - y) for x, y in zip(xs, ys, strict=True))
        ax.text(
            0.04,
            0.94,
            f"MAE={mae:.4f}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
        )

    fig.suptitle("同种子配对：点越贴近虚线，说明复现越接近作者结果", y=0.99)
    fig.tight_layout()
    out = FIG / "fig2_seed_pairing.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok  ] {out.relative_to(REPO)}")
    return out


def fig_cost(repro: dict[str, dict[str, Any]]) -> Path | None:
    """图 3：参数效率——参数量与**单次**训练耗时的关系（主张 B 的量化依据）。

    只取同一绑核条件（``cpu_affinity_mask`` 已记录）的批次：早期未绑核的
    california 15 种子被 E 核拖慢，混进来会把耗时放大 40%，不可比。
    各批次种子数不同（2/5/10），故耗时统一换算成「分钟/种子」。
    """
    points: list[tuple[str, int, float]] = []
    for key, summary in sorted(repro.items()):
        if not summary.get("cpu_affinity_mask"):
            continue  # 只比较同掩码条件
        seconds = summary.get("wall_seconds_total")
        seeds = summary.get("n")
        params = summary.get("n_parameters")
        if not seconds or not seeds or not params:
            continue
        points.append((key, int(params), seconds / seeds / 60.0))

    if len(points) < 2:
        print("[skip] fig3：需要 ≥2 条同掩码且含耗时/参数量的实验")
        return None

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for key, params, minutes in points:
        parts = key.split("__")
        model = parts[0]
        label = parts[1] + ("-" + "-".join(parts[2:]) if len(parts) > 2 else "")
        ax.scatter(params, minutes, s=70, color=COLORS.get(model, "#666666"))
        ax.annotate(
            f"{model}/{label}",
            (params, minutes),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")  # 耗时跨 0.4–60 分钟两个数量级，线性轴会把低端点压在一起
    ax.set_xlabel("参数量")
    ax.set_ylabel("单次训练耗时（分钟）")
    ax.set_title("参数效率：参数量 vs 训练耗时")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG / "fig3_cost.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok  ] {out.relative_to(REPO)}")
    return out


def fig_k_sweep(repro: dict[str, dict[str, Any]]) -> Path | None:
    """图 4：k 消融曲线——只改 ``[model].k`` 时指标随子模型数 k 的变化。

    数据全部取自 ``results/raw/tabm__<ds>__k1 / __k8`` 与主结果
    ``tabm__<ds>``（k=32）；每个点带 15 种子样本标准差误差棒。k=32 处另画
    论文 Table 18 的 TabM 参照虚线（论文没有报告 k=1/8，故只能画 k=32 一点）。
    """
    sources = ((1, "tabm__{ds}__k1"), (8, "tabm__{ds}__k8"), (32, "tabm__{ds}"))
    panels: list[tuple[str, list[tuple[int, float, float, int]]]] = []
    for dataset in DATASETS:
        points: list[tuple[int, float, float, int]] = []
        for k, tpl in sources:
            summary = repro.get(tpl.format(ds=dataset))
            if summary is None:
                continue
            points.append(
                (
                    k,
                    to_report_scale(dataset, summary["mean"]),
                    summary["std"],
                    int(summary["n"]),
                )
            )
        if points:
            panels.append((dataset, points))

    if not panels:
        print("[skip] fig4：results/raw 尚无 k 消融汇总")
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.0))
    if len(panels) == 1:
        axes = [axes]
    for ax, (dataset, points) in zip(axes, panels, strict=True):
        metric, _ = DATASETS[dataset]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        errs = [p[2] for p in points]
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="o",
            markersize=6,
            capsize=4,
            linewidth=1.8,
            color=COLORS["tabm"],
            label="本复现（15 种子 mean±std）",
        )
        for k, mean, _err, n in points:
            ax.annotate(
                f"{mean:.4f}\n(n={n})",
                (k, mean),
                textcoords="offset points",
                xytext=(0, 14),
                ha="center",
                fontsize=8,
            )
        ref = PAPER_REF.get(("tabm", dataset))
        if ref is not None:
            ax.axhline(
                ref[0],
                linestyle="--",
                linewidth=1.2,
                color="black",
                label="论文 Table 18 TabM（k=32）",
            )
        ax.margins(y=0.18)  # 给误差棒与数值标注留白，避免贴边被裁切
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlabel("子模型数 k（对数刻度）")
        ax.set_ylabel(metric)
        ax.set_title(f"{dataset}（{metric}，k 消融）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = FIG / "fig4_k_sweep.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok  ] {out.relative_to(REPO)}")
    return out


def fig_data_scale(_repro: dict[str, dict[str, Any]] | None = None) -> Path | None:
    """图 5：数据规模扫描——固定超参、改变 churn train 子集规模时，
    TabM(k=32) 与 MLP 的准确率及二者之差 Δ(f) 的变化。

    数据直接读 ``results/raw/data_scale__churn.json``（嵌套结构，不经 load_repro）。
    左图：两条模型曲线（带 5 种子 std 误差棒）；右图：Δ(f)=TabM−MLP 曲线，
    虚线为全量基线 Δ(1.00)，用于对照「优势是否随样本减少而减弱」。
    """
    path = RAW / "data_scale__churn.json"
    if not path.is_file():
        print("[skip] fig5：尚无 data_scale__churn.json")
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    fracs = sorted({v["frac"] for v in data.values()})
    models = ["mlp", "tabm"]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # 左图：两模型准确率随规模变化
    for model in models:
        xs, ys, errs = [], [], []
        for f in fracs:
            key = f"{model}__f{f:.2f}"
            if key not in data:
                continue
            xs.append(f)
            ys.append(data[key]["mean"])
            errs.append(
                statistics.stdev(data[key]["scores"].values())
                if data[key]["n"] >= 2
                else 0.0
            )
        ax_l.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="o",
            markersize=6,
            capsize=4,
            linewidth=1.8,
            color=COLORS[model],
            label="TabM (k=32)" if model == "tabm" else "MLP",
        )
    ax_l.set_xlabel("训练集规模比例（相对全量）")
    ax_l.set_ylabel("Accuracy")
    ax_l.set_title("churn：准确率随数据规模（5 种子 mean±std）")
    ax_l.set_xticks(fracs)
    ax_l.set_xticklabels([f"{f:.2f}" for f in fracs])
    ax_l.grid(alpha=0.3)
    ax_l.legend(fontsize=9, frameon=False)

    # 右图：Δ(f) = TabM − MLP
    xs, dys, derrs = [], [], []
    for f in fracs:
        tm = data.get(f"tabm__f{f:.2f}")
        mp = data.get(f"mlp__f{f:.2f}")
        if tm is None or mp is None:
            continue
        d_scores = {
            str(s): tm["scores"].get(str(s), 0.0) - mp["scores"].get(str(s), 0.0)
            for s in sorted(set(tm["scores"]) & set(mp["scores"]), key=lambda x: int(x))
        }
        xs.append(f)
        dys.append(sum(d_scores.values()) / len(d_scores))
        derrs.append(statistics.stdev(d_scores.values()) if len(d_scores) >= 2 else 0.0)
    ax_r.errorbar(
        xs,
        dys,
        yerr=derrs,
        marker="s",
        markersize=6,
        capsize=4,
        linewidth=1.8,
        color="#2F6DB3",
        label="Δ(f)=TabM−MLP（同种子配对）",
    )
    if dys:
        ax_r.axhline(
            dys[-1],
            linestyle="--",
            linewidth=1.2,
            color="black",
            label=f"全量基线 Δ(1.00)={dys[-1]:.4f}",
        )
    ax_r.axhline(0, color="grey", linewidth=0.8, alpha=0.6)
    ax_r.set_xlabel("训练集规模比例（相对全量）")
    ax_r.set_ylabel("Δ Accuracy（TabM − MLP）")
    ax_r.set_title("优势随数据规模的变化")
    ax_r.set_xticks(fracs)
    ax_r.set_xticklabels([f"{f:.2f}" for f in fracs])
    ax_r.grid(alpha=0.3)
    ax_r.legend(fontsize=9, frameon=False)

    fig.tight_layout()
    out = FIG / "fig5_data_scale.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok  ] {out.relative_to(REPO)}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["fig1", "fig2", "fig3", "fig4", "fig5"],
        default=None,
        help="只生成指定图",
    )
    args = parser.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    repro = load_repro()
    builders = {
        "fig1": fig_main,
        "fig2": fig_pairing,
        "fig3": fig_cost,
        "fig4": fig_k_sweep,
        "fig5": fig_data_scale,
    }
    selected = [args.only] if args.only else list(builders)
    made = [builders[name](repro) for name in selected]
    print(f"[DONE] 生成 {sum(p is not None for p in made)}/{len(selected)} 张图")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
