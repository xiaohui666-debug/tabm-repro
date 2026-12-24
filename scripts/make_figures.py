"""由 ``results/raw/*.json`` 与官方参照结果生成论文图表（不生成任何“示意数据”）。

设计原则：**图上出现的每个数字都能追到文件**。因此本脚本只读两类来源——

1. ``results/raw/<tag>.json``：我们复跑的汇总（mean/std/参数量/耗时）；
2. ``third_party/tabm/paper/exp/<model>/<dataset>/0-evaluation/<seed>/report.json``：
   作者公开的同配置参照结果，用于“同种子配对”图。

视觉规范采用 ``scientific-figure-making`` 的出版风格：语义色板、无上/右边框、
无框图例、衬线以外的无衬线字体、300 dpi PNG 与矢量 PDF。语义色保持全图一致：
TabM＝主蓝、MLP＝对比红、MLP×5＝青、CatBoost＝紫；论文参照/恒等线/零线均用
中性灰，绿色留给机制示意图中的训练分支。数据不足时对应图表跳过并打印原因，
绝不画空柱或占位数字。

用法（在仓库根执行）::

    python scripts/make_figures.py                 # 生成全部可生成的图
    python scripts/make_figures.py --only fig2     # 只生成同种子配对图

输出：``results/figures/fig*.png``（300 dpi，用于 Word/README）与同名
``results/figures/fig*.pdf``（矢量版，用于打印或后续排版）。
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FormatStrFormatter,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
    NullLocator,
)
from matplotlib.transforms import ScaledTranslation  # noqa: E402

# ---------------------------------------------------------------------------
# 出版风格：调色板、字体、线宽与导出
# ---------------------------------------------------------------------------
# 色值与 scientific-figure-making/references/api.md 的 PALETTE 一致。
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

INK = "#272727"
MUTED = "#4D4D4D"
GRID = "#D9D9D9"
REFERENCE_COLOR = MUTED
REFERENCE_DASH = (0, (4, 3))

# 方法 → 颜色。蓝＝本文主方法；红＝普通 MLP 对照；青/紫＝其他强基线。
COLORS = {
    "tabm": PALETTE["blue_main"],
    "mlp": PALETTE["red_strong"],
    "mlp_ens5": PALETTE["teal"],
    "catboost": PALETTE["violet"],
}

# 方法与标记形状一一对应，灰度打印时仍可区分（颜色不是唯一编码）。
MARKERS = {
    "tabm": "o",
    "mlp": "s",
    "mlp_ens5": "^",
    "catboost": "D",
}

PUBLICATION_RCPARAMS = {
    # Arial 负责西文/数字，缺失字形按顺序回退到思源黑体/微软雅黑。
    "font.family": ["Arial", "Noto Sans SC", "Microsoft YaHei", "DejaVu Sans"],
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelweight": "normal",
    "axes.linewidth": 1.05,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.unicode_minus": False,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.transparent": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}
plt.rcParams.update(PUBLICATION_RCPARAMS)

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "results" / "raw"
FIG = REPO / "results" / "figures"
PAPER = REPO / "third_party" / "tabm" / "paper"

# 数据集 → (指标名, 取值方向)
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


# ---------------------------------------------------------------------------
# 通用样式助手
# ---------------------------------------------------------------------------
def _style_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    """统一坐标轴：浅色主网格、弱化刻度线、数据置于网格之上。"""
    ax.set_axisbelow(True)
    ax.grid(
        True,
        which="major",
        axis=grid_axis,
        color=GRID,
        linewidth=0.65,
        alpha=0.9,
        zorder=0,
    )
    ax.tick_params(which="major", length=3.2, width=0.9, pad=2.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _panel_title(ax: plt.Axes, tag: str, text: str, *, pad: float = 8.0) -> None:
    """左对齐的粗体面板编号 + 简短变量名，详细解释留给正文图注。"""
    ax.set_title(f"({tag}) {text}", loc="left", fontsize=10.8, pad=pad)


def _reference_handle(label: str = "论文 Table 18 参照（均值）") -> Line2D:
    return Line2D(
        [0],
        [0],
        color=REFERENCE_COLOR,
        linewidth=1.35,
        linestyle=REFERENCE_DASH,
        label=label,
    )


def _plain_log_tick(value: float, _position: float) -> str:
    return f"{value:g}"


def _save_figure(fig: plt.Figure, out_stem: Path) -> Path:
    """保存 300 dpi PNG（论文嵌入）与同名矢量 PDF。"""
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf, metadata={"Title": out_stem.stem})
    plt.close(fig)
    print(f"[ok  ] {png.relative_to(REPO)}  (+ {pdf.name})")
    return png


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 图 2（文件 fig1）：主结果——点估计 + 误差棒 + 论文参照
# ---------------------------------------------------------------------------
def fig_main(repro: dict[str, dict[str, Any]]) -> Path | None:
    """主结果：水平点估计与标准差误差棒，虚线标记论文 Table 18 参照均值。

    旧版用从非零截断的柱形表示相差不足 0.01 的指标，柱长会放大视觉差距；
    这里改为点估计 + 误差棒（dot-and-whisker）。位置、误差、参照均未改。
    """
    rows = [
        ("tabm", "TabM"),
        ("mlp", "MLP"),
        ("mlp_ens5", "MLP×5 集成"),
        ("catboost", "CatBoost"),
    ]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.35, 2.95))
    axes = list(axes) if len(DATASETS) > 1 else [axes]

    for idx, (ax, (dataset, (metric, direction))) in enumerate(
        zip(axes, DATASETS.items(), strict=True)
    ):
        available = []
        for model, label in rows:
            summary = repro.get(f"{model}__{dataset}")
            if summary is None:
                continue
            available.append(
                (
                    model,
                    label,
                    to_report_scale(dataset, summary["mean"]),
                    float(summary["std"]),
                )
            )
        if not available:
            ax.set_visible(False)
            continue

        positions = list(range(len(available) - 1, -1, -1))  # TabM 排在最上方
        lows, highs = [], []
        for pos, (model, _label, mean, err) in zip(positions, available, strict=True):
            color = COLORS[model]
            ax.errorbar(
                mean,
                pos,
                xerr=err,
                fmt=MARKERS[model],
                markersize=6.8,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.7,
                color=color,
                ecolor=color,
                elinewidth=1.6,
                capsize=4.0,
                capthick=1.3,
                zorder=4,
            )
            lows.append(mean - err)
            highs.append(mean + err)
            ref = PAPER_REF.get((model, dataset))
            if ref is not None:
                ax.plot(
                    [ref[0], ref[0]],
                    [pos - 0.23, pos + 0.23],
                    color=REFERENCE_COLOR,
                    linestyle=REFERENCE_DASH,
                    linewidth=1.4,
                    zorder=2,
                )

        ax.set_yticks(positions, [label for _, label, _, _ in available])
        ax.set_ylim(-0.62, len(available) - 0.38)
        span = max(highs + lows) - min(highs + lows)
        pad = span * 0.08 if span > 0 else abs(highs[0]) * 0.01
        ax.set_xlim(min(lows) - pad, max(highs) + pad)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        hint = "越低越好" if direction == "lower" else "越高越好"
        ax.set_xlabel(f"{metric}（{hint}）")
        _panel_title(ax, "ab"[idx], dataset)
        _style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", pad=3)

    fig.legend(
        handles=[_reference_handle()],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=1,
        handlelength=2.5,
        borderaxespad=0,
    )
    fig.tight_layout(pad=0.55, w_pad=1.7, rect=(0, 0.075, 1, 1))
    return _save_figure(fig, FIG / "fig1_main_scores")


# ---------------------------------------------------------------------------
# 图 3（文件 fig2）：同种子配对散点
# ---------------------------------------------------------------------------
def fig_pairing(repro: dict[str, dict[str, Any]]) -> Path | None:
    """同种子配对——复现 vs 作者公开结果，点应落在 y=x 附近。"""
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

    fig, axes = plt.subplots(1, len(pairs), figsize=(6.15, 3.0))
    axes = list(axes) if len(pairs) > 1 else [axes]

    for idx, (ax, (dataset, xs, ys)) in enumerate(zip(axes, pairs, strict=True)):
        lo, hi = min(xs + ys), max(xs + ys)
        span = hi - lo or 0.001
        pad = span * 0.09
        limits = (lo - pad, hi + pad)
        ax.plot(
            limits,
            limits,
            color=REFERENCE_COLOR,
            linestyle=REFERENCE_DASH,
            linewidth=1.25,
            zorder=1,
        )
        ax.scatter(
            xs,
            ys,
            s=46,
            marker=MARKERS["tabm"],
            facecolor=COLORS["tabm"],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.95,
            zorder=3,
        )
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        decimals = 4 if span < 0.01 else 3
        formatter = FormatStrFormatter(f"%.{decimals}f")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            axis.set_major_formatter(formatter)
        metric, _direction = DATASETS[dataset]
        _panel_title(ax, "ab"[idx], f"{dataset} · {metric}", pad=9.0)
        ax.set_xlabel("作者公开结果（同配置）")
        ax.set_ylabel("本复现结果")
        _style_axes(ax, grid_axis="both")
        mae = statistics.fmean(abs(x - y) for x, y in zip(xs, ys, strict=True))
        ax.text(
            0.045,
            0.055,
            f"MAE = {mae:.4f}\nn = {len(xs)}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.8,
            color=INK,
            linespacing=1.3,
            bbox={
                "boxstyle": "round,pad=0.32",
                "facecolor": "white",
                "edgecolor": PALETTE["neutral"],
                "linewidth": 0.65,
                "alpha": 0.96,
            },
            zorder=5,
        )

    fig.tight_layout(pad=0.55, w_pad=1.6)
    return _save_figure(fig, FIG / "fig2_seed_pairing")


# ---------------------------------------------------------------------------
# 图 5（文件 fig3）：参数量—训练耗时，双对数
# ---------------------------------------------------------------------------
def fig_cost(repro: dict[str, dict[str, Any]]) -> Path | None:
    """参数效率：参数量与**单次**训练耗时的关系（主张 B 的量化依据）。

    只取同一绑核条件（``cpu_affinity_mask`` 已记录）的批次：早期未绑核的
    california 15 种子被 E 核拖慢，混进来会把耗时放大 40%，不可比。
    各批次种子数不同（2/5/10/15），故耗时统一换算成「分钟/种子」。

    每个数据集单独成面板，避免 10 个带长标签的点在一张图里互相遮挡。
    颜色编码模型（TabM 蓝 / MLP 红），形状编码模型家族（圆 / 菱），
    实心/空心编码计时批次（受控计时子批 n=2 / 正式运行 n=15）。churn 上
    MLP 的两个批次参数量相同、耗时只差约 8%，仅作 ±4.2 pt 的显示级横向
    错位以免符号完全重叠；横轴数值与表 13 不变。
    """
    points: list[tuple[str, int, float, int]] = []
    for key, summary in sorted(repro.items()):
        if not summary.get("cpu_affinity_mask"):
            continue  # 只比较同掩码条件
        seconds = summary.get("wall_seconds_total")
        seeds = summary.get("n")
        params = summary.get("n_parameters")
        if not seconds or not seeds or not params:
            continue
        points.append((key, int(params), seconds / seeds / 60.0, int(seeds)))

    if len(points) < 2:
        print("[skip] fig3：需要 ≥2 条同掩码且含耗时/参数量实验")
        return None

    grouped: dict[str, dict[str, list[tuple[str, int, float, int]]]] = {
        dataset: {"tabm": [], "mlp": []} for dataset in DATASETS
    }
    for key, params, minutes, seeds in points:
        parts = key.split("__")
        model = parts[0]
        dataset = parts[1]
        tag = parts[2] if len(parts) > 2 else ""
        if model in grouped.get(dataset, {}) and model in {"tabm", "mlp"}:
            grouped[dataset][model].append((tag, params, minutes, seeds))

    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.95), sharey=True)
    x_specs = {
        "california": (
            (3.2e4, 6.2e5),
            [5e4, 1e5, 2e5, 3e5, 5e5],
            ["50k", "100k", "200k", "300k", "500k"],
        ),
        "churn": (
            (9e4, 4.2e6),
            [1e5, 2e5, 5e5, 1e6, 2e6, 3e6],
            ["100k", "200k", "500k", "1M", "2M", "3M"],
        ),
    }

    for idx, (ax, dataset) in enumerate(zip(axes, DATASETS, strict=True)):
        ax.set_xscale("log")
        ax.set_yscale("log")

        # TabM：蓝色圆点；正式批次空心，受控计时子批实心。
        for tag, params, minutes, _seeds in sorted(
            grouped[dataset]["tabm"], key=lambda item: item[1]
        ):
            is_timing = tag in {"timing", "k32"}
            ax.plot(
                params,
                minutes,
                marker=MARKERS["tabm"],
                markersize=6.8,
                markerfacecolor=COLORS["tabm"] if is_timing else "white",
                markeredgecolor=COLORS["tabm"],
                markeredgewidth=1.5,
                linestyle="none",
                zorder=4,
            )
            if tag == "timing":
                k_label = "k=32"
            elif tag.startswith("k"):
                k_label = f"k={tag[1:]}"
            else:
                k_label = "TabM"
            ax.annotate(
                k_label,
                (params, minutes),
                xytext=(7, -1),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.4,
                color=COLORS["tabm"],
                zorder=5,
            )

        # MLP：红色菱形；计时子批实心，正式批次空心。
        mlp_points = sorted(grouped[dataset]["mlp"], key=lambda item: -item[2])
        for tag, params, minutes, _seeds in mlp_points:
            is_timing = tag in {"timing", "k32"}
            # churn 的同一 MLP 配置有两次几乎重合的耗时记录：仅移动显示位置。
            dodge_pt = (
                (4.2 if is_timing else -4.2)
                if dataset == "churn" and len(mlp_points) > 1
                else 0.0
            )
            marker_transform = ax.transData + ScaledTranslation(
                dodge_pt / 72.0, 0.0, fig.dpi_scale_trans
            )
            ax.plot(
                params,
                minutes,
                marker="D",
                markersize=6.6,
                markerfacecolor=COLORS["mlp"] if is_timing else "white",
                markeredgecolor=COLORS["mlp"],
                markeredgewidth=1.45,
                linestyle="none",
                zorder=4,
                transform=marker_transform,
            )
        if grouped[dataset]["mlp"]:
            mlp_x = grouped[dataset]["mlp"][0][1]
            mlp_y = statistics.fmean(p[2] for p in grouped[dataset]["mlp"])
            if dataset == "california":
                ax.annotate(
                    "MLP",
                    (mlp_x, mlp_y),
                    xytext=(8, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8.4,
                    color=COLORS["mlp"],
                    zorder=5,
                )
            else:
                ax.annotate(
                    "MLP",
                    (mlp_x, mlp_y),
                    xytext=(-10, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8.4,
                    color=COLORS["mlp"],
                    zorder=5,
                )

        xlim, xticks, xticklabels = x_specs[dataset]
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks, xticklabels)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("参数量（个，对数刻度）")
        _panel_title(ax, "ab"[idx], dataset)
        _style_axes(ax, grid_axis="both")
        ax.tick_params(which="minor", length=2.0, width=0.6, color=MUTED)
        ax.tick_params(axis="x", pad=3)

    y_ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    axes[0].set_ylim(0.09, 100)
    axes[0].set_yticks(y_ticks)
    axes[0].yaxis.set_major_formatter(FuncFormatter(_plain_log_tick))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("单次训练耗时（分钟／种子，对数刻度）")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.4,
            markerfacecolor=COLORS["tabm"],
            markeredgecolor=COLORS["tabm"],
            markeredgewidth=1.4,
            label="TabM｜计时子批 n=2",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=6.4,
            markerfacecolor="white",
            markeredgecolor=COLORS["tabm"],
            markeredgewidth=1.4,
            label="TabM｜正式批次 n=15",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markersize=6.0,
            markerfacecolor=COLORS["mlp"],
            markeredgecolor=COLORS["mlp"],
            markeredgewidth=1.4,
            label="MLP｜计时子批 n=2",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor=COLORS["mlp"],
            markeredgewidth=1.4,
            label="MLP｜正式批次 n=15",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=4,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.15,
        borderaxespad=0,
        fontsize=8.2,
    )
    fig.tight_layout(pad=0.55, w_pad=1.15, rect=(0, 0.085, 1, 1))
    return _save_figure(fig, FIG / "fig3_cost")


# ---------------------------------------------------------------------------
# 图 4（文件 fig4）：k 消融曲线
# ---------------------------------------------------------------------------
def fig_k_sweep(repro: dict[str, dict[str, Any]]) -> Path | None:
    """k 消融曲线——只改 ``[model].k`` 时指标随子模型数 k 的变化。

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
                    float(summary["std"]),
                    int(summary["n"]),
                )
            )
        if points:
            panels.append((dataset, points))

    if not panels:
        print("[skip] fig4：results/raw 尚无 k 消融汇总")
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(6.15, 2.8))
    axes = list(axes) if len(panels) > 1 else [axes]
    for idx, (ax, (dataset, points)) in enumerate(zip(axes, panels, strict=True)):
        metric, _direction = DATASETS[dataset]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        errs = [p[2] for p in points]
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            fmt="o-",
            markersize=6.4,
            markerfacecolor=COLORS["tabm"],
            markeredgecolor="white",
            markeredgewidth=0.7,
            color=COLORS["tabm"],
            ecolor=COLORS["tabm"],
            elinewidth=1.5,
            capsize=4.0,
            capthick=1.3,
            linewidth=1.8,
            zorder=4,
            label="本复现（n = 15；均值 ± 标准差）",
        )
        for k, mean, err, _n in points:
            ax.annotate(
                f"{mean:.4f}",
                (k, mean + err),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.7,
                color=COLORS["tabm"],
                zorder=5,
            )
        ref = PAPER_REF.get(("tabm", dataset))
        values = [y - e for y, e in zip(ys, errs, strict=True)]
        values += [y + e for y, e in zip(ys, errs, strict=True)]
        if ref is not None:
            ax.axhline(
                ref[0],
                linestyle=REFERENCE_DASH,
                linewidth=1.35,
                color=REFERENCE_COLOR,
                zorder=2,
                label="论文 Table 18 参照（k=32）",
            )
            values.append(ref[0])
        lo, hi = min(values), max(values)
        span = hi - lo or abs(hi) * 0.01 or 1.0
        ax.set_ylim(lo - 0.09 * span, hi + 0.28 * span)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.78, 42)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("子模型数 k（对数刻度）")
        ax.set_ylabel(metric)
        _panel_title(ax, "ab"[idx], f"{dataset} · {metric}")
        _style_axes(ax, grid_axis="y")
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.tick_params(axis="x", pad=3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=2,
        handlelength=2.5,
        handletextpad=0.6,
        columnspacing=1.7,
        borderaxespad=0,
        fontsize=8.8,
    )
    fig.tight_layout(pad=0.55, w_pad=1.6, rect=(0, 0.08, 1, 1))
    return _save_figure(fig, FIG / "fig4_k_sweep")


# ---------------------------------------------------------------------------
# 图 6（文件 fig5）：数据规模扫描
# ---------------------------------------------------------------------------
def fig_data_scale(_repro: dict[str, dict[str, Any]] | None = None) -> Path | None:
    """图 6：数据规模扫描——固定超参、改变 churn train 子集规模时，
    TabM(k=32) 与 MLP 的准确率及二者之差 Δ(f) 的变化。

    数据直接读 ``results/raw/data_scale__churn.json``（嵌套结构，不经 load_repro）。
    左图：两条模型曲线（带 5 种子标准差误差棒）；右图：Δ(f)=TabM−MLP 曲线，
    虚线为全量基线 Δ(1.00)，用于对照「优势是否随样本减少而减弱」。
    """
    path = RAW / "data_scale__churn.json"
    if not path.is_file():
        print("[skip] fig5：尚无 data_scale__churn.json")
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    fracs = sorted({v["frac"] for v in data.values() if isinstance(v, dict)})
    models = ["mlp", "tabm"]
    pct_ticks = [f"{f:.0%}" for f in fracs]

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(6.25, 2.8),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )

    # 左图：两模型准确率随规模变化。先画 MLP，再画 TabM，让主方法位于上层。
    acc_lows, acc_highs = [], []
    for model in models:
        xs, ys, errs = [], [], []
        for f in fracs:
            key = f"{model}__f{f:.2f}"
            if key not in data:
                continue
            score_values = list(data[key]["scores"].values())
            xs.append(f)
            ys.append(data[key]["mean"])
            err = statistics.stdev(score_values) if len(score_values) >= 2 else 0.0
            errs.append(err)
            acc_lows.append(data[key]["mean"] - err)
            acc_highs.append(data[key]["mean"] + err)
        ax_l.errorbar(
            xs,
            ys,
            yerr=errs,
            fmt="s-" if model == "mlp" else "o-",
            markersize=6.2,
            markerfacecolor=COLORS[model],
            markeredgecolor="white",
            markeredgewidth=0.7,
            color=COLORS[model],
            ecolor=COLORS[model],
            elinewidth=1.5,
            capsize=3.8,
            capthick=1.25,
            linewidth=1.8,
            label="TabM (k=32)" if model == "tabm" else "MLP",
            zorder=4 if model == "tabm" else 3,
        )
    if acc_lows:
        lo, hi = min(acc_lows), max(acc_highs)
        span = hi - lo or abs(hi) * 0.01 or 1.0
        ax_l.set_ylim(lo - 0.08 * span, hi + 0.12 * span)
    ax_l.set_xlim(0.21, 1.04)
    ax_l.set_xticks(fracs, pct_ticks)
    ax_l.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_l.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax_l.set_xlabel("训练集规模（占全量比例）")
    ax_l.set_ylabel("Accuracy")
    _panel_title(ax_l, "a", "churn · Accuracy")
    _style_axes(ax_l, grid_axis="y")
    ax_l.legend(
        loc="lower right",
        handlelength=1.9,
        handletextpad=0.55,
        labelspacing=0.35,
        borderaxespad=0.35,
    )

    # 右图：Δ(f) = TabM − MLP，同种子配对差。
    xs, dys, derrs = [], [], []
    for f in fracs:
        tm = data.get(f"tabm__f{f:.2f}")
        mp = data.get(f"mlp__f{f:.2f}")
        if tm is None or mp is None:
            continue
        common = sorted(set(tm["scores"]) & set(mp["scores"]), key=int)
        if not common:
            continue
        d_scores = [tm["scores"][s] - mp["scores"][s] for s in common]
        xs.append(f)
        dys.append(statistics.fmean(d_scores))
        derrs.append(statistics.stdev(d_scores) if len(d_scores) >= 2 else 0.0)

    gain = PALETTE["teal"]
    ax_r.axhline(
        0,
        color=PALETTE["neutral"],
        linewidth=0.9,
        zorder=1,
    )
    ax_r.errorbar(
        xs,
        dys,
        yerr=derrs,
        fmt="s-",
        markersize=6.2,
        markerfacecolor=gain,
        markeredgecolor="white",
        markeredgewidth=0.7,
        color=gain,
        ecolor=gain,
        elinewidth=1.6,
        capsize=4.0,
        capthick=1.3,
        linewidth=1.8,
        zorder=4,
        label="TabM − MLP（同种子配对）",
    )
    if dys:
        baseline = dys[-1]
        ax_r.axhline(
            baseline,
            linestyle=REFERENCE_DASH,
            linewidth=1.35,
            color=REFERENCE_COLOR,
            label=f"全量基线 Δ(1.00) = {baseline:+.4f}",
            zorder=2,
        )
        peak = max(range(len(dys)), key=dys.__getitem__)
        ax_r.annotate(
            f"{dys[peak]:+.4f}",
            (xs[peak], dys[peak]),
            xytext=(9, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.7,
            color=gain,
            zorder=5,
        )
        top = max(y + e for y, e in zip(dys, derrs, strict=True))
        ax_r.set_ylim(0, max(top * 1.17, 0.01))
    ax_r.set_xlim(0.21, 1.04)
    ax_r.set_xticks(xs, [f"{f:.0%}" for f in xs])
    ax_r.set_yticks([0, 0.005, 0.010, 0.015, 0.020])
    ax_r.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax_r.set_xlabel("训练集规模（占全量比例）")
    ax_r.set_ylabel("Δ Accuracy（TabM − MLP）")
    _panel_title(ax_r, "b", "相对优势 Δ(f)")
    _style_axes(ax_r, grid_axis="y")
    ax_r.legend(
        loc="upper right",
        handlelength=2.1,
        handletextpad=0.55,
        labelspacing=0.35,
        borderaxespad=0.35,
    )

    fig.tight_layout(pad=0.55, w_pad=1.6)
    return _save_figure(fig, FIG / "fig5_data_scale")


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
