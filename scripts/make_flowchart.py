"""生成方法流程图（自绘，不截取原论文图片）。

对应指导书 8.3 要求：用一幅自绘流程图说明数据如何经过各模块得到输出。
输出 ``results/figures/fig0_pipeline.png``。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

BLUE = "#E8F0FA"
ORANGE = "#FBEDE4"
GREEN = "#E9F1E9"
GREY = "#F2F2F2"


def box(ax, x, y, w, h, text, fc, fs=10.5, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor="#4A4A4A",
            linewidth=1.1,
        )
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        linespacing=1.6,
        fontweight="bold" if bold else "normal",
        color="#1A1A1A",
    )


def arrow(ax, p1, p2, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.3,
            linestyle=ls,
            color="#333333",
            shrinkA=3,
            shrinkB=3,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 8.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.2)
    ax.axis("off")

    box(
        ax,
        5,
        13.2,
        8.0,
        1.2,
        "输入：表格数据\n数值特征 X_num · 类别特征 X_cat · 二值特征 X_bin",
        GREY,
    )
    box(
        ax,
        5,
        11.3,
        8.0,
        1.5,
        "预处理（.fit() 只喂训练集，避免泄漏）\n"
        "数值 → noised QuantileTransformer ／ 类别 → ordinal 编码",
        GREY,
    )
    box(
        ax,
        5,
        9.4,
        8.0,
        1.2,
        "训练阶段：一个 batch 沿样本维切成 k 份（默认 k = 32）",
        ORANGE,
    )

    box(
        ax,
        5,
        7.2,
        9.2,
        1.9,
        "核心：k 路并行前向\n"
        "共享 MLP backbone：Linear → N ×（Linear-ReLU-Dropout）→ Linear\n"
        "＋ 每个子模型一套轻量 adapter（backbone 权重共享，参数只涨 34%）",
        BLUE,
        bold=False,
    )
    box(
        ax,
        5,
        5.0,
        9.2,
        0.95,
        "k 个并行预测  ŷ(1) , ŷ(2) , … , ŷ(k)（同一次前向得到）",
        BLUE,
    )

    box(
        ax,
        2.6,
        2.9,
        4.2,
        1.9,
        "训练目标（每个 step 重复）\n"
        "子模型 i 只在自己那份 batch 上求梯度\n"
        "→ 成员之间天然产生差异",
        GREEN,
        fs=9.8,
    )
    box(
        ax,
        7.4,
        2.9,
        4.2,
        1.9,
        "推理\nŷ = (1/k) · Σ ŷ(i)\n不切分，只做一次前向",
        GREEN,
        fs=9.8,
    )
    box(ax, 5, 0.9, 8.0, 0.95, "评价：回归 RMSE ↓ ／ 分类 Accuracy ↑", GREY)

    arrow(ax, (5, 12.6), (5, 12.05))
    arrow(ax, (5, 10.55), (5, 10.0))
    arrow(ax, (5, 8.8), (5, 8.15))
    arrow(ax, (5, 6.25), (5, 5.5))
    arrow(ax, (4.2, 4.52), (2.8, 3.85))
    arrow(ax, (5.8, 4.52), (7.2, 3.85))
    arrow(ax, (2.6, 1.95), (4.2, 1.38))
    arrow(ax, (7.4, 1.95), (5.8, 1.38))

    ax.set_title(
        "图 1  TabM 的数据流：共享 backbone ＋ 每子模型轻量 adapter",
        fontsize=12,
        pad=10,
    )
    fig.tight_layout()
    out = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "figures"
        / "fig0_pipeline.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[ok  ] {out}")


if __name__ == "__main__":
    main()
