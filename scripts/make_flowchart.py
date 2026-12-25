"""生成方法流程图（自绘，不截取原论文图片）。

对应指导书 8.3 要求：用一幅自绘流程图说明数据如何经过各模块得到输出。
配色沿用 scientific-figure-making 的出版色板：数据/评价用中性灰，TabM 的
共享计算用主蓝（深色实底突出核心），训练分支用浅绿，推理分支用浅青；不再
使用高饱和橙色和统一灰边。输出 ``results/figures/fig0_pipeline.png``（300 dpi）
及同名矢量 PDF。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "red_1": "#F6CFCB",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

INK = "#272727"
MUTED = "#4D4D4D"
GREY_EDGE = "#767676"
WHITE = "#FFFFFF"

# 角色 → (填充、边框、文字、线宽)。浅色均由色板原色叠加白底得到，不引入新色相。
ROLE_STYLES = {
    "neutral": (to_rgba(PALETTE["neutral"], 0.24), GREY_EDGE, INK, 1.0),
    "blue_tint": (to_rgba(PALETTE["blue_main"], 0.075), PALETTE["blue_main"], INK, 1.2),
    "core": (PALETTE["blue_main"], PALETTE["blue_main"], WHITE, 1.35),
    "train": (PALETTE["green_1"], PALETTE["teal"], INK, 1.15),
    "infer": (to_rgba(PALETTE["teal"], 0.11), PALETTE["teal"], INK, 1.15),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": [
                "Arial",
                "Noto Sans SC",
                "Microsoft YaHei",
                "DejaVu Sans",
            ],
            "font.size": 9.2,
            "axes.unicode_minus": False,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    role: str,
    *,
    fs: float = 9.2,
    linespacing: float = 1.52,
) -> tuple[FancyBboxPatch, plt.Text]:
    """圆角模块框：统一圆角、细边框、居中文字，返回图形对象供版式自检。"""
    face, edge, color, linewidth = ROLE_STYLES[role]
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(patch)
    label = ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        linespacing=linespacing,
        color=color,
        zorder=3,
    )
    return patch, label


def arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float]) -> None:
    """统一方向、线宽、箭头尺度的连接线。"""
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=11.5,
            linewidth=1.25,
            color=MUTED,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=1,
        )
    )


def _check_text_inside(
    fig: plt.Figure,
    boxes: dict[str, tuple[FancyBboxPatch, plt.Text]],
) -> None:
    """防止字体回退导致文字溢出模块；CI/本机出图时立即报错而非静默裁切。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for name, (patch, label) in boxes.items():
        pb = patch.get_window_extent(renderer)
        tb = label.get_window_extent(renderer)
        tolerance = 0.75  # 像素，仅容忍抗锯齿/字形外伸
        if (
            tb.x0 < pb.x0 - tolerance
            or tb.x1 > pb.x1 + tolerance
            or tb.y0 < pb.y0 - tolerance
            or tb.y1 > pb.y1 + tolerance
        ):
            raise RuntimeError(
                f"流程图模块 {name!r} 的文字超出边框："
                f"text=({tb.x0:.1f},{tb.y0:.1f},{tb.x1:.1f},{tb.y1:.1f}) "
                f"box=({pb.x0:.1f},{pb.y0:.1f},{pb.x1:.1f},{pb.y1:.1f})"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "生成方法流程图 fig0_pipeline.png / .pdf（数据流为示意，不含实验数值）"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="输出目录（默认仓库 results/figures；相对路径按当前目录解析）",
    )
    args = parser.parse_args(argv)
    _apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 6.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.2)
    ax.axis("off")

    boxes: dict[str, tuple[FancyBboxPatch, plt.Text]] = {}
    boxes["input"] = box(
        ax,
        5,
        13.02,
        8.5,
        1.08,
        "输入：表格数据\n数值特征 X_num  ·  类别特征 X_cat  ·  二值特征 X_bin",
        "neutral",
        fs=9.05,
        linespacing=1.55,
    )
    boxes["preprocess"] = box(
        ax,
        5,
        11.42,
        8.9,
        1.24,
        "预处理（.fit() 只喂训练集，避免泄漏）\n"
        "数值 → noised QuantileTransformer ／ 类别 → ordinal 编码",
        "neutral",
        fs=9.0,
        linespacing=1.55,
    )
    boxes["batch_split"] = box(
        ax,
        5,
        9.72,
        8.9,
        1.05,
        "训练阶段：一个 batch 沿样本维切成 k 份（默认 k = 32）",
        "blue_tint",
        fs=9.25,
    )
    boxes["shared_core"] = box(
        ax,
        5,
        7.66,
        9.55,
        2.02,
        "核心：k 路并行前向\n"
        "共享 MLP backbone\n"
        "Linear → N ×（Linear–ReLU–Dropout）→ Linear\n"
        "＋ 每个子模型一套轻量 adapter\n"
        "backbone 权重共享 · california：k=1→32 参数 +34.2%",
        "core",
        fs=8.9,
        linespacing=1.58,
    )
    boxes["predictions"] = box(
        ax,
        5,
        5.60,
        9.45,
        1.05,
        "k 个并行预测   ŷ(1), ŷ(2), … , ŷ(k)（同一次批量调用，k 路前向）",
        "blue_tint",
        fs=9.0,
    )
    boxes["train"] = box(
        ax,
        2.55,
        3.45,
        4.38,
        1.82,
        "训练目标（每个 step 重复）\n"
        "子模型 i 仅在自己那份 batch 上\n"
        "求梯度 → 成员间天然产生差异",
        "train",
        fs=8.25,
        linespacing=1.58,
    )
    boxes["infer"] = box(
        ax,
        7.45,
        3.45,
        4.38,
        1.82,
        "推理（不切分样本）\nŷ = (1/k) · Σ ŷ(i)\n一次批量调用，k 路前向再取平均",
        "infer",
        fs=8.0,
        linespacing=1.58,
    )
    boxes["evaluate"] = box(
        ax,
        5,
        1.27,
        8.6,
        0.9,
        "评价：回归 RMSE ↓ ／ 分类 Accuracy ↑",
        "neutral",
        fs=9.1,
    )

    # 主干数据流（自上而下）
    arrow(ax, (5, 12.43), (5, 12.09))
    arrow(ax, (5, 10.75), (5, 10.30))
    arrow(ax, (5, 9.14), (5, 8.74))
    arrow(ax, (5, 6.59), (5, 6.18))
    # k 路预测 → 训练目标 / 推理
    arrow(ax, (4.32, 5.00), (2.72, 4.42))
    arrow(ax, (5.68, 5.00), (7.28, 4.42))
    # 两条分支 → 统一评价
    arrow(ax, (2.82, 2.48), (4.12, 1.79))
    arrow(ax, (7.18, 2.48), (5.88, 1.79))

    ax.set_title(
        "TabM 数据流：共享 backbone ＋ 每子模型轻量 adapter",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    fig.tight_layout(pad=0.3)
    _check_text_inside(fig, boxes)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(__file__).resolve().parents[1] / "results" / "figures"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "fig0_pipeline.png"
    pdf = out_dir / "fig0_pipeline.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf, metadata={"Title": "TabM data flow"})
    plt.close(fig)
    print(f"[ok  ] {png}  (+ {pdf.name})")


if __name__ == "__main__":
    main()
