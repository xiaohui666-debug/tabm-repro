"""实验编排的纯函数部分：改写官方配置、汇总 report.json。

放在 src/ 而不是 scripts/，是为了让"配置改写"与"结果汇总"这两段逻辑
能被单元测试覆盖（scripts/ 只做命令行入口）。
"""

from __future__ import annotations

import statistics
from typing import Any

# 论文报告 mean ± std 时使用的口径：样本标准差（ddof=1）
# 依据：论文附录 D.2 "the mean test metric and its standard deviation"
# 未指明总体/样本口径，这里取保守的样本标准差并显式记录。


def rewrite_config(text: str, *, seed: int | None = None, k: int | None = None) -> str:
    """改写官方配置文本中的顶格 ``seed`` 与 ``[model]`` 段的 ``k``。

    其余键保持逐字节不变，以保证"除种子外与官方完全一致"这一点可被审计。

    Raises:
        ValueError: 指定的键在原文中不存在（避免静默失效）。
    """
    section = ""
    out: list[str] = []
    seed_done = False
    k_done = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped.strip("[]")
        elif "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key == "seed" and not section and seed is not None and not seed_done:
                line = f"seed = {seed}"
                seed_done = True
            elif key == "k" and section == "model" and k is not None and not k_done:
                line = f"k = {k}"
                k_done = True
        out.append(line)

    if seed is not None and not seed_done:
        raise ValueError("没有找到顶格 seed 键")
    if k is not None and not k_done:
        raise ValueError("[model] 段没有 k 键")
    return "\n".join(out) + "\n"


def summarize_reports(reports: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """把多次运行的 report.json 汇总成 mean ± std 结构。

    Args:
        reports: {seed: report.json 内容}
    """
    if not reports:
        raise ValueError("没有任何 report 可以汇总")

    scores: dict[int, float] = {}
    params: dict[int, int] = {}
    steps: dict[int, int] = {}
    for seed, report in sorted(reports.items()):
        metrics = report.get("metrics", {}).get("test", {})
        if "score" not in metrics:
            raise ValueError(f"seed {seed} 的 report 缺少 metrics.test.score")
        scores[seed] = float(metrics["score"])
        params[seed] = int(report.get("n_parameters", 0))
        steps[seed] = int(report.get("best_step", 0))

    values = list(scores.values())
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": std,
        "min": min(values),
        "max": max(values),
        "scores": scores,
        "n_parameters": max(params.values()),
        "best_step_median": statistics.median(steps.values()),
    }
