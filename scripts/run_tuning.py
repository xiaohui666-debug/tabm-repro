#!/usr/bin/env python
"""在绑定性能核后调用上游 ``bin/tune.py``，用于 churn 20 trials 调参验证。

本机 i7-13700H 是 6P+8E 混合架构，Windows 在用户活跃时会把后台训练线程迁到能效核，
实测同配置可慢约 4 倍（差异表 D18）。绑核只影响墙钟时间，不改变任何数值；用法：

    TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_tuning.py runs/churn_tuning20.toml
    python scripts/run_tuning.py --help

命令行参数与上游 ``paper/bin/tune.py`` 保持一一对应，仅额外负责绑核与目录切换。
``config`` 按上游约定相对 ``third_party/tabm/paper/`` 解析，也可给绝对路径。
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "third_party" / "tabm" / "paper"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="绑核后调用上游 bin/tune.py 执行 TabM 调参（参数透传上游）",
        epilog="config 相对 third_party/tabm/paper/ 解析，也可给绝对路径。",
    )
    parser.add_argument("config", help="上游调参配置，如 runs/churn_tuning20.toml")
    parser.add_argument("--output", default=None, help="透传给上游的输出目录")
    parser.add_argument(
        "--force",
        action="store_true",
        help="透传给上游：输出目录已存在时强制覆盖",
    )
    parser.add_argument(
        "--continue",
        action="store_true",
        dest="continue_",
        help="透传给上游：从已有输出目录继续未完成的搜索",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 复用 run_eval 的绑核实现；脚本同目录由 Python 启动时自动加入 sys.path。
    from run_eval import apply_cpu_affinity

    mask = apply_cpu_affinity()
    if mask is not None:
        print(f"[INFO] CPU 亲和性掩码 0x{mask:X}", flush=True)

    tune_py = PAPER / "bin" / "tune.py"
    if not tune_py.is_file():
        print(
            f"[ERROR] 未找到上游调参入口 {tune_py}；"
            "请先运行 python scripts/fetch_upstream.py",
            file=sys.stderr,
        )
        return 2

    upstream_argv = ["bin/tune.py", args.config]
    if args.output is not None:
        upstream_argv += ["--output", args.output]
    if args.force:
        upstream_argv.append("--force")
    if args.continue_:
        upstream_argv.append("--continue")

    os.chdir(PAPER)
    sys.argv = upstream_argv
    runpy.run_path(str(tune_py), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
