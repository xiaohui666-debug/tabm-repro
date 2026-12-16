#!/usr/bin/env python
"""在绑定性能核后调用上游 ``bin/tune.py``，用于 churn 20 trials 调参验证。

本机 i7-13700H 是 6P+8E 混合架构，Windows 在用户活跃时会把后台训练线程迁到能效核，
实测同配置可慢约 4 倍（差异表 D18）。绑核只影响墙钟时间，不改变任何数值；用法：

    TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_tuning.py runs/churn_tuning20.toml

其余参数原样透传给上游 ``paper/bin/tune.py``。
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "third_party" / "tabm" / "paper"


def main() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_eval import apply_cpu_affinity

    mask = apply_cpu_affinity()
    if mask is not None:
        print(f"[INFO] CPU 亲和性掩码 0x{mask:X}", flush=True)

    os.chdir(PAPER)
    sys.argv = ["bin/tune.py", *sys.argv[1:]]
    runpy.run_path(str(PAPER / "bin" / "tune.py"), run_name="__main__")


if __name__ == "__main__":
    main()
