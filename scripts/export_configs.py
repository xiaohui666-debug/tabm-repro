"""把"官方配置 + 只改 seed/k"的正式实验配置导出到 configs/，便于审计。

为什么不直接把 runs/ 里的配置复制过来：``runs/`` 位于 ``third_party/`` 下，
已被 ``.gitignore`` 排除，无法作为提交物；而指导书 9.1 要求提交包内**包含每个
正式实验的完整参数**。本脚本复用与真正跑实验完全相同的
:func:`tabm_repro.experiments.rewrite_config`，因此 ``configs/`` 里的文件与
训练时实际使用的配置逐字节一致，构成单一事实来源。

用法（在仓库根执行）::

    python scripts/export_configs.py --dataset california --model tabm \\
        --seeds 0-14 --out configs/e3_tabm_california
    python scripts/export_configs.py --dataset churn --model mlp \\
        --seeds 0-14 --out configs/e2_mlp_churn

不训练、不写 ``runs/``、不改官方 ``exp/``，只读官方 ``0-evaluation/0.toml``。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tabm_repro.experiments import rewrite_config

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"


def parse_seeds(text: str) -> list[int]:
    """支持 ``0-14``、``0,3,7`` 与两段混合写法。"""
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
    if not seeds:
        raise ValueError("seed 列表为空")
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="数据集名，如 california")
    parser.add_argument(
        "--model", required=True, help="exp/ 下的模型目录，如 tabm / mlp"
    )
    parser.add_argument("--seeds", default="0-14")
    parser.add_argument("--k", type=int, default=None, help="覆盖 [model] 段的 k")
    parser.add_argument("--out", required=True, help="输出目录（相对仓库根）")
    args = parser.parse_args()

    source = PAPER / "exp" / args.model / args.dataset / "0-evaluation" / "0.toml"
    if not source.exists():
        print(f"FAIL 找不到官方配置: {source}", flush=True)
        return 1
    text = source.read_text(encoding="utf-8")

    out_dir = (REPO / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in parse_seeds(args.seeds):
        rewritten = rewrite_config(text, seed=seed, k=args.k)
        target = out_dir / f"seed{seed}.toml"
        target.write_text(rewritten, encoding="utf-8", newline="\n")
        print(f"[OK  ] {target.relative_to(REPO).as_posix()}", flush=True)

    print(
        f"[DONE] 共 {len(parse_seeds(args.seeds))} 份，源: {source.relative_to(REPO)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
