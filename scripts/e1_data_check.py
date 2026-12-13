"""E1 数据与指标核验的命令行入口。

业务逻辑位于 ``tabm_repro.e1``，本文件只负责参数解析、结果打印与落盘。

用法::

    python scripts/e1_data_check.py \
        --data-dir third_party/tabm/paper/data/california \
        --run-dir third_party/tabm/paper/exp/debug/0 \
        --out results/raw/e1_data_check.json

全项通过时退出码为 0，任一检查失败为 1。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tabm_repro.e1 import run_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1 数据与指标核验")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("third_party/tabm/paper/data/california"),
        help="california 数据目录",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("third_party/tabm/paper/exp/debug/0"),
        help="一次完成的运行输出目录（需含 report.json 与 predictions.npz）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/raw/e1_data_check.json"),
        help="核验报告输出路径",
    )
    args = parser.parse_args(argv)

    payload = run_all(args.data_dir, args.run_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for check in payload["checks"]:
        print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['name']}")
        if check["name"] == "划分与样本完整性":
            print(f"       样本数 {check['sizes']}（期望 {check['expected_sizes']}）")
            print(f"       跨划分重复行 {check['duplicate_rows_across_parts']}")
        elif check["name"] == "指标口径一致（RMSE 复算）":
            for part, row in check["parts"].items():
                print(
                    f"       {part:5s} 复算 {row['recomputed_rmse']:.6f} "
                    f"vs 官方 {row['official_rmse']:.6f} 差 {row['abs_diff']:.2e}"
                )

    print(f"\n结果已写入 {args.out.as_posix()}")
    print("全部通过" if payload["all_passed"] else "存在未通过项，见上方 FAIL")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
