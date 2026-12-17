"""E1 数据与指标核验的命令行入口。

业务逻辑位于 ``tabm_repro.e1``，本文件只负责参数解析、结果打印与落盘。

用法::

    # 回归（默认）
    python scripts/e1_data_check.py \
        --data-dir third_party/tabm/paper/data/california \
        --run-dir third_party/tabm/paper/runs/tabm__california/seed0

    # 二分类
    python scripts/e1_data_check.py \
        --data-dir third_party/tabm/paper/data/churn \
        --run-dir third_party/tabm/paper/runs/tabm__churn/seed0

``--out`` 默认按数据集命名（``results/raw/e1_data_check__<dataset>.json``），
两个数据集的结果互不覆盖。全项通过时退出码为 0，任一检查失败为 1。

为什么 ``--run-dir`` 指向 ``runs/`` 而不是上游 ``exp/``：上游 ``.gitignore``
含 ``**/exp/**/*.*``，发布的仓库里没有任何 ``predictions.npz``，
指标复算只能基于本仓库实际产出的运行目录（内含 ``report.json`` 与
``predictions.npz``）。这一差异记在 ``docs/differences.md``。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from tabm_repro.e1 import read_task_type, run_all

# 规范 §3.6：错误与结论走 logging 留档，print 仅用于面向用户的核验明细。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("tabm_repro.e1_data_check")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1 数据与指标核验")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("third_party/tabm/paper/data/california"),
        help="数据集目录（需含 info.json 与 *.npy）",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("third_party/tabm/paper/runs/tabm__california/seed0"),
        help="一次完成的运行输出目录（需含 report.json 与 predictions.npz）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="核验报告输出路径，默认 results/raw/e1_data_check__<dataset>.json",
    )
    args = parser.parse_args(argv)

    dataset = args.data_dir.name
    out_path = args.out or Path("results/raw") / f"e1_data_check__{dataset}.json"

    # 指标复算依赖一次完整运行的产物；缺文件时给出可操作的提示，而不是抛栈。
    missing = [
        name
        for name in ("report.json", "predictions.npz")
        if not (args.run_dir / name).is_file()
    ]
    if missing:
        logger.error(
            "%s 缺少 %s；先跑一次评估：python scripts/run_eval.py "
            "--dataset %s --model tabm --seeds 0 --tag tabm__%s",
            args.run_dir.as_posix(),
            ", ".join(missing),
            dataset,
            dataset,
        )
        return 2

    task_type = read_task_type(args.data_dir)
    payload = run_all(args.data_dir, args.run_dir, dataset=dataset)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"数据集 {dataset}（{task_type}）")
    for check in payload["checks"]:
        print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['name']}")
        if check["name"] == "划分与样本完整性":
            print(f"       样本数 {check['sizes']}（期望 {check['expected_sizes']}）")
            print(f"       跨划分重复行 {check['duplicate_rows_across_parts']}")
        elif check["name"].startswith("指标口径一致"):
            for part, row in check["parts"].items():
                print(
                    f"       {part:5s} 复算 {row['recomputed']:.6f} "
                    f"vs 官方 {row['official']:.6f} 差 {row['abs_diff']:.2e}"
                )
            if "predicted_counts" in check["parts"]["test"]:
                print(
                    f"       test 预测分布 {check['parts']['test']['predicted_counts']}"
                )

    # 结论留档：核验通过/失败作为结构化日志，便于回溯。
    if payload["all_passed"]:
        logger.info(
            "E1 核验通过：dataset=%s task_type=%s -> %s",
            dataset,
            task_type,
            out_path,
        )
    else:
        logger.warning("E1 核验存在未通过项：dataset=%s -> %s", dataset, out_path)
    print(f"\n结果已写入 {out_path.as_posix()}")
    print("全部通过" if payload["all_passed"] else "存在未通过项，见上方 FAIL")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
