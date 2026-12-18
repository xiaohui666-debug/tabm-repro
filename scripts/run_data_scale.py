"""E5 数据规模扫描：批量训练各规模点 × 种子 × 模型的 churn 实验。

复用 ``sample_subsets.py`` 生成的子集数据目录与配置
（``runs/<model>__churn_scale/configs/seed<seed>.toml``，其 ``[data] path``
已指向 ``data/churn_scale_f{frac}_s{seed}``），逐个调用上游 ``bin/model.py``
训练，并汇总成 ``results/raw/data_scale__<model>__churn.json``。

与 ``run_eval.py`` 的区别：本脚本按「规模 × 种子 × 模型」三维遍历，
且每次运行额外记录 ``best_step``（供早停噪声分析）。

用法：
    python scripts/run_data_scale.py --fracs 0.25,0.50,0.75,1.00 --seeds 0-4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from run_eval import apply_cpu_affinity, parse_seeds

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
RAW = REPO / "results" / "raw"

MODELS = ("mlp", "tabm")


def main() -> int:
    parser = argparse.ArgumentParser(description="E5 数据规模扫描训练")
    parser.add_argument("--dataset", default="churn")
    parser.add_argument("--fracs", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--models", default="mlp,tabm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="已完成种子跳过")
    args = parser.parse_args()

    fracs = [float(x) for x in args.fracs.split(",")]
    seeds = parse_seeds(args.seeds)
    models = args.models.split(",")

    affinity_mask = apply_cpu_affinity()
    if affinity_mask is not None:
        print(f"[INFO] CPU 亲和性掩码 0x{affinity_mask:X}（子进程继承）", flush=True)

    all_results: dict[str, dict] = {}

    for model in models:
        for frac in fracs:
            key = f"{model}__f{frac:.2f}"
            reports: dict[int, dict] = {}
            for seed in seeds:
                cfg = (
                    PAPER
                    / "runs"
                    / f"{model}__churn_scale"
                    / "configs"
                    / f"f{frac:.2f}_seed{seed}.toml"
                )
                out_dir = (
                    PAPER
                    / "runs"
                    / f"{model}__churn_scale"
                    / f"f{frac:.2f}"
                    / f"seed{seed}"
                )

                if args.resume and (out_dir / "report.json").is_file():
                    report = json.loads(
                        (out_dir / "report.json").read_text(encoding="utf-8")
                    )
                    report.setdefault("wall_seconds", None)
                    reports[seed] = report
                    print(
                        f"[SKIP] {model} f={frac:.2f} seed={seed} 已有结果 "
                        f"test={report['metrics']['test']['score']:.6f}",
                        flush=True,
                    )
                    continue

                rel_cfg = cfg.relative_to(PAPER).as_posix()
                rel_out = out_dir.relative_to(PAPER).as_posix()
                cmd = [sys.executable, "bin/model.py", rel_cfg, "--output", rel_out]
                print(
                    f"[RUN ] {model} f={frac:.2f} seed={seed} -> {rel_out}", flush=True
                )
                if args.dry_run:
                    continue

                if out_dir.exists():
                    backup = out_dir.with_name(f"seed{seed}.bak{int(time.time())}")
                    out_dir.rename(backup)

                log_path = out_dir.parent / f"seed{seed}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                with log_path.open("w", encoding="utf-8") as log:
                    proc = subprocess.run(
                        cmd, cwd=PAPER, stdout=log, stderr=subprocess.STDOUT
                    )
                elapsed = time.time() - t0
                if proc.returncode != 0:
                    print(
                        f"[FAIL] {model} f={frac:.2f} seed={seed} 退出码 "
                        f"{proc.returncode}，见 {log_path}",
                        file=sys.stderr,
                    )
                    return 1

                report = json.loads(
                    (out_dir / "report.json").read_text(encoding="utf-8")
                )
                report["wall_seconds"] = round(elapsed, 1)
                reports[seed] = report
                score = report["metrics"]["test"]["score"]
                best_step = report.get("best_step", 0)
                print(
                    f"[OK  ] {model} f={frac:.2f} seed={seed} test={score:.6f} "
                    f"best_step={best_step} {elapsed:.0f}s",
                    flush=True,
                )

            # 汇总该模型该规模点（dry-run 无结果，跳过）
            if args.dry_run or not reports:
                continue
            scores = [r["metrics"]["test"]["score"] for r in reports.values()]
            steps = [r.get("best_step", 0) for r in reports.values()]
            walls = [r.get("wall_seconds") for r in reports.values()]
            all_results[key] = {
                "dataset": args.dataset,
                "model": model,
                "frac": frac,
                "n": len(scores),
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
                "scores": {str(s): v for s, v in zip(seeds, scores, strict=False)},
                "best_steps": {
                    str(s): int(v) for s, v in zip(seeds, steps, strict=False)
                },
                "wall_seconds": {str(s): v for s, v in zip(seeds, walls, strict=False)},
            }

    out_path = RAW / f"data_scale__{args.dataset}.json"
    out_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] 结果已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
