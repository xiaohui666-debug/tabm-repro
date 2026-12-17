"""在官方配置上批量跑多种子评估，并把结果汇总到 results/raw/。

用法（在仓库根执行）::

    python scripts/run_eval.py --dataset churn --model tabm --seeds 0-14
    python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --k 8
    python scripts/run_eval.py --dataset churn --model tabm --seeds 0 --dry-run

设计要点：
- 只改写 seed（与可选的 k），其余配置逐字节沿用官方 ``0-evaluation``；
- 输出写到 ``third_party/tabm/paper/runs/<tag>/``，绝不覆盖官方 exp/ 下的参照结果；
- 每个种子的 stdout 落到 ``runs/<tag>/seed<N>.log``，便于提交原始日志；
- 全部成功退出码 0，任一失败退出码 1（CI/人工都能当闸门用）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from tabm_repro.experiments import rewrite_config, summarize_reports

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
RAW = REPO / "results" / "raw"

# 规范 §3.6：正式代码用 logging 记录阶段、参数摘要与指标；print 仅保留
# 面向用户的简短进度提示（[RUN]/[OK]/[FAIL] 等）。这里把两者分开：
# logger 输出结构化留档信息，print 只负责交互式终端反馈。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("tabm_repro.run_eval")


def apply_cpu_affinity() -> int | None:
    """把本进程绑到指定逻辑核集合，子进程会自动继承。

    背景（本机实测，见 docs/environment.md）：i7-13700H 是 6P+8E 混合架构。
    Windows 调度器在用户活跃时会把后台训练线程迁到能效核（E 核），单核性能
    约为 P 核的 1/4，实测同一个种子从 12.4 秒/轮退化到 47 秒/轮。绑核后恢复。

    这只影响墙钟时间，不影响任何数值结果；但会让"TabM 与单模型成本相当"
    这类耗时结论失真，所以三种模型必须以同一掩码测量，掩码会写进汇总 JSON。

    掩码由环境变量 ``TABM_CPU_AFFINITY_MASK`` 给出，支持 ``0xFFF`` / ``4095``；
    未设置或非 Windows 平台时不做任何事，返回 None。
    """
    raw = os.environ.get("TABM_CPU_AFFINITY_MASK")
    if not raw or sys.platform != "win32":
        return None
    try:
        mask = int(raw, 0)
    except ValueError:
        logger.warning("TABM_CPU_AFFINITY_MASK 无法解析为整数：%s", raw)
        return None

    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # 必须显式声明原型：默认 restype 是 32 位 int，会截断 64 位进程句柄，
    # 导致 SetProcessAffinityMask 返回 ERROR_INVALID_HANDLE(6)。
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    handle = kernel32.GetCurrentProcess()
    if not kernel32.SetProcessAffinityMask(handle, mask):
        logger.warning("设置亲和性失败：%s", ctypes.get_last_error())
        return None
    return mask


def parse_seeds(text: str) -> list[int]:
    """支持 ``0-14``、``0,3,7`` 与混合写法。"""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--model", required=True, help="exp/ 下的模型目录，如 tabm / mlp"
    )
    parser.add_argument("--seeds", default="0-14")
    parser.add_argument("--k", type=int, default=None, help="覆盖 [model] 段的 k")
    parser.add_argument("--tag", default=None, help="结果名，默认 <model>__<dataset>")
    parser.add_argument("--dry-run", action="store_true", help="只生成配置，不训练")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="已存在 report.json 的种子直接复用，不重跑（长任务中断后续跑用）",
    )
    args = parser.parse_args()

    # 参数摘要：留档本次运行的完整口径（数据集/模型/k/种子范围/标签）。
    logger.info(
        "启动 %s：dataset=%s model=%s seeds=%s k=%s tag=%s dry_run=%s",
        "run_eval",
        args.dataset,
        args.model,
        args.seeds,
        args.k,
        args.tag or f"{args.model}__{args.dataset}",
        args.dry_run,
    )

    if not PAPER.is_dir():
        logger.error("找不到上游论文目录：%s（先跑 scripts/fetch_upstream.py）", PAPER)
        return 1

    tag = args.tag or f"{args.model}__{args.dataset}"
    src_dir = PAPER / "exp" / args.model / args.dataset / "0-evaluation"
    if not src_dir.is_dir():
        logger.error("找不到官方评估配置目录：%s", src_dir)
        return 1

    seeds = parse_seeds(args.seeds)
    affinity_mask = apply_cpu_affinity()
    if affinity_mask is not None:
        print(f"[INFO] CPU 亲和性掩码 0x{affinity_mask:X}（子进程继承）", flush=True)
    run_root = PAPER / "runs" / tag
    cfg_dir = run_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[int, dict] = {}
    started = time.time()
    for seed in seeds:
        src_cfg = src_dir / f"{seed}.toml"
        if not src_cfg.is_file():
            logger.error("缺少官方配置 %s", src_cfg)
            return 1

        text = rewrite_config(src_cfg.read_text(encoding="utf-8"), seed=seed, k=args.k)
        cfg_path = cfg_dir / f"seed{seed}.toml"
        # 固定 LF：与 configs/ 下入库的配置逐字节一致，也避免 Windows 下
        # CRLF 让"除种子外与官方一致"的审计产生无意义的行尾差异。
        cfg_path.write_text(text, encoding="utf-8", newline="\n")

        out_dir = run_root / f"seed{seed}"
        rel_cfg = cfg_path.relative_to(PAPER).as_posix()
        rel_out = out_dir.relative_to(PAPER).as_posix()

        # 断点续跑：已完成（有 report.json）的种子直接复用，避免长任务中断后
        # 从头再来。仅在显式传 --resume 时生效，默认仍会重跑并留档旧结果。
        if args.resume and (out_dir / "report.json").is_file():
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            report.setdefault("wall_seconds", None)
            reports[seed] = report
            print(
                f"[SKIP] seed={seed} 已有结果，复用 "
                f"test score={report['metrics']['test']['score']:.6f}",
                flush=True,
            )
            continue
        # 注意：不传 --force。官方 start() 在 force 时会调用 shutil.rmtree，
        # 而某些沙箱环境会拦截删除操作导致整次运行失败。这里改为自行把
        # 旧的输出目录改名留档，让 start() 走"创建新目录"的正常分支。
        cmd = [
            sys.executable,
            "bin/model.py",
            rel_cfg,
            "--output",
            rel_out,
        ]
        print(f"[RUN ] {tag} seed={seed} k={args.k} -> {rel_out}", flush=True)
        if args.dry_run:
            continue

        if out_dir.exists():
            backup = out_dir.with_name(f"seed{seed}.bak{int(time.time())}")
            out_dir.rename(backup)
            print(f"[WARN] 旧输出已改名留档：{backup.name}", flush=True)

        log_path = run_root / f"seed{seed}.log"
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=PAPER, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            logger.error("seed=%d 退出码 %d，见 %s", seed, proc.returncode, log_path)
            return 1

        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        report["wall_seconds"] = round(elapsed, 1)
        reports[seed] = report
        score = report["metrics"]["test"]["score"]
        print(
            f"[ OK ] seed={seed} test score={score:.6f} "
            f"best_step={report.get('best_step')} {elapsed:.0f}s",
            flush=True,
        )

    if args.dry_run:
        print(f"dry-run 完成，配置在 {cfg_dir}")
        return 0

    RAW.mkdir(parents=True, exist_ok=True)
    out_json = RAW / f"{tag}.json"

    wall = {s: r.get("wall_seconds") for s, r in sorted(reports.items())}
    total = round(time.time() - started, 1)
    # --resume 复用已完成的结果时，report.json 里没有 wall_seconds 字段。
    # 若直接写盘就会把上一次真实记录的耗时覆盖成 null/0（曾经发生过），
    # 故此处从既有汇总里回填，保证"复用"不会丢失已测数据。
    if out_json.is_file() and any(v is None for v in wall.values()):
        previous = json.loads(out_json.read_text(encoding="utf-8"))
        previous_wall = previous.get("wall_seconds") or {}
        wall = {
            s: (v if v is not None else previous_wall.get(str(s)))
            for s, v in wall.items()
        }
        if all(v is not None for v in wall.values()):
            total = previous.get("wall_seconds_total", total)

    # 追加种子场景：旧汇总的 total 只含旧种子耗时，直接沿用会漏掉本次新跑的
    # 种子；故 --resume 时以"全部种子墙钟之和"作为总耗时（与既有文件口径一致：
    # 原 total 即各 seed 墙钟之和，仅差不到 1 秒的循环间隙）。
    if args.resume and all(v is not None for v in wall.values()):
        total = round(sum(wall.values()), 1)

    summary = summarize_reports(reports)
    summary.update(
        {
            "tag": tag,
            "dataset": args.dataset,
            "model": args.model,
            "k": args.k,
            "seeds": seeds,
            "upstream": {
                "path": "third_party/tabm",
                "source_config": f"exp/{args.model}/{args.dataset}/0-evaluation",
            },
            "wall_seconds_total": total,
            "wall_seconds": wall,
            "cpu_affinity_mask": (
                f"0x{affinity_mask:X}" if affinity_mask is not None else None
            ),
        }
    )
    out_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 指标摘要：以 logging 留档最终统计口径（均值/标准差/极值/种子数）。
    logger.info(
        "完成 %s: n=%d score=%.5f ± %.5f (%.5f ~ %.5f) -> %s",
        tag,
        summary["n"],
        summary["mean"],
        summary["std"],
        summary["min"],
        summary["max"],
        out_json,
    )
    print(
        f"[DONE] {tag}: n={summary['n']} "
        f"score={summary['mean']:.5f} ± {summary['std']:.5f} "
        f"({summary['min']:.5f} ~ {summary['max']:.5f}) -> {out_json}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
