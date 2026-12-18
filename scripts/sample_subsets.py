"""E5 数据规模扫描：为 churn 生成分层子集数据目录与对应配置。

对每个种子 seed 与规模 f，从 churn 的 train 集（6,400 行）按标签分层抽样出
``floor(train_size * f)`` 行，生成一个独立的子集数据目录
``data/churn_scale_f{frac}_s{seed}/``：train 的 X/Y 替换为子集，val/test 原样复制。
上游 ``bin/model.py`` 的 ``transform_num`` 只在该子集 train 上 fit 标准化器，
因此防泄漏天然正确（val/test 不参与任何 fit，子集只从 train 抽）。

同时生成对应 toml 配置（复用官方 ``exp/<model>/churn/0-evaluation/<seed>.toml``，
仅把 ``[data] path`` 改为子集目录），供训练直接调用。

用法：
    python scripts/sample_subsets.py --dataset churn \\
        --fracs 0.25,0.50,0.75,1.00 --seeds 0-4
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from tabm_repro.data_scale import sha256_array, stratified_indices

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "third_party" / "tabm" / "paper"
DATA_ROOT = PAPER / "data"
RAW = REPO / "results" / "raw"
EXPORT_CFG = REPO / "configs" / "e5_data_scale_churn"

# 每个数据集的标签文件名与任务类型（仅支持二分类分层）。
PARTS = ("train", "val", "test")


def parse_seeds(raw: str) -> list[int]:
    """解析 ``0-4`` / ``0,2,4`` 形式的种子串。"""
    seeds: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if "-" in tok:
            a, b = tok.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(tok))
    return seeds


def _load(path: Path, name: str) -> np.ndarray:
    return np.load(path / f"{name}.npy", allow_pickle=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="E5 数据规模扫描：生成分层子集目录与配置"
    )
    parser.add_argument("--dataset", default="churn")
    parser.add_argument(
        "--fracs", default="0.25,0.50,0.75,1.00", help="逗号分隔的规模比例"
    )
    parser.add_argument("--seeds", default="0-4", help="种子，如 0-4")
    parser.add_argument(
        "--models", default="mlp,tabm", help="要生成配置的模型，逗号分隔"
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印不写文件")
    args = parser.parse_args()

    src_dir = DATA_ROOT / args.dataset
    info = json.loads((src_dir / "info.json").read_text(encoding="utf-8"))
    if info["task_type"] != "binclass":
        print(
            f"[ERROR] 仅支持二分类分层抽样，{args.dataset} 是 {info['task_type']}",
            file=sys.stderr,
        )
        return 2

    fracs = [float(x) for x in args.fracs.split(",")]
    seeds = parse_seeds(args.seeds)
    models = args.models.split(",")

    y_train = _load(src_dir, "Y_train")
    n_train = len(y_train)

    # 数据文件名前缀（num/cat/bin 特征 + 标签）
    feat_names = ["X_num", "X_cat", "X_bin"]

    for frac in fracs:
        n_sub = int(round(n_train * frac))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx = stratified_indices(y_train, n_sub, rng)

            dst = DATA_ROOT / f"{args.dataset}_scale_f{frac:.2f}_s{seed}"
            if not args.dry_run:
                dst.mkdir(parents=True, exist_ok=True)

            # 写 train 子集 + 复制 val/test + info.json
            for name in feat_names:
                full = _load(src_dir, f"{name}_train")
                _save = dst / f"{name}_train.npy"
                if not args.dry_run:
                    np.save(_save, full[idx])
            for name in ["Y_train"]:
                _save = dst / f"{name}.npy"
                if not args.dry_run:
                    np.save(_save, y_train[idx])
            for part in ("val", "test"):
                for name in feat_names + ["Y"]:
                    src = src_dir / f"{name}_{part}.npy"
                    _save = dst / f"{name}_{part}.npy"
                    if not args.dry_run:
                        shutil.copy2(src, _save)
            if not args.dry_run:
                # info.json 的 train_size 必须与子集数组一致；旧版本直接复制，
                # 会留下 6400 行但只有 1600 行的元数据不一致。
                info = json.loads((src_dir / "info.json").read_text(encoding="utf-8"))
                info["train_size"] = int(len(idx))
                (dst / "info.json").write_text(
                    json.dumps(info, ensure_ascii=False, indent=4) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )

                counts, count_values = np.unique(y_train[idx], return_counts=True)
                manifest = {
                    "dataset": args.dataset,
                    "fraction": frac,
                    "subset_seed": seed,
                    "n_train_source": int(n_train),
                    "n_train_subset": int(len(idx)),
                    "class_counts": {
                        str(int(cls)): int(cnt)
                        for cls, cnt in zip(counts, count_values, strict=True)
                    },
                    "indices_sha256": sha256_array(idx),
                    "train_labels_sha256": sha256_array(y_train[idx]),
                    "source": src_dir.relative_to(PAPER).as_posix(),
                }
                RAW.mkdir(parents=True, exist_ok=True)
                manifest_path = (
                    RAW / f"data_subset__{args.dataset}_f{frac:.2f}_s{seed}.json"
                )
                manifest_path.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                print(f"      manifest -> {manifest_path.relative_to(REPO)}")

            # 生成指向子集目录的 toml（复用官方配置，仅改 data.path）
            rel_data = dst.relative_to(PAPER).as_posix()
            for model in models:
                _gen_configs(model, seed, frac, rel_data, args.dry_run)

            counts = np.unique(y_train[idx], return_counts=True)[1].tolist()
            print(
                f"[OK] {args.dataset} f={frac:.2f} seed={seed} "
                f"n={n_sub} (类别 {counts}) -> {rel_data}"
            )
    return 0


def _gen_configs(
    model: str, seed: int, frac: float, rel_data: str, dry_run: bool
) -> None:
    """复用官方 seed 配置，把 [data] 的 path 改为子集目录，写到 runs 下的配置目录。"""
    src_cfg = PAPER / "exp" / model / "churn" / "0-evaluation" / f"{seed}.toml"
    if not src_cfg.is_file():
        print(f"[WARN] 缺少官方配置 {src_cfg}，跳过 {model}", file=sys.stderr)
        return

    cfg_dir = PAPER / "runs" / f"{model}__churn_scale" / "configs"
    if not dry_run:
        cfg_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    section = ""
    path_done = False
    for line in src_cfg.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped.strip("[]")
        elif "=" in stripped and section == "data":
            key = stripped.split("=", 1)[0].strip()
            if key == "path":
                line = f'path = "{rel_data}"'
                path_done = True
            elif key == "cache":
                # 派生目录不应复用全量数据的预处理缓存；churn 数据小，
                # 关缓存不会显著增加耗时，但能避免“看起来在子集上训练”的隐患。
                line = "cache = false"
        lines.append(line)

    if not path_done:
        print(f"[WARN] {src_cfg} 无 [data] path 键", file=sys.stderr)
        return

    out_cfg = cfg_dir / f"f{frac:.2f}_seed{seed}.toml"
    if not dry_run:
        out_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"      cfg -> {out_cfg.relative_to(PAPER)}")

        # configs/ 是提交物，runs/ 随 third_party 被 ignore；把同一份配置
        # 再落一份到 configs/，满足指导书 §9.1「每个正式实验的完整参数」。
        EXPORT_CFG.mkdir(parents=True, exist_ok=True)
        export_cfg = EXPORT_CFG / f"{model}__f{frac:.2f}_seed{seed}.toml"
        export_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"      cfg -> {export_cfg.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
