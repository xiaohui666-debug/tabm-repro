"""按固定提交拉取上游 TabM 代码。

上游代码不纳入本仓库版本控制（避免"整体复制他人代码"与仓库体积膨胀），
改为用本脚本按 commit 精确还原。CI 与单元测试不依赖本脚本。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

UPSTREAM_URL = "https://github.com/yandex-research/tabm.git"
PINNED_COMMIT = "b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c"
DEFAULT_DEST = "third_party/tabm"


def _git(*args: str, cwd: Path | None = None) -> str:
    """执行 git 命令并返回标准输出。"""
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _head_commit(repo: Path) -> str:
    try:
        return _git("rev-parse", "HEAD", cwd=repo)
    except subprocess.CalledProcessError:
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="按固定提交拉取上游 TabM 仓库（默认克隆到 third_party/tabm）"
    )
    parser.add_argument("--dest", default=DEFAULT_DEST, help="目标目录")
    parser.add_argument("--commit", default=PINNED_COMMIT, help="固定提交 SHA")
    parser.add_argument(
        "--force",
        action="store_true",
        help="目标目录已存在且提交不符时，强制切换到指定提交",
    )
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    if dest.exists():
        current = _head_commit(dest)
        if current == args.commit:
            print(f"已就绪：{dest} 位于 {args.commit[:12]}")
            return 0
        if not args.force:
            print(
                f"目标目录已存在但提交不符（当前 {current[:12] or '未知'}，"
                f"期望 {args.commit[:12]}）。如确认可覆盖，请加 --force。",
                file=sys.stderr,
            )
            return 1
        print(f"切换到 {args.commit[:12]} ...")
        _git("fetch", "--depth", "1", "origin", args.commit, cwd=dest)
        _git("checkout", "--detach", args.commit, cwd=dest)
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"克隆 {UPSTREAM_URL} 到 {dest} ...")
    _git("clone", UPSTREAM_URL, str(dest))
    _git("checkout", "--detach", args.commit, cwd=dest)
    print(f"完成：{dest} 位于 {_head_commit(dest)[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
