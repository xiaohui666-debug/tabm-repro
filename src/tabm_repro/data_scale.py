"""E5 数据规模扫描的纯函数：分层抽样与完整性摘要。

这里只放可测试的纯逻辑，文件读写与训练编排留在 ``scripts/`` 中。
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray


def stratified_indices(
    y: NDArray[np.generic], n: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """按标签分层抽取 ``n`` 个互不重复的索引。

    使用最大余数法分配各类别配额，保证总数严格等于 ``n``，且各类别
    抽样数与其在全体中的比例尽量接近（差异不超过 1 个样本）。

    Args:
        y: 一维标签数组，长度等于训练集样本数。
        n: 目标子集大小，必须满足 ``0 < n <= len(y)``。
        rng: 由调用方固定种子的随机数生成器，保证可复现。

    Returns:
        升序排列的 ``int64`` 索引数组，长度为 ``n``。

    Raises:
        ValueError: ``y`` 不是一维数组，或 ``n`` 超出合法范围。
    """
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError(f"y 必须是一维数组，实际形状为 {labels.shape}")
    if not 0 < n <= len(labels):
        raise ValueError(f"n 必须在 (0, {len(labels)}] 内，实际为 {n}")

    classes, counts = np.unique(labels, return_counts=True)
    quotas = counts * n / len(labels)
    base = np.floor(quotas).astype(np.int64)

    # 最大余数法：把 floor 之后的剩余名额分给小数部分最大的类别。
    remainder = n - int(base.sum())
    if remainder:
        order = np.argsort(-(quotas - base), kind="stable")
        base[order[:remainder]] += 1

    indices: list[int] = []
    for cls, k in zip(classes, base, strict=True):
        cls_idx = np.where(labels == cls)[0]
        chosen = rng.choice(cls_idx, size=int(k), replace=False)
        indices.extend(chosen.tolist())

    return np.sort(np.asarray(indices, dtype=np.int64))


def sha256_array(array: NDArray[np.generic]) -> str:
    """返回数组内容的 SHA-256，用于记录子集与标签的完整性。"""
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()
