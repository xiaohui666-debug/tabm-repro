"""E5 分层抽样的单元测试：类别比例、可复现性与边界。"""

from __future__ import annotations

import numpy as np
import pytest

from tabm_repro.data_scale import sha256_array, stratified_indices


def test_stratified_indices_preserves_class_counts() -> None:
    y = np.array([0] * 80 + [1] * 20)
    idx = stratified_indices(y, 25, np.random.default_rng(0))

    assert len(idx) == 25
    assert len(np.unique(idx)) == 25
    counts = np.bincount(y[idx], minlength=2)
    assert counts.tolist() == [20, 5]


def test_stratified_indices_is_deterministic() -> None:
    y = np.array([0] * 80 + [1] * 20)
    first = stratified_indices(y, 30, np.random.default_rng(7))
    second = stratified_indices(y, 30, np.random.default_rng(7))

    assert np.array_equal(first, second)


def test_stratified_indices_returns_sorted_unique_indices() -> None:
    y = np.array([0] * 60 + [1] * 40)
    idx = stratified_indices(y, 50, np.random.default_rng(3))

    assert np.all(np.diff(idx) > 0)
    assert idx.dtype == np.int64


@pytest.mark.parametrize("n", [0, -1, 101])
def test_stratified_indices_rejects_invalid_n(n: int) -> None:
    y = np.array([0] * 60 + [1] * 40)
    with pytest.raises(ValueError, match="n 必须在"):
        stratified_indices(y, n, np.random.default_rng(0))


def test_stratified_indices_rejects_non_1d_input() -> None:
    y = np.zeros((2, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="一维"):
        stratified_indices(y, 2, np.random.default_rng(0))


def test_sha256_array_is_stable_and_content_sensitive() -> None:
    first = np.array([1, 2, 3], dtype=np.int64)
    second = np.array([1, 2, 4], dtype=np.int64)

    assert sha256_array(first) == sha256_array(first.copy())
    assert sha256_array(first) != sha256_array(second)
