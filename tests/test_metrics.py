"""``tabm_repro.metrics`` 的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from tabm_repro.metrics import regression_score, rmse


def test_rmse_known_value() -> None:
    """误差平方均值 1/3 时，RMSE 应为 sqrt(1/3)。"""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    assert rmse(y_true, y_pred) == pytest.approx(0.5773502691896258)


def test_rmse_zero_for_perfect_prediction() -> None:
    y = np.array([0.5, -1.5, 2.0])
    assert rmse(y, y) == pytest.approx(0.0)


def test_regression_score_is_negative_rmse() -> None:
    """论文口径：score = -RMSE。"""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    assert regression_score(y_true, y_pred) == pytest.approx(-rmse(y_true, y_pred))


def test_rmse_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="形状不一致"):
        rmse(np.zeros(3), np.zeros(4))


def test_rmse_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="NaN 或 Inf"):
        rmse(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
