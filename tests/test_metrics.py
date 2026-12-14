"""``tabm_repro.metrics`` 的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from tabm_repro.metrics import accuracy, probs_to_labels, regression_score, rmse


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


def test_accuracy_known_value() -> None:
    """4 个样本中 3 个判对，accuracy 应为 0.75（论文分类主指标）。"""
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    assert accuracy(y_true, y_pred) == pytest.approx(0.75)


def test_accuracy_rejects_probabilities() -> None:
    """把概率当标签传进来必须报错，否则会静默得到 0 分。"""
    with pytest.raises(ValueError, match="疑似传入概率"):
        accuracy(np.array([0, 1]), np.array([0.3, 0.8]))


def test_accuracy_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="形状不一致"):
        accuracy(np.zeros(3), np.zeros(4))


def test_probs_to_labels_binclass_uses_round() -> None:
    """上游口径：二分类用 np.round 把正类概率切成 0/1。"""
    probs = np.array([0.2, 0.5, 0.49, 0.51])
    assert probs_to_labels(probs, "binclass").tolist() == [0, 0, 0, 1]


def test_probs_to_labels_accepts_single_column() -> None:
    probs = np.array([[0.1], [0.9]])
    assert probs_to_labels(probs, "binclass").tolist() == [0, 1]


def test_probs_to_labels_multiclass_uses_argmax() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    assert probs_to_labels(probs, "multiclass").tolist() == [0, 2]


def test_probs_to_labels_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="不支持的任务类型"):
        probs_to_labels(np.array([0.5]), "regression")
