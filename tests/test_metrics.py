"""``tabm_repro.metrics`` 的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from tabm_repro.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    macro_f1,
    mae,
    probs_to_labels,
    r2,
    regression_score,
    rmse,
    roc_auc,
)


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


def test_mae_known_value() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 2.0, 2.0])
    assert mae(y_true, y_pred) == pytest.approx(0.5)


def test_r2_known_value() -> None:
    """y=[1,2,3], pred=[1,2,4]：SS_res=1, SS_tot=2 → R^2=0.5。"""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    assert r2(y_true, y_pred) == pytest.approx(0.5)


def test_r2_perfect_is_one() -> None:
    y = np.array([0.5, -1.5, 2.0])
    assert r2(y, y) == pytest.approx(1.0)


def test_r2_rejects_constant_target() -> None:
    with pytest.raises(ValueError, match="R\\^2 无定义"):
        r2(np.ones(4), np.array([1.0, 0.9, 1.1, 1.0]))


def test_roc_auc_perfect_and_reversed() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_roc_auc_known_without_ties() -> None:
    """3 对 (pos, neg) 中正类胜出 2 对 → AUC = 2/3。"""
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    assert roc_auc(y, scores) == pytest.approx(0.75)


def test_roc_auc_ties_take_average_rank() -> None:
    assert roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_roc_auc_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="同时包含 0 和 1"):
        roc_auc(np.array([0, 0]), np.array([0.1, 0.2]))


def test_f1_known_value() -> None:
    """tp=1, fp=1, fn=1 → F1 = 0.5。"""
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    assert f1_score(y_true, y_pred) == pytest.approx(0.5)


def test_f1_zero_division_returns_zero() -> None:
    assert f1_score(np.array([0, 0]), np.array([0, 0])) == 0.0


def test_macro_f1_known_value() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    assert macro_f1(y_true, y_pred) == pytest.approx(0.5)


def test_confusion_matrix_layout() -> None:
    """行=真实、列=预测：[[TN, FP], [FN, TP]]。"""
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 0])
    cm = confusion_matrix(y_true, y_pred)
    assert cm.tolist() == [[2, 1], [1, 1]]
