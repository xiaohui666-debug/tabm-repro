"""评价指标的独立实现。

E1（数据与指标核验）要求"用独立脚本复算指标并与原文口径对照"，因此这里
不使用上游 ``lib/metrics.py``，而是按论文定义自行实现，以便交叉验证。

注意口径：

- 回归：TabM 论文表格中的 ``score`` 是 **负 RMSE**（``score = -RMSE``，越大越好），
  而 :func:`rmse` 返回正的 RMSE；
- 分类：``score`` 就是 **accuracy**（默认指标；仅 TabReD 那 8 个数据集用 ROC-AUC），
  概率必须先按上游口径还原成标签再比，见 :func:`probs_to_labels`。
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算均方根误差。

    Args:
        y_true: 真实标签，形状 ``(n,)``。
        y_pred: 预测值，形状必须与 ``y_true`` 相同。

    Returns:
        正的 RMSE 值。

    Raises:
        ValueError: 形状不一致或包含非有限值。
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.shape != yp.shape:
        raise ValueError(f"形状不一致: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size == 0:
        raise ValueError("输入为空数组")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("输入包含 NaN 或 Inf")

    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def regression_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """按论文口径计算回归分数 ``-RMSE``，用于直接与原文表格对照。"""
    return -rmse(y_true, y_pred)


def probs_to_labels(y_pred: np.ndarray, task_type: str) -> np.ndarray:
    """把模型输出的概率还原成类别标签，口径与上游 ``lib/metrics.py`` 一致。

    上游 ``_get_labels_and_probs`` 的约定：

    - ``binclass``：输出是"正类"的单列概率，用 ``np.round`` 取 0/1；
    - ``multiclass``：输出是每类的概率矩阵，用 ``argmax`` 取类别下标。

    Args:
        y_pred: 概率预测。``binclass`` 形状 ``(n,)`` 或 ``(n, 1)``；
            ``multiclass`` 形状 ``(n, n_classes)``。
        task_type: ``"binclass"`` 或 ``"multiclass"``。

    Returns:
        形状 ``(n,)`` 的 int64 标签。

    Raises:
        ValueError: 任务类型不受支持，或概率矩阵形状不合法。
    """
    probs = np.asarray(y_pred, dtype=np.float64)
    if probs.size == 0:
        raise ValueError("输入为空数组")
    if not np.isfinite(probs).all():
        raise ValueError("输入包含 NaN 或 Inf")

    if task_type == "binclass":
        if probs.ndim == 2 and probs.shape[1] == 1:
            probs = probs[:, 0]
        elif probs.ndim != 1:
            raise ValueError(f"binclass 概率形状非法: {probs.shape}")
        return np.round(probs).astype(np.int64)
    if task_type == "multiclass":
        if probs.ndim != 2:
            raise ValueError(f"multiclass 概率形状非法: {probs.shape}")
        return probs.argmax(axis=1).astype(np.int64)
    raise ValueError(f"不支持的任务类型: {task_type}")


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算分类正确率（论文分类任务的主指标，``score = accuracy``）。

    Args:
        y_true: 真实类别标签，形状 ``(n,)``。
        y_pred: 预测类别标签（非概率），形状必须与 ``y_true`` 相同。

    Returns:
        正确率，取值 ``[0, 1]``，越大越好。

    Raises:
        ValueError: 形状不一致、输入为空或包含 NaN。
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if yt.shape != yp.shape:
        raise ValueError(f"形状不一致: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size == 0:
        raise ValueError("输入为空数组")
    # 标签只做等值比较，这里检查的是"没被当成浮点概率传进来"。
    if np.issubdtype(yt.dtype, np.floating) and not np.isfinite(yt).all():
        raise ValueError("输入包含 NaN 或 Inf")
    if np.issubdtype(yp.dtype, np.floating) and not np.isfinite(yp).all():
        raise ValueError("输入包含 NaN 或 Inf")
    if np.issubdtype(yp.dtype, np.floating) and not np.array_equal(yp, np.round(yp)):
        raise ValueError("y_pred 含非整数，疑似传入概率而非标签")

    return float(np.mean(yt == yp))
