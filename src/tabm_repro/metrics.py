"""评价指标的独立实现。

E1（数据与指标核验）要求"用独立脚本复算指标并与原文口径对照"，因此这里
不使用上游 ``lib/metrics.py``，而是按论文定义自行实现，以便交叉验证。

注意口径：TabM 论文表格中的回归 ``score`` 是 **负 RMSE**
（``score = -RMSE``，越大越好），而 :func:`rmse` 返回正的 RMSE。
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
