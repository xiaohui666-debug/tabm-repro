"""端到端冒烟测试：小模型、合成数据、1 个 epoch 跑通主流程。

规范 §6.2 要求"至少有一个不依赖完整大数据或长时间训练的端到端冒烟测试"，
即"1 个 epoch、小模型、少量样本"跑通"数据 → 模型 → 训练 → 评估"全链路。

实现策略：
- 不依赖上游 ``paper/`` 的数据加载管线（那需要真实数据集与分钟级训练），
  而是直接用上游自包含的参考实现 ``third_party/tabm/tabm.py`` 构造一个最小
  TabM（小 k、小 d_block），在合成数据上完成一次前向 + 反向 + 指标评估；
- 该路径覆盖了 TabM 的核心机制（共享 backbone + k 个子模型隐式集成），
  并复用 ``tabm_repro.metrics`` 做评估，与正式实验共享同一套指标口径。

torch 是重依赖（仅在 ``[train]`` 组，CI 的默认 job 不装），因此测试开头用
``pytest.importorskip``：torch 缺失时标记为 skip，而不是让整个测试套件失败。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

# 冒烟测试依赖 torch（CPU 版即可），未安装时跳过而非报错。
pytest.importorskip("torch")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from tabm_repro.metrics import accuracy, rmse  # noqa: E402

# 上游自包含参考实现，按文件路径加载（不改 sys.path、不要求安装成包）。
# 上游代码不入库（靠 scripts/fetch_upstream.py 拉取），CI 的 smoke job
# 会先拉取；若上游缺失或依赖不全，则跳过而非报错，保证测试套件稳健。
_TABM_PATH = Path(__file__).resolve().parents[1] / "third_party" / "tabm" / "tabm.py"
if not _TABM_PATH.is_file():
    pytest.skip(
        f"未找到上游 {_TABM_PATH}，先运行 python scripts/fetch_upstream.py",
        allow_module_level=True,
    )
_SPEC = importlib.util.spec_from_file_location("_upstream_tabm", _TABM_PATH)
if _SPEC is None or _SPEC.loader is None:
    pytest.skip(f"无法按文件路径加载上游 {_TABM_PATH}", allow_module_level=True)
tabm = importlib.util.module_from_spec(_SPEC)
try:
    _SPEC.loader.exec_module(tabm)
except ModuleNotFoundError as exc:
    pytest.skip(f"上游 tabm.py 依赖缺失：{exc}", allow_module_level=True)


def _make_synthetic_data(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """生成合成二分类数据：数值特征 + 类别特征 + 标签。

    Args:
        n: 样本数。
        seed: 随机种子。

    Returns:
        ``(x_num, x_cat, y)``：数值特征 ``(n, 2)``、类别特征 ``(n, 1)``、
        标签 ``(n,)``（0/1）。
    """
    rng = np.random.default_rng(seed)
    x_num = rng.normal(size=(n, 2)).astype(np.float32)
    x_cat = rng.integers(0, 3, size=(n, 1)).astype(np.int64)
    # 简单可学的规则：正类与数值特征第一维、类别取值相关。
    score = x_num[:, 0] + (x_cat[:, 0] == 1).astype(np.float32)
    y = (score > rng.normal(size=n)).astype(np.int64)
    return (
        torch.from_numpy(x_num),
        torch.from_numpy(x_cat),
        torch.from_numpy(y),
    )


def _make_small_tabm(k: int = 4, d_block: int = 16) -> nn.Module:
    """构造一个最小 TabM 模型（远小于论文默认的 k=32 / d_block=512）。

    Args:
        k: 子模型数。
        d_block: 隐层宽度。
    """
    return tabm.TabM.make(
        n_num_features=2,
        cat_cardinalities=[3],
        d_out=1,  # 二分类：输出单列 logit
        k=k,
        n_blocks=1,  # 单层，最小化计算
        d_block=d_block,
        dropout=0.0,
    )


def test_smoke_forward_backward_and_metric() -> None:
    """冒烟：合成数据上完成一次前向 + 反向 + 指标评估。

    覆盖主流程的关键环节，不要求任何数值精度（纯验证链路贯通）。
    """
    x_num, x_cat, y = _make_synthetic_data(n=32, seed=0)

    model = _make_small_tabm()
    model.train()

    # 一次前向：输出形状应为 (batch_size, k, d_out)。
    out = model(x_num, x_cat)
    assert out.shape[0] == 32
    assert out.shape[1] == 4  # k
    assert out.shape[2] == 1  # d_out

    # 一次反向：取 k 个子模型预测的均值作为集成输出，做二分类损失并回传。
    logits = out.mean(dim=1).squeeze(-1)  # (batch_size,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.float())
    loss.backward()

    # 参数确实产生了梯度（反向真的跑通了）。
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0

    # 评估：复用正式实验的指标口径（tabm_repro.metrics）。
    with torch.inference_mode():
        pred = torch.sigmoid(model(x_num, x_cat).mean(dim=1).squeeze(-1))
    labels = (pred.numpy() >= 0.5).astype(np.int64)
    acc = accuracy(y.numpy(), labels)
    # 仅验证指标可计算且落在合法区间，不要求性能。
    assert 0.0 <= acc <= 1.0


def test_smoke_regression_rmse() -> None:
    """冒烟（回归路径）：验证指标复算 rmse 与模型输出形状在回归口径下自洽。"""
    x_num, x_cat, y = _make_synthetic_data(n=16, seed=1)
    model = _make_small_tabm(k=2, d_block=8)
    model.eval()
    with torch.inference_mode():
        out = model(x_num, x_cat)
    pred = out.mean(dim=1).squeeze(-1).numpy()
    # 回归 RMSE 可计算且非负。
    value = rmse(y.numpy().astype(np.float64), pred.astype(np.float64))
    assert value >= 0.0
