"""test_experiments.py: 配置改写与结果汇总的单元测试（不依赖数据与 torch）。"""

from __future__ import annotations

import pytest

from tabm_repro.experiments import rewrite_config, summarize_reports

SAMPLE = """\
seed = 0
batch_size = 256
n_epochs = -1

[data]
path = "data/churn"

[model]
arch_type = "tabm"
k = 32
share_training_batches = false

[model.backbone]
type = "MLP"
d_block = 192
"""


def test_rewrite_seed_only() -> None:
    out = rewrite_config(SAMPLE, seed=7)
    assert "seed = 7" in out
    assert "k = 32" in out
    assert "seed" not in out.split("[data]")[1]


def test_rewrite_k_only() -> None:
    out = rewrite_config(SAMPLE, k=8)
    assert "k = 8" in out
    assert "seed = 0" in out


def test_rewrite_keeps_other_lines_intact() -> None:
    out = rewrite_config(SAMPLE, seed=3, k=1)
    before = SAMPLE.splitlines()
    after = out.splitlines()
    assert len(before) == len(after)
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert changed == [("seed = 0", "seed = 3"), ("k = 32", "k = 1")]


def test_rewrite_rejects_missing_keys() -> None:
    with pytest.raises(ValueError):
        rewrite_config("[model]\nk = 8\n", seed=1)
    with pytest.raises(ValueError):
        rewrite_config("seed = 0\n[model]\narch_type = 'mlp'\n", k=8)


def _report(score: float, params: int = 100, best_step: int = 10) -> dict:
    return {
        "metrics": {"test": {"score": score}},
        "n_parameters": params,
        "best_step": best_step,
    }


def test_summarize_mean_and_std() -> None:
    summary = summarize_reports({0: _report(0.10), 1: _report(0.20), 2: _report(0.30)})
    assert summary["n"] == 3
    assert summary["mean"] == pytest.approx(0.20)
    assert summary["std"] == pytest.approx(0.10, abs=1e-12)
    assert summary["min"] == 0.10
    assert summary["max"] == 0.30
    assert summary["scores"] == {0: 0.10, 1: 0.20, 2: 0.30}


def test_summarize_single_seed_has_zero_std() -> None:
    summary = summarize_reports({0: _report(0.5, params=7, best_step=3)})
    assert summary["std"] == 0.0
    assert summary["n_parameters"] == 7
    assert summary["best_step_median"] == 3


def test_summarize_rejects_empty_and_broken() -> None:
    with pytest.raises(ValueError):
        summarize_reports({})
    with pytest.raises(ValueError):
        summarize_reports({0: {"metrics": {}}})
