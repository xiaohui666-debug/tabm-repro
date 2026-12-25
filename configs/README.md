# configs/ — 正式实验配置（可版本化，不含绝对路径）

## 为什么要入库

指导书 9.1 要求提交包内包含**每个正式实验的完整参数**。上游 `paper/exp/` 下的
配置是"作者跑实验时的配置"，我们真正运行的是"官方配置 + 只改 seed/k"的派生配置，
两者必须都能被审计，因此派生配置统一导出到这里，而不是留在被 `.gitignore` 排除的
`third_party/tabm/paper/runs/` 里。

## 生成方式（单一事实来源）

```bash
python scripts/export_configs.py --dataset california --model tabm \
    --seeds 0-14 --out configs/e3_tabm_california
```

脚本调用与训练完全相同的 `tabm_repro.experiments.rewrite_config`，只改顶格 `seed`
与 `[model].k`，其余键逐字节沿用官方 `0-evaluation/0.toml`。已抽查
`configs/e3_tabm_california/seed0.toml` 与训练时实际使用的配置内容一致。

## 目录

| 目录 | 阶段 | 模型 | 数据集 | 份数 |
|---|---|---|---|---|
| `e1_data_check.toml` | E1 | —（不训练） | california | 1 |
| `e2_mlp_california/seed0..14.toml` | E2 基线 | MLP（k=1） | california | 15 |
| `e2_mlp_churn/seed0..14.toml` | E2 基线 | MLP（k=1） | churn | 15 |
| `e3_tabm_california/seed0..14.toml` | E3 主方法 | TabM（k=32） | california | 15 |
| `e3_tabm_churn/seed0..14.toml` | E3 主方法 | TabM（k=32） | churn | 15 |
| `e4_tabm_california_k1/seed0..14.toml` | E4 k消融 | TabM（k=1） | california | 15 |
| `e4_tabm_california_k8/seed0..14.toml` | E4 k消融 | TabM（k=8） | california | 15 |
| `e4_tabm_churn_k1/seed0..14.toml` | E4 k消融 | TabM（k=1） | churn | 15 |
| `e4_tabm_churn_k8/seed0..14.toml` | E4 k消融 | TabM（k=8） | churn | 15 |
| `e4_churn_tuning_20trials.toml` | E4 调参流程验证 | TabM（k=32） | churn | 1 |
| `e5_data_scale_churn/{mlp,tabm}__f{0.25,0.50,0.75,1.00}_seed{0..4}.toml` | E5 数据规模扫描 | MLP（k=1）、TabM（k=32） | churn | 40 |

`e4_churn_tuning_20trials.toml` 逐字节复制官方 `exp/tabm/churn/0-tuning.toml`，仅把
`n_trials` 从 100 改为 20；搜索空间、sampler、数据路径均未改动，用于验证官方 Optuna 调参
流程可在 CPU 上跑通（与作者 100 trials 结果对比，见 `docs/differences.md` D17）。

E2、E3 与 E4 k消融的派生配置均覆盖 `seed` 0–14，共 120 份，与论文"多数情况
15 个随机种子"的口径一致（论文附录 D.2），也与作者公开的 `exp/` 参照结果逐一对应。
另有 E1 核验配置 1 份、E4 调参配置 1 份，以及 E5 的 4 个训练规模 × 2 个模型 ×
5 个种子（0–4）共 40 份；仓库合计 162 份 TOML 实验配置。

## 约定

- `path` 字段是相对 `third_party/tabm/paper/` 的路径（上游代码的工作目录），
  不是仓库根；这是上游 `lib/data.py` 的既定约定，未作修改。
- 配置中 `amp = true` 在 CPU 下由上游逻辑自动失效（`torch.cuda.is_available()`
  为 False），属官方行为，不是我们的改动。
- 新增实验阶段请新建目录，不要覆盖已有阶段的配置，以保证结果可追溯。
