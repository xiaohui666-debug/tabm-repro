# tabm-repro

TabM（ICLR 2025）的课程复现工程。目标不是"跑出一个数"，而是按指导书要求
交付一条**可复核的推理链**：论文说了什么 → 我们如何复现 → 结果是否支持它 →
差异从哪来。

- 论文：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*
- 上游代码：https://github.com/yandex-research/tabm @ `b53fd7cf`（Apache-2.0）
- 运行环境：Windows 11 + CPU-only（Intel Iris Xe，无 CUDA），Python 3.10

## 五分钟上手

```bash
# 1. 建环境（CPU 版 torch）
conda create -y -n tabm python=3.10 pip && conda activate tabm
pip install -e ".[dev]"

# 2. 单元测试（无需数据集，用合成数据）
pytest

# 3. 代码质量门禁（与 CI 一致）
ruff format --check . && ruff check .

# 4. 取上游代码与数据（二者都不入库）
python scripts/fetch_upstream.py
#    数据下载与 SHA-256 校验见 data/README.md

# 5. 冒烟：跑通"数据→模型→评价→日志"全链路（CPU 约 24 秒）
cd third_party/tabm/paper
python bin/model.py exp/debug/0.toml --force
```

第 5 步成功后，`exp/debug/0/` 下会出现 `DONE`、`summary.json`、`report.json`
与 TensorBoard 记录——这是"环境贯通"的完成标志。

## E1：数据与指标核验

```bash
python scripts/e1_data_check.py \
    --data-dir third_party/tabm/paper/data/california \
    --run-dir third_party/tabm/paper/runs/tabm__california/seed0
```

四项核验（划分与样本完整性、原始特征未被预归一化、预处理器仅在训练集拟合、
主指标复算与官方口径对照）全部通过时退出码为 0。指标按数据集的 `task_type`
自动选择：回归复算 RMSE，分类复算 accuracy（把概率按上游口径还原成标签后再比）。
结果写入 `results/raw/e1_data_check__<dataset>.json`，两个数据集互不覆盖。
任何一项失败都会打印 `FAIL` 并返回 1，可直接接进 CI 或作为闸门检查。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/tabm_repro/` | 复现胶水代码：配置解析、指标独立实现、实验编排纯函数 |
| `tests/` | 单元测试（合成数据，CI 依赖，31 个用例） |
| `configs/` | 各阶段正式实验的完整参数，由 `scripts/export_configs.py` 生成，见 `configs/README.md` |
| `scripts/` | `fetch_upstream.py` 取上游、`e1_data_check.py` 数据核验、`export_configs.py` 导出配置、`run_eval.py` 批量跑种子、`make_figures.py` 出图 |
| `data/` | **仅**数据说明与校验信息，不含数据本体 |
| `results/raw/` | 原始指标表与日志（小文本可入库，checkpoint 与预测不入库） |
| `results/figures/` | 由 `make_figures.py` 生成，不手改 |
| `docs/` | `environment.md` 环境清单、`differences.md` 差异表、`paper-card.md` 事实卡、`report.md` 报告工作稿 |
| `third_party/` | 上游代码说明（代码本体按需拉取，含 `UPSTREAM.md`） |

## 文档索引

| 想了解什么 | 看哪里 |
|---|---|
| 从零复现一遍（含全部命令与耗时） | `REPRODUCTION.md` |
| 环境版本、数据哈希、冒烟记录 | `docs/environment.md` |
| 与论文的 16 条差异及影响 | `docs/differences.md` |
| 论文事实卡、方法流程图、主张—证据映射 | `docs/paper-card.md` |
| 报告正文工作稿 | `docs/report.md` |
| 代码/数据/AI 使用声明 | `DECLARATION.md` |

## 复现进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| G1 | 论文选题审批 | 审批表已备，待签字 |
| G2 | 环境贯通 + 冒烟 | **已完成**：CPU 23.8 s 跑通全链路 |
| E1 | 数据与指标核验 | **已完成**：划分/泄漏/预处理/口径四项核验通过 |
| E2 | 基线（MLP / MLP×5 集成 / CatBoost） | **已完成**：MLP 15 种子；MLP×5 复用预测平均；CatBoost 照搬 `tabular-dl-tabr` 配置 15 种子，逐种子与官方一致（差 ≤2.6e-9） |
| E3 | 主方法 15 种子 | **已完成**：`california` 0.4414±0.0011、`churn` 0.8613±0.0013，均在论文 1σ 内，与 MLP 配对 15/15 全胜 |
| E4 | 深入分析（k 的敏感性 / 效率 / 稳定性） | **已完成**：k∈{1,8,32} 消融、同掩码成本表、参数效率与标准差分析 |
| E5 | 扩展（可选） | 未启动（候选：XGBoost/LightGBM 基线、更多数据集） |

冒烟基线（`california`，1,281 参数，337 epoch）：

| 指标 | 值 |
|---|---|
| train / val / test score | −0.5169 / −0.5369 / **−0.5484** |
| 耗时 | 23.8 s |

score = −RMSE，故 test RMSE ≈ 0.548。

## 可复现性约定

- **固定提交**：上游代码锁定 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`，不跟随 main。
- **固定数据**：数据按 SHA-256 校验后使用，哈希见 `data/README.md`。
- **固定种子**：每个实验配置写明种子，结果保留全部种子而非最好的一次。
- **诚实记录**：与上游的任何偏差（依赖版本、缩放配置、数据集数量）都写入
  `docs/环境清单.md` 与差异表，不静默处理。

## 引用与许可

本项目代码采用 Apache-2.0（见 `LICENSE`）。上游 TabM 亦为 Apache-2.0，
来源与引用见 `third_party/UPSTREAM.md`。若使用本项目，请同时引用原论文。

## 声明

本项目为课程复现工作，非原创方法。外部代码、数据与 AI 辅助的使用情况
记录于 `DECLARATION.md`。
