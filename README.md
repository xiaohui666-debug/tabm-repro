# tabm-repro

TabM（ICLR 2025）的课程复现工程。目标不是"跑出一个数"，而是按指导书要求
交付一条**可复核的推理链**：论文说了什么 → 我们如何复现 → 结果是否支持它 →
差异从哪来。

- 论文：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*
- 上游代码：https://github.com/yandex-research/tabm @ `b53fd7cf`（Apache-2.0）
- 运行环境：Windows 11 + CPU-only（Intel Iris Xe，无 CUDA），Python 3.10

## 问题定义、适用场景与主要功能

**问题**：表格数据（tabular data）上的深度学习方法长期弱于梯度提升决策树（GBDT）。
经典做法是用显式集成（训练 k 个独立模型再平均）追平 GBDT，但代价是 k 倍的参数与训练开销。

**方法**：TabM 提出"隐式集成"——**k 个共享 backbone 的子模型**在同一模型内并行前向，
每个子模型只增加轻量 adapter。原论文报告其平均参数量与MLP可比，且远低于k个独立模型；具体到某一官方调优配置，参数量也取决于骨干宽度与深度。训练与推理耗时是否接近单模型则取决于硬件、任务与实现；本项目在CPU上分别实测两个数据集，不能笼统写成"参数和时间都接近单模型"。

**适用场景**：特征为数值/类别/二值混合的表格任务（回归与分类），尤其是希望用深度模型、
但预算不足以训练 k 个独立模型的情况。本仓库以两个经典基准（`california` 回归、`churn` 分类）
作为最小验证集。

**主要功能**：数据与指标核验（E1）、多族基线对照（MLP / MLP×5 集成 / CatBoost，E2）、
主方法多种子复现（E3）、k 敏感性 / 效率 / 稳定性 / 次级指标深入分析（E4）。

## 方法概述

数据经预处理（数值 noised QuantileTransformer、类别 ordinal 编码，`.fit()` 只喂训练集）后，
一个 batch 沿样本维切成 k 份，k 路共享 MLP backbone 并行前向，各子模型在自己那份 batch 上求梯度
从而产生差异；推理时不切分样本，一次批量调用完成 k 路前向（计算量约 k 倍），再取 k 路预测的均值。
![方法流程图](results/figures/fig0_pipeline.png)

## 五分钟上手（快速安装：开发、测试与冒烟）

> 本节的可编辑安装按 `pyproject.toml` 的版本范围解析依赖，适合快速跑通代码；全新环境可能得到较新的
> 兼容版本，不等同于正式实验的逐包冻结环境。需要精确复现报告表C1及正式实验结果时，请按
> [`REPRODUCTION.md`](REPRODUCTION.md) §1 使用 `requirements.txt`。

```bash
# 1. 建环境（CPU 版 torch；train 组含上游冒烟所需依赖）
conda create -y -n tabm python=3.10 pip && conda activate tabm
pip install -e ".[dev,train]"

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

需要重新生成图表时，再安装绘图依赖：`pip install -e ".[figures]"`。

`results/raw/` 中的汇总 JSON 可直接审计和重绘主图，但仓库不提交各次运行的
`predictions.npz`。从干净克隆复算 MAE、R²、AUC、F1、混淆矩阵等次级指标前，须先完成
对应主实验、k 消融与 CatBoost 重跑以生成预测文件，或取得与 `results/raw/` 来源一致的
归档预测。没有预测文件时，`run_secondary_metrics.py` 不能直接复跑；其提交结果仍可依据
`secondary_metrics__*.json` 审查。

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

## 主要结果与指标口径

对标口径为论文附录 E **Table 18 的 "Single model" 列**（对应上游 `exp/<model>/<ds>/0-evaluation`）。
每个配置跑 **15 个随机种子（seed 0–14）**，报 **mean ± std（样本标准差，`ddof=1`）**，
保留全部种子、不筛种子、不取最好的一次。

| 指标 | 定义 | 计算对象 | 方向 |
|---|---|---|---|
| `california` RMSE | `sqrt(mean((y − ŷ)²))`，在**反标准化后的原始量纲**上计算 | 4,128 条 test | 越低越好 |
| `churn` Accuracy | 先把概率按上游口径还原成标签（二分类 `round`、多分类 `argmax`），再算判对比例 | 2,000 条 test | 越高越好 |

> 上游 `report.json` 中回归的 `score = −RMSE`（越大越好），与本表的 RMSE 互为相反数。
> 本仓库的 `src/tabm_repro/metrics.py` 是**独立实现**（不 import 上游指标代码），
> E1 用它与官方 `report.json` 逐划分对照：`california` 最大偏差 **1.6e-08**（float32 精度量级），
> `churn` **完全相等**（差 0，整数标签等值比较）。

主结果（15 种子，本项目实测）：

| 数据集 | 指标 | MLP | **TabM (k=32)** | CatBoost（GBDT） | MLP×5 集成 | 论文 Table 18 |
|---|---|---|---|---|---|---|
| `california` | RMSE ↓ | 0.493143 ± 0.004815 | **0.441448 ± 0.001072** | 0.429420 ± 0.001219 | 0.486254 ± 0.000550 | TabM 0.4414 ± 0.0012 / MLP 0.4948 ± 0.0058 / CatBoost 0.4294 ± 0.0012 |
| `churn` | Accuracy ↑ | 0.855233 ± 0.002506 | **0.861333 ± 0.001277** | 0.858167 ± 0.001718 | 0.857333 ± 0.002843 | TabM 0.8605 ± 0.0016 / MLP 0.8553 ± 0.0029 / CatBoost 0.8582 ± 0.0017 |

- **配对检验（同种子）**：`california` TabM 优于 MLP **15/15**（RMSE 降 10.48%，配对 t=45.9）；
  `churn` **15/15**（t=8.0）。四行主结果均落在论文值 1σ 内。
- **k 消融**（k=1/8/32 各 15 种子）：`california` → 0.49203 / 0.45784 / 0.44145
  （两段均 15/15 逐种子单调改善）；`churn` → 0.85350 / 0.86020 / 0.86133
  （k=1→8 15/15 改善；k=8→32 均值仅 +0.0011，8/15 改善、4 平、3 降，已饱和）。
  曲线见 `results/figures/fig4_k_sweep.png`，详表见最终 Word 报告 §5.1 表 7 与图 4。
- **次级指标**（指导书 §5.3，独立复算，见报告 §4.6）：`california` R² MLP 0.8135 / TabM 0.8505 /
  CatBoost 0.8586（TabM≫MLP，CatBoost 最高）；`churn` ROC-AUC MLP 0.8486 / TabM 0.8594 /
  CatBoost 0.8596，Macro-F1 TabM 0.7407 vs MLP 0.7289、CatBoost 0.7283；但三模型正类召回仅
  0.41–0.45（正类占 20.4%），Accuracy 0.86 主要来自多数类，误差集中在高目标四分位。
  数值见 `results/raw/secondary_metrics__*.json`。
- **与 CatBoost 的关系**：`california` TabM 输给 CatBoost（0.4414 vs 0.4294）、`churn` 略胜
  （0.8613 vs 0.8582），方向与论文一致——论文本身并未主张"击败 GBDT"。
- **调参缩减验证**（`churn`，官方搜索空间 20/100 trials）：最优验证 Accuracy 0.875，与官方
  100 trials 的 0.874375 接近（仅高 0.000625），但最优配置结构不同（5×160 对 4×192），说明存在多个表现接近的候选配置；`california`
  未重跑调参、主结果仍复用官方配置。详见最终 Word 报告 §5.6 与差异表 D17。
- 逐种子数值见 [`results/raw/`](results/raw/)，图表见 [`results/figures/`](results/figures/)，
  完整差异见 [`docs/differences.md`](docs/differences.md)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/tabm_repro/` | 复现胶水代码：配置解析、指标独立实现、实验编排纯函数 |
| `tests/` | 单元测试（合成数据，CI 依赖；51 个测试函数，参数化展开后 `pytest` 收集 53 个用例） |
| `configs/` | 各阶段正式实验的完整参数，由 `scripts/export_configs.py` 生成，见 `configs/README.md` |
| `scripts/` | `fetch_upstream.py` 取上游、`e1_data_check.py` 数据核验、`export_configs.py` 导出配置、`run_eval.py` 批量跑种子、`run_catboost.py` CatBoost 基线、`run_secondary_metrics.py` 次级指标独立复算、`run_tuning.py` 调参缩减验证、`run_inference_time.py` 推理/端到端计时、`make_ensemble.py` 显式集成、`sample_subsets.py` / `run_data_scale.py` / `analyze_data_scale.py` E5 数据规模、`make_figures.py` 出图 |
| `requirements.txt` | **正式实验精确复现的权威锁定快照**（65 个包，对应报告表C1，NumPy 1.26.3，torch 为 CPU 版）。精确复现按文件头注释安装；仅做开发、测试与冒烟时，可用 `pip install -e ".[dev,train]"` 快速安装较新的兼容依赖 |
| `data/` | **仅**数据说明与校验信息，不含数据本体 |
| `results/raw/` | 原始指标表与日志（小文本可入库，checkpoint 与预测不入库）；文件含义与已作废记录见 `results/raw/README.md` |
| `results/figures/` | 图 2–图 6 由 `make_figures.py` 生成；脚本版方法流程图 `fig0_pipeline.png` 由 `make_flowchart.py` 生成；Word 报告图 1 为作者自绘，源图存为 `fig0_pipeline_handdrawn.png`。均不手改 |
| `docs/` | `environment.md` 环境清单、`differences.md` 差异表、`paper-card.md` 事实卡、`archive/report_v1.4.1_work_draft.md` 历史报告工作稿（非终稿）、`experiment-matrix.md` 实验矩阵、`self-check.md` 提交自查表、`e5_data_scale_design.md` E5 设计、`clean-env-check.md` 干净环境复跑记录、`references-check.md` 参考文献核查、`qa.md` 答辩问答提纲 |
| `third_party/` | 上游代码说明（代码本体按需拉取，含 `UPSTREAM.md`） |

## 文档索引

| 想了解什么 | 看哪里 |
|---|---|
| 从零复现一遍（含全部命令与耗时） | [`REPRODUCTION.md`](REPRODUCTION.md) |
| 环境版本、数据哈希、冒烟记录 | [`docs/environment.md`](docs/environment.md) |
| 与论文、官方实现的 22 条差异及影响 | [`docs/differences.md`](docs/differences.md) |
| 论文事实卡、方法流程图、主张—证据映射 | [`docs/paper-card.md`](docs/paper-card.md) |
| 历史归档：报告工作稿（非终稿） | [`docs/archive/report_v1.4.1_work_draft.md`](docs/archive/report_v1.4.1_work_draft.md) |
| 数据卡（来源/许可/规模/划分/预处理/质量检查）、哈希与划分口径 | [`data/README.md`](data/README.md) |
| 代码/数据/AI 使用声明 | [`DECLARATION.md`](DECLARATION.md) |

## 复现进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| G1 | 论文选题审批 | **已完成**：审批表内教师意见为同意 |
| G2 | 环境贯通 + 冒烟 | **已完成**：CPU 23.8 s 跑通全链路 |
| E1 | 数据与指标核验 | **已完成**：划分/泄漏/预处理/口径四项核验通过 |
| E2 | 基线（MLP / MLP×5 集成 / CatBoost） | **已完成**：MLP 15 种子；MLP×5 复用预测平均；CatBoost 照搬 `tabular-dl-tabr` 配置 15 种子，逐种子与官方一致（差 ≤2.6e-9） |
| E3 | 主方法 15 种子 | **已完成**：`california` 0.4414±0.0011、`churn` 0.8613±0.0013，均在论文 1σ 内，与 MLP 配对 15/15 全胜 |
| E4 | 深入分析（k 的敏感性 / 效率 / 稳定性 / 次级指标） | **已完成**：k∈{1,8,32} 各 15 种子消融与曲线、同掩码成本表、参数效率与标准差分析、R²/MAE/ROC-AUC/F1/混淆矩阵与误差分布；另补 churn 调参缩减验证（20/100 trials）。时间发现按受控计时子批与正式运行日志分列，口径见最终 Word 报告 §5.3 |
| E5 | 扩展（数据规模扫描） | **已完成**：churn 上按标签分层抽 25%/50%/75%/100% 四个规模点、各 5 种子，MLP 与 TabM(k=32) 共用同一子集（严格配对、固定超参），结论见最终 Word 报告 §5.7（Δ(0.25)≈2.6×Δ(1.00)，5/5 同号） |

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
  [`docs/environment.md`](docs/environment.md) 与 [`docs/differences.md`](docs/differences.md)，
  不静默处理。

## 已知限制

- **范围**：仅复现 2 个数据集（论文 40+），未覆盖论文全部结果；结论在这两个数据集上成立，
  不构成对论文全貌的复验。
- **硬件**：全程 CPU（无 CUDA），未复现 GPU 训练；AMP 在 CPU 下被官方逻辑自动关闭，非人为修改。
- **缩减**：k 消融仅取 k∈{1,8,32}、调参仅做了 `churn` 的 20 trials 缩减验证（`california` 复用官方配置），
  未做全网格调参。
- **上游代码依赖**：训练核心逻辑来自上游 `third_party/tabm`（按需拉取、不入库），
  本仓库 `src/tabm_repro` 是"复现胶水层"（配置解析、指标独立实现、实验编排），并非完整重写训练实现。
  这与规范默认的纯 `src/` 布局不同，原因是为忠实复现论文核心、避免引入二次实现误差。
- **导入路径**：`src/tabm_repro`、`tests/` 与各脚本的项目内导入均靠可编辑安装，不修改
  `sys.path`。仅 `make_ensemble.py`、`run_inference_time.py` 两处，为导入不入库、未安装的
  上游 `third_party/tabm/paper` 的 `lib` 包，在脚本运行时把该目录加入 `sys.path`；冒烟测试
  改为按文件路径加载上游 `tabm.py`，不再修改 `sys.path`。
- **推理/端到端耗时**：最终 Word 报告 §5.4 已补充推理与端到端计时（`scripts/run_inference_time.py`，表 10），
  与训练耗时（表 9）均在同一 CPU 亲和性掩码下测量；推理为 seed 0 检查点的重复测量中位数，训练耗时受控子批仅含 2 个种子，不能解释为 15 个种子的精确平均。

### 规范未采用的"建议"（SHOULD）条款说明

按《Python 与 GitHub 工程代码规范》要求，以下建议级条款未采用，原因如下：

- **CONTRIBUTING.md**（规范 §8.2，多人项目建议）：本项目为 1 人独立完成，无协作分工需求；
  实际使用的 issue → 分支 → PR → 合并流程已在上方"团队分工与贡献说明"一节完整记录，
  无需单独的协作指南文件。
- **SECURITY.md**（规范 §8.2，联网、部署或使用密钥的项目建议）：本项目为离线 CPU 复现，
  不部署任何服务、不调用外部 API、仓库中无密钥与环境变量管理，不存在漏洞报告场景。

## 引用与许可

本项目代码采用 Apache-2.0（见 `LICENSE`）。上游 TabM 亦为 Apache-2.0，
来源与引用见 `third_party/UPSTREAM.md`。若使用本项目，请同时引用原论文。

## 团队分工与贡献说明

本项目为**个人项目（1 人）**，没有团队成员分工；为避免"口头说明"，按**环节**列出责任与
可核对的证据（issue、PR、提交、标签）：

| 环节 | 承担人 | 具体工作 | 证据 |
|---|---|---|---|
| 选题与合规决策 | 邓晓慧 | 选定 TabM 复现、确定对标口径（Table 18 "Single model" 列）、审批表填写与送签 | issue [#6](https://github.com/xiaohui666-debug/tabm-repro/issues/6)–[#9](https://github.com/xiaohui666-debug/tabm-repro/issues/9)、[`docs/paper-card.md`](docs/paper-card.md) |
| 环境贯通与数据核验 | 邓晓慧（AI 助手协助编码，见 [`DECLARATION.md`](DECLARATION.md) §四） | Windows + CPU 依赖适配、冒烟、E1 四项核验 | issue [#6](https://github.com/xiaohui666-debug/tabm-repro/issues/6) / [#7](https://github.com/xiaohui666-debug/tabm-repro/issues/7)，PR [#1](https://github.com/xiaohui666-debug/tabm-repro/pull/1) / [#2](https://github.com/xiaohui666-debug/tabm-repro/pull/2) / [#4](https://github.com/xiaohui666-debug/tabm-repro/pull/4) |
| 实验编排与执行 | 邓晓慧（同上） | 15 种子主结果、k 消融、MLP / MLP×5 / CatBoost 基线、计时批次 | issue [#8](https://github.com/xiaohui666-debug/tabm-repro/issues/8) / [#10](https://github.com/xiaohui666-debug/tabm-repro/issues/10) / [#11](https://github.com/xiaohui666-debug/tabm-repro/issues/11)，PR [#3](https://github.com/xiaohui666-debug/tabm-repro/pull/3) / [#16](https://github.com/xiaohui666-debug/tabm-repro/pull/16) / [#17](https://github.com/xiaohui666-debug/tabm-repro/pull/17)，[`results/raw/`](results/raw/) |
| 结果分析与文档 | 邓晓慧（WorkBuddy 与 OpenAI Codex 辅助起草、审查和修订；作者负责核对与定稿） | 配对检验、差异诊断、最终 Word 报告与仓库文档 | issue [#9](https://github.com/xiaohui666-debug/tabm-repro/issues/9) / [#12](https://github.com/xiaohui666-debug/tabm-repro/issues/12) / [#13](https://github.com/xiaohui666-debug/tabm-repro/issues/13)，PR [#5](https://github.com/xiaohui666-debug/tabm-repro/pull/5)，[`docs/archive/report_v1.4.1_work_draft.md`](docs/archive/report_v1.4.1_work_draft.md) |
| 合并与版本冻结 | 邓晓慧 | 审阅并合并 PR、处理 CI、打标签 | issue [#14](https://github.com/xiaohui666-debug/tabm-repro/issues/14)，标签 `v1.0.0`–`v1.5.2`（实验结果冻结于 `v1.4.1`，最终交付文档与图件为 `v1.5.2`，见 [`DECLARATION.md`](DECLARATION.md) §七），CI `quality (3.10)` / `quality (3.11)` |

协作流程（规范 §12.7.3）：**先建 issue**（目标、验收条件、负责人）→ 从最新 `main` 拉分支 →
小步提交 → PR 正文关联 issue（`Closes #NN`）→ 合并后打标签冻结交付版本。工作项与证据的对应：

| 工作项 | issue | PR / 标签 |
|---|---|---|
| 环境贯通与冒烟证据归档 | #6 | PR #1 |
| E1 数据与指标核验（含分类指标） | #7 | PR #2、#4、#16 |
| E2/E3 多种子批量评估 | #8 | PR #3、#16 |
| 交付文档补齐与数字修正 | #9 | PR #5、#16、#17 |
| 第二基线：CatBoost | #10 | PR #17 |
| MLP×5 深度集成 | #11 | PR #16 |
| 报告正文与图表 | #12 | PR #5、#16、#17 |
| 差异表三条 + README 两节 | #13 | PR #18 |
| 数据卡补齐（指导书 §4.4 六项） | #13（文档补齐回溯） | PR #20 |
| 结果入库与版本冻结 | #14 | PR #16、#17、#18；`v1.0.0`、`v1.1.0`、`v1.2.0` |
| E4 深入分析最终版 | —（随 E4 分支合并） | PR #22；`v1.3.0` |
| E5 数据规模扫描 | #25 | PR #26；`v1.4.1`（实验结果冻结），随后由 `v1.5.0` 完成交付文档与图件收尾，`v1.5.1` 收紧主张口径并同步图表与注记 |

**所有结果均在本机实际运行产生**（命令与日志见 `results/raw/`、`logs/`），没有引用他人结果
冒充自测；AI 助手的使用范围已在 [`DECLARATION.md`](DECLARATION.md) §四逐项声明。

## 声明

本项目为课程复现工作，非原创方法。外部代码、数据与 AI 辅助的使用情况
记录于 `DECLARATION.md`。
