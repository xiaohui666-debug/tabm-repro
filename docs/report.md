# TabM 复现报告（工作稿）

> **状态说明**：本文件是报告正文的工作稿，随实验推进逐步回填。
> 标注 `［待回填］` 的段落必须等对应实验跑完再写，**不允许先写结论再凑数据**。
> 全文数字均可在 `results/raw/` 或 `docs/environment.md` 中查到。

## 摘要

本文复现 ICLR 2025 论文 *TabM: Advancing Tabular Deep Learning with Parameter-Efficient
Ensembling* 的核心主张：用一次训练获得 k 个子模型的隐式集成，以接近单模型的参数与时间
成本逼近 k 个独立模型的集成效果。复现在 **Windows 11 + CPU-only** 环境下完成，
覆盖 `california`（回归）与 `churn`（二分类）两个数据集，各 15 个随机种子（seed 0–14），
与作者公开的同配置结果做**逐种子配对**比对，并对差异做量化诊断。

［待回填：一句话结论——支持/部分支持/不支持，及关键数值］

## 1 问题与选题依据

表格数据在工业场景中占比极高，但深度学习长期不如 GBDT。TabM 的出发点是：集成能稳定
提升性能，但训练 k 个独立模型的成本随 k 线性增长；若能让一个网络内部"装着" k 个模型，
就有机会以近单模型成本拿到集成收益。

选题同时满足课程对"可验证、可分析、可复跑"的要求：上游提供 CPU-only 跑法与完整公开数据，
k 是天然的消融维度，且论文公开了 15 个种子的逐数据集结果，使"独立核验"成为可能
（不是只能和自己比）。

## 2 论文拆解

完整的论文事实卡、方法流程图与主张—证据映射见 `docs/paper-card.md`。三条待判定主张：

- **A**：TabM 显著优于同 backbone 的普通 MLP；
- **B**：以接近单模型的成本逼近 k 模型集成；
- **C**：与 GBDT 竞争（california 输、churn 持平）。

复现只对 A、B 做独立判定；C 因缺少 GBDT 实现无法独立验证（差异 D2），仅引用原文数值。

## 3 复现方案

| 项 | 设定 |
|---|---|
| 代码版本 | 上游 `b53fd7cf`，**未修改任何源码** |
| 数据 | `california`（20,640 → 13,209/3,303/4,128）、`churn`（10,000） |
| 主方法 | TabM，`k=32`，官方调参配置 |
| 基线 1 | 同 backbone 的普通 MLP（`k=1`） |
| 基线 2 | MLP×5 独立深集成（`bin/ensemble.py` 组合 5 个 MLP 的预测） |
| 种子 | 0–14，共 15 个，与论文口径一致 |
| 指标 | 回归 RMSE↓（上游 score = −RMSE）、分类 Accuracy↑ |
| 硬件 | i7-13700H，14 线程，16 GB，**无 CUDA** |
| 一致性保证 | 配置只改 `seed` 与（消融时）`k`，其余逐字节沿用官方；配置入库 `configs/` |

与原文的全部差异及影响见 `docs/differences.md`（14 条）。

## 4 数据核验（E1，已完成）

四项核验全部通过（`results/raw/e1_data_check.json`）：

1. **划分与样本完整性**：13,209 / 3,303 / 4,128，与上游 `info.json` 一致；
2. **跨划分重复行**：train-test / train-val / val-test 均为 0；
3. **原始特征未预归一化**：取值明显超出 [0,1]（如 `AveOccup` 最大 35,682），说明发布的是原始量纲；
4. **预处理器仅在训练集拟合**：上游 `lib/data.py` 中 3 处 `.fit()` 全部只喂 train。

此外用 `src/tabm_repro/metrics.py` 独立复算 RMSE，与官方 `report.json` 逐项对照，
最大偏差 1.8e-08（float32 精度量级），确认评价代码口径一致。

> 排错记录：早期文档把训练集规模写成 16,512（按 80/20 估算），E1 实测为 13,209，
> 已修正 `data/README.md` 与 `docs/environment.md`。

## 5 环境贯通与成本实测（已完成）

- 冒烟：`exp/debug/0.toml` 全链路 23.8 s，337 epoch，1,281 参数，test score −0.5484。
- 成本：`california` TabM k=32 约 0.27–0.39 s/步、52 步/epoch、best_step 中位 12,896，
  单次约 58–85 分钟，15 种子约 20 小时；`churn` 单次约 172 s；MLP 单次约 1 分钟。
- 结论：CPU 可完成"2 数据集 × 15 种子"的方案，但 `california` 是唯一关键路径，须夜间连续跑。

## 6 主结果（E2/E3）

［待回填］计划呈现：

1. 表：两数据集上 MLP / TabM / MLP×5 的 mean±std（15 种子），并列论文 Table 18 同列数值；
2. 图：`results/figures/fig1_main_scores.png`（复现值 vs 论文参照）；
3. 图：`results/figures/fig2_seed_pairing.png`（同种子配对散点，MAE 与相关系数）；
4. 判定：主张 A 是否成立（差值是否超过种子间波动）。

已知的单种子预验证：`churn` seed0 复现 0.8595 vs 官方同种子 0.8585（差 +0.0010），
参数量 194,112 与官方完全相同，best_step 550 vs 475。

## 7 深入分析（E4）

［待回填］计划：

- **k 的敏感性**：k ∈ {8, 32} 在同一配置下比较，看"集成收益/成本比"；
- **参数效率**：TabM（k=32，438,688 参数）vs 5×MLP 独立集成（参数与训练时间均 ×5）；
- **成本表**：参数量、单次训练时间、15 种子总机时。

## 8 差异诊断

见 `docs/differences.md`。核心判断：**六个维度（数据、划分、预处理、配置、指标、种子数）
完全一致；差异集中在硬件与运行环境（CPU、torch 2.5.1、AMP 关闭）与规模缩减（2/40+ 数据集、
基线改为 MLP 与 MLP×5）**。因此本复现主张"机制方向与相对排序可复现"，
不主张"绝对数值逐位一致"。

## 9 局限

1. 仅 2 个数据集，不能外推到全基准；
2. 无 GBDT 实现，主张 C 无法独立验证；
3. 无 CUDA，AMP 关闭，数值不可逐位复现，仅保证统计结论；
4. 复用作者调参配置，未重跑 100 trials 的调参协议；
5. 单机单卡 CPU，未测并行效率。

## 10 结论

［待回填：按 A/B 两条主张分别给出"支持程度 + 关键数值 + 与论文的偏差"］

## 参考文献

1. Gorishniy, Y., Kotelnikov, A., & Babenko, A. *TabM: Advancing Tabular Deep Learning
   with Parameter-Efficient Ensembling*. ICLR 2025. arXiv:2410.24210.
2. Gorishniy, Y., et al. *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021.
3. Grinsztajn, L., Oyallon, E., & Varoquaux, G. *Why do tree-based models still outperform
   deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks.
4. 上游代码：https://github.com/yandex-research/tabm （Apache-2.0，commit `b53fd7cf`）。
