# 论文事实卡与方法拆解（任务 2 交付物）

> 对应指导书任务 2：**事实卡 + 方法流程图 + 主张—证据映射**。
> 事实卡中的每条都可回到原文（章节/表号）或上游仓库（文件路径）。

## 一、事实卡

| 项 | 内容 | 出处 |
|---|---|---|
| 题目 | TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling | 论文标题页 |
| 作者 | Yury Gorishniy, Akim Kotelnikov, Artem Babenko（Yandex Research） | 标题页 |
| 发表 | ICLR 2025（arXiv:2410.24210） | — |
| 任务类型 | 表格数据：回归与分类（含二分类、多分类） | §2 |
| 研究问题 | 表格数据上深度模型长期弱于梯度提升决策树；能否用接近单模型的开销获得集成收益 | 摘要、§1 |
| 输入与输出 | 输入：表格样本（数值 / 类别 / 二值特征混合）。`california` 为 8 个数值特征 → 回归目标（房价中位数）；`churn` 为混合特征 → 二分类（流失 = 1）。输出：回归为标量预测，分类为类别概率（评估时按阈值还原为标签） | §2、`data/README.md`、官方 `info.json` |
| 核心思想 | 一个 MLP backbone（k 个 batch 共享）加 **每个子模型一套轻量 adapter**（per-submodel 的小权重），一次批量调用并行算出 k 个预测（计算量约 k 倍）；训练时每个子模型只看自己那份 batch | §3.2 |
| 损失与优化 | 回归用 MSE、分类用交叉熵；优化器 **AdamW**，batch 256，梯度裁剪 1.0，早停按验证集主指标、`patience=16`；学习率 / 权重衰减 / dropout 由每个数据集调参给出（california：lr 8.72e-4、wd 0.0378、dropout 0.208；churn：lr 7.09e-4、wd 0） | `exp/*/0-evaluation/*.toml`、`configs/e3_tabm_*/seed0.toml` |
| 三项主要贡献 | ① 提出 TabM：共享 backbone + 每子模型轻量 adapter 的参数高效集成；② 在 46 个数据集上系统验证 TabM 总体优于普通 MLP 基线、能与 GBDT 竞争，且参数量远少于 k 个独立模型；③ 给出 k 的作用、参数 / 时间效率与实现，并开源代码 | 摘要、§1、§4–§5 |
| 一项核心主张（项目检验版本） | 在官方调优配置与固定数据划分下，比较单个 TabM（k=32）与普通 MLP。主比较的两条官方配置在主干预变量上并不相同，因此结论限定为官方配置下的性能排序；完整的 A / B1 / B2 / C / D / E 与判定标准见本文件第三节与报告 §3.1 | 摘要、§1 |
| 核心证据 | 附录 E **Table 18**（Single model 列）、附录 B 表 3（参数量）、图 4（训练时间与吞吐）、图 5 / 图 6（k 与成员预测对比） | 附录 B、D、E |
| 参数量 | **远小于 k 个独立 MLP**，具体倍数取决于配置。本机 california 实测（同一 TabM 配置只改 `k`）：k=1/8/32 → 326,809 / 352,072 / 438,688 参数，即 k 增 32 倍、参数增加 **34.2%**；churn 的 k=1→32 参数由 116,178 增至 194,112，增加 **67.1%**。按 32 个官方普通 MLP 计，california 总参数为 1,457,696，TabM k=32 占其 **30.1%** | §3.2、报告表 13；`results/raw/tabm__*json` |
| 关键超参 | `k`（默认 32）、`n_blocks`、`d_block`、`dropout`、`lr`、`weight_decay` | `paper/exp/*/*.toml` |
| 评价指标 | 回归 RMSE↓、分类 Accuracy↑（TabReD 8 个数据集用 ROC-AUC） | 附录 D.2 |
| 上游代码 | https://github.com/yandex-research/tabm ，Apache-2.0，固定 `b53fd7cf` | 仓库 |
| 数据 | 论文共 **46 个数据集**（38 个主基准 + 8 个 TabReD）；`data.tar`（HF `rototoHF/tabm-data`）打包 38 个主基准、解压 78 个目录（含调参试验编号副本），SHA-256 `d8038250…485d` | `paper/data` |
| 论文主表 | 附录 E **Table 18**（分 Single model / Ensemble 两列展开每个数据集） | 附录 E |
| 对照数值（本复现对标） | california：MLP 0.4948±0.0058、**TabM 0.4414±0.0012**、CatBoost 0.4294±0.0012；churn：MLP 0.8553±0.0029、**TabM 0.8605±0.0016**、CatBoost 0.8582±0.0017 | Table 18 |
| 重要限度 | TabM 在 california **输给** CatBoost/XGBoost/LightGBM，在 churn 与 XGBoost 持平；本复现已补测 CatBoost，复现了该方向（california 0/15 种子胜，churn 14/15 胜） | Table 18、`results/raw/catboost__*.json` |
| 随机性 | 多数数据集 15 个种子，报 mean ± std | 附录 D.2 |
| 调参预算 | (A) 100 / (B) 50 / (C) 25 trials | 附录 D.1 |
| 实验假设 | 表格任务以中小规模、固定划分为主；调参预算按数据集分 100 / 50 / 25 trials；训练在 GPU + 混合精度下完成；模型选择只用验证集、不碰测试集 | 附录 D.1、D.2、§5 |
| 复现所需信息 | 正文 §3.2 与附录 B（结构、超参空间）、附录 D（协议与种子数）、附录 E Table 18（逐数据集结果）；代码 `bin/model.py` + `exp/*.toml`；数据包与官方预处理脚本。**缺口**：未给逐数据集随机种子清单、GPU 型号细节，部分数据集版本未锁定 | 论文附录、上游仓库 |

## 二、方法流程图

```mermaid
flowchart TD
    A[表格数据<br/>数值特征 + 类别特征] --> B[预处理<br/>数值: QuantileTransformer noised<br/>类别: ordinal 编码]
    B --> C{第 i 个子模型<br/>i = 1..k}
    C --> D[共享 backbone<br/>Linear → N × Block → Linear<br/>Block = Linear-ReLU-Dropout]
    C --> E[轻量 adapter<br/>每子模型一套小权重<br/>backbone 权重共享]
    D --> F[预测 y_i]
    E --> F
    F --> G[训练: 每个子模型只见<br/>自己那份 batch 的样本]
    G --> H[推理: 平均 k 个预测<br/>ŷ = mean y_i]
    H --> I[评价<br/>回归 RMSE / 分类 Accuracy]
    style C fill:#eef3fa
    style H fill:#eef3fa
```

要点：**共享的是 backbone 权重，不共享的是每个子模型的轻量 adapter**——所以参数量随 k
增长极慢（california 的 k=1→32 增加 34.2%，churn 增加 67.1%），而不是"参数乘 k"；
训练时用 batch 切分让不同子模型看到不同样本，从而制造多样性；
推理时对 k 个输出取平均，等价于 k 个模型的集成；成员批处理把 k 次调用合并成一次批量调用，但每个样本仍要经过 k 组变换，计算量约 k 倍（本机 california 实测推理为单 MLP 的 341 倍）。

> 早期版本的事实卡写成"k 组独立参数 / 每子模型一套完整权重 / 参数量约增加 k×"，
> 与本机实测（k 从 1 到 32，参数只从 32.7 万涨到 43.9 万）直接矛盾，已按论文 §3.2
> 的 adapter 结构改正。这条错误若留在报告里，答辩时会被一句"参数量对不上"问倒。

## 三、主张—证据映射

> 六列正式版（编号 / 待检验主张 / 原文证据 / 本项目实验 / 判定标准 / 状态）见
> [`docs/appendix-c-claims-evidence.md`](appendix-c-claims-evidence.md)；本表保留早期四列形式，
> 状态与 Word 终稿一致。

| # | 主张来源与项目检验版本 | 判定实验 | 本复现证据 | 状态 |
|---|---|---|---|---|
| A | 论文总体声称 TabM 是更强的 MLP 类表格模型；本项目在官方调优配置下检验 TabM(k=32) 是否优于普通 MLP | 同数据集、各自采用官方调优配置，TabM(k=32) 与 MLP 各 15 个同号种子，逐种子配对；主比较不是同骨干单变量实验 | california：0.4414 vs 0.4931，**15/15 全胜**，配对差 +0.0517，t=45.9，RMSE 低 10.48%；churn：0.8613 vs 0.8552，**15/15 全胜**，t=8.0 → `results/raw/tabm__*.json`、`mlp__*.json` | **已完成，在官方配置口径下支持** |
| B1 | 论文声称参数量**远小于** k 个独立 MLP；本项目以 32 个官方普通 MLP 的总参数为分母 | 参数量对照（TabM 固定其余配置只改 k）+ 与"32×官方普通 MLP"的总参数比较 | TabM k=32 为 438,688（california）/ 194,112（churn）；32 个官方普通 MLP 为 1,457,696 / 91,058,240，即 TabM 占 **30.1% / 0.21%**。该分母不是 32 个 TabM k=1 | **已完成，支持** |
| B2 | 本项目另提的更强推论：训练**时间**是否接近单个 MLP；原论文只称其比独立训练 k 个模型更高效 | 同一 CPU 亲和性掩码下实测每种子训练耗时 | california 59.6 min vs MLP 0.41 min（**≈145×**，不通过）；churn 1.85 min vs 0.68 min（**≈2.73×**，低于 3×阈值） | **作为跨任务一般主张不支持：churn 单点通过，california 不通过** |
| C | TabM 与 GBDT **竞争**（california 输、churn 持平） | 同数据集 CatBoost 复跑（照搬 `tabular-dl-tabr` 官方配置，15 种子） | california：TabM 0.4414 vs CatBoost 0.4294，**0/15 种子胜**（t=38.4）；churn：0.8613 vs 0.8582，**14/15 胜**（t=5.70）→ `results/raw/catboost__*.json` | **部分支持**（方向与 Table 18 一致：california 0/15 胜、churn 14/15 胜；XGBoost/LightGBM 未测） |
| D | 原论文 §5.3 观察到性能依赖 k、过大 k 可能有害且最佳 k 随结构变化；本项目在 k∈{1,8,32} 上检验均值改善与边际收益递减 | k 消融（固定其余超参，各 15 种子） | california：k=1 0.4920 → k=8 0.4578 → k=32 0.4414，两段均 **15/15 逐种子单调改善**，k1→8 降 0.0342、k8→k32 再降 0.0164（边际收益递减）；churn：0.8535 → 0.8602 → 0.8613，k1→8 15/15 改善，k8→k32 均值仅 +0.0011（逐种子 8/15 改善、4 平、3 降，**饱和**） | **本项目两套固定配置的局部判据得到支持；不外推为所有结构的普遍规律** |
| E | 多个预测"单独弱、集体强" | k=1 时 TabM 退化为单模型，与 MLP 直接比较 | california k=1 0.4920 ≈ MLP 0.4931（差 −0.0011、10/15 胜，噪声内）；churn k=1 0.8535 ≈ MLP 0.8552（差 −0.0017、4/15 胜）；k 提到 32 后 california 变为 0.4414 | **证据不足**（需同一 k=32 模型内各成员单独预测与平均预测的对比；本文未直接检验，见终稿 §3.1 表 1 注） |

## 四、为什么对标 "Single model" 列而不是 "Ensemble" 列

Table 18 的两列含义不同：

- **Single model**：一次训练得到的一个模型（TabM 的 k 个子模型已内含在这一次训练里）；
- **Ensemble**：把 5 个**独立训练**的模型平均。

我们的复现对象是"用一次训练获得集成效果"，因此对标 Single model 列；
Ensemble 列只作为**上界参照**，用于衡量 TabM 距离"真·5 模型集成"还差多少（主张 B）。
