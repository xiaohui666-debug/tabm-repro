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
| 核心思想 | 一个 MLP backbone（k 个 batch 共享）加 **每个子模型一套轻量 adapter**（per-submodel 的小权重），一次前向得到 k 个预测；训练时每个子模型只看自己那份 batch | §3.2 |
| 参数量 | **远小于 k 个独立 MLP**，具体倍数取决于配置。本机实测（同一配置只改 `k`）：k=1/8/32 → 326,809 / 352,072 / 438,688 参数，即 k 增 32 倍参数只涨 **34%**；而 32 个独立 MLP 需 1,457,696（california），是 TabM k=32 的 **3.3 倍** | §3.2、附录 B；`results/raw/tabm__california__k*.json` |
| 关键超参 | `k`（默认 32）、`n_blocks`、`d_block`、`dropout`、`lr`、`weight_decay` | `paper/exp/*/*.toml` |
| 评价指标 | 回归 RMSE↓、分类 Accuracy↑（TabReD 8 个数据集用 ROC-AUC） | 附录 D.2 |
| 上游代码 | https://github.com/yandex-research/tabm ，Apache-2.0，固定 `b53fd7cf` | 仓库 |
| 数据 | 论文共 **46 个数据集**（38 个主基准 + 8 个 TabReD）；`data.tar`（HF `rototoHF/tabm-data`）打包 38 个主基准、解压 78 个目录（含调参试验编号副本），SHA-256 `d8038250…485d` | `paper/data` |
| 论文主表 | 附录 E **Table 18**（分 Single model / Ensemble 两列展开每个数据集） | 附录 E |
| 对照数值（本复现对标） | california：MLP 0.4948±0.0058、**TabM 0.4414±0.0012**、CatBoost 0.4294±0.0012；churn：MLP 0.8553±0.0029、**TabM 0.8605±0.0016**、CatBoost 0.8582±0.0017 | Table 18 |
| 重要限度 | TabM 在 california **输给** CatBoost/XGBoost/LightGBM，在 churn 与 XGBoost 持平；本复现已补测 CatBoost，复现了该方向（california 0/15 种子胜，churn 14/15 胜） | Table 18、`results/raw/catboost__*.json` |
| 随机性 | 多数数据集 15 个种子，报 mean ± std | 附录 D.2 |
| 调参预算 | (A) 100 / (B) 50 / (C) 25 trials | 附录 D.1 |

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
增长极慢（k=1→32 只涨 34%），而不是"参数乘 k"；
训练时用 batch 切分让不同子模型看到不同样本，从而制造多样性；
推理时对 k 个输出取平均，等价于 k 个模型的集成但只做一次前向。

> 早期版本的事实卡写成"k 组独立参数 / 每子模型一套完整权重 / 参数量约增加 k×"，
> 与本机实测（k 从 1 到 32，参数只从 32.7 万涨到 43.9 万）直接矛盾，已按论文 §3.2
> 的 adapter 结构改正。这条错误若留在报告里，答辩时会被一句"参数量对不上"问倒。

## 三、主张—证据映射

| # | 论文主张 | 判定实验 | 本复现证据 | 状态 |
|---|---|---|---|---|
| A | TabM 显著优于**同 backbone 的普通 MLP** | 同数据集、同一套官方调参配置，TabM(k=32) 与 MLP 各 15 个同号种子，逐种子配对 | california：0.4414 vs 0.4931，**15/15 全胜**，配对差 +0.0517，t=45.9，RMSE 低 10.48%；churn：0.8613 vs 0.8552，**15/15 全胜**，t=8.0 → `results/raw/tabm__*.json`、`mlp__*.json` | **已完成，支持** |
| B1 | 参数量**远小于** k 个独立 MLP | 参数量对照（同配置只改 k）+ 与"32×MLP"的总参数比较 | TabM k=32 为 438,688（california）/ 194,112（churn）；32 个独立 MLP 为 1,457,696 / 91,058,240，即 TabM 只占 **31% / 0.21%** | **已完成，支持** |
| B2 | 训练**时间**接近单模型 | 同一 CPU 亲和性掩码下实测每种子训练耗时 | california 59.6 min vs MLP 0.41 min（**≈145×**）；churn 1.85 min vs 0.68 min（**≈2.7×**） | **已完成，不支持**（时间并不接近，详见差异 D19） |
| C | TabM 与 GBDT **竞争**（california 输、churn 持平） | 同数据集 CatBoost 复跑（照搬 `tabular-dl-tabr` 官方配置，15 种子） | california：TabM 0.4414 vs CatBoost 0.4294，**0/15 种子胜**（t=38.4）；churn：0.8613 vs 0.8582，**14/15 胜**（t=5.70）→ `results/raw/catboost__*.json` | **已完成，支持**（方向与 Table 18 一致；XGBoost/LightGBM 未测） |
| D | k 越大越好，但**收益递减** | k ∈ {1, 8, 32} 消融（固定其余超参，各 15 种子） | california：k=1 0.4920 → k=8 0.4578 → k=32 0.4414，两段均 **15/15 逐种子单调改善**，k1→8 降 0.0342、k8→k32 再降 0.0164（收益递减成立）；churn：0.8535 → 0.8602 → 0.8613，k1→8 15/15 改善，k8→k32 均值仅 +0.0011（逐种子 8/15 改善、4 平、3 降，**饱和**） | **已完成，支持（饱和点随数据集不同）** |
| E | 多个预测"单独弱、集体强" | k=1 时 TabM 退化为单模型，与 MLP 直接比较 | california k=1 0.4920 ≈ MLP 0.4931（差 −0.0011、10/15 胜，噪声内）；churn k=1 0.8535 ≈ MLP 0.8552（差 −0.0017、4/15 胜）；k 提到 32 后 california 变为 0.4414 | **已完成，支持（本复现补充的证据）** |

## 四、为什么对标 "Single model" 列而不是 "Ensemble" 列

Table 18 的两列含义不同：

- **Single model**：一次训练得到的一个模型（TabM 的 k 个子模型已内含在这一次训练里）；
- **Ensemble**：把 5 个**独立训练**的模型平均。

我们的复现对象是"用一次训练获得集成效果"，因此对标 Single model 列；
Ensemble 列只作为**上界参照**，用于衡量 TabM 距离"真·5 模型集成"还差多少（主张 B）。
