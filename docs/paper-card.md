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
| 核心思想 | 用一个 MLP backbone 加 **k 组独立参数**（batch-wise 的"隐式集成"），一次前向得到 k 个预测，训练时每个子模型只见自己那份 batch | §3.2 |
| 参数量 | 相对普通 MLP 约增加 k×（backbone 由 k 个 batch 共享，参数不乘 k） | §3.2、附录 B |
| 关键超参 | `k`（默认 32）、`n_blocks`、`d_block`、`dropout`、`lr`、`weight_decay` | `paper/exp/*/*.toml` |
| 评价指标 | 回归 RMSE↓、分类 Accuracy↑（TabReD 8 个数据集用 ROC-AUC） | 附录 D.2 |
| 上游代码 | https://github.com/yandex-research/tabm ，Apache-2.0，固定 `b53fd7cf` | 仓库 |
| 数据 | 78 个数据集打包为 `data.tar`（HF `rototoHF/tabm-data`），SHA-256 `d8038250…485d` | `paper/data` |
| 论文主表 | 附录 E **Table 18**（分 Single model / Ensemble 两列展开每个数据集） | 附录 E |
| 对照数值（本复现对标） | california：MLP 0.4948±0.0058、**TabM 0.4414±0.0012**、CatBoost 0.4294±0.0012；churn：MLP 0.8553±0.0029、**TabM 0.8605±0.0016**、CatBoost 0.8582±0.0017 | Table 18 |
| 重要限度 | TabM 在 california **输给** CatBoost/XGBoost/LightGBM，在 churn 与 XGBoost 持平 | Table 18 |
| 随机性 | 多数数据集 15 个种子，报 mean ± std | 附录 D.2 |
| 调参预算 | (A) 100 / (B) 50 / (C) 25 trials | 附录 D.1 |

## 二、方法流程图

```mermaid
flowchart TD
    A[表格数据<br/>数值特征 + 类别特征] --> B[预处理<br/>数值: QuantileTransformer noised<br/>类别: ordinal 编码]
    B --> C{第 i 个子模型<br/>i = 1..k}
    C --> D[共享 backbone<br/>Linear → N × Block → Linear<br/>Block = Linear-ReLU-Dropout]
    C --> E[独立参数<br/>每子模型一套权重]
    D --> F[预测 y_i]
    E --> F
    F --> G[训练: 每个子模型只见<br/>自己那份 batch 的样本]
    G --> H[推理: 平均 k 个预测<br/>ŷ = mean y_i]
    H --> I[评价<br/>回归 RMSE / 分类 Accuracy]
    style C fill:#eef3fa
    style H fill:#eef3fa
```

要点：**共享的是结构与大部分参数，独立的是"每个子模型的权重副本"**；
训练时用 batch 切分让不同子模型看到不同样本，从而制造多样性；
推理时对 k 个输出取平均，等价于 k 个模型的集成但只做一次前向。

## 三、主张—证据映射

| # | 论文主张 | 判定实验 | 本复现证据 | 状态 |
|---|---|---|---|---|
| A | TabM 显著优于**同 backbone 的普通 MLP** | 同数据集、同调参配置下 TabM(k=32) 与 MLP(k=1) 的 15 种子 mean±std 对比 | california / churn 各 15 种子复跑结果 → `results/raw/tabm__*.json`、`mlp__*.json` | 待 E2/E3 完成后判定 |
| B | TabM 以**接近单模型的参数与时间成本**逼近 k 个独立模型的集成 | ①参数量对照（TabM 438,688 vs 5×MLP）；②TabM 与 MLP×5 集成的分数差 | `docs/environment.md` §七 参数与耗时；`bin/ensemble.py` 组合 5 个 MLP 的 `predictions.npz` | 待 E2/E3 完成后判定 |
| C | TabM 与 GBDT **竞争**（california 输、churn 持平） | 需同数据集的 CatBoost/XGBoost 复跑 | **无**：上游 `exp/` 不含 GBDT 实现 | 无法独立验证，仅引用论文数值（差异 D2） |
| D | k 越大越好，但收益递减 | k ∈ {8, 32} 消融 | 复用官方配置改 `[model].k` → `scripts/run_eval.py --k 8` | 待 E4 |

## 四、为什么对标 "Single model" 列而不是 "Ensemble" 列

Table 18 的两列含义不同：

- **Single model**：一次训练得到的一个模型（TabM 的 k 个子模型已内含在这一次训练里）；
- **Ensemble**：把 5 个**独立训练**的模型平均。

我们的复现对象是"用一次训练获得集成效果"，因此对标 Single model 列；
Ensemble 列只作为**上界参照**，用于衡量 TabM 距离"真·5 模型集成"还差多少（主张 B）。
