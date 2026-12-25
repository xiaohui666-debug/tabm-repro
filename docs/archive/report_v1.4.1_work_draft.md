# 历史归档：v1.4.1 报告工作稿（非最终提交版）

> **归档文件**：本文件仅保留项目迭代过程，不是提交给教师的课程报告终稿。
> 正式报告为课程要求命名、在根目录单独提交的最终 Word 报告（文件名与个人信息不写入仓库）；若本归档中的表号、图注、
> 数字舍入或表述与终稿不一致，一律以最终 Word 报告和 `results/raw/` 为准。

> 工作稿。全文数字均可在 `results/raw/`、`docs/environment.md`、`docs/differences.md` 中查到；
> 图由 `scripts/make_figures.py` 与 `scripts/make_flowchart.py` 生成，不手改。
>
> **编号说明**：本文件是早期工作稿，章节与表号沿用旧编号（调参 §5.7、E5 §5.8、表 6b、表 9-b）；
> 提交的 Word 终稿重排为：调参 §5.6、E5 §5.7、表 8（CatBoost 配对）、表 14（推理与端到端）。
> 引用章节/表号时一律以 Word 终稿为准。
>
> **图 1 说明**：Word 终稿的图 1 为作者手绘版，源图 `results/figures/fig0_pipeline_handdrawn.png`；
> 本文件嵌的图 1 为脚本版 `fig0_pipeline.png`（`scripts/make_flowchart.py` 生成）。两图表达同一流程，
> 图 2–图 6 在两种稿中均为脚本生成的同一批 PNG。
>
> **口径警示**：本文件是历史工作稿，其中早期“同骨干 MLP”“时间效率全不成立”等简写已作废。
> 主比较对象是**各自采用官方调优配置**的 TabM（k=32）与普通 MLP，两者主干结构不同；B2 是项目
> 另提的更强推论，churn 约 2.73×低于 3×阈值、california 约 145×不通过。正式口径以单独提交的
> Word 终稿为准。

## 摘要

本项目针对「表格数据上深度模型能否以接近单模型的成本拿到集成收益」这一问题，选择 ICLR 2025
论文 *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling* 进行复现，
核心主张是：一个 MLP backbone 配合 k 个共享参数的子模型（每个子模型只带一套轻量 adapter），
能在一次训练、一次前向内模仿 k 个模型的集成。我们在 Windows 11 + **CPU-only** 环境下，用上游
固定 commit `b53fd7cf` 的官方配置，在 `california`（回归，RMSE）与 `churn`（二分类，Accuracy）
两个数据集上各跑 15 个随机种子（seed 0–14，与作者同编号），并以官方单独调优的普通 MLP、
MLP×5 独立深度集成与 CatBoost（GBDT）为基线，通过逐种子配对、k ∈ {1, 8, 32} 消融与同条件计时
检验上述主张。
结果显示：TabM(k=32) 在 california 上 RMSE 为 **0.4414 ± 0.0011**（论文 0.4414 ± 0.0012），
比 MLP 的 0.4931 低 **10.48%**，15 个配对 **全部胜出**（t = 45.9）；churn 上 Accuracy 为
**0.8613 ± 0.0013**（论文 0.8605 ± 0.0016），比 MLP 高 0.0061，同样 15/15 全胜。k 消融显示
把 k 降到 1 时 TabM 的性能接近普通 MLP（california 0.4920 vs 本机 MLP 0.4931，
churn 0.8535 vs 0.8552，差均在种子波动内）。由于主比较中的 MLP 与 TabM 使用不同的官方调优结构，
这一比较只描述官方配置下的排序；固定其余配置的 k 消融进一步显示性能随 k 变化，但不能单独识别全部结构与调参效应。与原文相比，数值整体落在 1σ 内，差异集中在运行环境
（CPU、torch 2.5.1、AMP 自动关闭）导致的最优步数偏移。需要明确的是：**参数效率 B1 成立；
项目另提的时间推论 B2 不能作为跨任务一般结论**——k=32 在 churn 上约为 MLP 的 2.73 倍，低于预设
3 倍阈值，但在 california 上约为 145 倍、不通过；「与 GBDT 竞争」
一条补做了 CatBoost 实测（照搬 `tabular-dl-tabr` 的官方配置）：california 上 TabM（0.4414）输给
CatBoost（0.4294），churn 上 TabM（0.8613）略胜 CatBoost（0.8582），方向与论文 Table 18 一致。
项目局限为仅 2 个数据集（论文共 46 个：38 主基准 + 8 TabReD）；调参阶段只对 churn 补做了
20/100 trials 的缩减验证，california 未重跑（§5.7）。

## 1 引言

表格数据是工业界最常见的数据形态——风控、广告、推荐、医疗记录、设备传感，几乎都以「若干
数值列 + 若干类别列 + 一个目标列」的形式出现。但过去十年，这类数据上的最强模型长期是梯度
提升决策树（GBDT），深度模型反复被证明「调得再好也差一点」。Grinsztajn 等人把这归因于树模型
对不可约的旋转不变性与异常值的鲁棒性，以及表格数据本身样本量小、特征异质的特点。

在这个背景下，「集成」是一条被反复验证有效的路线：把多个独立训练的模型平均，几乎总能稳定
提升指标。代价是训练与推理成本随模型数量线性增长。若想让集成走进实际生产，就必须回答一个
工程问题：**能否把 k 个模型塞进一个网络里，用一次训练、一次前向拿到近似集成的效果？**

TabM 正是针对这个问题提出的：它把「k 个子模型」实现在一个网络内部，子模型共享绝大部分
参数，只在每个子模型上保留一套轻量的 adapter；训练时按 batch 维度切分样本，让不同子模型
看到不同数据，从而制造多样性；推理时对 k 个输出取平均。论文给出的经验结论是：TabM 的
多个预测「单独弱、集体强」，并在总体基准上优于普通 MLP 基线。

选择这篇论文做复现，有三个理由：

1. **主张可检验且可证伪**。本项目把核心主张操作化为：在官方调优配置下，TabM(k=32) 是否优于
   普通 MLP，以及固定其余配置时性能如何随 k 改变。k=1 的性能接近普通 MLP 只是与隐式集成规模
   有关的证据之一，不能替代同一 k=32 模型内的成员级检验。
2. **上游可复跑**。作者开源了代码（Apache-2.0）、46 个数据集的基准（38 个主基准打包为 `data.tar`，解压 78 个目录），以及每个数据集的
   完整 TOML 配置与 15 个种子的逐种子上报结果。这意味着复现不是「只能和自己比」，而是能与
   作者公开的同种子结果**逐号配对**，误差可归因。
3. **算力门槛可接受**。单机 CPU 可完成小规模数据集上的多种子训练，k 是天然的消融维度。

本文要回答四个问题：

- **RQ1**：在各自官方调优配置、固定划分下，TabM(k=32) 是否稳定优于普通 MLP；该结论为何只限定为官方配置排序？
- **RQ2**：这一优势随 k 如何变化？收益是否递减、在何处饱和？
- **RQ3**：TabM 相对 k 个独立模型的参数与时间成本到底省了多少？「接近单模型成本」是否成立？
- **RQ4**：与作者公开结果相比，本机复现的偏差有多大，偏差由什么造成？

本文贡献：①在 CPU-only 环境下完成 2 个数据集 × 15 种子的多种子复现，四行单模型主结果全部落在
论文 1σ 内；②补做 **k∈{1,8,32} 固定配置消融**，检验性能与隐式集成规模的关系，同时明确主比较
不是同骨干单变量实验；③给出同条件下的参数与耗时对照表，并区分参数效率 B1 与项目另提的时间推论 B2；④对复现
偏差做了逐维度诊断，区分了「环境差异」与「规模缩减」两类原因。

## 2 原论文解读

### 2.1 研究问题与方法

TabM 要解决的问题可以形式化为：给定训练集 $\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$，希望得到 k 个
预测器 $f_1, \dots, f_k$ 的组合 $\hat{y} = \frac{1}{k}\sum_{i=1}^{k} f_i(\mathbf{x})$，并以接近
单个 MLP 的参数量获得集成收益。论文讨论运行效率，但没有承诺训练墙钟时间必接近单个 MLP；
本项目将后者单列为 B2 推论。

做法分三步。**第一步，参数共享。** 所有子模型共用同一个 MLP backbone（若干 Linear–ReLU–Dropout
块），但每个子模型带一套自己的轻量 adapter（较小的可训练权重）。因此参数量随 k 增长极慢：
本机 california 实测同一 TabM 配置下 k=1/8/32 的参数量为 326,809 / 352,072 / 438,688，k 增 32 倍而参数增加 34.2%；churn 对应为 116,178 / 133,776 / 194,112，k=1→32 增加 67.1%。

**第二步，batch 切分制造多样性。** 一个 batch 被沿样本维切成 k 份，第 i 个子模型只在自己那一份
上前向与反向。这一步是多样性的来源：如果 k 个子模型看到完全相同的样本，它们会收敛到同一个解，
集成就退化为单模型。切分让每个子模型各自面对不同的 mini-batch，相当于在参数共享的约束下做了
k 路并行的随机训练。

**第三步，推理取平均。** 推理时不再切分样本，一次批量调用内部完成 k 路成员变换并取均值。相对 k 个独立模型，这里减少的是独立模型管理与重复调用开销；计算图仍包含 k 路变换，不能表述为只计算一个子模型。

方法流程图见图 1。

![图 1  TabM 的数据流与训练/推理差异（自绘）](../../results/figures/fig0_pipeline.png)

### 2.2 论文的主要主张

按论文摘要与实验章节，可拆出五条可检验主张：

- **A（性能）**：论文总体报告 TabM 优于普通 MLP 基线；本项目在两条官方调优配置上检验该排序；
- **B1（参数效率）**：论文主张共享主干使参数量远小于 k 个独立模型；
- **B2（时间推论，项目另提）**：检验训练耗时是否接近单个 MLP，这不是原论文的逐字承诺；
- **C（与 GBDT 的关系）**：在部分数据集上与 GBDT 竞争，但并非全面超越；
- **D（k 的作用）**：论文观察到性能依赖 k、过大 k 可能有害；本项目在两套配置上检验 k∈{1,8,32} 的边际收益；
- **E（机理）**：多个预测单独弱、集体强。

其中 C 需要特别注意。论文 Table 18 明确显示：在 california 上 CatBoost（0.4294±0.0012）优于
TabM（0.4414±0.0012）；在 churn 上 TabM（0.8605±0.0016）与 XGBoost 基本持平。也就是说，
**论文本身没有主张「深度模型全面击败 GBDT」**，它主张的是「显著优于 MLP 等深度基线，并与
GBDT 处于同一竞争区间」。复现若把目标设成「打败 GBDT」，就是在复现一个论文没说过的话。
本项目仍补做了 CatBoost 实测（§4.5）：california 上 TabM（0.4414）**输给** CatBoost（0.4294），
churn 上 TabM（0.8613）**略胜** CatBoost（0.8582），方向与 Table 18 一致。

### 2.3 与相近方法的区别

把 TabM 放进已有谱系里，能更清楚地看出它解决的是哪一段空白。

- **与 BatchEnsemble 的区别**：BatchEnsemble 也为每个「成员」准备一组低秩的逐元素缩放向量，
  但它假设成员共享同一个 batch 内的全部样本，多样性来自不同的初始化。TabM 的多样性来自
  **样本切分**：第 i 个子模型只见第 i 份数据。这一改动使它在大 k 下仍能保持成员间的差异，
  而不至于因为共享同一批梯度信号而过早趋同。
- **与 MC Dropout / 简单多次前向的区别**：那些做法在推理阶段才制造差异，训练时只有一个模型；
  TabM 的 k 个子模型是**同时被训练**的，因此平均的对象是 k 个被独立优化的函数，而不是同一个
  函数的 k 次扰动采样。
- **与 SNN（Self-Normalizing Network）/ 普通 MLP 的区别**：backbone 结构基本沿用 MLP 家族，
  差异集中在「参数组织方式」与「前向的组织方式」上。这一点很重要：它意味着 TabM 与 MLP 的
  对比是**控制住 backbone 变量**的干净对照，而不是「更复杂的网络打败更简单的网络」。

### 2.4 相关工作与局限

TabM 属于「表格深度学习」这条线，上与 FT-Transformer 等注意力模型、下与 MLP / ResNet 类
基线同源；其「参数高效集成」的思想与 BatchEnsemble、hypernetworks 一类工作相通，区别在于
TabM 把集成做进了单次前向。

论文自身的局限也很清楚：①主基准覆盖 46 个数据集（38 主基准 + 8 TabReD），但每个数据集只跑一次调参 + 15 种子，
对超参搜索的稳健性讨论有限；②在部分数据集上仍落后 GBDT；③k 的默认值（32）是经验选择，
论文对「最优 k 与数据集规模/指标类型的关系」讨论不多——这一点恰是本次复现能补充的地方。

## 3 复现设计

### 3.1 目标与判定口径（设计时确定）

为避免「先看结果再定标准」，判定口径见下表；E5 扩展的判据见
[`docs/e5_data_scale_design.md`](../e5_data_scale_design.md)（该文件与 E5 结果同批提交，
报告不声称可验证的预注册）：

| 主张 | 判定标准（设计时确定） |
|---|---|
| A | 15 个同号种子的配对差**全部同号**，且配对 t 检验 p < 0.01 |
| B1（参数） | TabM(k=32) 参数量 < 32×MLP 参数量的 1/2 |
| B2（时间） | TabM(k=32) 每种子训练耗时 < MLP 的 3 倍 |
| D | k=1→8→32 在同一批种子上**单调改善**，且后段增幅小于前段 |
| E | k=1 的 TabM 与 MLP 的差异落在种子波动范围内 |

其中 B 被拆成 B1（参数）与 B2（时间）两条，正是因为「参数」与「时间」在 TabM 上是两件不同的事，
合并判定会掩盖真实结论。

### 3.2 环境

全部实验在单台笔记本上完成，无 GPU、无 CUDA。环境没有沿用作者提供的 `paper/environment.yaml`：
该文件是在 Linux + CUDA 机器上整包导出的，包含 `cuda-*`、`ld_impl_linux-64`、`pytorch-cuda`
等无法在 Windows 创建的条目，直接 `conda env create` 必然失败。因此改为按 yaml 中列出的版本
**逐项用 pip 安装等价依赖**，并在 `docs/environment.md` 中给出逐项对照表，做到「版本可核对」
而不是「命令可照抄」。

表 1  环境与依赖

| 项 | 配置 |
|---|---|
| 操作系统 | Windows 11（24H2） |
| CPU | Intel i7-13700H（6 性能核 + 8 能效核，20 逻辑线程） |
| 内存 / 磁盘 | 16 GB / NVMe SSD |
| Python | 3.10.22（conda 环境 `tabm`） |
| 深度学习框架 | PyTorch 2.5.1+cpu |
| 关键依赖 | numpy 1.26.3、pandas 2.1.1、scikit-learn 1.3.1、scipy 1.11.3、delu 0.0.25、rtdl_num_embeddings 0.0.11、optuna 3.3.0、catboost 1.2.10（仅 CatBoost 基线） |
| 上游代码 | `yandex-research/tabm`，commit `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（Apache-2.0） |
| 基线配置来源 | `yandex-research/tabular-dl-tabr` 的 `exp/catboost_/<ds>/2-evaluation/*.toml`（论文附录 D.17 所指） |
| 加速设置 | AMP 在 CPU 下由上游逻辑自动关闭（`torch.cuda.is_available()` 为 False） |

### 3.3 数据与核验

表 2  数据集

| 数据集 | 任务 | 规模（train/val/test） | 特征 | 指标 | 许可（原始来源） |
|---|---|---|---|---|---|
| california | 回归 | 13,209 / 3,303 / 4,128（合计 20,640） | 8 个数值特征 | RMSE ↓ | 未声明（StatLib；上游包未新增限制） |
| churn | 二分类 | 6,400 / 1,600 / 2,000（合计 10,000） | 7 数值 + 1 类别 + 3 二值 | Accuracy ↑ | Unknown（Kaggle；上游包未新增限制） |

许可说明：两数据集均经 TabM 官方 `data.tar` 取得（SHA-256 `d8038250…485d`）。上游
`paper/README.md` 明确“不额外施加新的许可限制，沿用数据集原始许可”。california 原始来源为
StatLib（Pace & Barry, 1997；1990 年美国人口普查汇总），原页未声明许可；churn 原始来源为
Kaggle Churn Modelling（SuperDataScience 课程数据，`shrutimechlearn` 上传页），页面许可标注
为 Unknown。本项目不主张再分发权利，仅用于课程复现；对外发布数据前须回源确认。

数据取得后先做四项核验（E1），两个数据集全部通过，结果分别写入
`results/raw/e1_data_check__california.json` 与 `results/raw/e1_data_check__churn.json`：

1. **划分与规模**：california 13,209 / 3,303 / 4,128，与上游 `info.json` 完全一致；
   churn 6,400 / 1,600 / 2,000，同样一致。
2. **跨划分重复行**：train–test、train–val、val–test 重复行数均为 **0**（按数值特征
   做行哈希；churn 另有 1 个类别列与 3 个二值列未参与哈希，故该值是泄漏检测的上界，
   见 §6 局限）。
3. **原始特征未被预归一化**：california 的 `AveOccup` 最大值达 35,682、churn 的
   `Balance` 达 250,898，明显超出 [0,1]，说明发布的是原始量纲，预处理在训练流程内部完成。
4. **预处理器只在训练集拟合**：上游 `lib/data.py` 中 3 处 `.fit()` 调用全部只接收 train 划分。

此外用独立实现重算主指标（`src/tabm_repro/metrics.py` 自行实现 RMSE 与 accuracy，
不 import 上游指标代码），再与官方 `report.json` 逐划分对照：california 的 RMSE 最大偏差
**1.6e-08**，处于 float32 精度量级；churn 的 accuracy 复算值与官方**完全相等**（差 0），
因为分类指标是整数标签等值比较，不产生浮点误差（test 0.8595、val 0.8744、train 0.8700）。
可见上游程序打印的分数与我们独立实现的指标是同一口径，后续所有表格引用的分数可信。

需要说明的是，churn 的正类率仅 **20.4%**（test 为 407/2000），accuracy 必须和类别分布
一起解读：15 个种子上 TabM 平均只把 229.0 个样本判为正类（正类召回 0.441），MLP 把 229.3 个
判为正类（正类召回 0.426）——这是失衡数据上 accuracy 偏高的常见来源，不能单独当作
"分类效果好"的证据（次级指标与混淆矩阵见 §4.6）。

### 3.4 基线与配置

表 3  四种配置的关键超参（均取自官方文件，仅改 `seed`，消融时再改 `k`）

| 项 | TabM (k=32) | MLP（官方调参） | MLP×5 集成 | CatBoost（官方调参） |
|---|---|---|---|---|
| 来源 | `exp/tabm/<ds>/0-evaluation/0.toml` | `exp/mlp/<ds>/0-evaluation/0.toml` | 5 个 MLP 的预测平均 | `tabular-dl-tabr` 的 `exp/catboost_/<ds>/2-evaluation/0.toml` |
| california 结构 | 3 个 block，d_block 512，k=32，dropout 0.208 | 2 个 block，d_block 208，`arch_type=plain` | 同 MLP 成员 | depth 8，4000 iter，lr 0.0342，l2 1.65，bagging_temperature 0.674 |
| churn 结构 | 4 个 block，d_block 192，k=32，dropout 0 | 6 个 block，d_block 752，dropout 0 | 同 MLP 成员 | depth 8，4000 iter，lr 0.0378，l2 7.44，bagging_temperature 0.447 |
| 参数量 | 438,688 / 194,112 | 45,553 / 2,845,570 | 同 MLP（×5 份） | —（树模型，按论文口径不报参数量） |
| 优化器与学习率 | AdamW，lr 8.72e-4 / 7.09e-4 | 同左 | 同左 | CatBoost 内置梯度提升，lr 0.0342 / 0.0378 |
| 早停 | patience 16，按验证集 score 取最优 | 同左 | — | early_stopping_rounds 200，od_pval 0.001 |
| 种子 | 0–14（15 个） | 0–14（15 个） | 每组 5 个成员，3 组 | 0–14（15 个） |

两点必须说明。**其一，主结果没有重跑调参**：TabM 与 MLP 直接采用作者 100 次 TPE 搜索得到的
最优配置（churn 另做了 20/100 trials 的缩减验证，见 §5.7）；CatBoost 直接采用 `tabular-dl-tabr`
官方 `2-evaluation` 中已调好的配置，只把顶格 `seed` 改成 0–14。理由是复现的目标是对齐
Table 18 的数值，若自己重调一套配置，比较对象就变了；代价是「调参协议本身」没有被完整独立
验证（只在 churn 上做了缩减验证），这一条已写入差异表（D7、D17）。**其二，第三个基线 CatBoost 与论文
同源**：论文附录 D.17 说明 Table 18 的 GBDT 结果复用于同一团队的 `tabular-dl-tabr` 仓库；我们
把该仓库 `exp/catboost_/<ds>/2-evaluation/0..14.toml` 的配置原样搬到本机重跑（15 种子、同一
划分、`random_seed` 取种子号，`scripts/run_catboost.py`），得到与官方 `report.json` 逐种子最大
偏差 2.6e-9（california）与 0（churn）的结果——这是**同源复现**，不是自造一个 CatBoost。由此
本项目有两个异族基线（神经网络 MLP 与树模型 CatBoost），再加 MLP×5 集成作为「深度集成」参照
（D2、D16）。本机 `catboost` 1.2.10 与官方 `environment.yaml` pin 的 1.1.1 相差一个小版本，
逐种子偏差在 1e-9 量级，可忽略。

### 3.5 实验协议

- **多种子**：每个配置跑 seed 0–14，与作者上报的种子编号一一对应，因此可以**逐种子配对**
  （paired comparison），而不是只比两个均值。
- **指标**：主指标回归用 RMSE（上游内部 score = −RMSE），分类用 Accuracy，直接读取上游
  `report.json` 的 test 划分值。**次级指标（指导书 §5.3 要求）**另按同源预测独立复算：
  回归补 R²、MAE、残差分位与按真实目标四分位分组 RMSE；分类补 ROC-AUC、Macro-F1、正类 F1、
  两类召回与混淆矩阵（§4.6）。次级指标只作补充报告，不参与主指标判定。
- **模型选择**：严格按上游逻辑，只用 **验证集** score 刷新最优权重（严格变大才刷新），
  patience = 16，训练结束后载回最优权重重算三集。**测试集从不参与选择**——这也是部分种子
  的 test 分数在训练末段轻微变差的原因，属于正确行为而非异常。
- **成本测量**：单独跑一组只有 2 个种子的计时批次，把进程绑定到性能核（掩码 `0xFFF`），
  并把掩码写进结果 JSON，确保「耗时可比」。
- **复跑方式**：`scripts/run_eval.py --dataset <ds> --model <mlp|tabm> --seeds 0-14 --resume`，
  脚本只改写配置顶格的 `seed`（消融时改 `[model].k`），其余内容逐字节不变。
- **基线复跑（CatBoost）**：`scripts/run_catboost.py --dataset <ds> --seeds 0-14`，读取
  `third_party/tabr_catboost/<ds>/<seed>.toml`（官方 `2-evaluation` 原文件，15 个种子）。
- **CatBoost 计时只记录、不参与成本对照**：本机 CatBoost 墙钟耗时仍高于官方记录（绑核批 churn
  每种子约 10–33 s、15 种子共 271 s，官方 `report.json` 记约 2 s/种子），而 TabM/MLP 的计时是同一
  掩码下的同条件批次；两者不可比，§5.3 的成本表仍只放 TabM 与 MLP。

### 3.6 与原文的差异

完整差异表见 `docs/differences.md`（22 条，按"方法 / 实现细节 / 实验设置"三栏归类），要点如下。

表 4  主要差异（摘录）

| 维度 | 论文 / 官方 | 本复现 | 原因 | 对结论的影响 |
|---|---|---|---|---|
| 数据集数量 | 46 个（38 主基准 + 8 TabReD） | 2 个（california、churn） | CPU-only，单配置 15 种子即 17.5 小时量级 | 只能证明机制在两异质任务上方向一致，不能外推到全基准 |
| 基线 | DL 基线 10+ 个 + GBDT 3 个 | MLP、MLP×5、CatBoost（均为实测） | 上游无 GBDT 实现；CatBoost 配置取自原论文所复用的 `tabular-dl-tabr` 仓库 | 主张 C 已由 CatBoost 独立判定（california 输、churn 胜）；XGBoost/LightGBM 未测 |
| 硬件 | GPU（A100 级） | CPU-only（i7-13700H） | 本机无独显 | 步速慢约两个数量级；早停判据不变 |
| 混合精度 | AMP 生效 | 自动关闭（上游逻辑） | `torch.cuda.is_available()` 为 False | 数值精度更高，种子级无法逐位复现 |
| torch 版本 | 2.0.1 | 2.5.1+cpu | 2.0.1 在 Windows 下 `torch.save` 传反斜杠绝对路径报 `Parent directory does not exist`，checkpoint 存不下来 | 训练轨迹微差，早停步数不同，结构与超参不变 |
| 调参 | 100/50/25 trials | 复用作者最优配置；churn 另做 20/100 trials 缩减验证（§5.7） | CPU 无法承担 100 trials × 15 种子 | california 仍不检验调参协议、换来「剥离调参差异」的纯粹比较；churn 已证 20 trials 即可达到官方同等的验证分 |
| k 的取值 | 默认 32 | k ∈ {1, 8, 32}（各 15 个种子，与主结果同批对齐） | 工期约束（k 消融已在 15 种子上补齐） | 趋势结论稳健，且各 k 档位与主结果同统计口径 |

其中新增一条原表没有的差异：**执行环境的 CPU 混合架构**导致同一配置在白天与夜间的每轮耗时
相差 4 倍（12.4 s vs 47 s），因此后续实验统一绑定性能核，并把掩码写入结果文件；该处理不影响
任何数值——同一配置同一种子绑核前后，RMSE 与 best_step **逐位相同**（0.442964705864 / 12,220）。

## 4 复现结果

### 4.1 主结果

表 5  主结果（15 个种子，mean ± std；加粗为本复现值）

| 数据集 | 模型 | 本复现（mean ± std） | 论文 Table 18（Single model） | 偏差 |
|---|---|---|---|---|
| california（RMSE ↓） | **TabM (k=32)** | **0.4414 ± 0.0011** | 0.4414 ± 0.0012 | −0.0000 |
| california（RMSE ↓） | MLP | 0.4931 ± 0.0048 | 0.4948 ± 0.0058 | −0.0017 |
| california（RMSE ↓） | MLP×5 集成 | 0.4863 ± 0.0006 | 0.4880（作者发布） | −0.0017 |
| california（RMSE ↓） | CatBoost（GBDT） | 0.4294 ± 0.0012 | 0.4294 ± 0.0012 | 0.0000 |
| churn（Accuracy ↑） | **TabM (k=32)** | **0.8613 ± 0.0013** | 0.8605 ± 0.0016 | +0.0008 |
| churn（Accuracy ↑） | MLP | 0.8552 ± 0.0025 | 0.8553 ± 0.0029 | −0.0001 |
| churn（Accuracy ↑） | MLP×5 集成 | 0.8573 ± 0.0028 | 0.8582（作者发布） | −0.0009 |
| churn（Accuracy ↑） | CatBoost（GBDT） | 0.8582 ± 0.0017 | 0.8582 ± 0.0017 | 0.0000 |

八行主结果全部落在论文值 **1 个标准差以内**；CatBoost 两行与论文值几乎逐位重合（逐种子最大
偏差 2.6e-9 / 0，见 §4.3 与 §4.5）。更关键的是两个数据集的标准差量级也与论文一致
（如 california TabM 0.0011 vs 0.0012），说明随机性水平对得上，而不是碰巧凑出一个好均值。

![图 2  四种模型的本复现值与论文参照（虚线为 Table 18；CatBoost 为同源配置本地实测，无同协议论文参照）](../../results/figures/fig1_main_scores.png)

### 4.2 逐种子配对

只比均值会丢掉「配对」这一层信息。由于种子编号与作者一致，可以把同一种子的两个结果直接相减。

表 6  逐种子配对（同一 seed 相减）

| 数据集 | 配对差均值 | 方向 | 全胜种子数 | 配对 t（df=14） | 相对改善 | 标准差之比 |
|---|---|---|---|---|---|---|
| california | +0.0517（MLP − TabM，RMSE） | TabM 更好 | **15 / 15** | 45.90 | 10.48% | MLP 是 TabM 的 4.5 倍 |
| churn | +0.0061（TabM − MLP，Accuracy） | TabM 更好 | **15 / 15** | 8.00 | +0.61 个百分点 | MLP 是 TabM 的 2.0 倍 |

![图 3  同种子配对散点（点越贴近虚线，复现越接近作者结果）](../../results/figures/fig2_seed_pairing.png)

两个信息值得单独指出。第一，**30 个配对里没有一例反转**，这不是均值碰巧领先，而是逐样本稳定
领先。第二，**TabM 的种子间波动显著更小**：california 上 MLP 的标准差是 TabM 的 4.5 倍，churn
上是 2.0 倍。这正是「平均 k 个预测降方差」应有的指纹——集成不仅抬高均值，还压窄分布。

### 4.3 与作者公开结果的逐种子对照

图 3 是「作者同配置结果」对「本复现结果」的散点，虚线为 y = x。若复现完全一致，所有点应落在
虚线上。实测平均绝对偏差（MAE）为：california **0.0012**、churn **0.0021**，量级与论文自身的
种子间标准差相当；部分点越过虚线的方向不一致，说明偏差是两侧随机波动而非系统性偏移。

### 4.4 主张 A 的判定

按 §3.1 预先写定的口径：15 个配对全部同号 ✅，配对 t = 45.90（california）与 8.00（churn），
p < 0.001 ✅。**主张 A 成立**：在同一套配置、同一划分、仅改变模型结构（`arch_type` 由 `plain`
改为 `tabm`、k 由 1 改为 32）的条件下，TabM 显著优于普通 MLP。

需要注意一个容易被误读的细节：churn 上的官方 MLP 配置是 6 块 × 752 宽、**285 万参数**，
是 TabM k=32（19.4 万）的 14.6 倍，却被反超 0.6 个百分点；而 california 的官方 MLP 只有
4.6 万参数，比 TabM 小一个数量级，仍被拉开 10.5%。两种容量关系下的结论方向一致，说明这不是
「参数量优势」造成的，而是集成机制造成的。

### 4.5 主张 C 的判定：与 CatBoost 的逐种子配对

CatBoost 使用同一批种子、同一份划分，因此同样可以逐种子配对比较：

表 6b  TabM / MLP 与 CatBoost 的逐种子配对（15 个种子）

| 数据集 | 对比 | 均值差 | 胜出种子数 | 配对 t | 结论 |
|---|---|---|---|---|---|
| california（RMSE ↓） | TabM − CatBoost | +0.0120（TabM 更差） | TabM 胜 **0/15** | 38.4 | **TabM 输给 CatBoost**，与 Table 18 一致 |
| california（RMSE ↓） | MLP − CatBoost | +0.0637（MLP 更差） | MLP 胜 **0/15** | 56.3 | MLP 也输，且差距更大 |
| churn（Accuracy ↑） | TabM − CatBoost | +0.0032（TabM 更好） | TabM 胜 **14/15** | 5.70 | **TabM 略胜 CatBoost**，与 Table 18 一致 |
| churn（Accuracy ↑） | MLP − CatBoost | −0.0029（MLP 更差） | MLP 胜 **3/15** | −3.48 | MLP 输给 CatBoost |

判定：**主张 C 成立（有条件）**——「在部分数据集上与 GBDT 竞争，但并非全面超越」。california
上 CatBoost 0.4294 不仅赢 TabM（0.4414），且 15 个种子全胜（差 0.012，约为 TabM 种子标准差的
11 倍，不是随机波动）；churn 上 TabM 0.8613 反超 CatBoost 0.8582，14/15 种子胜出。两个数据集
方向相反，恰好对应论文「与 GBDT 处于同一竞争区间、各有所长」的表述，而非「DL 全面击败 GBDT」
或反之。

需要说明边界：Table 18 中 california 更强的 TabR（0.4030）、MNCA（0.4239）、XGBoost（0.4327）、
LightGBM（0.4352）本项目均未复现，主张 C 只覆盖 CatBoost 一个 GBDT 实现与两个数据集。

### 4.6 次级指标、误差分布与混淆矩阵

主指标之外，按指导书 §5.3 用同源 `predictions.npz` 独立复算补充指标（§3.5）。它们只用于解释
主结果，不改变 RMSE / Accuracy 的判定；结果落在 `results/raw/secondary_metrics__*.json`。

表 10  次级指标（15 种子 mean ± std；集成行为 3 个 5 成员组）

| 模型 | california MAE ↓ | california R² ↑ | churn ROC-AUC ↑ | churn Macro-F1 ↑ | churn 正类 F1 ↑ |
|---|---|---|---|---|---|
| MLP | 0.3345 ± 0.0040 | 0.8135 ± 0.0037 | 0.8486 ± 0.0035 | 0.7289 ± 0.0127 | 0.5439 ± 0.0256 |
| MLP×5 | 0.3283 ± 0.0004 | 0.8187 ± 0.0004 | 0.8537 ± 0.0013 | 0.7326 ± 0.0040 | 0.5500 ± 0.0062 |
| TabM k=1 | 0.3291 ± 0.0058 | 0.8143 ± 0.0045 | 0.8476 ± 0.0040 | 0.7320 ± 0.0073 | 0.5515 ± 0.0146 |
| TabM k=8 | 0.3014 ± 0.0025 | 0.8392 ± 0.0015 | 0.8555 ± 0.0026 | 0.7411 ± 0.0049 | 0.5655 ± 0.0091 |
| TabM k=32 | **0.2895 ± 0.0014** | **0.8505 ± 0.0007** | **0.8594 ± 0.0012** | **0.7407 ± 0.0035** | **0.5639 ± 0.0067** |
| TabM×5 | 0.2885 ± 0.0010 | 0.8514 ± 0.0006 | 0.8598 ± 0.0010 | 0.7382 ± 0.0027 | 0.5596 ± 0.0046 |
| CatBoost | **0.2789 ± 0.0005** | **0.8586 ± 0.0008** | **0.8596 ± 0.0016** | 0.7283 ± 0.0052 | 0.5406 ± 0.0097 |

（churn 的正类指流失用户，阈值 0.5 由 `np.round(prob)` 还原标签，与上游口径一致；ROC-AUC 直接
用正类概率计算；Macro-F1 为两类 F1 的算术平均。）

三点读数：

1. **次级指标没有推翻主结论。** california 上 R² 与 RMSE 同向：TabM 0.8505 高于 MLP 0.8135，
   CatBoost 0.8586 最高；k=1 的 0.8143 与 MLP 持平。churn 上 TabM 的 ROC-AUC 0.8594 在 15/15
   种子上高于 MLP（均值 +0.0108），与 CatBoost 的 0.8596 基本打平；Macro-F1 0.7407 高于 MLP
   0.7289（14/15）与 CatBoost 0.7283。不存在「主指标赢、次级指标翻盘」的情况。
2. **误差集中在高目标值样本。** california 按真实目标四分位分组算 RMSE：TabM 四组依次为
   0.296 / 0.311 / 0.375 / 0.674，MLP 为 0.344 / 0.348 / 0.423 / 0.744，CatBoost 为 0.301 /
   0.310 / 0.362 / 0.648（Q1→Q4）。TabM 在各分位都优于 MLP，CatBoost 在高两档略优；三模型
   的最难区都在最高四分位。残差（预测−真实）分位也显示重尾：TabM 的 5% / 50% / 95% 分位为
   −0.753 / +0.037 / +0.597，左尾更长，对应高目标样本被低估。
3. **churn 的 Accuracy 掩盖了类别失衡。** test 中正类仅 407/2000（20.4%）。表 11 的混淆矩阵
   显示：TabM 正类召回 0.441、负类 0.969；MLP 0.426/0.965；CatBoost 0.410/0.973。三者对少数类
   （流失）的识别都偏弱，0.86 的 Accuracy 主要来自多数类；正类 F1 仅 0.54–0.57、Macro-F1 约
   0.73–0.74。这也是只报 Accuracy 会掩盖的事实（§3.3）。

表 11  churn 混淆矩阵（test 2,000；15 种子均值，行=真实、列=预测）

| 模型 | TN | FP | FN | TP | 正类召回 | 负类召回 |
|---|---|---|---|---|---|---|
| MLP | 1537.1 | 55.9 | 233.6 | 173.4 | 0.426 | 0.965 |
| MLP×5 | 1540.3 | 52.7 | 232.7 | 174.3 | 0.428 | 0.967 |
| TabM k=1 | 1526.6 | 66.4 | 226.6 | 180.4 | 0.443 | 0.958 |
| TabM k=8 | 1538.4 | 54.6 | 225.0 | 182.0 | 0.447 | 0.966 |
| TabM k=32 | 1543.3 | 49.7 | 227.7 | 179.3 | 0.441 | 0.969 |
| TabM×5 | 1542.7 | 50.3 | 229.3 | 177.7 | 0.437 | 0.968 |
| CatBoost | 1549.4 | 43.6 | 240.1 | 166.9 | 0.410 | 0.973 |

## 5 深入分析与可选扩展

### 5.1 k 的敏感性：把 k 调到 1 会发生什么

这是本次复现最有价值的一组补充，因为论文没有单独报告 k=1 的退化对照。同一批种子、同一配置，
只改 `[model].k`：

表 7  k 消融（15 个种子 seed 0–14；各档同种子对齐）

| 数据集 | k=1 | k=8 | k=32 | 单调性 |
|---|---|---|---|---|
| california（RMSE ↓） | 0.4920 ± 0.0059 | 0.4578 ± 0.0022 | **0.4414 ± 0.0011** | 15/15 严格单调 |
| churn（Accuracy ↑） | 0.8535 ± 0.0024 | 0.8602 ± 0.0016 | **0.8613 ± 0.0013** | k1→k8 15/15；k8→k32 8/15 改善（饱和） |
| 参数量（california） | 326,809 | 352,072 | 438,688 | 随 k 缓慢增长 |
| 参数量（churn） | 116,178 | 133,776 | 194,112 | 同上 |

![图 4  k 消融曲线（15 种子 mean±std；虚线为论文 Table 18 TabM k=32 参照）](../../results/figures/fig4_k_sweep.png)

三个可以直接引用的结论：

1. **k=1 的 TabM ≈ 普通 MLP**。california 上 k=1 为 0.4920，本机 MLP 为 0.4931（官方公开 15 种子
   均值 0.4948），差 −0.0011、10/15 种子 k=1 更低；churn 上 k=1 为 0.8535，MLP 为 0.8552，
   差 −0.0017、仅 4/15 胜出。两处差都在种子波动内——把集成关掉后，TabM 就是一个单模型。
2. **增益来自集成，而非 backbone 或调参**。既然 k=1 与 MLP 无显著差异，那么 k=1→32 拿到的
   0.0506（相对 k=1 降低 10.3%）就只能归因于 k 路子模型的隐式集成。这构成了主张 E 的直接证据。
3. **收益递减，且饱和点随数据集不同**。california 上 k=1→8 降低 0.0342（15/15）、k=8→32 再降
   0.0164（15/15），到 32 仍在改善；churn 上 k=1→8 提升 0.0067（15/15），k=8→32 均值只再升
   0.0011，且逐种子 8/15 改善、4 平、3 降，已进入饱和（不再单调）。

关于两个数据集饱和点不同，我倾向的解释是**指标粒度差异**：churn 用 Accuracy，测试集 2,000 条，
0.001 的差别只对应 2 条样本，分辨率本身就粗，天花板也低；california 用连续型 RMSE，对集成带来
的方差下降更敏感。这一解释属于推测，报告中标注为「推测」，未做进一步验证。

### 5.2 隐式集成 vs 显式集成

用同一批 MLP 的逐样本预测做 5 成员平均（每组 5 个种子，共 3 组），得到真实的深度集成基线；
再把 TabM 自己的 15 个模型同样做 5 成员平均，作为对照：

表 8  显式集成与隐式集成

| 数据集 | MLP 单模型 | MLP×5 | 集成带来 | TabM 单模型 | TabM×5 | 再集成带来 |
|---|---|---|---|---|---|---|
| california（RMSE ↓） | 0.4931 | **0.4863** | −0.0069（1.40%） | **0.4414** | 0.4402 | −0.0013（0.29%） |
| churn（Accuracy ↑） | 0.8552 | **0.8573** | +0.0021 | **0.8613** | 0.8602 | −0.0012 |

这一栏比单纯的「TabM 好于 MLP」更有信息量：**MLP 还能靠集成再赚 1.4%，而 TabM 再集成只剩
0.29%（churn 上甚至下降）**。换句话说，TabM 的单个模型已经把集成本该带来的收益吸收掉了，
这正是「implicit ensemble」这个命名的直接含义。同时，一个 TabM 单模型（0.4414）就优于
5 个独立 MLP 的平均（0.4863），好 0.0449。

### 5.3 参数效率与时间成本：一个必须分开讲的结论

表 9  同条件成本（进程绑定性能核，掩码 `0xFFF`；均换算为每种子耗时）

| 配置 | 参数量 | california 每种子耗时 | churn 每种子耗时 |
|---|---|---|---|
| MLP（官方调参） | 45,553 / 2,845,570 | **0.41 分钟** | **0.68 分钟** |
| TabM k=1 | 326,809 / 116,178 | 0.69 分钟 | 0.13 分钟 |
| TabM k=8 | 352,072 / 133,776 | 8.92 分钟 | 0.41 分钟 |
| TabM k=32 | 438,688 / 194,112 | **59.60 分钟** | **1.85 分钟** |

![图 5  参数效率：参数量与单次训练耗时（双对数）](../../results/figures/fig3_cost.png)

结论必须分两个方向说：

- **参数上成立（B1）**。32 个官方普通 MLP 在 california 上需要 1,457,696 参数，TabM k=32 只需
  438,688（30.1%）；churn 上 32 个官方普通 MLP 需 91,058,240，TabM 只需 194,112（**0.21%**）。
- **B2 只在 churn 单点通过、不能跨任务推广**。california 上 TabM k=32 的每种子耗时是 MLP 的 **≈145 倍**，
  churn 上约 **2.73 倍**、低于预设 3×阈值。k=32 意味着计算图仍包含 32 路成员变换，参数量靠共享
  压住了，计算量并未压到单成员水平。

需要为 TabM 说一句公道话：它的比较对象本是「同等规模的深度集成」，而非「单个 MLP」。按这个
口径，TabM 的参数优势是真实的——32 个独立模型需 1,457,696 参数、且要跑 32 次训练，TabM 用 30.1% 的
参数与一次训练（约 60 分钟，而 32 个 MLP 串行约 13 分钟但需管理 32 份权重与预测）换到相近
分数。**所以「效率」结论必须写明比较对象，笼统说「接近单模型成本」在时间维度上是错的。**

另外，churn 上 TabM k=1 与 k=8 的训练耗时反而**低于**官方调参 MLP（0.13、0.41 对 0.68 分钟），
因为官方给 churn 调出的 MLP 是 285 万参数的宽模型。这说明 TabM 的性价比取决于**基线被调到
多大**，不存在一个固定的倍数。

#### 5.3.1 推理时间与端到端时间（补充 §5.2 要求）

表 9 只覆盖了**训练**耗时；规范 §5.2 要求同时区分训练、推理与端到端时间。为补这一维度，
用 `scripts/run_inference_time.py` 复用已训练 checkpoint（不重新训练），在 test 集上计时，
条件与表 9 一致（绑性能核 `0xFFF`，CPU）。三口径定义：

- **推理（inference）**：test 集一次 `@torch.inference_mode()` 前向（不含指标计算）；
- **评估（evaluate）**：前向 + 反标准化/softmax + 指标计算；
- **端到端（end-to-end）**：从读数据文件到产出指标（含数据加载与预处理）。

表 9-b 推理与端到端耗时（中位数，单位秒；n_test：california 4,128 / churn 2,000）

| 配置 | california 推理 | california 端到端 | churn 推理 | churn 端到端 |
|---|---|---|---|---|
| MLP | 0.0011 | 0.0037 | 0.0315 | 0.0465 |
| TabM k=1 | 0.0068 | 0.0092 | 0.0025 | 0.0133 |
| TabM k=8 | 0.0798 | 0.0843 | 0.0232 | 0.0260 |
| TabM k=32 | 0.3753 | 0.4344 | 0.0926 | 0.1007 |

两点观察，与训练耗时（表 9）形成对照：

- **推理随 k 线性上升，量级与训练一致**：california 上 k 从 1→32，推理耗时从 0.0068 s 涨到
  0.3753 s（约 55 倍），与训练的 86 倍同量级——印证「k 个子模型并行前向」的机制代价在推理阶段
  同样存在，不因训练完成而消失。
- **绝对量级小，但相对单模型不可忽略**：california 上 TabM k=32 的推理（0.375 s）是单 MLP
  （0.0011 s）的约 340 倍。这补全了表 9「时间上不成立」的结论——不仅训练慢，推理也慢；TabM 省的是
  **参数与训练次数**，不是**单次前向的计算量**。churn 上这一差距较小（0.093 vs 0.032 s，约 3 倍），
  与表 9 中 churn 训练耗时差距较小（2.7 倍）一致，根源仍是官方把 churn 的 MLP 调成了宽模型。

原始计时结果见 `results/raw/inference_time__*.json`（每配置一个文件，含 repeats 与掩码）。

### 5.4 稳定性

标准差随 k 单调下降：california 0.00592（k=1）→ 0.00220（k=8）→ 0.00107（k=32），32 个子模型
把种子间波动压到了单子模型的 1/5.5；churn 0.00242 → 0.00161 → 0.00128（1/1.9）。同一指标下 TabM 的
标准差也只有 MLP 的 1/4.5（california）与 1/2.0（churn）。对工程落地而言，**波动小往往比均值
高更有价值**——它意味着调一次参、训一次模型，结果更少依赖抽到哪个种子。

### 5.5 一个次要观察：早停之后的测试分数回落

训练日志里能看到一个容易被误读的现象：部分种子在训练末期，测试集分数会比中途「临时最优」时
略差。例如 california 上某个种子在验证集最优时的临时测试 RMSE 为 0.442606，载回最优权重后
正式记为 0.442743。

这不是 bug，而是「只用验证集选模型」的正常代价：训练中每轮都会评估 val 与 test，但只有 **val**
分数严格变大时才刷新最优权重，test 只记录、不参与比较。由于 val 与 test 的最优点不在同一轮，
最终载回的是 val 的最优权重，test 分数就可能比它自己历史上的某次更高值略差。反过来说，**如果
test 分数从来不回落，才是需要警惕的信号**——那往往意味着测试集被用进了模型选择。本项目保留
这一现象并写入报告，正是为了让「没有偷看测试集」这件事可被审计，而不是只在文字上声明。

### 5.6 稳定性的代价

集成收益不是免费的。k 从 1 增到 32，california 的训练耗时从 0.69 分钟涨到 59.60 分钟——约 86 倍，
而 RMSE 只从 0.4920 降到 0.4414（10.3%）。若按「每单位算力换取的精度」衡量，k=8 是这条曲线上的
拐点：california 上 k=1→8 花 8.92 分钟换来 0.0342 的降低，而 k=8→32 花 50 分钟只再换 0.0164。
这也是论文把默认值定在 32 而非更高、同时允许大 k 只在小数据上使用的现实原因。

### 5.7 调参阶段的缩减验证：churn 20/100 trials

§3.4 说过主结果没有重跑调参。为回答「复现代码能否跑通调参、20 trials 能搜到什么程度」，在
churn 上补做了一次缩减验证：配置取官方 `exp/tabm/churn/0-tuning.toml`，**只把 `n_trials`
从 100 改为 20**，搜索空间、预处理策略（`noisy-quantile` / `ordinal`）、早停 patience、种子
全部不变（`configs/e4_churn_tuning_20trials.toml`），用 `scripts/run_tuning.py` 绑性能核
（`0xFFF`）在 CPU 上跑完 20 个 trial（`results/raw/e4_churn_tuning20.json`）。

表 12  官方 100 trials 与本次 20 trials 的最优配置对照

| 项 | 官方 100 trials | 本次 20 trials |
|---|---|---|
| 最优 trial 验证 Accuracy | 0.874375（trial 11） | **0.875000**（trial 6） |
| 最优 trial 测试 Accuracy | 0.8585 | 0.8640 |
| 参数量 | 194,112 | 187,456 |
| 最优结构 | 4 block × d_block 192，lr 7.09e-4，wd 0 | 5 block × d_block 160，lr 2.92e-4，wd 2.07e-3 |
| 墙钟耗时 | 9 分 21 秒（GPU） | 2 小时 55 分（CPU） |

三点观察，按证据强度排序：

1. **20 trials 已把最优验证分推到同一水平**。20 个 trial 的验证分 0.87097 ± 0.00229
   （区间 0.86625–0.875），无失败 trial；最优 0.875 与官方 100 trials 的 0.874375 只差
   0.0006，而官方配置 15 种子的 test 波动本身就是 ±0.0013（0.8613 ± 0.0013）。也就是说，
   在 churn 上再搜 80 trials 带来的边际验证收益已经很有限。
2. **但最优配置不唯一，不能声称「复现出作者的配置」**。本次找到的是 5×160、lr 2.92e-4、
   wd 2.07e-3，与官方的 4×192、lr 7.09e-4、wd 0 结构不同，两者验证分只差 0.0006——这说明该
   数据集的 TPE 搜索景观在顶部相当平坦，多组配置能达到同一验证水平；换一批 trial 就可能是
   另一份最优配置。
3. **成本上仍不可扩展到全量**。20 trials 在 CPU 上用了 2 小时 55 分（平均约 8.8 分钟/trial，
   trial 间差异大），且只用了 seed 0 做内层评估；若按官方 100 / 50 / 25 trials 的上限重跑并
   配套 15 种子，california 上不可行。因此主表仍只复用官方配置（§3.4），本条只作方法学补强，
   不改动任何主结果数值。

### 5.8 数据规模扫描：固定超参下 TabM 的优势是否随样本减少而减弱

前面的实验都在完整训练集上做。一个自然的问题是：论文的「隐式集成能降低方差」这一机制，在
**小样本**下是否还成立——样本减少时方差本就更大，集成降方差的作用既可能更明显，也可能被
「每个子模型分到的有效样本变少、共享 backbone 过拟合风险上升」所抵消。方向需实验判定。

为此在 churn 上做数据规模扫描（E5）。设计要点（完整五要素见
`docs/e5_data_scale_design.md`）：固定全量调好的超参不变，仅从 train（6,400 行）按标签分层
抽 25% / 50% / 75% / 100% 四个规模点（`scripts/sample_subsets.py`），各 5 个种子；MLP 与
TabM(k=32) 共用**同一份子集**（严格配对）；val/test 不变，数值特征的标准化器只在子集 train
上 fit（防泄漏天然正确）。事先判据：**若 Δ(0.25) ≥ 0.5×Δ(1.00) 且 ≥4/5 种子同号，判定优势
仍成立**。

表 13  churn 数据规模扫描（5 种子 mean ± std；Δ = TabM − MLP，同种子配对）

| 规模 | TabM(k=32) | MLP | Δ = TabM − MLP | 同号种子 |
|---|---|---|---|---|
| 25% | 0.8539 ± 0.0025 | 0.8401 ± 0.0083 | **+0.0138** | 5/5 |
| 50% | 0.8589 ± 0.0031 | 0.8524 ± 0.0041 | +0.0065 | 5/5 |
| 75% | 0.8594 ± 0.0012 | 0.8519 ± 0.0011 | +0.0075 | 5/5 |
| 100% | 0.8609 ± 0.0015 | 0.8555 ± 0.0037 | +0.0054 | 5/5 |

![图 6  数据规模扫描：左为两模型准确率（5 种子 mean±std），右为优势 Δ(f) 随规模变化，虚线为全量基线](../../results/figures/fig5_data_scale.png)

三点观察，按证据强度排序：

1. **优势在小样本下非但没有减弱，反而更明显，与「集成降方差」的机制一致**。Δ(0.25) = +0.0138，
   是全量 Δ(1.00) = +0.0054 的约 2.6 倍，且 5/5 种子同号。按事先判据（≥0.5×Δ(1.00) 且 ≥4/5
   同号）**优势成立**。方向上，样本越少、单模型方差越大，TabM 的 k 个子模型平均降方差带来的
   收益越突出，这与论文「隐式集成等价于集成平均」的机制假设相符——但也因此需要警惕：这一放大
   可能部分来自小样本下 MLP 的方差本就更大（表 13 中 MLP 在 25% 时 std 达 0.0083，是全量的
   两倍以上），而非 TabM 绝对精度更高。
2. **Δ 在 50%–100% 之间基本平稳（0.0054–0.0075）**。说明 churn 上样本一旦超过约一半，两模型的
   相对差距就趋于稳定；25% 才是差距被明显拉大的临界区间。这提示 TabM 的优势在「极低样本」下
   最有区分度，与「集成在数据稀缺时更有价值」的直觉一致。
3. **这是严格配对、固定超参的公平对照**。两模型共用同一子集、同一早停 patience、同一批种子，
   唯一的变量是模型结构（MLP vs TabM k=32），因此 Δ(f) 可直接归因于隐式集成。局限是只覆盖
   churn 一个数据集、未做回归任务，且未在缩小样本后重调超参（重调会引入「调参预算不一致」的
   新变量，故有意不做）；因此结论不能外推到多分类、回归或超大规模数据。失败设置按设计预先
   声明：若个别种子早停异常，不剔除、原样展示（本次 5/5 同号，未触发）。

## 6 讨论

### 6.1 偏差从哪里来

四行主结果都落在 1σ 内，但并非逐位一致。可归因的原因有三层：

1. **环境层**：CPU 与 GPU 的算子实现、torch 版本（2.5.1 vs 2.0.1）、AMP 关闭，都会改变随机数
   消耗与浮点舍入，导致训练轨迹偏移。最直接的体现是**早停步数不同**：同一配置同一种子，
   作者 churn seed0 的最优步是 475，本机是 550，而两者参数量 194,112 **逐位相同**——结构无误，
   差异只在训练过程。
2. **规模层**：只做 2 个数据集，无法判断「机制在多少数据集上成立」。
3. **协议层**：主结果未重跑调参；churn 的 20 trials 缩减验证（§5.7）表明同一搜索空间下
   20 trials 已能逼近官方 100 trials 的最优验证分，但最优配置不唯一。主结果沿用官方配置
   既是限制也是优点——它剥离了调参差异，使「结构差异」成为唯一变量。

### 6.2 适用边界

结论对以下情形**有证据支持**：中等规模表格数据（万级样本）、回归与二分类、单机 CPU 环境、
官方配置不变、种子数 ≥ 5、与 CatBoost 这一 GBDT 实现的对照。对以下情形**没有证据**：多分类与
ROC-AUC 指标（TabReD 那 8 个数据集）、超大规模数据、XGBoost/LightGBM 等其余 GBDT 实现、GPU 下
的绝对耗时。

数据规模扫描（§5.8）额外提供了一条**单向、有限**的证据：在 churn 二分类上，TabM 相对 MLP 的
优势随训练样本减少而**增强**（Δ(0.25)≈2.6×Δ(1.00)）。但这只覆盖 churn 一个数据集、且未重调
超参，故「小样本优势更强」目前只能作为该数据集上的观察，不能外推到回归、多分类或其他数据域。

### 6.3 失败经验（对复跑者最有用的部分）

1. **上游 `bin/ensemble.py` 在官方发布物上跑不通**。它要求每个单模型目录里有 `predictions.npz`，
   而上游 `.gitignore` 忽略 `*.npz` 与 `**/exp/**/*.*`，公开的 `exp/` 只有 `report.json` 与 `DONE`。
   直接运行会在 `lib/util.py:309` 抛 `FileNotFoundError`。本项目的处理是改为读取我们自己 `runs/`
   下的 `predictions.npz` 计算集成（`scripts/make_ensemble.py`），并在报告中注明数据来源。
2. **混合架构 CPU 的调度陷阱**。i7-13700H 为 6P+8E，Windows 会把后台训练线程挪到能效核，
   同一配置每轮耗时从 12.4 s 变为 47 s（约 4 倍）。绑定性能核后恢复，且验证了数值逐位不变。
3. **torch 2.0.1 在 Windows 下存不了 checkpoint**：`torch.save` 传反斜杠绝对路径会报
   `Parent directory ... does not exist`；升到 2.5.1 解决。已做对照（换正斜杠即通过），排除中文路径因素。
4. **不要盲目多进程**：4 进程并行时每个进程默认开满 20 个 OMP 线程，80 线程争抢 20 核，吞吐
   只提升 1.18 倍。正确做法是限线程（`OMP_NUM_THREADS=1`）后再并行。

### 6.4 关于 GBDT 基线的补做记录

审阅时一定会问：论文的核心语境之一是「深度模型能否与 GBDT 竞争」，你的 GBDT 在哪？原方案曾
打算不补，复核指导书与论文附录后改为补做——过程与结果如实记录如下。

1. **为什么补**：指导书「完整复现的标准配置」写明「1 项主张 + **至少两个基线** + 3 个种子 +
   1 项深入分析 + 1 套可复跑提交包」，等级量规中「良好 80–89」要求「主方法两个基线完整」。
   原先记的第二个基线 MLP×5 与 MLP 同 backbone、同实现，属同一族；补一个异族基线（GBDT）才算数。
2. **为什么能同源**：论文附录 D.17 写明，Table 18 的 CatBoost/XGBoost/LightGBM 结果直接复用于
   同一团队的 `yandex-research/tabular-dl-tabr` 仓库，配置与结果均公开。我们只取该仓库
   `exp/catboost_/<ds>/2-evaluation/0..14.toml` 的配置原样复跑，不引入自调参数。
3. **怎么做的**：`scripts/run_catboost.py` 按官方 `bin/catboost_.py` 的流程实现（`merge_num_bin`、
   回归 `y_policy="standard"`、`cat_features`、`[model]` 全键照抄、`random_seed` 取种子号），先跑
   seed 0 对官方 `report.json`（0.4304132753 → 本机 0.4304132778，差 2.5e-9），再跑满 15 种子。
4. **结果**：california 0.429420±0.001219（官方 0.429420±0.001219，论文 0.4294±0.0012）；churn
   0.858167±0.001718（官方 0.858167±0.001718，论文 0.8582±0.0017），逐种子最大偏差 2.6e-9 / 0。
5. **改变了什么**：主张 C 从「仅引用论文数值」变为「独立判定」（§4.5），并如实写进报告：**california
   上 TabM 输给 CatBoost（0/15 种子胜）**，churn 上 TabM 略胜（14/15）。表里因此多了一行对主
   方法不利的结果——这是诚实的价格，不是缺陷。
6. **仍未做**：XGBoost、LightGBM 与其余 10+ 个 DL 基线未复现；调参协议只在 churn 上跑了
   20/100 trials 缩减验证（§5.7），california 未重跑、主结果仍复用官方配置；CatBoost 在本机
   churn 的墙钟耗时（绑核重跑约 10–33 s/种子、15 种子共 271 s；早期未绑核批 1052 s）仍慢于官方记录的
  约 2 s，故不进入 §5.3 成本表。

## 7 结论

逐条回答 §1 的四个问题：

- **RQ1（性能）**：成立。california 上 TabM 比 MLP 低 10.48%（0.4414 vs 0.4931），churn 上高
  0.61 个百分点（0.8613 vs 0.8552），两个数据集各 15 个同号种子**全部胜出**，配对 t 为 45.9 与 8.0。
- **RQ2（k 的作用）**：成立且带条件。california 上 k=1→8→32 逐种子 15/15 单调改善（0.4920 →
  0.4578 → 0.4414），到 32 仍在涨；churn 上 k=8→32 均值仅再升 0.0011，逐种子 8/15 改善、4 平、
  3 降（0.8602 → 0.8613），已饱和。收益递减成立，饱和点随指标粒度变化。
- **RQ3（成本）**：参数效率 B1 成立——TabM k=32 占 32 个官方普通 MLP 总参数的 30.1%（california）
  与 0.21%（churn）。项目另提的 B2 不能作为跨任务一般结论：california 约 145 倍、不通过，
  churn 约 2.73 倍、低于 3×阈值而单点通过。
- **RQ4（偏差）**：可解释。八行主结果均在论文 1σ 内，偏差来自环境（CPU、torch 版本、AMP 关闭）
  造成的训练轨迹差异，表现为早停步数不同，而参数量与结构逐位一致。
- **主张 C（与 GBDT 的关系）**：成立且有条件。补做 CatBoost 实测后：california 上 TabM 0.4414
  输给 CatBoost 0.4294（0/15 种子胜），churn 上 0.8613 胜 0.8582（14/15），方向与 Table 18 一致。
- **扩展 E5（数据规模）**：优势随样本减少而增强，但仅限 churn。固定超参下，Δ(0.25)=+0.0138
  约为 Δ(1.00)=+0.0054 的 2.6 倍，5/5 种子同号，与「隐式集成降方差」的机制一致；因只覆盖
  churn 二分类、未重调超参，该结论不可外推。

一句话总结：**TabM 用「参数几乎不涨」的代价换来了稳定的集成收益，代价是训练时间随 k 线性上升；
它优于的是普通 MLP 与「同等规模的独立集成」，而不是单个轻量 MLP 的训练成本。此外在 churn 上，
这一优势在样本减少时反而更明显——集成降方差的价值在数据稀缺时最突出，但此观察尚待更多数据集验证。**

## 参考文献

1. Gorishniy, Y., Kotelnikov, A., & Babenko, A. TabM: Advancing Tabular Deep Learning with
   Parameter-Efficient Ensembling. *ICLR 2025*. arXiv:2410.24210.
2. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. Revisiting Deep Learning Models for
   Tabular Data. *NeurIPS 2021*.
3. Grinsztajn, L., Oyallon, E., & Varoquaux, G. Why do tree-based models still outperform deep
   learning on typical tabular data? *NeurIPS 2022 Datasets and Benchmarks Track*.
4. Gorishniy, Y., et al. TabReD: A Benchmark of Tabular Machine Learning in-the-Wild. 2024.
5. 上游代码仓库：https://github.com/yandex-research/tabm （Apache-2.0，commit `b53fd7cf`）。

## 贡献说明

本项目为个人独立完成：选题与论文拆解、环境搭建、数据核验、实验脚本、全部训练与统计、
图表与报告撰写均由本人完成。上游代码与数据为第三方资产，来源与版本已在表 1 与 `README.md`
中登记；本项目新增的代码集中在 `src/tabm_repro/`、`scripts/`、`tests/`，未修改上游源码。

## AI 声明

本报告与配套代码在撰写过程中使用了 AI 编程助手，用途包括：环境排错、脚本骨架生成、
绘图与排版、文字润色。所有实验数值均由本机实际运行产生，AI 不参与结果生成；报告中每条数值
都可追溯到 `results/raw/*.json`。AI 生成的内容已经由本人逐条核对，尤其对「结论是否超出数据
支持范围」做了专门复查——例如把「接近单模型成本」更正为「参数省、时间不省」。

## 附录 A  复跑命令

```bash
# 0. 环境与数据（详见 REPRODUCTION.md）
python scripts/e1_data_check.py --data-dir third_party/tabm/paper/data/california \
       --run-dir third_party/tabm/paper/runs/tabm__california/seed0
python scripts/e1_data_check.py --data-dir third_party/tabm/paper/data/churn \
       --run-dir third_party/tabm/paper/runs/tabm__churn/seed0

# 1. 主结果：两个数据集 × 两个模型 × 15 种子
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --resume
python scripts/run_eval.py --dataset california --model mlp  --seeds 0-14
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14
python scripts/run_eval.py --dataset churn      --model mlp  --seeds 0-14

# 2. k 消融（k∈{1,8,32} 各 15 种子；k=32 即主结果）
export TABM_CPU_AFFINITY_MASK=0xFFF
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --k 1 --tag tabm__california__k1 --resume
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --k 8 --tag tabm__california__k8 --resume
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14 --k 1 --tag tabm__churn__k1 --resume
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14 --k 8 --tag tabm__churn__k8 --resume

# 2.5 次级指标复算（R²/MAE、ROC-AUC/Macro-F1/F1/混淆矩阵；读取 predictions.npz，不重训）
python scripts/run_secondary_metrics.py --dataset california
python scripts/run_secondary_metrics.py --dataset churn

# 3. CatBoost 基线（GBDT，官方 tabular-dl-tabr 配置，15 种子）
python scripts/run_catboost.py --dataset california --seeds 0-14
python scripts/run_catboost.py --dataset churn      --seeds 0-14

# 4. 显式集成（读取已保存的 predictions.npz，不重新训练）
python scripts/make_ensemble.py --dataset california --ensemble-size 5
python scripts/make_ensemble.py --dataset churn      --ensemble-size 5

# 4.5 调参缩减验证（churn 20/100 trials；CPU 绑核约 3 小时，见 §5.7）
cp configs/e4_churn_tuning_20trials.toml third_party/tabm/paper/runs/churn_tuning20.toml
TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_tuning.py runs/churn_tuning20.toml

# 4.6 数据规模扫描（churn；分层抽样 + 训练 + 统计，见 §5.8）
python scripts/sample_subsets.py --dataset churn --fracs 0.25,0.50,0.75,1.00 --seeds 0-4
TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_data_scale.py --fracs 0.25,0.50,0.75,1.00 --seeds 0-4
python scripts/analyze_data_scale.py

# 5. 出图
python scripts/make_flowchart.py && python scripts/make_figures.py
```

## 附录 B  结果文件索引

| 文件 | 内容 |
|---|---|
| `results/raw/tabm__california.json` / `tabm__churn.json` | 主方法 15 种子逐项分数、参数量、best_step |
| `results/raw/mlp__california.json` / `mlp__churn.json` | 基线 1（官方单独调优的普通 MLP）15 种子 |
| `results/raw/catboost__california.json` / `catboost__churn.json` | 基线 2（CatBoost / GBDT，官方 `tabular-dl-tabr` 配置）15 种子 |
| `third_party/tabr_catboost/<ds>/*.toml` / `*.report.json` | 官方 CatBoost 配置（15 种子）与官方逐种子结果（对照用） |
| `results/raw/mlp_ensemble__*.json` / `tabm_ensemble__*.json` | 显式 5 成员集成（3 组） |
| `results/raw/tabm__*__k1/k8.json` | k 消融（各 15 种子：seed 0–14，与主结果同批） |
| `results/raw/secondary_metrics__california.json` / `__churn.json` | 次级指标：R²/MAE/残差分位/分组 RMSE；ROC-AUC/Macro-F1/正类 F1/召回/混淆矩阵（逐种子） |
| `results/raw/*__timing.json` | 同掩码计时批次（含 `cpu_affinity_mask`） |
| `results/raw/e1_data_check__california.json` / `__churn.json` | E1 四项核验结果（回归复算 RMSE、分类复算 accuracy） |
| `results/raw/e4_churn_tuning20.json` | churn 调参缩减验证（20 trials 验证分、最优配置与官方 100 trials 对照） |
| `results/raw/data_scale__churn.json` | churn 数据规模扫描（4 规模点 × 5 种子 × {MLP, TabM}，含 best_step 与耗时） |
| `results/raw/data_scale__churn.json` 来源子集 | `data/churn_scale_f{frac}_s{seed}/`（分层抽样，20 个，见 `scripts/sample_subsets.py`） |
| `results/figures/fig0_pipeline.png` | 自绘方法流程图 |
| `results/figures/fig1_main_scores.png` | 主结果与论文参照 |
| `results/figures/fig2_seed_pairing.png` | 同种子配对散点 |
| `results/figures/fig3_cost.png` | 参数—耗时关系（图 5） |
| `results/figures/fig4_k_sweep.png` | k 消融曲线（图 4；k=1/8/32 各 15 种子） |
| `results/figures/fig5_data_scale.png` | 数据规模扫描（图 6；churn 4 规模点，左准确率、右 Δ 优势） |
