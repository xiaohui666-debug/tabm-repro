# 差异表（原论文 vs 本复现）

> 对应指导书 §6.2 / 附录 D。原则：**每条差异都写清"是什么、为什么、对结论有何影响"**，
> 不静默处理。没有差异的维度也列出并注明"一致"，避免验收时无法判断。
> 数值证据可追到 `docs/environment.md`、`results/raw/`、`logs/`。
>
> **三栏归类口径**：**方法** = 算法、结构与评价口径；**实现细节** = 代码、依赖、数值精度、
> 数据管线；**实验设置** = 数据与划分、基线、随机种子、调参、硬件与规模。

## 一、差异条目

| 编号 | 归类 | 维度 | 论文 / 官方 | 本复现 | 差异原因 | 对结论的影响 | 证据 |
|---|---|---|---|---|---|---|---|
| D1 | 实验设置 | 数据集数量 | 主基准 46 个（38 主基准 + 8 TabReD，附录 E Table 18） | **2 个**：`california`（回归）、`churn`（二分类） | CPU-only，单数据集 15 种子即 20 小时量级（见 D5） | 结论普适性受限：只能证明机制在两个异质任务上方向一致，不能声称"全基准复现" | `REPRODUCTION.md` §6 耗时表 |
| D2 | 实验设置 | 基线范围 | DL 基线 10+ 个 + GBDT 3 个（CatBoost/XGBoost/LightGBM） | **官方单独调优的普通 MLP**、**MLP×5 独立深集成**、**CatBoost（GBDT）**；MLP 与 CatBoost 为 15 种子，MLP×5 为 3 组五成员集成 | 上游 `exp/` 无 GBDT 实现；但论文附录 D.17 指出 GBDT 结果复用于同团队的 `tabular-dl-tabr` 仓库，照搬其 `exp/catboost_/<ds>/2-evaluation/*.toml` 即可同源复跑。官方普通 MLP 与 TabM k=1 的深度、宽度、Dropout 和参数量均不同 | 三族基线可检验"官方配置下 TabM 优于普通 MLP"、"与 5 模型集成的关系"和"与 GBDT 竞争（仅 CatBoost）"；**主比较不是同骨干单变量实验**，结构效应由固定其余配置的 k 消融补充；XGBoost/LightGBM 与其余 DL 基线未复现 | `results/raw/mlp__*.json`、`results/raw/catboost__*.json`、`third_party/tabr_catboost/` |
| D3 | 实现细节 | torch 版本 | `2.0.1` + CUDA 11.8 | **`2.5.1`+cpu** | 2.0.1 在 Windows 下 `torch.save` 传反斜杠绝对路径报 `Parent directory does not exist`，checkpoint 存不下来（已做对照：换正斜杠即通过，排除中文路径） | 训练轨迹可能微差（随机数生成与算子实现），表现为早停步数不同（见 D9）；模型结构与超参未变 | `docs/environment.md` §六 |
| D4 | 实现细节 | 环境构建方式 | `paper/environment.yaml`（Linux + CUDA 的 conda 全量导出） | pip 安装等价依赖 | 该 yaml 含 `cuda-*`、`ld_impl_linux-64`、`pytorch-cuda`，Windows 无法创建 | 无：numpy/pandas/scipy/sklearn/delu/rtdl_* 版本逐项对齐官方 pin | `docs/environment.md` §二 版本对照表 |
| D5 | 实验设置 | 硬件 | 论文使用 GPU（A100 级） | **CPU-only**（i7-13700H） | 本机无 NVIDIA 独显、无 CUDA | 步速低约 2 个数量级：k=32 约 0.27–0.39 s/步；但早停由**验证集指标**触发，收敛判据不变，不改变方法等价性 | `docs/environment.md` §七 |
| D6 | 实现细节 | 混合精度 | GPU 下 `amp = true` 生效 | **自动关闭** | 上游代码 `amp_enabled` 依赖 `torch.cuda.is_available()`，CPU 下为 False | 数值精度高于论文（fp32 vs 混合精度），梯度舍入不同，**种子级无法逐位复现**，只保证"同流程、同统计结论" | 同上 §六.4 |
| D7 | 实验设置 | 调参协议（用哪份配置） | 100 / 50 / 25 trials（按数据集分组） | TabM 与普通 MLP 分别复用各自作者的官方最优配置。TabM 的配置如 california：lr=8.72e-4、wd=0.0378、dropout=0.208；churn：lr=7.09e-4、wd=0；MLP 另有自己的官方配置 | CPU 无法承担完整重调参；主实验也不重新搜索配置，以避免新的调参预算混杂 | 剥离了“本项目重新调参”的差异，但**没有剥离两条官方配置的结构差异**：california 的 MLP 为 2×208、45,553 参数，TabM k=1 为 326,809 参数；churn 的 MLP 为 6×752、2,845,570 参数，TabM k=1 为 116,178 参数。故主比较只支持官方配置下的排序；只有 k 消融是固定其余配置的单变量比较 | `configs/e3_tabm_*/seed*.toml`、`configs/e2_mlp_*/seed*.toml`、报告 §3.4 |
| D8 | 实验设置 | 随机种子 | 多数数据集 15 个，报 mean±std（附录 D.2） | **15 个（seed 0–14）**，同口径 | — | **一致**：且与作者公开的 15 份结果逐种子对应，可配对比较 | `results/raw/*.json` |
| D9 | 实现细节 | 早停步数 | churn seed0：best_step 475 | churn seed0：best_step **550** | D3/D5/D6 导致训练轨迹不同 | 分数差 +0.0010（0.8595 vs 0.8585）；参数量 194,112 与官方**完全相同**，说明结构无误、差异只来自训练过程 | `results/raw/tabm__churn.json` |
| D10 | 实现细节 | 数据获取 | HuggingFace 官方 | `hf-mirror.com` 镜像 | 官方域名在测试网络不可达 | **不构成版本差异**：文件 1,034,147,840 字节、SHA-256 与 HF LFS oid 逐字符一致 | `data/README.md` |
| D11 | 实现细节 | 配置改写 | 作者 `0-evaluation/*.toml` | 只改顶格 `seed`（消融时改 `[model].k`），其余逐字节不变 | 让"除种子外与官方一致"可被审计 | **一致**（这是可复现性的核心保证） | `configs/README.md`、`tests/test_experiments.py` |
| D12 | 方法 | 指标口径 | california RMSE↓、churn Accuracy↑；上游 score = −RMSE / accuracy | 同 | — | **一致**：E1 用独立实现复算——california 的 RMSE 与官方 `report.json` 最大偏差 1.6e-08；churn 的 accuracy 与官方**完全相等**（差 0，整数标签等值比较） | `results/raw/e1_data_check__california.json`、`__churn.json` |
| D13 | 实验设置 | 划分与预处理 | 上游固定划分，`noisy-quantile` 仅在训练集 fit | 同（未改数据代码） | — | **一致**：california 13,209/3,303/4,128、churn 6,400/1,600/2,000；跨划分重复行 0；3 处 `.fit()` 全部只喂 train | 同上 |
| D14 | 实验设置 | 时间成本报告 | 论文未报告 CPU 端到端时间 | 补充实测（单种子分钟级、15 种子 20 小时级） | CPU 复现的必要补充信息 | 属增量信息，不构成与原论文的冲突 | `docs/environment.md` §七 |
| D15 | 实现细节 | E1 指标复算的对照运行目录 | 官方 `exp/` 下带 `predictions.npz` 的运行目录 | 本仓库 `runs/<tag>/seed0`（同样含 `report.json` + `predictions.npz`） | 上游 `.gitignore` 含 `**/exp/**/*.*`，发布的仓库里 `exp/` 下没有任何预测文件，官方运行目录无法直接用于复算 | **不影响核验效力**：复算对象是我们按官方配置跑出的预测，且报告分数与 `runs/*/report.json` 同源，等于顺带证明了"我们产出的分数"与"独立实现的指标"一致 | `scripts/e1_data_check.py` 注释、`results/raw/e1_data_check__*.json` |
| D16 | 实现细节 | CatBoost 的配置来源与版本 | 论文 Table 18 的 CatBoost 数值由作者复用 Gorishniy et al. (2024)（附录 D.17） | 照搬 `tabular-dl-tabr` 的 `exp/catboost_/<ds>/2-evaluation/0..14.toml`（15 种子）在本机重跑；本机 catboost 1.2.10，官方 `environment.yaml` pin 1.1.1 | 保持同源：同数据、同划分、同种子编号，超参照抄，仅 `random_seed` 取种子号 | **一致**：逐种子与官方 `report.json` 最大偏差 2.6e-9（california）/ 0（churn）；15 种子均值 0.429420±0.001219 / 0.858167±0.001718 与论文 0.4294±0.0012 / 0.8582±0.0017 吻合。本机 churn 墙钟耗时仍远慢于官方记录（绑核重跑 15 种子共 271 s，约 10–33 s/种子；官方 `report.json` 约 2 s/种子；早期未绑核批 1052 s），仅记录、不参与成本比较 | `third_party/tabr_catboost/`、`results/raw/catboost__*.json`、`scripts/run_catboost.py` |
| D17 | 实验设置 | 调参阶段本身 | 作者用 Optuna TPE 搜索最优超参，迭代预算按数据集分组 100 / 50 / 25 trials | california **未重跑**（复用作者配置）；churn **补做缩减验证**：官方 `0-tuning.toml` 仅改 `n_trials` 100→20，CPU 绑核跑完 20 trials（2 h 55 min）。最优 val 0.875 / test 0.864（trial 6，187,456 参数），官方 100 trials 最优 val 0.874375 / test 0.8585（trial 11，194,112 参数）；20 个 trial 的 val 0.87097±0.00229（0.86625–0.875） | CPU 上 100 trials × 15 种子不可行；只选单 trial 最短的 churn 做「缩减验证」（官方 GPU 100 trials 9 分 21 秒，本机 20 trials 2 小时 55 分）。D7 记录「用了哪份配置」，本条记录「调参环节被验证到什么程度」 | ①补跑最优 val 比官方 100 trials 高 0.000625（1,600 条验证样本约合多判对 1 条），但 20 次试验的平均 val 0.870969 明显低于其最优值 0.875，说明当前最优结果依赖抽到较优 trial，不能断言继续搜索不会带来收益；单次 test 差 0.0055 仅作事实记录，不能据此判定已近顶部；②两种最优配置（补跑 5×160、lr 2.92e-4、wd 2.07e-3；官方 4×192、lr 7.09e-4、wd 0）不同但验证分接近，只说明存在多个表现接近的候选，不足以判定整个搜索空间顶部平坦，也不能声称「复现出作者的配置」；③该缩减实验只证明调参流程可在 CPU 运行并得到有限预算下的局部结果，不替代完整调参；california 未重跑调参，「调参公平」对它仍只靠配置同源 | `results/raw/e4_churn_tuning20.json`、`configs/e4_churn_tuning_20trials.toml`、`scripts/run_tuning.py`、报告 §5.6 |
| D18 | 实现细节 | CPU 亲和性绑定 | 论文未涉及（GPU 训练，无此问题） | `run_eval.py` / `run_catboost.py` 新增 `TABM_CPU_AFFINITY_MASK`，Windows 下绑 8 个 P 核（`0xFFF`），掩码写入结果 JSON | i7-13700H 为 6P+8E 混合架构，Windows 在用户活跃时把训练线程迁到能效核，实测同一颗种子由 12.4 s/轮退化到 47 s/轮（约 4 倍） | **不影响任何数值**：绑核前后同种子同配置的分数逐位相同（已做对照）；只影响墙钟时间，因此耗时类比较必须在同一掩码下测量才可比 | issue #13、`docs/environment.md` §六.6、`results/raw/tabm__*__timing.json` 的 `cpu_affinity_mask` |
| D19 | 实验设置 | 成本比的度量口径 | 原论文强调相对朴素训练 k 个独立模型更高效，并指出 MLP 最快、TabM 次之；未承诺 TabM 的训练时间接近单个 MLP | 实测（CPU、同一掩码 0xFFF）：california TabM k=32 ÷ 单 MLP = **约145×**，÷ MLP×5 训练成本 = **约29×**；churn 分别为 **2.73×** 与 **约0.55×** | 成本比的分母选择直接改变结论方向；CPU 上未观察到 TabM 相对单 MLP 的时间收益。参数方面，TabM k=1→32 在 california 增加 34.2%，在 churn 增加 67.1% | **结论必须分任务、分基线**：参数效率 B1 支持；项目另提的时间推论 B2 在 churn 低于 3×阈值、在 california 远不通过，不能概括为跨任务的“训练时间接近单模型” | `results/raw/*__timing.json`、报告 §5.3 |
| D20 | 方法 | 架构 / 损失 / 优化器 / k 机制 | 论文 §3：k 个子模型共享 backbone、各自轻量 adapter，输出平均 | **未修改**上游 `model.py`，k 在 `[model].k` 中设定，损失与优化器沿用官方 | — | **一致**：参数量与官方逐位相同（california k=1/8/32：326,809 / 352,072 / 438,688；churn：116,178 / 133,776 / 194,112），配置除 `seed`（消融时加 `k`）外逐字节不变 | `docs/paper-card.md`、`tests/test_experiments.py` |
| D21 | 实验设置 | 次级指标（辅助报告口径） | 论文主表只报主指标（回归 RMSE、分类 Accuracy）；上游 `report.json` 另算 mae/r2/roc-auc/分类 report，但论文主表未呈现 | 按指导书 §5.3 补充：回归 R²、MAE、残差分位与按真实目标四分位分组 RMSE；分类 ROC-AUC、Macro-F1、正类 F1、两类召回与混淆矩阵；全部由同源 `predictions.npz` 独立复算 | 指导书 §5.3 的「必须补充」栏要求误差分布/分组误差、每类表现/混淆矩阵；churn 正类仅 20.4%（test 407/2000），只报 Accuracy 属于该节明确列出的常见误用 | 不改变主指标判定：ROC-AUC 与 Accuracy 方向一致（TabM>MLP），同时揭示两模型正类召回均偏低（~0.44），解读比 Accuracy 更诚实 | `results/raw/secondary_metrics__*.json`、报告 §4.6 |
| D22 | 实验设置 | 训练集规模扫描（E5） | 论文在 46 个数据集上观察规模差异，但没有控制训练集比例的扫描；主实验固定全量 train | churn 上按标签分层抽 25%/50%/75%/100%，各 5 种子；MLP 与 TabM(k=32) 共用同一子集；复用全量调好的超参，val/test 不变 | E5 扩展，检验小样本下隐式集成优势是否仍成立；CPU 成本限制，只做 churn 二分类 | **不改变主结果**：Δ(0.25)=+0.0138，约为 Δ(1.00)=+0.0054 的 2.6 倍，5/5 同号；但只覆盖 churn，且超参未按子集重调，不能外推到回归/多分类 | `docs/e5_data_scale_design.md`、`results/raw/data_scale__churn.json`、`results/figures/fig5_data_scale.png`、报告 §5.7 |

## 二、一句话总结（答辩可用）

> 我们的复现与原论文在**方法（架构、损失、优化器、k 机制）**、**数据、划分、预处理、
> 配置、指标（主指标口径；另按指导书 §5.3 补次级指标，见 D21）、种子数**上一致，
> 差异集中在**硬件与运行环境**（CPU 替代 GPU、torch 2.0.1→2.5.1、AMP 自动关闭、CPU 绑核）
> 和**规模缩减**（2 个数据集、基线为 MLP、MLP×5 与 CatBoost、调参阶段只在 churn 上做 20/100 trials 缩减验证），
> 因此我们主张的是"**机制方向与相对排序可复现**"，而不是"绝对数值逐位一致"。

## 三、差异对结论的限制（写进报告"局限"一节）

1. **不能声称全面复现**：2/46 数据集（38 主基准 + 8 TabReD），且都是中小规模表格任务。
2. **与 GBDT 的竞争关系只验证到 CatBoost**：已补测 CatBoost（california TabM 输、churn TabM 胜，方向与 Table 18 一致）；XGBoost / LightGBM 与其余 DL 基线未复现，不能据此推广到"所有 GBDT"。
3. **数值不可逐位复现（TabM/MLP）**：无 CUDA，AMP 关闭，torch 版本不同，仅保证"同流程同统计结论"（CatBoost 不受此影响，逐种子与官方一致）。
4. **调参阶段只做了缩减验证**（D17）：california 复用作者配置、未重跑；churn 用官方搜索空间跑 20/100 trials（CPU 2 h 55 min），最优验证分与官方持平（0.875 对 0.874375）但最优配置结构不同（5×160 对 4×192），说明最优不唯一、不能声称"复现出作者配置"；"调参公平"仍主要靠配置同源保证。
5. **成本结论依赖基线选择**（D19）：同一份耗时数据，对单 MLP 是 145× / 2.7×，对 5 成员集成是 29× / 0.55×；引用任何成本比都必须同时给出分母，否则不可解释。
6. **churn 类别失衡**（D21，报告 §4.6）：正类仅 20.4%（test 407/2,000），Accuracy 0.86 主要来自多数类；三个模型的正类召回只有 0.41–0.45、正类 F1 0.54–0.57，Macro-F1 0.73–0.74。结论只能说明「在失衡数据上 TabM 相对 MLP 的排序成立、与 CatBoost 持平」，不能把 Accuracy 当作少数类识别能力的证据；`california` 的误差也集中在最高目标四分位（RMSE 0.67–0.74），高值样本外推需谨慎。
7. **E5 数据规模扫描只覆盖 churn**（D22，报告 §5.7）：25%/50%/75%/100% 四个规模点、各 5 种子，结论是“优势随样本减少而增强”，但未覆盖回归/多分类，也未按子集重调超参；不能把“小样本优势更强”外推到其他任务或超参预算。
