# 声明（DECLARATION）

本文件用于声明本复现工程的**代码来源、数据许可、AI 工具使用情况与个人贡献**，
以便验收者区分"我做的"与"别人的"。

## 一、本项目的性质

本项目是《数据分析与数据挖掘实践》课程期末项目的**论文复现**工作，不是原创方法。
被复现论文与上游代码的全部知识产权归原作者：

- 论文：Gorishniy, Y., Kotelnikov, A., & Babenko, A. *TabM: Advancing Tabular Deep
  Learning with Parameter-Efficient Ensembling*. ICLR 2025. arXiv:2410.24210
- 代码：https://github.com/yandex-research/tabm ，许可证 **Apache-2.0**，
  固定提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`

## 二、上游代码的使用方式

- 上游代码**未纳入本仓库版本控制**，由 `scripts/fetch_upstream.py` 按固定 commit 拉取到
  `third_party/tabm/`，因此不存在"整体复制他人代码而未注明来源"的问题。
- **截至当前提交，未修改任何上游源码**：所有实验均以
  `python bin/model.py <config.toml>` 原样调用。若后续为兼容性打补丁，必须在
  `third_party/UPSTREAM.md` 与 `docs/differences.md` 中逐条登记：改了哪个文件、为什么、
  对结果的影响。
- 本项目自有部分（`src/tabm_repro/`、`scripts/`、`tests/`、文档）采用 Apache-2.0，
  见 `LICENSE`。

## 三、数据来源与许可

| 项 | 内容 |
|---|---|
| 数据集 | TabM 论文配套数据：论文共 46 个数据集（38 个主基准 + 8 个 TabReD）；`data.tar` 覆盖 38 个主基准，本项目使用其中 `california`、`churn` |
| 分发地址 | `huggingface.co/datasets/rototoHF/tabm-data` → `data.tar` |
| 大小 / 校验 | 1,034,147,840 字节 / SHA-256 `d8038250…485d`（与 HF LFS oid 一致） |
| 原始出处 | `california` 来自 1990 年美国人口普查汇总（StatLib，Pace & Barry, 1997）；`churn` 来自 Kaggle Churn Modelling（SuperDataScience 课程数据）；上游数据包声明不额外施加新许可限制 |
| 原始许可 | `california` 原页未声明；`churn` 原页标注 Unknown（见 `data/README.md` 数据卡与报告表 2） |
| 是否入库 | **否**。仅提交下载方式与哈希，见 `data/README.md` |
| 隐私 | 两者均为公开的脱敏表格数据，不含个人身份信息 |

## 四、AI 工具使用声明

按课程规范"无论代码来源如何，提交者必须能解释、测试、标注引用并承担正确性责任"，
如实声明如下：

| 范围 | 使用情况 |
|---|---|
| 复现胶水代码（`src/tabm_repro/`、`scripts/`） | 在 AI 编程助手（WorkBuddy）协助下编写，作者逐行审查并运行验证 |
| 单元测试（51 个测试函数） | 同上；测试均可在本地与 CI 复跑通过 |
| 文档（README、docs/、本文件） | 由 AI 助手起草，作者核对事实与数字后定稿 |
| 实验执行与结果 | **全部在本机实际运行产生**，命令与日志见 `logs/`、`results/raw/`，无任何编造或引用他人结果冒充 |
| 论文数值 | 均引自论文原文（附录 E Table 18），引用处标注了表号 |

作者对以上内容的正确性负责，并可逐行解释实现细节。

## 五、个人贡献

- 环境贯通：Windows + CPU 下的依赖适配，torch 2.0.1 的 Windows checkpoint 缺陷定位与规避。
- 数据核验（E1）：划分复原、跨划分重复检测、预处理泄漏检查、RMSE / accuracy 独立复算。
- 实验编排：`export_configs.py` / `run_eval.py` / `run_catboost.py`，保证"除种子外与官方逐字节一致"。
- 基线补测：照搬 `tabular-dl-tabr` 的官方配置重跑 CatBoost 15 种子，与官方 `report.json` 逐种子对照（偏差 ≤2.6e-9）。
- 结果分析：同种子配对比对、参数量与耗时对照、差异诊断（20 条，见 `docs/differences.md`）。

## 六、明确未做的事（避免误读）

- 未复现论文全部 46 个数据集（38 主基准 + 8 TabReD），只做 2 个（`california`、`churn`），原因见差异表 D1。
- GBDT 基线**仅补齐 CatBoost**：上游 `exp/` 不含 GBDT 实现，CatBoost 按论文附录 D.17 指向的
  同团队仓库 `tabular-dl-tabr` 官方配置重跑（逐种子与官方一致）；XGBoost / LightGBM 与其余
  DL 基线仍未复现，见差异表 D2、D16。第二个基线的演化过程为：MLP×5 独立深集成（同族，
  只算一个基线族）→ 补 CatBoost 后满足"两个异族基线"。
- 调参阶段只做了缩减验证：`churn` 用官方搜索空间跑 20/100 trials（CPU 2 h 55 min），最优验证
  分 0.875 与官方 100 trials 的 0.874375 持平，但最优配置结构不同（5×160 对 4×192），
  `california` 未重跑、主结果仍复用作者最优配置，见 D17。
- 未追平论文的绝对数值（TabM / MLP）：CPU 与 GPU 的早停步数不同，允许存在小偏差，差异已量化；
  CatBoost 与官方逐种子一致，见 D16。

## 七、版本冻结与交付物一致性

规范 §8.3 要求"最终版本用标签冻结，且标签对应的代码、文档、配置与结果一致"。本项目以**版本链**
落实该要求，每个标签都指向一个自身自洽的 `main` 提交：

| 标签 | 对应提交 | 对应 PR | 冻结内容 |
|---|---|---|---|
| `v1.0.0` | `c8b9923` | #16 | 实验产物入库、E1 支持分类指标、报告 v1 |
| `v1.1.0` | `72326a2` | #17 | 补 CatBoost 基线，两数据集三族基线齐全 |
| `v1.2.0` | PR #20 合并后的 `main` 头（打标签时回填哈希） | #18、#19、#20 | 差异表三栏归类、README 贡献说明、图片相对路径修复、版本链说明、数据卡（指导书 §4.4 六项） |
| `v1.3.0` | `a1fbe98` | #22 | E4 深入分析最终版（k 消融 15 种子、次级指标、churn 调参缩减验证） |
| `v1.4.0` | `f597755` | #26 | 数据规模扫描（churn 4 规模点 × 5 种子）、报告 §5.8、README 口径与版本链同步 |
| `v1.4.1` | 合并提交（打标签时回填） | #29–#32 | 实验矩阵、提交自查表、E5 元数据/manifest/测试/配置、图 2 含 CatBoost、版本链对齐 |

**最终交付以 `v1.4.1` 为准**。若按规范原文"以 `v1.0.0` 冻结最终版本"理解，请以 `v1.4.1` 为最终
冻结标签：`v1.0.0` 是首个可交付版本，`v1.1.0`–`v1.4.0` 均为内容补充，**未改动任何实验结果**
（`results/raw/` 下的主结果 JSON 自 `v1.0.0` 起未再生变化；E5 新增的是独立文件
`data_scale__churn.json` 与 `fig5_data_scale.png`，不改动既有主结果）。Word 成品的数值取自同一批
产物，与 `v1.4.1` 上的 `docs/report.md` 一致。
