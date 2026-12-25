# Issue 创建清单

本文件用于在 GitHub 网页上逐条创建 Issue。每条已按《Python 与 GitHub 工程代码规范》8.3 的要求写好：**背景、目标、验收条件、负责人、截止时间**，并给出建议标签。

创建方式：打开 `https://github.com/xiaohui666-debug/tabm-repro/issues/new` → 填标题 → 粘贴代码块内的正文 → 右侧选标签 → Create。

## 为什么此前没有 Issue

2026-12-14 首次尝试通过连接器创建时返回：

```
POST https://.../repos/xiaohui666-debug/tabm-repro/issues
403 Resource not accessible by integration
```

该 GitHub App 有 `Issues: read` 与 `Pull requests: write`，但**没有 `Issues: write`**。因此此前 5 个 PR 都走了「分支 → PR → CI → 合并」的完整流程，唯独 issue 这一环缺失，PR 正文中也没有 `Closes #N`。

---

# 一、待办（保持 open）

## 1. [P1] 补测第二个基线：CatBoost（本机实测）

- **标签**：`experiment`、`priority-high`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-16

```markdown
## 背景

指导书「任务 5 核心复现」与第 11 章评分要求**主方法 + 两个基线**。目前仓库只有 MLP 一个实测基线；CatBoost 的数值（california 0.4294±0.0012 / churn 0.8582±0.0017）仅引用论文附录 E Table 18，未经本机验证，属「基线数量存在明显不足」。

## 目标

在同一数据划分、同一随机种子编号下跑通 CatBoost，得到可逐种子配对比较的第二个实测基线。

## 验收条件

- [ ] california / churn 各 3 个种子（seed 0–2，与 TabM / MLP 同编号）
- [ ] 数据划分与 `docs/environment.md` 记录一致（同一 `paper/data` 目录，`.fit()` 只喂 train）
- [ ] 结果写入 `results/raw/catboost__<dataset>.json`，字段与现有汇总对齐：`n / mean / std / min / max / scores / wall_seconds / upstream_commit`
- [ ] 与论文 Table 18 的偏差写入 `docs/differences.md`
- [ ] 报告中可判定「支持 / 不支持」：预期 california 上 CatBoost 优于 TabM（0.4294 < 0.4414），用以说明论文**并未**主张全面击败 GBDT

## 负责人

@xiaohui666-debug（由代理执行）

## 截止时间

2026-12-16

## 备注

官方仓库 `yandex-research/tabm` 不含 GBDT 实现，需引入 CatBoost，作为新增第三方依赖在 README「数据与第三方代码来源」登记版本与许可证（Apache-2.0）。CPU 预估 1 小时。
```

---

## 2. [P1] MLP×5 深度集成基线（验证 TabM ≈ k 模型集成）

- **标签**：`experiment`、`priority-high`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-17

```markdown
## 背景

论文的核心主张之一是 TabM 的隐式集成与 k 个独立模型的深度集成效果相当（正文 Empirical analysis 一节）。当前该主张在 `docs/claims.md` 中标记为 D 条、状态「未复现」，只能引用论文，缺本地证据。

## 目标

用官方 `bin/ensemble.py` 训练 5 个独立 MLP 并取平均预测，与 TabM k=32 对比精度与成本。

## 验收条件

- [ ] california / churn 各训练 5 个 MLP 成员（官方 `exp/mlp/<dataset>/0-evaluation` 原配置，仅改 seed）
- [ ] 集成精度与 TabM k=32 同数据集结果对比，给出差值与是否显著
- [ ] 成本对比：参数量与训练墙钟，验证「TabM 参数量约为同等规模集成的 1/24」这一条
- [ ] 结果写入 `results/raw/mlp_ensemble__<dataset>.json` 并用于报告「效率」一节

## 负责人

@xiaohui666-debug（由代理执行）

## 截止时间

2026-12-17

## 备注

MLP 极快（california 0.13 秒/轮），预估 1 小时内完成。注意：TabM k=32 的计算量约为单个调参 MLP 的 100 倍（california）/ 1.8 倍（churn），报告中「高效」必须明确比较对象是**同等规模的深度集成**，不是单个 MLP。
```

---

## 3. [P1] 报告正文与图表（6000–9000 字 / 6 表 / 3 图）

- **标签**：`docs`、`priority-high`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-19

```markdown
## 背景

`docs/archive/report_v1.4.1_work_draft.md` 对应早期报告工作稿，当时仅 1,138 字、1 张图。指导书要求正文 6000–9000 字、6 张必备表，并至少包含一张架构图或方法流程图。

## 目标

产出可通过验收的报告正文与全部图表。

## 验收条件

- [ ] 正文汉字数 6000–9000（用脚本统计 `[\u4e00-\u9fff]` 计数，不用字数估计）
- [ ] 6 张表：主结果、配对对比、k 消融、成本、差异诊断、环境与复现条件
- [ ] 图 ≥3 张：配对散点（含 y=x 参考线）、种子分布箱线、k–性能曲线
- [ ] 与 `docs/claims.md` 的主张–证据映射一一对应，每条主张标注「支持 / 部分支持 / 未复现」
- [ ] 引用论文位置标注到节（如「附录 E Table 18」「附录 D.2」）
- [ ] 所有数值可由 `results/raw/*.json` 复算，不出现手工填写的数字

## 负责人

@xiaohui666-debug

## 截止时间

2026-12-19
```

---

## 4. [P2] 差异表补三条 + README 补两节

- **标签**：`docs`、`priority-medium`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-18

```markdown
## 背景

两处规范缺口：

1. `docs/differences.md` 未记录三项新发现——调参阶段未复现、CPU 亲和性适配、TabM 相对 MLP 的成本比；
2. README 缺规范 8.1 第 9 项「主要结果与指标口径」与第 11 项「团队分工与贡献说明」。

## 目标

补齐差异诊断与 README 的必备结构。

## 验收条件

- [ ] 差异表新增：调参阶段未复现（实质差异）、CPU 亲和性绑定（不影响数值，已用同种子逐位相同证明）、成本比高度依赖基线规模
- [ ] 差异表按「方法 / 实现细节 / 实验设置」三栏归类，无差异项明确写「一致」及一致之处
- [ ] README 新增「主要结果与指标口径」：给出 california RMSE、churn accuracy 的口径定义与 15 种子 mean±std
- [ ] README 新增「团队分工与贡献说明」：以 issue、PR、提交记录为证据，不写口头说明
- [ ] 所有文档内链接可点（无死链）

## 负责人

@xiaohui666-debug

## 截止时间

2026-12-18
```

---

## 5. [P2] 结果入库、合并 main、v1.0.0 冻结

- **标签**：`docs`、`priority-medium`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-20

```markdown
## 背景

当前状态：

- `results/raw/` 下 12 份汇总 JSON 全部未提交（含 TabM/MLP 两数据集、k 消融、计时批次）；
- 工作分支 `docs/compliance-fixes` 领先 `main`，`main` 不是最新可运行版本；
- 规范 8.3 要求最终版本用 `v1.0.0` 标签冻结，且标签对应的代码、文档、配置与结果必须一致。

## 目标

把实验产物入库，`main` 回到唯一可运行主分支，打 `v1.0.0`。

## 验收条件

- [ ] `results/raw/*.json` 全部入库，单文件均小于 100 KB，无绝对路径
- [ ] 提交信息符合 Conventional Commits，不含「update」「修改一下」「final」等无效信息
- [ ] `main` 上 CI 绿色（ruff format / ruff check / pytest 全通过）
- [ ] 合并后删除已合并的远端短分支
- [ ] `v1.0.0` 标签指向与 README 所述结果一致的提交
- [ ] 标签对应的仓库在干净环境内可按 README 跑通最小示例

## 负责人

@xiaohui666-debug

## 截止时间

2026-12-20

## 依赖

建议在「第二个基线」「报告正文」两项关闭后执行。
```

---

## 6. [P2] churn 20 trials 调参验证（补「调参阶段未复现」缺口）

- **标签**：`experiment`、`priority-medium`
- **负责人**：xiaohui666-debug
- **截止时间**：2026-12-18

```markdown
## 背景

本次复现直接采用作者 100 trials TPE 搜索得到的最优配置，未独立重跑调参。这是与原文的**实质差异**，已在 `docs/differences.md` 登记。为了把该缺口从「完全未验证」降级为「缩减复现」，补一个小规模调参对照。

## 目标

在 churn 上用官方 `bin/tune.py` 与作者同一搜索空间跑 20 trials，验证搜索流程可用，并对比我们得到的最优验证分与作者配置在同一验证集上的表现。

## 验收条件

- [x] `python bin/tune.py exp/tabm/churn/0-tuning` 以 `n_trials = 20` 跑完（官方配置原样，不改搜索空间）
- [x] 记录最优验证分与作者 `exp/tabm/churn/0-tuning/report.json` 的 100 trials 结果对比
- [x] 若 20 trials 的最优配置落点接近作者值，差异表把该项从「未复现」改为「缩减复现（20/100 trials）」
- [x] 若结论相反（差距明显），如实记录并说明可能原因
- [x] 结果与结论写入报告「实验设置」一节（终稿为报告 §5.6）

## 负责人

@xiaohui666-debug（由代理执行）

## 截止时间

2026-12-18

## 备注

作者 GPU 上 100 trials 用 9 分 21 秒；本机纯 CPU 20 trials 实测 **2 小时 55 分**（绑性能核 `0xFFF`；搜索空间抽到的参数量从 23,616 到 4,597,056，平均约 8.8 分钟/trial，远超 35 分钟预估）。此项为**可选补强**，不影响主结果成立。结果见 `results/raw/e4_churn_tuning20.json` 与报告 §5.6：最优 val 0.875（官方 0.874375）、最优配置 5×160（官方 4×192）、最优不唯一。
```

---

# 二、追溯登记（建完立即 Close）

以下四项工作在 Issue 机制启用前已完成，补建目的是让 PR ↔ Issue 链条完整。正文已注明「追溯登记」，不伪造时间线。

创建后在页面底部选择 **Close as completed**。

## 7. [R1] 环境贯通与冒烟证据归档

- **标签**：`docs`
- **对应 PR**：#1

```markdown
## 背景

本项目 issue 机制在 2026-12-14 才启用，此前工作只有 PR 记录。本条为**追溯登记**（2026-12-14 补建），用于补齐任务与交付的对应关系，不代表该工作发生在建 issue 之后。

## 目标

固定上游代码版本并归档环境可用性证据。

## 完成情况

- 上游固定为 commit `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（Apache-2.0）
- 官方冒烟配置 `exp/debug/0.toml` 跑通：337 epochs / 23.8 秒 / EXIT=0
- 环境清单与日志归档至 `docs/environment.md`

## 验收条件

- [x] 上游 commit 在文档中固化，可复现拉取
- [x] 冒烟测试可执行且成功
- [x] 环境差异（torch 2.0.1 → 2.5.1、Linux+CUDA → Windows+CPU）写入差异表

## 交付

PR #1 `docs: 归档 G2 环境清单与冒烟证据`
```

---

## 8. [R2] E1 数据与指标核验

- **标签**：`experiment`
- **对应 PR**：#4（PR #2 为其前置重复提交）

```markdown
## 背景

**追溯登记**（2026-12-14 补建）。对应工作已于 2026-12-13 由 PR #4 交付。

## 目标

在正式跑实验前，独立验证数据划分与指标实现正确，避免用错误的数据或口径做多种子实验。

## 完成情况

四项核验全部通过：

| 核验项 | 结果 |
|---|---|
| 划分尺寸 | 13,209 / 3,303 / 4,128，合计 20,640，与 `info.json` 一致 |
| 跨划分重复行 | 0 |
| 原始特征是否预归一化 | 未预归一化（均值非 0、方差非 1） |
| `.fit()` 是否只喂 train | 是 |

独立复算 RMSE 与官方实现相差 6.2e-09 ~ 1.8e-08。

## 验收条件

- [x] 核验脚本 `scripts/e1_data_check.py` 可重复执行
- [x] 结果写入 `src/tabm_repro/e1.py`，附合成数据单元测试
- [x] 核验结论写入 `docs/` 并在报告中引用

## 交付

PR #4 `feat(e1): 实现数据与指标核验并附合成数据测试`
```

---

## 9. [R3] E2/E3 多种子批量评估脚本

- **标签**：`experiment`
- **对应 PR**：#3

```markdown
## 背景

**追溯登记**（2026-12-14 补建）。对应工作已于 2026-12-13 由 PR #3 交付。

## 目标

支持「固定配置、只改随机种子」的批量评估，保证除 seed 外配置逐字节不变。

## 完成情况

- `rewrite_config` 只改写 `seed`（消融时再改 `k`），其余内容逐字节不变
- `summarize_reports` 输出 mean±std（ddof=1）、参数量、best_step 中位数
- `--resume` 支持断点续跑，复用已有结果时不清零实测耗时
- churn seed 0 验证：accuracy 0.8595，参数量 194,112，与官方逐位一致

## 验收条件

- [x] 改写逻辑有单元测试覆盖
- [x] 单种子结果与官方实现一致（参数量、指标均逐位相同）
- [x] 结果汇总字段固定，可供报告直接引用

## 交付

PR #3 `feat(e2e3): 多种子评估批量脚本与 churn 单种子验证`
```

---

## 10. [R4] 交付文档补齐与数字修正

- **标签**：`docs`
- **对应 PR**：#5

```markdown
## 背景

**追溯登记**（2026-12-14 补建）。对应工作已于 2026-12-13 由 PR #5 交付。

## 目标

补齐复现交付物，并把此前估计值替换为实测值。

## 完成情况

- 新增 `REPRODUCTION.md`、`DECLARATION.md`、`docs/differences.md`、`docs/paper-card.md` 及报告工作稿（现归档于 `docs/archive/report_v1.4.1_work_draft.md`）
- 数据划分尺寸由估计值 16,512 修正为实测 13,209 / 3,303 / 4,128
- 修复文档中的死链

## 验收条件

- [x] 交付物清单与指导书要求的 8 项任务对应
- [x] 文档内数字均来自实测或论文原文，不保留估计值
- [x] 链接可点

## 交付

PR #5 `docs: 补齐复现交付物并修正文档数字（含两处数据修复）`
```

---

# 三、创建后回填

建完后请把编号回填到下表，我据此更新 `docs/claims.md`、`DECLARATION.md` 与后续 PR 正文（补 `Closes #N`）。

> **编号说明**：GitHub 的 issue 与 PR 共用同一编号序列。仓库已有 PR #1–#5，因此本批 issue 从 #6 起。下表「计划序号」是本文件内的条目编号，与 GitHub 实际编号不同。

| 计划序号 | 标题 | GitHub 编号 | 状态 |
|---|---|---|---|
| 7 | 环境贯通与冒烟证据（追溯） | **#6** | closed（Done） |
| 8 | E1 数据与指标核验（追溯） | **#7** | closed（Done） |
| 9 | E2/E3 多种子批量脚本（追溯） | **#8** | closed（Done） |
| 10 | 交付文档补齐（追溯） | **#9** | closed（Done） |
| 1 | 补测第二个基线：CatBoost | 待建（预期 #10） | open |
| 2 | MLP×5 深度集成基线 | 待建（预期 #11） | open |
| 3 | 报告正文与图表 | 待建（预期 #12） | open |
| 4 | 差异表补三条 + README 补两节 | 待建（预期 #13） | open |
| 5 | 结果入库与 v1.0.0 冻结 | 待建（预期 #14） | open |
| 6 | churn 20 trials 调参验证 | 未单建（本地完成，见 D17 / 报告 §5.6） | done |

## PR ↔ Issue 对应关系

| Issue | 交付 PR | 关联方式 |
|---|---|---|
| #6 | #1 `docs: 归档 G2 环境清单与冒烟证据` | issue 正文「交付」段 + PR 正文 `Closes #6` |
| #7 | #4 `feat(e1): 实现数据与指标核验并附合成数据测试` | issue 正文「交付」段 + PR 正文 `Closes #7` |
| #8 | #3 `feat(e2e3): 多种子评估批量脚本与 churn 单种子验证` | issue 正文「交付」段 + PR 正文 `Closes #8` |
| #9 | #5 `docs: 补齐复现交付物并修正文档数字（含两处数据修复）` | issue 正文「交付」段 + PR 正文 `Closes #9` |

> PR #2 为 PR #4 的前置重复提交（同分支 `exp/e1-data-check`），实际交付以 #4 为准。

## 标签说明

规范建议使用 `bug`、`feature`、`docs`、`experiment`、`priority-high` 等少量一致标签。GitHub 默认只有 `bug`、`enhancement`、`documentation` 等，需在仓库 Labels 页先新建：

- `experiment`（颜色建议 `0e8a16`）
- `priority-high`（`b60205`）
- `priority-medium`（`fbca04`）
- `docs`（`0075ca`）

若懒得建，可临时用默认标签替代：`experiment` → `enhancement`，`docs` → `documentation`，优先级留在标题的 `[P1]`/`[P2]` 前缀里。
