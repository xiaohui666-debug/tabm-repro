# 附录 H 两周任务看板

> 对应《数据分析与数据挖掘实践》指导书附录 H（10 次课 × 3 学时）。个人独立完成，负责人一栏
> 均为本人。状态用词：未开始、进行中、待复核、已完成、阻塞。日期为实际执行日期（2026-12-13 起），
> 课次按指导书第 10 章的节奏对应，非课程实际排课日期。

| 课次 | 计划 | 负责人 | 产物路径 | 状态与问题 |
|---|---|---|---|---|
| 第 1 次 | 课程说明、选题与两周可行性评估；确定核心表图；固定上游 commit、下载数据 | 邓晓慧 | 报告目录下 `TabM_论文选题审批表.docx`；`DECLARATION.md`（上游 `b53fd7cf`）；`data/README.md`（SHA-256 校验） | **待复核**：内容已与最终方案对齐，缺教师签字（G1） |
| 第 2 次 | 三轮阅读、方法拆解、主张—证据映射、实验预算 | 邓晓慧 | `docs/paper-card.md`（事实卡+方法图）、`TabM_方法流程图.png`、`docs/experiment-matrix.md`、`docs/appendix-c-claims-evidence.md` | **已完成** |
| 第 3 次 | 建环境、定位入口、冒烟测试、建立日志规范 | 邓晓慧 | `docs/environment.md`、`logs/smoke-2026-12-13.log`、`logs/env-freeze-2026-12-13.txt`、`requirements.txt`、`pyproject.toml`、CI（`.github/workflows/ci.yml`） | **已完成**（G2 通过） |
| 第 4 次 | 核验数据划分、预处理与指标复算；跑简单基线初值 | 邓晓慧 | `results/raw/e1_data_check__*.json`、`mlp__*.json`（seed 0） | **已完成** |
| 第 5 次 | 补齐基线、启动主方法、监控损失与资源 | 邓晓慧 | `results/raw/catboost__*.json`、`tabm__*.json`（seed 0） | **已完成** |
| 第 6 次 | 多种子汇总、与原文对照、排查第一轮差异 | 邓晓慧 | 15 种子主结果（`results/raw/tabm__*.json`、`mlp__*.json`）、`docs/differences.md`（D1–D22） | **已完成** |
| 第 7 次 | 消融、参数与时间效率、错误分析 | 邓晓慧 | `tabm__*__k1.json`、`__k8.json`、`secondary_metrics__*.json`、`inference_time__*.json`、`fig3_cost.png`、`fig4_k_sweep.png` | **已完成**（G3 通过） |
| 第 8 次 | 统计汇总与可视化、逐项诊断、形成结论边界；可选扩展 | 邓晓慧 | `fig1_main_scores.png`、`fig2_seed_pairing.png`、`fig5_data_scale.png`、`e4_churn_tuning20.json`、`data_scale__churn.json`、报告 §6–7 | **已完成** |
| 第 9 次 | 报告初稿、README 与复跑手册、交叉检查 | 邓晓慧 | 报告目录下课程报告（按课程命名规范，含学号的文件名不写入仓库）、`README.md`、`REPRODUCTION.md`、`docs/self-check.md`、`docs/appendix-e-experiment-log.md` | **已完成**：报告、README 与复跑手册已收口；干净环境复跑见 `docs/clean-env-check.md`，参考文献核对见 `docs/references-check.md` |
| 第 10 次 | 成果演示、随机提问与现场复跑抽查、归档 | 邓晓慧 | 报告目录下答辩 PPT 与其同名 PDF（文件名含学号，不写入仓库）、`docs/appendix-c-claims-evidence.md`、`docs/appendix-h-task-board.md`、`docs/qa.md` | **待复核**：交付材料与答辩提纲已完成；唯一外部待办为 G1 教师签字 |

## 阻塞与遗留事项

| 事项 | 状态 | 说明与下一步 |
|---|---|---|
| G1 教师签字 | 待复核 | 审批表内容已按最终方案修订，需任课教师签"教师意见"栏 |
| 干净环境复跑（附录 F 第 11 项） | 已完成 | `docs/clean-env-check.md`：干净 conda 环境安装后 `pytest` 53 passed，上游冒烟退出码 0，test score −0.5483698 |
| 参考文献逐条核对（附录 F 第 13 项） | 已完成 | `docs/references-check.md`：正文引用 1–14 全覆盖，逐条核对作者、题名、会议/卷页与链接 |
| 答辩演练（附录 F 第 16 项） | 已完成 | `docs/qa.md` 已整理 5 分钟讲稿锚点与常见问答；答辩时以最终 Word 报告口径为准 |
