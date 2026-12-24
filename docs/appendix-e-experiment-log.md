# 附录 E 实验记录表

> 对应《数据分析与数据挖掘实践》指导书附录 E。一行一个实验块，字段与模板一致（模板 13 项）。
> 为便于阅读拆成两张表：E-1 记录编号、目的、代码版本与命令；E-2 记录数据、种子、输出、
> 结果、异常与结论。**运行环境为大表共用**，见表后说明。
> 代码版本指本仓库提交（上游固定为 `yandex-research/tabm@b53fd7cf`）。

## E-1 实验编号、目的、代码版本与命令

| 实验编号 | 日期与执行人 | 研究目的 | 代码版本 | 运行命令 | 配置文件 |
|---|---|---|---|---|---|
| E1 | 2026-12-13～14，邓晓慧 | 划分、预处理与指标复算是否与论文一致 | `c8b9923` | `python scripts/e1_data_check.py --data-dir third_party/tabm/paper/data/<ds> --run-dir third_party/tabm/paper/runs/tabm__<ds>/seed0` | 无独立配置（读取官方 toml 的运行产物） |
| E2-MLP | 2026-12-14，邓晓慧 | 官方单独调优的普通 MLP 基线（主张 A 的对照；结构与 TabM k=1 不同） | `c8b9923` | `python scripts/run_eval.py --dataset <ds> --model mlp --seeds 0-14` | `configs/e2_mlp_<ds>/seed*.toml` |
| E2-Ensemble | 2026-12-14，邓晓慧 | 5 成员显式集成的上界参照（与隐式集成对照） | `c8b9923` | `python scripts/make_ensemble.py --dataset <ds> --ensemble-size 5` | 复用 E2-MLP / E3 的预测，不重训 |
| E2-CatBoost | 2026-12-15，邓晓慧 | GBDT 基线（主张 C5 的对照） | `72326a2` | `python scripts/run_catboost.py --dataset <ds> --seeds 0-14` | `third_party/tabr_catboost/<ds>/2-evaluation/*.toml`（官方原样） |
| E3 | 2026-12-14，邓晓慧 | 主方法多种子复现（主张 A、B1、B2） | `c8b9923` | `python scripts/run_eval.py --dataset <ds> --model tabm --seeds 0-14` | `configs/e3_tabm_<ds>/seed*.toml` |
| E4-k | 2026-12-14～17，邓晓慧 | k 的消融：k=1 / 8 / 32（主张 C4） | `c8b9923`、`3816359` | `python scripts/run_eval.py --dataset <ds> --model tabm --seeds 0-14 --k 1`（k=8 同） | `configs/e4_tabm_<ds>_k1/`、`configs/e4_tabm_<ds>_k8/` |
| E4-计时 | 2026-12-14（训练）、2026-12-18（推理），邓晓慧 | 训练、推理、端到端三口径成本（主张 B2） | `c8b9923`、`3b03798` | `python scripts/run_inference_time.py --dataset <ds> --model <mlp|tabm>` | 同主配置（计时开关由脚本控制） |
| E4-次级 | 2026-12-17，邓晓慧 | R²/MAE、ROC-AUC/F1、混淆矩阵与分组误差（指导书 §5.3） | `3816359` | `python scripts/run_secondary_metrics.py --dataset <ds>` | 读取已训练 `predictions.npz`，不重训 |
| E4-调参 | 2026-12-16，邓晓慧 | churn 上调参预算缩减验证（20 / 100 trials） | `ea8e351` | `cp configs/e4_churn_tuning_20trials.toml <runs>/ && TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_tuning.py <runs>/churn_tuning20` | `configs/e4_churn_tuning_20trials.toml`（仅 `n_trials` 100→20） |
| E5 | 2026-12-18，邓晓慧 | 固定超参下优势是否随样本减少而减弱（可选扩展） | `342ee8b` | `python scripts/sample_subsets.py --dataset churn --fracs 0.25,0.50,0.75,1.00 --seeds 0-4` → `python scripts/run_data_scale.py ...` → `python scripts/analyze_data_scale.py` | `configs/e5_data_scale_churn/` |

## E-2 数据、种子、输出、结果、异常与结论

| 实验编号 | 数据版本与划分 | 随机种子 | 输出路径 | 主要结果 | 异常与处理 | 初步结论 |
|---|---|---|---|---|---|---|
| E1 | california 13,209/3,303/4,128；churn 6,400/1,600/2,000（官方固定划分，数据包 SHA-256 已校验） | 沿用官方 seed0 产物 | `results/raw/e1_data_check__<ds>.json` | 四项核验全部通过（`all_passed=true`）：california RMSE 复算与官方 `report.json` 最大偏差 1.6e-08；churn accuracy 完全相等 | 初版只实现回归指标，分类项缺失 → 补 metrics 分支后重跑（`c8b9923`） | 划分、预处理与指标口径可信，可作为后续对照基准 |
| E2-MLP | 同上 | 0–14（15 个） | `results/raw/mlp__<ds>.json` | california RMSE 0.4931±0.0048；churn Acc 0.8552±0.0025 | 无 | 官方单独调优的普通 MLP 基线可用于检验官方配置下的主张 A；主比较不能单独分离结构因果效应 |
| E2-Ensemble | 同上 | 0–14（按连续 5 个种子一组，共 3 组五成员集成） | `results/raw/mlp_ensemble__<ds>.json`、`tabm_ensemble__<ds>.json` | california：5 个独立 MLP 平均 0.4863，单个 TabM(k=32) 0.4414，后者好 0.0448 | 只读已有 `predictions.npz`，无重训 | 在这 3 组固定分组下，TabM 单模型的性能已接近或超过显式 5 成员平均；分组未穷尽所有组合 |
| E2-CatBoost | 同上 | 0–14（15 个） | `results/raw/catboost__<ds>.json` | california 0.4294±0.0012；churn 0.8582±0.0017 | 初版只存 `report.json`、缺逐样本预测 → 12-17 补跑以支持同种子配对与次级指标（`logs/catboost_rerun_predictions_2026-12-17.log`） | 方向与 Table 18 一致：california 输、churn 略胜 |
| E3 | 同上 | 0–14（15 个） | `results/raw/tabm__<ds>.json`、`tabm__<ds>__timing.json` | california 0.4414±0.0011；churn 0.8613±0.0013；参数量 438,688 / 194,112 | Windows 下 torch 2.0.1 无法保存反斜杠绝对路径 checkpoint → 固定 2.5.1+cpu（差异 D3）；CPU 下 AMP 自动关闭（D6） | 四行主结果均落在论文 Table 18 的 1σ 内，主张 A 成立 |
| E4-k | 同上 | 0–14（每档 15 个） | `results/raw/tabm__<ds>__k1.json`、`__k8.json` | california 0.4920 / 0.4578 / 0.4414；churn 0.8535 / 0.8602 / 0.8613 | k=1、k=8 初版仅 5 种子 → 12-17 补至 15（`logs/k_ablation_to15_2026-12-17.log`） | california 两段单调改善；churn 在 k=8→32 已饱和，收益递减成立 |
| E4-计时 | 同上 | 训练：MLP 与 TabM k=32 的受控子批各 2 个；k=1/8 为同掩码 15 个正式种子；推理：seed 0 重复 5–7 次取中位数 | `*__timing.json`、`results/raw/inference_time__*.json` | 每种子训练：california MLP 0.41 min / TabM k=32 59.60 min；churn 0.68 / 1.85 min。推理：california 0.0011 / 0.3753 s；churn 0.0315 / 0.0926 s | 初版计时受其他进程干扰 → 统一绑性能核（掩码 `0xFFF`）后重测；不同批次只作近似成本画像 | B2 作为跨任务一般主张不成立：churn 约 2.73×，低于 3×阈值；california 约 145×，不通过。推理同样随 k 上升 |
| E4-次级 | 同上 | 0–14（与主结果同批预测） | `results/raw/secondary_metrics__<ds>.json` | california R² 0.8135（MLP）/ 0.8505（TabM）/ 0.8586（CatBoost）；churn ROC-AUC 0.8486 / 0.8594 / 0.8596，Macro-F1 0.7289 / 0.7407 / 0.7284 | 无（独立实现复算，不读上游指标字段） | 补充指标与主指标排序一致；但三模型正类召回仅 0.41–0.45，Accuracy 主要来自多数类 |
| E4-调参 | 同上 | Optuna TPE 20 trials（单次搜索，不按种子重复） | `results/raw/e4_churn_tuning20.json` | 最优验证 Acc 0.875（官方 100 trials 0.874375）；最优结构 5×160、187,456 参数；官方 4×192、194,112 参数 | CPU 实际耗时 2 h 55 min，远超 35 min 预估（搜索抽到 4.6M 参数配置）；仅 churn 可承担 | 20 trials 已接近官方 100 trials 的验证分，但最优配置不唯一，不能声称复现出作者配置 |
| E5 | churn 训练集按标签分层抽 25/50/75/100%；val/test 不变 | 0–4（每规模 5 个） | `results/raw/data_scale__churn.json`、`data_subset__churn_f*_s*.json`；`results/figures/fig5_data_scale.png` | Δ(0.25)=+0.0138、Δ(0.50)=+0.0065、Δ(0.75)=+0.0075、Δ(1.00)=+0.0054，四个规模均 5/5 同号 | 子集 `info.json` 初版误记全量样本数 → 12-18 修正元数据并补 manifest（PR #29/#30） | 小样本下优势更强（约为全量的 2.6 倍），事先判据成立；只覆盖 churn，不外推到回归 |

## 共用运行环境

| 项 | 内容 |
|---|---|
| 操作系统 | Windows 11 23H2（内部版本 22631） |
| 硬件 | Intel Core i7-13700H（6 性能核 + 8 能效核，20 逻辑线程），16 GB 内存，无独立 GPU |
| Python / 环境 | Python 3.10.22，conda 环境 `tabm` |
| 框架 | PyTorch 2.5.1+cpu（CPU 下 AMP 由上游逻辑自动关闭）；CatBoost 1.2.10 |
| 关键依赖 | NumPy 1.26.3、pandas 2.1.1、scikit-learn 1.3.x（完整清单见 `docs/environment.md`、`logs/env-freeze-2026-12-13.txt`） |
| 上游代码 | `yandex-research/tabm@b53fd7cf`（Apache-2.0），未修改源码 |
| 计时条件 | 进程绑定性能核，`TABM_CPU_AFFINITY_MASK=0xFFF`；训练耗时按每种子折算 |
