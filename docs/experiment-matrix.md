# 实验矩阵（E0–E5）

> 对应指导书 §5.1 与 §3.5。目的：把“实验—问题—最低要求—产物”集中到一张表，
> 使报告、README、`results/raw/`、`configs/` 能互相索引。
> 所有运行均由脚本产生，数字来源见各行的结果文件。

## 一、E0–E5 任务矩阵

| 实验 | 回答的问题 | 指导书最低要求 | 本项目实际完成 | 产物 |
|---|---|---|---|---|
| E0 冒烟 | 数据与代码链路能否跑通 | 小数据、少轮次、单次运行 | california debug 配置，337 epoch，1,281 参数，23.8 s | `logs/smoke-2026-12-13.log` |
| E1 数据与指标 | 输入与评价是否与论文一致 | 核对划分、预处理、指标小样例 | 两数据集四项核验（样本数/划分/重复/预处理泄漏/指标复算） | `results/raw/e1_data_check__*.json`、`data/README.md` |
| E2 基线 | 参照结果是否可信 | 至少 1 个简单基线（标准 2 个） | MLP 15 种子；MLP×5 显式集成 3 组×5；CatBoost 15 种子 | `results/raw/{mlp,mlp_ensemble,catboost}__*.json` |
| E3 主方法 | 核心性能主张是否成立 | 相同协议、至少 3 种子 | TabM k=32，15 种子 × 2 数据集 | `results/raw/tabm__*.json`、`configs/e3_tabm_*` |
| E4 深入分析 | 为什么有效/在哪里失效 | 消融/参数/效率/鲁棒性/错误分析至少一项 | k=1/8/32 各 15 种子；训练/推理/端到端成本；稳定性；R²/MAE/ROC-AUC/F1/混淆矩阵；churn 调参缩减 | `results/raw/tabm__*__k{1,8}.json`、`*__timing.json`、`inference_time__*.json`、`secondary_metrics__*.json`、`e4_churn_tuning20.json` |
| E5 扩展 | 新条件下是否仍成立 | 明确假设、只改一个主要因素、正负结果与局限 | churn 训练集比例 25/50/75/100%，各 5 种子；MLP 与 TabM 共用同一子集；固定全量超参 | `results/raw/data_scale__churn.json`、`results/figures/fig5_data_scale.png`、`docs/e5_data_scale_design.md` |

## 二、运行网格

| 模型/实验 | 数据集 | k | 种子 | 配置（提交物） | 结果 |
|---|---|---|---|---|---|
| TabM 主方法 | california | 32 | 0–14 | `configs/e3_tabm_california/` | `tabm__california.json` |
| TabM 主方法 | churn | 32 | 0–14 | `configs/e3_tabm_churn/` | `tabm__churn.json` |
| MLP 基线 | california / churn | 1 | 0–14 | `configs/e2_mlp_california/`、`configs/e2_mlp_churn/` | `mlp__*.json` |
| MLP×5 显式集成 | california / churn | — | 3 组×5 | 复用 MLP 预测，无新配置 | `mlp_ensemble__*.json` |
| CatBoost 基线 | california / churn | — | 0–14 | `third_party/tabr_catboost/`（官方同源） | `catboost__*.json` |
| TabM k 消融 | california / churn | 1 / 8 | 0–14 | `configs/e4_tabm_<ds>_k{1,8}/` | `tabm__*__k1.json`、`tabm__*__k8.json` |
| 计时批次 | california / churn | 1/8/32 | 0–1 | 同主配置，仅加计时 | `*__timing.json` |
| 推理/端到端 | california / churn | 1/8/32 | 已有 checkpoint | `scripts/run_inference_time.py` | `inference_time__*.json` |
| 次级指标 | california / churn | 32 | 0–14 | 读取 `predictions.npz`，不重训 | `secondary_metrics__*.json` |
| churn 调参缩减 | churn | 32 | 单 trial | `configs/e4_churn_tuning_20trials.toml` | `e4_churn_tuning20.json` |
| E5 数据规模 | churn | 32 | 0–4 × 4 规模 | `configs/e5_data_scale_churn/`（由 `sample_subsets.py` 生成） | `data_scale__churn.json` |

## 三、实验编号 → 命令 → 产物

| 编号 | 命令（在仓库根执行） | 产物 |
|---|---|---|
| E0 | `python scripts/run_eval.py --dataset california --model tabm --seeds 0 --dry-run` 后按 README 冒烟 | `logs/smoke-2026-12-13.log` |
| E1 | `python scripts/e1_data_check.py --data-dir third_party/tabm/paper/data/california --run-dir third_party/tabm/paper/runs/tabm__california/seed0`（churn 同；`--out` 可指定输出路径） | `results/raw/e1_data_check__*.json` |
| E2-MLP | `python scripts/run_eval.py --dataset <ds> --model mlp --seeds 0-14` | `mlp__<ds>.json` |
| E2-CatBoost | `python scripts/run_catboost.py --dataset <ds> --seeds 0-14` | `catboost__<ds>.json` |
| E3 | `python scripts/run_eval.py --dataset <ds> --model tabm --seeds 0-14` | `tabm__<ds>.json` |
| E4-k | `python scripts/run_eval.py --dataset <ds> --model tabm --seeds 0-14 --k 1`（k=8 同） | `tabm__<ds>__k1.json`、`tabm__<ds>__k8.json` |
| E4-计时 | `python scripts/run_inference_time.py ...` | `inference_time__*.json`、`*__timing.json` |
| E4-次级 | `python scripts/run_secondary_metrics.py ...` | `secondary_metrics__*.json` |
| E5 | `python scripts/sample_subsets.py --dataset churn --fracs 0.25,0.50,0.75,1.00 --seeds 0-4` 后 `python scripts/run_data_scale.py ...` | `data_scale__churn.json`、`configs/e5_data_scale_churn/`、`results/raw/data_subset__*.json` |

## 四、图表索引

| 图/表 | 内容 | 来源 |
|---|---|---|
| 图 1 | TabM 数据流与训练/推理差异 | `scripts/make_flowchart.py` → `results/figures/fig0_pipeline.png` |
| 图 2 | 主结果 | `scripts/make_figures.py` → `fig1_main_scores.png` |
| 图 3 | 同种子配对 | `fig2_seed_pairing.png` |
| 图 4 | k 敏感性 | `fig4_k_sweep.png` |
| 图 5 | 成本 | `fig3_cost.png` |
| 图 6 | E5 数据规模 | `fig5_data_scale.png` |
| 表 3 / 表 5 | 主结果、CatBoost 同种子配对 | `results/raw/*.json` |
| 表 6 / 表 C4 | 混淆矩阵、补充指标（附录 C） | `secondary_metrics__*.json` |
| 表 7 / 表 8 | k 消融、显式集成 | `tabm__*__k*.json`、`tabm_ensemble__*.json` |
| 表 9 / 表 10 | 参数与训练耗时、推理与端到端耗时 | `*__timing.json`、`inference_time__*.json` |
| 表 C5（附录 C） | 调参缩减验证 | `e4_churn_tuning20.json` |
| 表 C6（附录 C） | E5 数据规模 | `data_scale__churn.json` |

## 五、已知缺口

1. E5 的派生数据目录在 `third_party/.../data/churn_scale_*`（被 ignore），提交包通过 `sample_subsets.py`、`results/raw/data_subset__*.json` 与 `configs/e5_data_scale_churn/` 重建与核验。
2. 图 2（主结果）已含 CatBoost；论文 Table 18 的 GBDT 数值来自其他论文复现，非本仓库同协议结果，因此图中不画 CatBoost 的虚线参照。
3. 计时批次（`*__timing.json`）的配置由 `run_eval.py` 在 `runs/` 下生成，未单独导出到 `configs/`；它们与主配置只差计时开关，主配置已入库。
