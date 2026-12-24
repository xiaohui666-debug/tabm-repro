# results/raw 说明

本目录是原始结果 JSON（只存文本汇总，checkpoint、预测文件与日志不入库）。
数值由 `scripts/` 下的脚本直接产出，报告表 6–表 16 与图 2–图 6 均可由此复算。

## 文件命名

- `tabm__<dataset>.json` / `mlp__<dataset>.json` / `catboost__<dataset>.json`：主结果，15 种子。
- `tabm__<dataset>__k1.json` / `__k8.json`：k 消融，15 种子；k=32 即主结果文件。
- `*__timing.json`：同掩码（`0xFFF`）受控计时子批（n=2）。
- `inference_time__mlp__<dataset>.json`、`inference_time__tabm__<dataset>_k{1,8,32}.json`：推理/评估/端到端计时（报告表 14）。
- `secondary_metrics__<dataset>.json`、`e1_data_check__<dataset>.json`、`e4_churn_tuning20.json`、`data_scale__churn.json`、`data_subset__churn_f*_s*.json`：次级指标、核验、调参缩减、E5 规模扫描及其逐种子明细。

## 已作废的历史文件（勿引用）

| 文件 | 原因 | 以哪个文件为准 |
|---|---|---|
| `inference_time__tabm__california.json` | 早期计时，k=1 且与正式批次口径不一致；其 `end_to_end_seconds`(0.0091) 小于 `inference_seconds`(0.0096)，记录本身不自洽 | `inference_time__tabm__california_k1.json`（0.0068 / 0.0073 / 0.0092） |
| `inference_time__tabm__churn.json` | 早期计时，k=8 但同一口径下与 `_k8` 数值不同 | `inference_time__tabm__churn_k8.json` |

这两个文件保留了原始字段并在 JSON 内追加了 `status: deprecated`、`superseded_by`
与 `deprecation_note` 三个注记字段，未改动任何测量数值。

## 表号说明

10 个 `inference_time__*.json` 的 `note` 已统一为终稿 **表 14（测试集推理与端到端耗时）**；
成本/参数量对应表 13。两个历史文件的 `deprecation_note` 也明确指向报告表 14 与
`superseded_by` 文件。
