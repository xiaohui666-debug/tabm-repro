# 上游代码说明（third_party）

## 为什么不把上游代码提交进本仓库

工程规范禁止"把别人代码整体复制进仓库但不注明来源、许可证和修改内容"，
同时禁止提交无必要的大文件。因此上游 TabM 代码**不纳入版本控制**，
而是由 `scripts/fetch_upstream.py` 按固定提交精确还原。

## 上游信息

| 项 | 值 |
|---|---|
| 论文 | TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling（ICLR 2025） |
| 仓库 | https://github.com/yandex-research/tabm |
| 固定提交 | `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c` |
| 提交日期 | 2026-11-07 |
| 许可证 | Apache-2.0 |
| 引用 | Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2024). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025. arXiv:2410.24210 |

## 使用方式

```bash
python scripts/fetch_upstream.py            # 克隆到 third_party/tabm 并切到固定提交
python scripts/fetch_upstream.py --force    # 目录已存在但提交不符时强制切换
```

## 本项目的修改内容

截至当前版本，**未修改任何上游源码**，复现实验均以
`python bin/model.py <config.toml>` 原样调用。若后续需要修改（例如为
Windows 兼容打补丁），必须在此处逐条记录：改了哪个文件、为什么改、
对结果有何影响，并在差异表中同步说明。

## 已知环境差异

上游 `paper/environment.yaml` 为 Linux + CUDA 的 conda 导出，且 pin 了
`torch==2.0.1`。该版本在 Windows 下无法以反斜杠绝对路径保存 checkpoint
（已做对照实验确认），故本机改用 `torch==2.5.1+cpu`，详见 `docs/environment.md`。

## CatBoost 基线配置（`third_party/tabr_catboost/`）

| 项 | 值 |
|---|---|
| 来源仓库 | https://github.com/yandex-research/tabular-dl-tabr |
| 许可证 | Apache-2.0 |
| 内容 | `california/` 与 `churn/` 各 15 个种子的 `2-evaluation/<seed>.toml` 与对应的 `report.json` |
| 用途 | 论文附录 D.17 说明 Table 18 的 GBDT 结果复用于该仓库；本项目照搬 toml 在本机复跑（`scripts/run_catboost.py`），`report.json` 仅用于逐种子对照 |
| 修改 | **无**：原样下载，未改一行 |
