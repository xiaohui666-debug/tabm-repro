# 干净环境复跑记录（指导书附录 F 第 11 项）

复跑日期：2026-12-24 23:47–23:53（GMT+8）。
目的：在**与日常开发环境隔离的新 conda 环境**中，按 README「五分钟上手」原样执行一条关键命令链，
验证环境文件与说明自洽。

> 口径：本记录验证的是 `pyproject.toml` 的**快速安装路线**（较新的兼容依赖），用于开发、测试与冒烟，
> 不作为正式实验版本对照。正式实验的权威冻结环境是 `requirements.txt`，对应报告表C1与
> `docs/environment.md`。

## 环境

| 项 | 值 |
|---|---|
| 新建环境 | `conda create -y -n tabm-clean python=3.10 pip`（未复用原 `tabm` 环境） |
| Python | 3.10.22 |
| 安装命令 | `pip install -e ".[dev,train]"`（PyPI 经清华镜像；Windows 11 + CPU） |
| 关键版本 | torch 2.5.1+cpu、numpy 1.26.4、pandas 2.3.3、scikit-learn 1.7.2 |

## 执行与结果

| 步骤 | 命令 | 结果 |
|---|---|---|
| 1. 单元测试 | `python -m pytest -q` | **53 passed**（4.53 s） |
| 2. 代码门禁 | `ruff check .` / `ruff format --check .` | All checks passed；49 files already formatted |
| 3. 上游冒烟 | `cd third_party/tabm/paper && python bin/model.py exp/debug/0.toml --force` | 退出码 0，产出 `DONE`、`summary.json`、`report.json`、`predictions.npz`；test score −0.5483698（README 记录 −0.5484，一致）；本次耗时 32.5 s（前一次 15.0 s，随机器负载波动；README 记为约 24 s） |

## 本次复跑发现并已修复的问题

1. **README 快速上手步骤 1 只装 `.[dev]`**，但步骤 5 冒烟需要 torch 与上游依赖，原写法会直接
   `ModuleNotFoundError`。已把步骤 1 改为 `pip install -e ".[dev,train]"`，并注明 train 组含冒烟依赖。
2. **`[train]` 缺 3 个上游直接 import 的包**（`loguru`、`tqdm`、`tomli-w`）：干净环境首次冒烟依次报
   缺 `loguru`、`loguru`→`tqdm`→`tomli_w`。已在 `pyproject.toml` 的 `train` 组补齐
   （`loguru==0.7.2`、`tqdm>=4.66,<5`、`tomli-w>=1.0,<2`），并验证卸载三者后重新
   `pip install -e ".[dev,train]"` 能自动装回，冒烟通过。

> 结论：按当前 README 从零建环境 → 53 个测试用例 → 冒烟，整条链路可跑通；
> 上述两处是本次实测暴露的文档/依赖缺口，已在同一提交修复。
