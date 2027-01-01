# 环境清单与冒烟记录（G2 闸门）

> 生成日期：2026-12-13　对应指导书阶段二：环境贯通

## 一、运行环境

| 项目 | 实测值 |
|---|---|
| 操作系统 | Windows 11 家庭中文版 10.0.22631（64 位） |
| CPU | 13th Gen Intel Core i7-13700H，14 核 20 线程 |
| 内存 | 16 GB |
| GPU | Intel Iris Xe 核显，**无 NVIDIA 独显、无 CUDA** → 全程 CPU 训练 |
| 磁盘 | 代码与数据均置于非系统盘，预留 500 GB 以上 |
| 训练线程数 | `torch.get_num_threads()` = 14 |

## 二、软件栈

- Conda 环境：`tabm`（安装位置随机器而异，不写死绝对路径）
- Python：**3.10.22**（官方 paper 环境为 3.10.12，同一 minor 版本）
- 深度学习框架：**torch 2.5.1+cpu**（CPU 版）
- 关键依赖（与官方 `paper/environment.yaml` 对齐的部分）：

| 包 | 本机版本 | 官方 pin | 是否一致 |
|---|---|---|---|
| numpy | 1.26.3 | 1.26.3 | ✅ |
| pandas | 2.1.1 | 2.1.1 | ✅ |
| scipy | 1.11.3 | 1.11.3 | ✅ |
| scikit-learn | 1.3.1 | 1.3.1 | ✅ |
| delu | 0.0.25 | 0.0.25 | ✅ |
| rtdl_num_embeddings | 0.0.11 | 0.0.11 | ✅ |
| rtdl_revisiting_models | 0.0.2 | 0.0.2 | ✅ |
| optuna | 3.3.0 | 3.3.0 | ✅ |
| tensorboard | 2.15.2 | 2.15.2 | ✅ |
| torch | **2.5.1+cpu** | 2.0.1 + CUDA 11.8 | ❌ 已替换，原因见第六节 |
| catboost | **1.2.10** | 1.1.1（`tabular-dl-tabr/environment.yaml`，仅 CatBoost 基线） | ⚠️ 小版本差；逐种子与官方最大偏差 2.6e-9（见差异表 D16） |

完整依赖快照见 `logs/env-freeze-2026-12-13.txt`（65 个包）；该快照已整理为
可安装的锁定文件 [`requirements.txt`](../requirements.txt)（torch 为 CPU 版，
CatBoost 为独立基线环境，见文件头注释），是正式实验与报告表C1的权威冻结入口。
`pyproject.toml` 的可编辑安装属于快速安装路线，会在声明范围内解析到较新的兼容版本，
只用于开发、测试和冒烟。

## 三、代码版本

| 项 | 值 |
|---|---|
| 上游仓库 | https://github.com/yandex-research/tabm |
| 获取方式 | `python scripts/fetch_upstream.py`（按 commit 精确检出到 `third_party/tabm`） |
| 固定 commit | `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（2026-11-07，git status 干净） |
| 许可证 | Apache License 2.0 |
| 是否修改官方源码 | 否（如需修改，必须登记于 `third_party/UPSTREAM.md` 与 `DECLARATION.md`） |

## 四、数据

| 项 | 值 |
|---|---|
| 官方分发 | `huggingface.co/datasets/rototoHF/tabm-data` → `data.tar` |
| 本机下载渠道 | `hf-mirror.com` 镜像（huggingface.co 在测试网络不可达） |
| 文件大小 | 1,034,147,840 字节（约 986 MiB），与 HF 仓库记录完全一致 |
| SHA-256 | `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d` |
| 校验结论 | 与 HF 仓库该文件的 LFS oid 逐字符一致，可认定为同一文件 |
| 解压位置 | `third_party/tabm/paper/data/`（78 个目录 = 38 个主基准数据集 × 调参试验编号展开，987 MB，不入库） |
| 冒烟使用 | `california`（回归，8 个特征；固定划分为 13,209 / 3,303 / 4,128，见 E1 核验） |

完整下载与校验步骤见 `data/README.md`。

## 五、冒烟测试记录（E0）

命令（先激活 `tabm` 环境，再在 `third_party/tabm/paper` 目录下执行）：

```bash
python bin/model.py exp/debug/0.toml --force
```

结果：`EXIT=0`，末行为官方约定的收尾标记
`[<<<] exp\debug\0 | 2026-12-13 18:29:56`。

| 指标 | 值 |
|---|---|
| 总耗时 | **23.8 秒**（337 个 epoch，早停触发） |
| 参数量 | 1,281（官方 debug 配置：MLP，1 block，d=128） |
| train / val / test score | −0.5169 / −0.5369 / **−0.5484**（score = −RMSE，故 RMSE ≈ 0.548） |
| 生成物 | `DONE`、`checkpoint.pt`、`predictions.npz`、`report.json`、`summary.json`、TensorBoard events |
| 完整日志 | `logs/smoke-2026-12-13.log` |

> 冒烟结果不代表论文数值——官方明确说明该配置仅用于验证环境是否可用。

## 六、与官方的差异（须写入报告差异表）

1. **torch 2.0.1 → 2.5.1**：torch 2.0.1 在 Windows 上对含反斜杠的绝对路径调用
   `torch.save` 会报 `RuntimeError: Parent directory ... does not exist`，导致
   checkpoint 无法保存（已做对照实验：同一路径改用正斜杠或文件对象即可通过，
   排除中文目录因素）。升级到 2.5.1 后问题消失。**这是本机唯一无法沿用官方 pin
   的依赖。**
2. **官方 `environment.yaml` 不可用**：该文件是 Linux + CUDA 11.8 的完整 conda
   导出（含 `cuda-*`、`ld_impl_linux-64`、`pytorch-cuda`），Windows 无法创建，
   故改为 pip 安装等价依赖。
3. **数据下载走镜像**：见第四节，哈希已与官方对齐，不构成数据版本差异。
4. **AMP 自动关闭**：配置中 `amp = true`，但代码内 `amp_enabled` 依赖
   `torch.cuda.is_available()`，CPU 下自动为 False。属官方逻辑，非人为修改。
5. **未安装 `tabm` 包本体**：`paper/` 代码自包含（只用 `lib/`），且根
   `pyproject.toml` 要求 `rtdl_num_embeddings>=0.0.12`，与 paper 环境的 0.0.11
   冲突，故不 `pip install -e .`。
6. **训练进程绑定性能核（P 核）**：本机 i7-13700H 为 6P+8E 混合架构。用户正在
   用机时，Windows 调度器会把后台训练线程迁到能效核（E 核），单核性能约为主
   核的 1/4。实测同一种子 `tabm/california` 每轮耗时由 **12.4 秒退化为 47 秒**
   （同期整机 CPU 占用仅 5%、训练进程仅占 0.5 核，可排除算力饱和；已插电满频，
   可排除降频）。解决办法是用 `TABM_CPU_AFFINITY_MASK=0xFFF`（逻辑核 0–11，
   即 6 个 P 核含超线程）运行，`scripts/run_eval.py` 会设置本进程亲和性并由子
   进程继承，掩码同时写入汇总 JSON 的 `cpu_affinity_mask` 字段备查。
   **只影响墙钟时间，不影响任何数值结果**；但耗时类结论（如"TabM 与单模型
   成本相当"）必须在同一掩码下测量才可比。
7. **CatBoost 版本 1.2.10（官方 1.1.1）**：仅 E2 的 CatBoost 基线使用。照搬
   `tabular-dl-tabr` 的 `exp/catboost_/<ds>/2-evaluation/*.toml` 在本机重跑后，
   逐种子与官方 `report.json` 最大偏差 california 2.6e-9、churn 0，可视为等价；
   详见差异表 D16。本机 churn 的墙钟耗时（约 40–150 s/种子）远慢于官方记录的
   2 s，故只记录、不参与成本对照。

## 七、对选题审批表资源估计的修正

原表写"预计 30–60 分钟/数据集/种子（待实测）"，现已有实测基线：

| 配置 | 参数量 | 步/epoch | 实测步速 | 单次训练（含早停） |
|---|---|---|---|---|
| debug（MLP，k=1，d=128） | 1,281 | — | — | **24 秒**（337 epoch） |
| `california` TabM k=8 | ≈110k | 52 | 0.07 s | 约 15 分钟 |
| `california` TabM k=32（官方配置） | 438,688 | 52 | 0.25–0.39 s | 约 58–85 分钟 |
| `churn` TabM k=32 | 194,112 | 40 | 0.32 s | 约 172 秒 |
| `california` 官方普通 MLP（单独调优配置） | 45,553 | 52 | ≈0.01 s | 约 1 分钟 |

依据：`california` 官方配置 best_step 中位 12,896（≈248 epoch），按 0.27 s/步 折合
约 58 分钟；E3 队列实测 0.385 s/步（与 pytest 争核时），故给出 58–85 分钟区间。

结论：原估计偏保守，"2 数据集 × 15 种子 ×（主方法 + 基线 + k 消融）"在 CPU 上
**可行**，无需降级到单数据集；但 `california` 15 种子单是**约 20 小时**量级，
必须夜间连续跑，不能按"数分钟一次"排期。
