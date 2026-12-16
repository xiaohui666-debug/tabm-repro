# 复现手册（REPRODUCTION）

> 目标：任何人拿到本仓库，在**一块 CPU** 上从零走到"能判定的结论"。
> 不含任何"我的电脑能跑"的隐性前提：所有路径相对仓库根，所有版本显式声明。

- 上游代码：`yandex-research/tabm` @ `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（Apache-2.0）
- 基线配置来源：`yandex-research/tabular-dl-tabr` 的 `exp/catboost_/<ds>/2-evaluation/*.toml`
  （论文附录 D.17 指明 CatBoost 结果来源）
- 论文：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*（ICLR 2025）
- 对照口径：论文附录 E **Table 18 "Single model" 列**

## 0. 机器要求

| 项 | 最低 | 本复现实测 |
|---|---|---|
| CPU | 4 核 | i7-13700H（14C/20T，`torch.get_num_threads()`=14） |
| 内存 | 8 GB | 16 GB |
| 磁盘 | 3 GB（含数据） | 数据 987 MB + 仓库 < 50 MB |
| GPU | **不需要** | 无 NVIDIA/CUDA，全程 CPU |
| 系统 | Windows 10+/Linux/macOS | Windows 11 22631 |

## 1. 建环境

```bash
conda create -y -n tabm python=3.10 pip
conda activate tabm
pip install -e ".[dev]"          # 测试与代码质量工具
pip install -e ".[train]"        # torch 2.5.1+cpu 与上游依赖
pip install -e ".[baseline]"     # catboost 1.2.10，仅 CatBoost 基线需要
pip install matplotlib           # 仅生成图表需要
```

> 需要**逐包锁定复现**时，改用 `requirements.txt`（本机 2026-12-13 实测导出的
> 65 个包完整快照，torch 为 CPU 版，含安装说明）：先
> `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`，
> 再 `pip install -r requirements.txt`。CatBoost 为独立基线环境，见文件末尾注释。

**为什么不用官方 `paper/environment.yaml`**：该文件是 Linux + CUDA 11.8 的完整 conda
导出（含 `cuda-*`、`ld_impl_linux-64`、`pytorch-cuda`），Windows 无法创建。
**为什么 torch 是 2.5.1 而不是官方 pin 的 2.0.1**：2.0.1 在 Windows 下对含反斜杠的
绝对路径调用 `torch.save` 会报 `Parent directory ... does not exist`，checkpoint
存不下来；升级后消失。这是唯一无法沿用官方 pin 的依赖，已记入差异表 D3。

## 2. 取代码与数据

```bash
python scripts/fetch_upstream.py          # 按固定 commit 检出到 third_party/tabm
# 数据：按 data/README.md 下载 data.tar，SHA-256 必须为
#   d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d
```

数据不入库。哈希与 HuggingFace 该文件的 LFS oid 逐字符一致，可认定为同一文件。

## 3. 质量门禁（不训练，秒级）

```bash
ruff format --check . && ruff check .
pytest -q                                  # 31 个用例，合成数据，无需真实数据集
```

CI（`.github/workflows/ci.yml`）在 push 到 main 与 PR 时跑同一组命令，Python 3.10/3.11 双矩阵。

## 4. 冒烟（验证环境贯通，约 24 秒）

```bash
cd third_party/tabm/paper
python bin/model.py exp/debug/0.toml --force
```

成功标志：`exp/debug/0/` 下出现 `DONE`、`report.json`、`predictions.npz`、TensorBoard 事件。
实测 337 epoch / 23.8 s / 1,281 参数 / test score −0.5484（score = −RMSE）。

> 注意：`--force` 内部走 `shutil.rmtree`，在某些沙箱环境会被 safe-delete 拦截并返回
> 退出码 1。这种环境下改用不带 `--force` 的写法，先把旧目录改名留档。

## 5. 数据核验（E1，秒级）

```bash
python scripts/e1_data_check.py \
    --data-dir third_party/tabm/paper/data/california \
    --run-dir third_party/tabm/paper/runs/tabm__california/seed0   # 结果写 results/raw/e1_data_check__california.json

python scripts/e1_data_check.py \
    --data-dir third_party/tabm/paper/data/churn \
    --run-dir third_party/tabm/paper/runs/tabm__churn/seed0        # 结果写 results/raw/e1_data_check__churn.json
```

四项：划分与样本完整性（california 13,209 / 3,303 / 4,128；churn 6,400 / 1,600 / 2,000）、
跨划分重复行（0）、原始特征未预归一化、预处理器仅在训练集拟合；外加主指标独立复算与
官方 `report.json` 对照（california RMSE 最大偏差 1.6e-08，churn accuracy 差 0）。
指标由 `info.json` 的 `task_type` 决定，回归算 RMSE、分类算 accuracy。

> 第 4 项需要一次完整运行的 `predictions.npz`，所以本步放在主实验之后执行更自然；
> 若此时还没跑过实验，先做第 6 步，再回来跑本条。缺文件时脚本返回 2 并提示要补哪条命令。

## 6. 正式实验

```bash
# 配置先入库（可审计），再按配置跑；脚本只改 seed，其余逐字节沿用官方 0-evaluation
python scripts/export_configs.py --dataset california --model tabm \
    --seeds 0-14 --out configs/e3_tabm_california
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --resume
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14
python scripts/run_eval.py --dataset churn      --model mlp  --seeds 0-14
```

- 输出写 `third_party/tabm/paper/runs/<model>__<dataset>/seed<N>/`，汇总写 `results/raw/<tag>.json`；
- **绝不覆盖**官方 `exp/` 下的参照结果，两者可同种子配对比较；
- `--resume` 跳过已有 `report.json` 的种子，长任务中断后不必从头再来。

**实测耗时（CPU）**：churn 单种子约 172 s；california k=32 约 58–85 分钟/种子，
15 种子约 20 小时。california 是唯一关键路径，必须夜间连续跑。

### 6.1 CatBoost 基线（GBDT，E2 第二个基线族）

官方配置在 `third_party/tabr_catboost/<ds>/{0..14}.toml`（从 `tabular-dl-tabr` 的
`exp/catboost_/<ds>/2-evaluation/` 原样下载，15 种子 × 2 数据集；测试用），只读不改：

```bash
python scripts/run_catboost.py --dataset california --seeds 0-14   # 约 6.5 分钟
python scripts/run_catboost.py --dataset churn      --seeds 0-14   # 约 17–18 分钟
```

输出写 `results/raw/catboost__<ds>.json`。与官方 `report.json` 的逐种子最大偏差：
california 2.6e-9、churn 0；15 种子均值 0.429420±0.001219 / 0.858167±0.001718。
`TABM_CPU_AFFINITY_MASK=0xFFF` 同样生效（本机 E 核降速见差异表）。

### 6.2 调参缩减验证（churn，20/100 trials，可选）

不是必需步骤，用于验证官方 Optuna 调参流程能在 CPU 上跑通（差异表 D17）。配置
`configs/e4_churn_tuning_20trials.toml` 与官方 `exp/tabm/churn/0-tuning.toml` 逐字节相同，只把
`n_trials` 从 100 改为 20：

```bash
cp configs/e4_churn_tuning_20trials.toml third_party/tabm/paper/runs/churn_tuning20.toml
TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_tuning.py runs/churn_tuning20.toml
# 原始产物在 third_party/tabm/paper/runs/churn_tuning20/；汇总已存 results/raw/e4_churn_tuning20.json
```

**实测耗时（CPU 绑核）**：2 小时 55 分（20 trials；搜索空间抽到的参数量 23,616–4,597,056，
平均约 8.8 分钟/trial，远超 35 分钟的早期预估）。最优验证分 0.875（官方 100 trials 0.874375），
最优结构 5×160（官方 4×192）——最优配置不唯一，见报告 §5.7。

## 7. 出图

```bash
python scripts/make_figures.py            # 数据不足的图会跳过并说明原因
```

图只读 `results/raw/*.json` 与官方 `report.json`，不画任何示意数字。

## 8. 产物与判据

| 产物 | 位置 | 判据 |
|---|---|---|
| 环境与差异 | `docs/environment.md` | 版本、commit、数据哈希齐全 |
| 差异表 | `docs/differences.md` | 每条差异有原因与影响 |
| 事实卡 | `docs/paper-card.md` | 主张—证据映射可逐条查 |
| 原始指标 | `results/raw/*.json` | 含每种子分数、参数量、best_step |
| 图表 | `results/figures/*.png` | 由脚本生成，不手改 |
| 报告 | `docs/report.md` | 数字均可在上述文件查到 |

## 9. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `torch.save` 报 Parent directory does not exist | torch 2.0.1 + Windows 反斜杠路径 | 升 2.5.1（差异 D3） |
| `--force` 退出码 1、目录未删 | 沙箱 safe-delete 拦截 `shutil.rmtree` | 去掉 `--force`，手工/脚本改名留档 |
| `bin/ensemble.py` 断言失败 | 它要求 cwd 为 `paper/` 且存在 `pixi.toml` | `cd third_party/tabm/paper` 后运行 |
| HuggingFace 下载超时 | 网络不可达 | 用 `hf-mirror.com` 镜像，校验 SHA-256 后可用 |
