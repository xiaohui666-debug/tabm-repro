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
pip install -e ".[figures]"      # matplotlib，仅生成图表需要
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
pytest -q                                  # 53 个用例，合成数据，无需真实数据集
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

**k 消融（E4，k∈{1,8,32}，与主结果同为 15 个种子 seed 0–14）**：除 `k` 外配置逐字节
沿用官方 `0-evaluation`，输出 tag 加 `__k1` / `__k8`（k=32 即主结果 `tabm__<ds>`）：

```bash
export TABM_CPU_AFFINITY_MASK=0xFFF   # 本机绑 P 核，否则 E 核降速约 4 倍
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14 --k 1 --tag tabm__churn__k1 --resume
python scripts/run_eval.py --dataset churn      --model tabm --seeds 0-14 --k 8 --tag tabm__churn__k8 --resume
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --k 1 --tag tabm__california__k1 --resume
python scripts/run_eval.py --dataset california --model tabm --seeds 0-14 --k 8 --tag tabm__california__k8 --resume
```

`--resume` 会跳过已有 `report.json` 的种子并回填其历史耗时；新增种子的耗时计入总耗时。
k=8（california）是这一步的关键路径。本次补齐 30 个缺失种子（churn k1/k8 各 5 个、california
k1/k8 各 10 个）实测总墙钟 **2 小时 04 分**（2026-12-17 夜间，绑核 `0xFFF`；california k=8
单种子 8–15 分钟，受机器负载影响波动）。补齐后各档 N=15，均值/标准差覆盖原汇总。

### 6.1 CatBoost 基线（GBDT，E2 第二个基线族）

官方配置在 `third_party/tabr_catboost/<ds>/{0..14}.toml`（从 `tabular-dl-tabr` 的
`exp/catboost_/<ds>/2-evaluation/` 原样下载，15 种子 × 2 数据集；测试用），只读不改：

```bash
python scripts/run_catboost.py --dataset california --seeds 0-14   # 约 6.5 分钟
python scripts/run_catboost.py --dataset churn      --seeds 0-14   # 约 4.5 分钟（绑核；早期批 17–18 分钟）
```

输出写 `results/raw/catboost__<ds>.json`，同时把每个种子的 `predictions.npz` 写到
`runs/catboost__<ds>/seed<N>/`（供 §6.3 次级指标复算，不改变任何分数）。与官方 `report.json` 的逐种子最大偏差：
california 2.6e-9、churn 0；15 种子均值 0.429420±0.001219 / 0.858167±0.001718（重跑前后逐种子完全相等）。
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
最优结构 5×160（官方 4×192）——最优配置不唯一，见报告 §5.6。

### 6.3 次级指标复算（R²/MAE、ROC-AUC/Macro-F1/F1、混淆矩阵）

不重新训练：读取每次运行已保存的 `predictions.npz`（CatBoost 的预测由
`run_catboost.py` 落盘到 `runs/catboost__<ds>/seedN/predictions.npz`；MLP×5 与
TabM×5 按 `results/raw/*_ensemble__<ds>.json` 记录的成员分组取平均），用
`src/tabm_repro/metrics.py` 的独立实现计算，对照指导书 §5.3：

```bash
python scripts/run_secondary_metrics.py --dataset california   # R²/MAE/残差分位/按目标四分位 RMSE
python scripts/run_secondary_metrics.py --dataset churn        # ROC-AUC/Macro-F1/正类 F1/两类召回/混淆矩阵
```

输出 `results/raw/secondary_metrics__<ds>.json`；不改主指标（RMSE / Accuracy）判定。

### 6.4 数据规模扫描（E5，churn，约 50 分钟）

验证固定超参下 TabM 相对 MLP 的优势是否随样本减少而变化。只覆盖 churn、未重调超参，
故结论不可外推（见报告 §5.7）。三行脚本分别做分层抽样、训练、统计：

```bash
# 1. 从 churn train（6,400 行）按标签分层抽 25%/50%/75%/100%，各 5 种子，生成子集数据目录与配置
python scripts/sample_subsets.py --dataset churn --fracs 0.25,0.50,0.75,1.00 --seeds 0-4

# 2. 训练：MLP 与 TabM(k=32) 共用同一子集（严格配对），复用全量调好的超参
TABM_CPU_AFFINITY_MASK=0xFFF python scripts/run_data_scale.py --fracs 0.25,0.50,0.75,1.00 --seeds 0-4

# 3. 统计：配对差 Δ(f)=TabM−MLP，按事先判据（≥0.5×Δ(1.00) 且 ≥4/5 同号）判定
python scripts/analyze_data_scale.py
```

输出：`results/raw/data_scale__churn.json`（4 规模点 × 5 种子 × {MLP, TabM}，含 best_step 与耗时）、
`results/figures/fig5_data_scale.png`（报告图 6）。设计五要素见 `docs/e5_data_scale_design.md`。
`--resume` 可跳过已有 `report.json` 的种子。子集只从 train 抽、val/test 不变，标准化器只在子集
train 上 fit，防泄漏天然正确。

## 7. 出图

```bash
python scripts/make_figures.py            # 数据不足的图会跳过并说明原因
```

图只读 `results/raw/*.json` 与官方 `report.json`，不画任何示意数字。`fig4_k_sweep.png`
（报告图 4）读取 k=1/8/32 三个汇总 JSON；其余图读取主结果与集成 JSON（`fig3_cost.png`
对应报告图 5）。

## 8. 产物与判据

| 产物 | 位置 | 判据 |
|---|---|---|
| 环境与差异 | `docs/environment.md` | 版本、commit、数据哈希齐全 |
| 差异表 | `docs/differences.md` | 每条差异有原因与影响 |
| 事实卡 | `docs/paper-card.md` | 主张—证据映射可逐条查 |
| 原始指标 | `results/raw/*.json` | 含每种子分数、参数量、best_step |
| 次级指标 | `results/raw/secondary_metrics__*.json` | 由 `predictions.npz` 独立复算的 R²/MAE/ROC-AUC/F1/混淆矩阵/误差分布 |
| 数据规模扫描 | `results/raw/data_scale__churn.json` | churn 4 规模点 × 5 种子 × {MLP, TabM}，Δ 与同号种子数 |
| 图表 | `results/figures/*.png` | 由脚本生成，不手改 |
| 报告 | `docs/report.md` | 数字均可在上述文件查到 |

## 9. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `torch.save` 报 Parent directory does not exist | torch 2.0.1 + Windows 反斜杠路径 | 升 2.5.1（差异 D3） |
| `--force` 退出码 1、目录未删 | 沙箱 safe-delete 拦截 `shutil.rmtree` | 去掉 `--force`，手工/脚本改名留档 |
| `bin/ensemble.py` 断言失败 | 它要求 cwd 为 `paper/` 且存在 `pixi.toml` | `cd third_party/tabm/paper` 后运行 |
| HuggingFace 下载超时 | 网络不可达 | 用 `hf-mirror.com` 镜像，校验 SHA-256 后可用 |
