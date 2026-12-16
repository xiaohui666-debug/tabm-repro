# data/ — 数据说明（数据本体不提交）

## 为什么这里没有数据

工程规范明确禁止提交完整数据集；指导书第 5 章要求"公开且可复现"，因此本项目
只提交**获取方式、校验信息与小样例**，数据由脚本按哈希校验后现场取得。

## 数据来源

| 项 | 值 |
|---|---|
| 数据集 | TabM 论文配套数据：论文共 **46 个数据集**（38 个主基准 + 8 个 TabReD）；本 `data.tar` 覆盖 38 个主基准，含本项目使用的 `california`、`churn` |
| 下载地址 | `https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar` |
| 国内镜像 | `https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar` |
| 文件大小 | 1,034,147,840 字节（约 986 MB） |
| SHA-256 | `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d` |
| 解压后 | 78 个目录（= 38 个主基准数据集 × 调参试验编号展开；同一数据集如 `wine` 占 5 个目录），约 987 MB |

镜像文件与 HuggingFace 官方 LFS oid 逐字符一致，已核验。

## 获取与校验

```bash
# 1. 下载（约 12 分钟，1.3 MB/s 实测）
mkdir -p ../tabm/paper/local
curl -L -C - --retry 5 \
  "https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar" \
  -o ../tabm/paper/local/data.tar

# 2. 校验：必须与上表 SHA-256 完全一致，否则不得用于实验
sha256sum ../tabm/paper/local/data.tar

# 3. 解压
mkdir -p ../tabm/paper/data
tar -xf ../tabm/paper/local/data.tar -C ../tabm/paper/data
```

## 划分口径（E1 核验对象）

`california` 共 20,640 条样本，按上游固定顺序切成 **13,209 / 3,303 / 4,128**
（64% / 16% / 20%），预处理仅在训练集上拟合。上述划分已由 E1 核验复算，
逐项结果见 `results/raw/e1_data_check__california.json`（`churn` 另有
`e1_data_check__churn.json`）；E1 另用 `src/tabm_repro/metrics.py` 独立复算
主指标，与上游 `report.json` 的最大偏差为 1.6e-08（california RMSE）与 0
（churn accuracy），确认评价代码口径一致。

> 早期文档曾写"16,512 训练样本"，那是对 20,640 按 80/20 切分的估算，并非
> 上游实际划分；以本节的 13,209 / 3,303 / 4,128 为准。

## 数据卡（指导书 §4.4 六项）

下表数值除注明外，均由 E1 实测（`results/raw/e1_data_check__*.json`）或上游 `info.json`
直接读出，不引用论文表格，可逐项复核。

| 应记录项 | `california` | `churn` |
|---|---|---|
| **名称 / 上游 id** | California Housing / `california--default` | Churn Modelling / `churn--default` |
| **来源** | TabM 论文配套数据包 `https://huggingface.co/datasets/rototoHF/tabm-data`；原始出处为 1990 年美国人口普查区块聚合的 California Housing（StatLib 发布，Pace & Barry, 1997） | 同一数据包；上游命名为 Churn Modelling，原始表 10,000 行（银行客户流失） |
| **来源链接与下载日期** | `data.tar` 于 **2026-12-13 18:25** 取得，1,034,147,840 B，SHA-256 `d8038250…485d`（见上节） | 同左（两数据集同处一个 tar 包） |
| **许可** | 原始 StatLib 页面未声明许可；TabM 官方数据包声明不额外施加新限制（`paper/README.md`）；上游代码 Apache-2.0 仅覆盖代码，不覆盖数据；本项目不再分发数据本体 | 原始 Kaggle 页面标注 **Unknown**；上游数据包与代码许可口径同左；本项目不再分发数据本体 |
| **规模** | 20,640 条 × 8 数值特征（无类别列、无二值列）；train/val/test = 13,209 / 3,303 / 4,128 | 10,000 条 × 11 特征 = 7 数值 + 1 类别（`Geography`，3 类：France / Germany / Spain）+ 3 二值；6,400 / 1,600 / 2,000 |
| **任务 / 标签分布** | 回归；y ∈ [0.150, 5.000]，mean 2.069（20,640 条合并统计） | 二分类；正类率 train 0.2037（1,304/6,400）/ val 0.2037（326/1,600）/ test 0.2035（407/2,000），三划分均衡 |
| **划分与固定索引位置** | 上游固定顺序切分，无随机打乱；索引即 `X_num_{train,val,test}.npy` 的行序，各划分规模记录在 `info.json` 的 `train_size` / `val_size` / `test_size` | 同左（`X_num` / `X_cat` / `X_bin` / `Y` 四个数组按同一行序切分） |
| **预处理** | 未预先标准化（原始量纲，`AveOccup` 最大 35,682）；建模时 `num_policy="noisy-quantile"`，即 `QuantileTransformer(output_distribution='normal')` 叠加按种子的 1e-5 抖动；**只在 train 上 `fit`** | 数值列同上；类别列保留原始字符串，`cat_policy="ordinal"` 序数编码并只在 train 上 `fit`；val/test 中不存在的类别映射到新索引（实测：两划分均无未见类别） |
| **质量检查** | NaN **0**（185,760 个元素全查）；跨划分重复行 **0**（train–test / train–val / val–test）；异常值未删除、未裁剪，按原始量纲保留 | NaN **0**（120,000 个元素全查）；跨划分重复行 **0**（按数值列哈希，属泄漏检测上界）；类别与二值列未参与哈希，见报告 §6 局限 |
| **个人敏感信息** | 无：区块级聚合统计，不含个人标识 | 无直接标识符；原始表的编号 / 姓名类列未进入上游的 11 列特征 |

> 上游 `lib/data.py` 对 NaN 的兜底做法是填 0（代码注释自述为 "quick hack"）；本项目两个数据集
> NaN 均为 0，该分支未触发，不影响任何结果。

## 小样例

单元测试与 CI 使用合成数据（`numpy` 随机生成），不需要真实数据，
因此克隆仓库后即可直接 `pytest`。
