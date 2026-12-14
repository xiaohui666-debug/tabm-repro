# data/ — 数据说明（数据本体不提交）

## 为什么这里没有数据

工程规范明确禁止提交完整数据集；指导书第 5 章要求"公开且可复现"，因此本项目
只提交**获取方式、校验信息与小样例**，数据由脚本按哈希校验后现场取得。

## 数据来源

| 项 | 值 |
|---|---|
| 数据集 | TabM 论文配套数据（78 个表格数据集，`california` 等） |
| 下载地址 | `https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar` |
| 国内镜像 | `https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar` |
| 文件大小 | 1,034,147,840 字节（约 986 MB） |
| SHA-256 | `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d` |
| 解压后 | 78 个目录，约 987 MB |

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

## 小样例

单元测试与 CI 使用合成数据（`numpy` 随机生成），不需要真实数据，
因此克隆仓库后即可直接 `pytest`。
