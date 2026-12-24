# 参考文献逐条核查记录

核查对象：最终 Word 报告《TabM 参数高效集成机制的复现与实证分析》参考文献 [1]–[14]。
核查日期：2026-12-24。

核查内容与结论：

1. **正文引用与文末条目一一对应**：正文出现的引用编号集合恰为 1–14，每个编号至少被引用一次，
   无"文末有条目、正文未引用"或"正文引用、文末缺条目"的情况。
2. **书目信息核对**：逐条核对作者、题名、会议/期刊、年份、卷期页码或 arXiv 编号，结果见下表。
3. **引用语境核对**：抽查每条编号首次出现处的论断与所引文献内容一致（如 [5] 用于 Monte Carlo
   Dropout 处的"多次随机前向取后验样本"，未误引为 TabM 的机制来源；[1,6] 处自我归一化网络
   被说明为"被比较的 MLP 类基线，而非 TabM 主干组成"）。

| # | 文献 | 核对结果 |
|---|---|---|
| 1 | Gorishniy, Kotelnikov, Babenko. TabM: Advancing tabular deep learning with parameter-efficient ensembling. ICLR 2025. arXiv:2410.24210 | 作者三人、ICLR 2025、arXiv 编号一致（与 ICLR 2025 正式版 PDF 及 arXiv 条目对照） |
| 2 | Grinsztajn, Oyallon, Varoquaux. Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS 2022 Datasets and Benchmarks Track | 作者、会议与年份一致 |
| 3 | Gorishniy, Rubachev, Khrulkov, Babenko. Revisiting deep learning models for tabular data. NeurIPS 2021 | 作者、会议与年份一致 |
| 4 | Wen, Tran, Ba. BatchEnsemble: An alternative approach to efficient ensemble and lifelong learning. ICLR 2020 | 作者、会议与年份一致 |
| 5 | Gal, Ghahramani. Dropout as a Bayesian approximation. ICML 2016, pp. 1050–1059 | 页码 1050–1059 与 PMLR 卷 48 一致 |
| 6 | Klambauer, Unterthiner, Mayr, Hochreiter. Self-normalizing neural networks. NeurIPS 2017 | 作者、会议与年份一致 |
| 7 | Gorishniy, Rubachev, Babenko. On embeddings for numerical features in tabular deep learning. NeurIPS 2022 | 作者、会议与年份一致 |
| 8 | Rubachev, Kartashev, Gorishniy, Babenko. TabReD. arXiv:2406.19380, 2024 | arXiv 编号与作者顺序一致 |
| 9 | Prokhorenkova, Gusev, Vorobev, Dorogush, Gulin. CatBoost. NeurIPS 2018 | 作者、会议与年份一致 |
| 10 | Gorishniy, Rubachev, Kartashev, Shlenskii, Kotelnikov, Babenko. TabR. ICLR 2024 | 作者、会议（ICLR 2024）一致 |
| 11 | Pace, Barry. Sparse spatial autoregressions. Statistics & Probability Letters, 33(3): 291–297, 1997 | 卷 33、期 3、页码 291–297 一致（california 数据集来源） |
| 12 | Yandex Research. TabM. GitHub, commit b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c, Apache-2.0 | commit 与许可与上游仓库一致 |
| 13 | Yandex Research. tabular-dl-tabr. GitHub | 仓库地址与用途（CatBoost 官方配置）一致 |
| 14 | shrutimechlearn. Churn Modelling. Kaggle dataset | 数据集页面与用途一致 |

残余说明：以上核对基于公开书目页/会议正式版信息与仓库实际 URL，未对纸质版版式逐字符比对；
如课程要求附 DOI，[1]–[10] 可按会议论文集条目补 DOI，[11] 的 DOI 为 10.1016/S0167-7152(96)00140-X。
