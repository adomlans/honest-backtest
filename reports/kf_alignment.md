# 判据 1 · 自建因子 vs Ken French 官方序列对齐

> 数据：Ken French Data Library（公开数据，口径见 DATA_SOURCES.md 第 1 组）。
> 复现：`python scripts/kfalign_run.py`（映射来自 config/kf_layout.json，人工确认过）。
> 阈值：corr >= 0.999 且 |均值差| <= 5.0bp/期 且 |beta-1| <= 0.020。

## 1. 每条对照的构造口径（写死在这里，防止事后改口径）

| 因子 | 组合表 | 构造 | 参数 | 块 | 用到列数 | 口径 | 列标签 | 构造说明 | 官方表 | 官方列 | 官方期数 | 自建期数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SMB | 25_Portfolios_5x5.csv | COL_GROUPS | {"被减列": ["SMALL LoBM", "SMALL HiBM"], "减列": ["BIG LoBM", "BIG HiBM"], "name": "SMB"} | Average Value Weighted Returns -- Monthly | 4 | 2026-12-16 实证：0.999 结构性不可达（corr≈0.78，数字见 KNOWN_BUGS W 节）。官方 SMB 是 2x3 NYSE 30/70 断点构造，库只分发 5x5 切角：这里取规模两端组各 2 列均值近似，审计保持红，不改阈值 | 用解析器读到的列名 | 被减 2 列 ['SMALL LoBM', 'SMALL HiBM'] 减 2 列 ['BIG LoBM', 'BIG HiBM'] | F-F_Research_Data_Factors.csv | SMB | 1204 | 1204 |
| HML | 25_Portfolios_5x5.csv | COL_GROUPS | {"被减列": ["SMALL HiBM", "ME2 BM5", "ME3 BM5", "ME4 BM5", "BIG HiBM"], "减列": ["SMALL LoBM", "ME2 BM1", "ME3 BM1", "ME4 BM1", "BIG LoBM"], "name": "HML"} | Average Value Weighted Returns -- Monthly | 10 | 2026-12-16 实证：0.999 结构性不可达（corr≈0.91，数字见 KNOWN_BUGS W 节）。官方 HML 是 2x3 构造、库内不分发；BM5-BM1 的 5 分位切角是现有数据里最接近的近似 | 用解析器读到的列名 | 被减 5 列 ['SMALL HiBM', 'ME2 BM5', 'ME3 BM5', 'ME4 BM5', 'BIG HiBM'] 减 5 列 ['SMALL LoBM', 'ME2 BM1', 'ME3 BM1', 'ME4 BM1', 'BIG LoBM'] | F-F_Research_Data_Factors.csv | HML | 1204 | 1204 |
| MOM | 10_Portfolios_Prior_12_2.csv | COL_GROUPS | {"被减列": ["PRIOR 8", "PRIOR 9", "Hi PRIOR"], "减列": ["Lo PRIOR", "PRIOR 2", "PRIOR 3"], "name": "MOM"} | Value Weight Returns -- Monthly | 6 | 2026-12-16 实证：0.999 结构性不可达（corr≈0.97，数字见 KNOWN_BUGS W 节）。动量文件自述：按规模 x 前期收益单排序的十分位，与官方 Mom 的 6 组合独立排序结构不同 | 用解析器读到的列名 | 被减 3 列 ['PRIOR 8', 'PRIOR 9', 'Hi PRIOR'] 减 3 列 ['Lo PRIOR', 'PRIOR 2', 'PRIOR 3'] | F-F_Momentum_Factor.csv | Mom | 1198 | 1198 |
| 3FF SMB | F-F_Research_Data_Factors.csv | OFFICIAL_COL | {"列": "SMB", "name": "3FF SMB"} |  | 1 | 跨文件互校（非重建）：3FF 的 SMB 列直取 vs 5FF 2x3 包的 SMB 列。实证两个官方文件自身不一致：200102 为 -0.64 vs +2.87；563/760 月差 >10bp、最大 351bp ⇒ 本项目目标钉死 3FF | 用解析器读到的列名 | 官方列直取：SMB | F-F_Research_Data_5_Factors_2x3.csv | SMB | 760 | 1204 |
| 3FF HML | F-F_Research_Data_Factors.csv | OFFICIAL_COL | {"列": "HML", "name": "3FF HML"} |  | 1 | 跨文件互校：3FF vs 5FF 2x3 的 HML 列，实证逐位相同（max|diff|=0，corr=1.0），本行应 PASS | 用解析器读到的列名 | 官方列直取：HML | F-F_Research_Data_5_Factors_2x3.csv | HML | 760 | 1204 |
| 3FF Mkt-RF | F-F_Research_Data_Factors.csv | OFFICIAL_COL | {"列": "Mkt-RF", "name": "3FF Mkt-RF"} |  | 1 | 跨文件互校：实证 corr≈0.999999、max|diff|=7bp、平均|差|0.30bp（94/760 月 >1bp，无 >10bp），数据 vintage 差异所致，应 PASS | 用解析器读到的列名 | 官方列直取：Mkt-RF | F-F_Research_Data_5_Factors_2x3.csv | Mkt-RF | 760 | 1204 |
| 3FF RF | F-F_Research_Data_Factors.csv | OFFICIAL_COL | {"列": "RF", "name": "3FF RF"} |  | 1 | 跨文件互校：3FF vs 5FF 2x3 的 RF 列，实证逐位相同（max|diff|=0），本行应 PASS | 用解析器读到的列名 | 官方列直取：RF | F-F_Research_Data_5_Factors_2x3.csv | RF | 760 | 1204 |

## 2. 对齐审计

| 因子 | 重叠期数 | 覆盖 | 相关系数 | 均值差bp | t_NW(差值) | beta | alpha_bp每期 | t_alpha | corr阈值 | beta容差 | 均值差阈值bp | 判定 | 说明 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SMB | 1204 | 1 | 0.784722 | -5.344 | -0.484 | 0.39156 | 12.05 | 2.338 | 0.999 | 0.02 | 5 | FAIL | beta=0.3916 偏离 1：多半是分组或加权口径不同; alpha=12.0bp/期：官方序列整体更高，检查是否漏了退市收益 |
| HML | 1204 | 1 | 0.913253 | 11.581 | 2.723 | 0.80499 | -2.415 | -0.674 | 0.999 | 0.02 | 5 | FAIL | beta=0.8050 偏离 1：多半是分组或加权口径不同 |
| MOM | 1198 | 1 | 0.96807 | 1.358 | 0.305 | 0.82977 | 9.259 | 2.385 | 0.999 | 0.02 | 5 | FAIL | beta=0.8298 偏离 1：多半是分组或加权口径不同; alpha=9.3bp/期：官方序列整体更高，检查是否漏了退市收益 |
| SMB(官方互校) | 760 | 0.6312 | 0.979764 | -3.734 | -1.525 | 0.98399 | 3.965 | 1.587 | 0.999 | 0.02 | 5 | FAIL | 只重叠 63.1% 的自建样本：先查日历口径 |
| HML(官方互校) | 760 | 0.6312 | 1 | 0 | 0 | 1 | 0 |  | 0.999 | 0.02 | 5 | PASS | 只重叠 63.1% 的自建样本：先查日历口径 |
| Mkt-RF(官方互校) | 760 | 0.6312 | 0.999999 | -0.016 | -0.517 | 0.99982 | 0.026 | 0.942 | 0.999 | 0.02 | 5 | PASS | 只重叠 63.1% 的自建样本：先查日历口径 |
| RF(官方互校) | 760 | 0.6312 | 1 | 0 | 0 | 1 | 0 |  | 0.999 | 0.02 | 5 | PASS | 只重叠 63.1% 的自建样本：先查日历口径 |

## 3. 判定

**FAIL**：判据 1 未通过 ⇒ 项目禁止进入"用自建因子谈收益"的阶段。
先看第 1 节的口径（分组数、加权、月末口径、退市收益），别看代码。
第 1 节的口径备注若已写明结构性不可达（官方构造库内不分发、只能取近似角），
则此 FAIL 是数据边界而不是配置错误：保持红、不改阈值、不换官方目标。

## 4. 这次没能覆盖的东西

- 对齐的是**月度**序列；日频口径（停牌日处理、RET vs RET_Deli）另有一判，未做。
- 2026-12-16 实证：重建行的 0.999 **结构性不可达**（SMB≈0.78 / HML≈0.91 / MOM≈0.97，数字与原因见 KNOWN_BUGS W 节）。官方 SMB/HML 是 2x3 NYSE 30/70 断点构造、官方 Mom 是 6 组合独立排序，库内只分发 5x5 切角与单排序十分位；重建行按数据边界保持红，不改阈值、不换官方目标。
- 官方序列跨文件互校（见因子名带「官方互校」的行）：HML/RF 在 3FF 与 5FF 2x3 两文件逐位相同，Mkt-RF 最大差 7bp（数据 vintage 差异）；SMB 两个官方文件自身不一致（200102: -0.64 vs +2.87，563/760 月差 >10bp）⇒ 本项目对齐目标钉死 3FF 月表。
