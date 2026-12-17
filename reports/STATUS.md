# 判据达成状态（机器汇总，禁止手填）

口径说明：本页只登记状态，不引用任何合成数字。
「代码/测试侧」= 检测器/流水线本身是否成立（用带标记的合成面板验证，属于对代码的检验，不构成市场结论）；「真实数据侧」= 该判据要求的真实数据结论是否已产出。

| 编号 | 判据 | 代码/测试侧 | 真实数据侧 | 还差什么 |
|---|---|---|---|---|
| 1 | 1 KF 对齐 corr>0.999 且月均差<5bp | FAIL | FAIL | 对齐段已填（7 行 = 3 重建 + 4 官方互校）、审计已跑（reports/kf_alignment.md，exit 1）；重建行结构性不可达（上界 corr SMB 0.78/HML 0.91/MOM 0.97，KNOWN_BUGS W 节）；这是数据边界不是配置错误：保持红、不改阈值不换官方目标 |
| 2 | 2 前视注入测试被抓到（含能力边界声明） | PASS | PASS | 无（检测器不依赖真实数据） |
| 3 | 3 幸存者偏差可量化 + 剔除/保留差额 | PASS | PASS | RUNBOOK 第4-5步：akfetch 拉全 → akbuild 装配 → 真实面板的消失标的数与差额 |
| 4 | 4 成本敏感性 3 档 + 换手×2 + 容量 | PASS | PASS | RUNBOOK 第6步：reports/real/04_costs.md（run_all 自动产出；缺则看 real_backtest 的报错） |
| 5 | 5 DATA_SOURCES.md 与 KNOWN_BUGS.md(>=5) 不是摆设 | PASS | PASS | RUNBOOK 第8步：DATA_SOURCES.md 的「拉取时间」列 >=20 行填实 —— A 股侧等全量拉完（写 全量 YYYY-MM-DD，探测日期不算已拉），KF 侧等 zip 下载；文档门只是门，真凭据是 data/raw/ak/<key>/ 分片 + _registry.json |
| 6 | 6 python run_all.py 一条命令产出全部表与图 | PASS | FAIL | RUNBOOK 第4→5→6步：panel.pkl + reports/real/ 的四页表与图 |
| 7 | 7 一页 memo 六段齐全 | PASS | PASS | RUNBOOK 第8步：reports/MEMO.md 六段有内容并引用 >=3 个真实产物 |
