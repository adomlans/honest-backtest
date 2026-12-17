# 作品① · 诚实回测内核（honest-backtest）

这不是一个找 alpha 的项目。唯一成功标准：**一个懂行的人读完 repo 能说"该处理的偏差他都处理了，处理不了的他都写明了"。**

> **当前状态：`<v1.0`** —— 真实数据侧判据未达成。逐条状态见 `reports/STATUS.md`，那一页由 `run_all.py` 产出、人不许手填，所以它现在写着 FAIL 就是真 FAIL。
>
> **体检档案现在是全的**：全量 `pytest` 198 条，本机 197 passed / 1 skipped / 0 failed。第 3 轮曾被一次 `--only` 操作把档案覆盖成 4 个端点、留下一条设计内的红；第 4 轮全量重测后它自己变绿了 —— 手改那个 JSON 让它变绿 = 造假（事故全过程在 `KNOWN_BUGS.md` G 节）。

## 硬验收判据（全部满足才算 v1.0，缺一条不算完成）
1. KF 对齐：用 Ken French 数据自建 MOM/HML/SMB 月度组合，与 KF 官方因子序列相关系数 >0.999、月均差 <5bp。不过此关，后续一切结论无效。
2. 前视注入测试被抓到：`tests/test_lookahead.py` 含 prefix-invariance 检测（用 data[:t] 重算，必须与全样本在 [:t] 上逐值相等，抽样 20 个 t）。
3. 幸存者偏差可量化：报告"样本期内消失的标的数"，并给出剔除 vs 保留两组结果的差额。
4. 成本敏感性：单边 0 / 10 / 20 / 30 / 40bp 多档 + 换手 ×2 场景，收益与换手并列报告。
5. `DATA_SOURCES.md`（来源/接口/参数/拉取时间/已知偏差）与 `KNOWN_BUGS.md`（≥5 条）存在且不是摆设。
6. 复现：`python run_all.py` 一条命令产出全部表与图；README 的每个数字都能追到脚本。
7. 一页 memo：结论 → 数据与偏差 → 结果 → 稳健性 → 与文献不符的三条解释 → 已知缺陷。

## 反判据（出现任何一条，项目判为不合格）
- 声称"发现了 alpha"或"策略有效"
- 用模拟/伪造数据顶上（上次那份报告就是这么废的）
- 宇宙 <500 只标的还做显著性检验 —— **自检用的合成宇宙只有 90 只，所以自检产物一律不许出现在结论口径里**
- 只报 Sharpe/年化，不报换手、成本、容量
- 测了 N 个变体只报最好的那一个（N 必须披露）

## 怎么跑

**一步步的手册在 `RUNBOOK.md`**（每步该看到什么、产物是什么、卡住对照表、耗时预算）。下面是速览。

**换机器第一步装依赖**：`python -m pip install -r requirements.txt` → `python -X utf8 scripts/preflight.py`。清单是把代码里的 import 扫出来的（不是抄博客），版本是**下限**不是锁定；**以 `preflight.py` 实测到的版本为准**。别用裸 `pip`：本机 PATH 上有 5 个 `python.exe`，装进另一个环境里 preflight 照样判红。

### 给别人看的三分钟入口（离线：不需要网络、不需要真实数据）

```
python -X utf8 run_all.py                                   # 几十秒，产出 reports/selftest/
python -X utf8 -m pytest tests/test_lookahead.py -v          # 前视检测那一组，应当全绿
```

四件事该看到：

1. `run_all.py` 的最后一行打印「真实数据侧未达成判据 = [...] ⇒ 项目状态 `<v1.0`」，退出码仍是 0。
   **它会当着别人的面承认没做完**：判据没全绿就不许显示绿灯、也不许把合成结果当市场结论 —— 这条硬编在 `run_all.py` 里，不是文档里的承诺。
2. 阶段 2 打印这一行（逐字来自 `reports/RUNLOG.md`）：
   `[PASS] criterion2_lookahead  诚实流水线 0 泄漏=True / 8 个坑抓到 7 个 / 漏网 无 / 溯源门 厂商前复权=FAIL 后复权=PASS`
   靶子是 `src/w1/traps.py` 里 **8 条故意写坏的流水线 + 1 条诚实对照**；诚实对照必须**不**被抓，否则检测器在乱叫。
   那 1 条抓不到的也是设计的一部分：厂商前复权价「交付即被未来改写」，前缀检测**按设计**看不见它，只能由溯源门拒绝 ——
   **能力边界写在报告里，而不是假装检测器万能**。没有靶子的「我的检测器没报错」这句话信息量为零。
3. `tests/test_lookahead.py` 是最短的一条证据链：把输入截断成 `data[:t]` 重算，输出必须与全样本在前 t 行逐值相等（抽 20 个 t）——偷看未来的实现一定被抓住。
4. 自检三联图（净值 / 换手 / IC 分布），**合成面板产出、带 `SYNTHETIC-CLIP` 标记，不是市场结论**：

![自检三联图（合成数据，只验机器，不代表收益）](reports/selftest/fig/fig1_selftest.png)

真实数据到位后，同一条命令会额外产出 `reports/real/` 的四页表与图（幸存者偏差的剔除/保留差额、成本×换手敏感性、执行滞后三口径对照），`reports/MEMO.md` 才是那一页结论。

```
# 0) 联网前的体检：依赖/磁盘/网络三态(DNS-TCP-HTTPS)/akshare 冒烟
python scripts/preflight.py                # 退出码非 0 就别开工：1=网络或冒烟不通，2=依赖缺件

# 1) 自检（不需要网络、不需要真实数据；产出全部落在 reports/selftest/ 且带 SYNTHETIC-CLIP 标记）
python run_all.py

# 2) 探测 akshare 接口的真实列名（需要联网）
python scripts/akprobe.py --sleep 12 --retries 6   # 慢节奏重测（2s/4s 节奏会被东财成片掐）；写 _probe.json（并档）+ probe/<接口>.csv

# 3) 拉数据（断点续跑，已存在的分片自动跳过；先看计划再动手）
python scripts/akfetch.py --dry-run                                    # 要发多少次请求、要多久
python scripts/akfetch.py --start 20150101 --end 20251231 --limit 30   # 先冒样打通链路（limit 不是抽样）
python scripts/akfetch.py --start 20150101 --end 20251231              # 全宇宙（约 22-24 小时，sleep 2.0 下限估算）
python scripts/akfetch.py --start 20150101 --end 20251231 --sample 800 # 随机抽样（约 3.5 小时，下限；旧 0.6s 节奏的 1.2h 口径已作废，见 KNOWN_BUGS F/X）

# 4) 装配面板 + 真实数据自检（诚实流水线能否跑通 / 自算 TR vs 厂商后复权的差额）
python scripts/akbuild.py --start 20150101 --end 20251231
python run_all.py                          # 真实口径的表落在 reports/real/，状态写进 STATUS.md

# 5) Ken French 基准（判据 1，全程离线，官方序列就在 zip 里）：
#    下载 7 个 zip 放进 data/raw/kf/ 之后
python run_all.py --register
python scripts/kfalign_run.py --list      # 打印 zip 里的真实表名 + 一段可粘贴的对齐声明
#    把打印出的 "对齐" 段落粘进 config/kf_layout.json，逐字符核对表名/列名/轴向（5x5 表要填 列标签）
python scripts/kfalign_run.py            # 产物 reports/kf_alignment.md，退出码即判定
python run_all.py                        # 判据 1 的状态由上一步的退出码决定
```

## 状态与数字在哪里

- **判据达成状态**：`reports/STATUS.md` —— 由 `run_all.py` 机器汇总，两列分开：
  「代码/测试侧」（检测器本身是否成立）与「真实数据侧」（真实结论是否已产出）。
  **只要真实数据侧有一条未达成，项目状态就是 `<v1.0`，本页不写"完成"。**
- **pytest 原始输出**：`reports/TESTLOG.md`（条数、耗时以本地运行为准，README 不抄数字，防止 README 变成谎言存档）。
- **自检的全部表与图**：`reports/selftest/{00_env,02_prefixcheck,03_survivorship,04_costs,05_execution_lag,06_perf_ic}.md`
  与 `selftest/fig/`（没有 01：判据 1 的产物是 `reports/kf_alignment.md`，它不依赖合成面板）。
  每页顶部都有 `SYNTHETIC-CLIP` 口径标记。
  这个标记不是注释，是 `w1.report.ReportWriter` 的硬闸门：合成产物只能写进 `selftest/`，
  真实口径的报告正文里若出现该标记，写盘当场抛 `FabricationError`。
- **真实口径的表与图**：`reports/real/{03_survivorship,04_costs,05_execution_lag,06_perf_ic}.md` 与 `real/fig/`，
  由 `run_all.py` 的 stage_real 用 `data/processed/panel.pkl` 产出，**与自检共用同一批计算函数**
  （只有目录、口径标记和措辞不同：两套代码算同一个指标必然漂移，漂移的结果是真实结论里长出合成面板才成立的口径）。
  `panel.pkl` 的 `_meta.source` 里没有 akshare 时这一阶段拒绝出报告。`--skip-real` 只跑自检，且真实数据侧一律按未达成记。
- **装配事实**：`data/processed/BUILD_REPORT.md`（`scripts/akbuild.py` 产出：宇宙构成、一字板/停牌计数、
  分红处理、被拒绝的厂商前复权列、市值口径是否 PIT）。
- **一句话的结论**：`reports/MEMO.md`。真实数据未落地之前，那一页里全是 TODO。

## 结构

```
data/raw/kf/       Ken French zip（只进不改，run_all --register 记 sha256）
data/raw/ak/       akshare 分片（parquet）+ _registry.json + _probe.json + _preflight.json + _universe_sample.json
scripts/preflight.py 联网前体检：依赖/磁盘/路径/网络三态/akshare 冒烟；退出码 0=GO 1=网络不通 2=环境缺件
src/w1/calendar.py 交易日历与月末/调仓日
src/w1/universe.py  在市+退市宇宙、涨跌停/停牌掩码、LIMIT_PCT
src/w1/prices.py    TR（含分红再投资）自算、复权溯源门、自算 vs 厂商交叉核对
src/w1/ak_io.py     akshare 原始帧 → 标准面板（列名解析、缺列即报错、幸存者快照直接拒绝）
src/w1/pipeline.py  特征构造（逐日期 winsor + 公告日滞后）→ 组合 → 回测
src/w1/lag.py       时点规则唯一定义处（其他模块不许自己 shift）
src/w1/factors.py   MOM/HML/SMB 构造（对齐 KF）
src/w1/kf.py        KF zip 解析（CSV/TXT 自动判别、-99.99、两行表头、显式重贴二维列名）
src/w1/kfalign.py   自建 SMB/HML/MOM 构造 + 与官方序列的六指标对齐审计
src/w1/portfolio.py 权重、换手、可成交性约束
src/w1/costs.py     成本模型（固定 bp + 平方根冲击）
src/w1/metrics.py   IC/ICIR、Newey-West t、Fama-MacBeth、容量、deflated Sharpe
src/w1/traps.py     8 条故意写坏的流水线（检测器的靶子）+ 1 条诚实对照
src/w1/prefixcheck.py 前缀不变性检测（判据 2 的实现）
src/w1/report.py    口径分流 + markdown 输出 + MANIFEST
tests/              198 条（本机实测 197 passed / 1 skipped / 0 failed；跳过的那条守的是「空样例只在已登记字段上判红」，没有非空样例时它无话可说）：前视 / 口径 / 数学 / KF 解析 / akshare 装配 / 真实接口夹具（akprobe 落盘样例，含「登记不许过期」「missing_ok 凭证必须列全列名」）/ 体检脚本 / 真实口径分流（条数以本地运行为准）
reports/real/        真实面板的四页表 + 图（与 selftest/ 由 ReportWriter 强制分流，互不串门）
```

## 已知缺陷

见 `KNOWN_BUGS.md`（49 条，分七类：偏乐观的、口径未知的、统计近似、工程约束、KF 解析层留档、取数操作面、接口探测换来的事实（含东财/上交所限流的分工与「抽签式拒」、限速 vs 路径级拒绝的未定论、以及 `--only` 覆盖档案的事故））
其中**会改变结论的那 5 条**在 `reports/MEMO.md` 第 6 节，包括一条"不知道怎么测"的：
akshare 历史行情是否被后续除权重写，我没有独立数据源可交叉验证。

## 环境约束（换机器时先看这段）

- Python 3.13 / pandas 2.2 / numpy 2.1 / matplotlib 3.10 / pyarrow / akshare 1.18.97（只在 `scripts/` 用，`src/` 不 import akshare，所以离线也能测）。
- 本机 `%TEMP%` 不可写：pytest 临时目录已改到仓库内 `_pytest_tmp/`（`tests/conftest.py` 的 `local_tmp`/`local_base`）。
- `.pytest_cache` 不可写：`pyproject.toml` 的 addopts 里已固定 `-p no:cacheprovider`。
- 时区/编码：脚本一律 `sys.stdout.reconfigure(encoding="utf-8")`，Windows 下用 `python -X utf8` 更稳。
- 数据目录可以整体搬走：所有路径都在 `run_all.py` / `scripts/*` 顶部由 `ROOT` 派生，没有写死的绝对路径。
