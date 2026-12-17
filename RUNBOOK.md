# RUNBOOK · 一步一步怎么把真实数据跑出来

这份文件是写给"明天早上坐到电脑前的你"的。每一步都有：**命令 / 屏幕上该看到什么 / 产出什么文件 / 算不算过 / 卡住怎么办 / 要花多久**。
照抄命令，别自己发明命令。

## 开工前的三条硬规矩

1. **不许改判据阈值**。`kfalign_run.py --corr/--bp/--beta`、`run_all.py` 里的成本档位，都是给机器读的验收线。改线 = 项目作废。
2. **不许手填数字**。`reports/STATUS.md`、`reports/RUNLOG.md`、`reports/real/*.md`、`data/processed/BUILD_REPORT.md` 里的数字全部由脚本产出。你只允许往 `DATA_SOURCES.md`、`KNOWN_BUGS.md`、`reports/MEMO.md` 里写字。
3. **不许跳过 BUILD_REPORT.md 的抽查**（第 5 步）。装配报告里"是/否"是脚本自己填的，脚本不知道自己对不对——所以那三行必须人工看一眼。

## 开工前的四个坑（都踩过，别再踩）

第一条是这台机器上的环境坑（最容易让你白跑一晚上），后三条是 PowerShell 的语法坑。

| 现象 | 原因 | 处置 |
|---|---|---|
| 明明装过 pandas，跑起来却说 `No module named pytest`，或 pandas 版本对不上 | 一台机器往往有多个 `python.exe`（本机 PATH 上 **5 个**）：默认 `python` 解析到 `C:\Python314\python.exe`，装了依赖的是 anaconda 那一个 —— **装包的和跑代码的必须是同一个解释器** | 第 0 步体检打印的「解释器」那一行就是答案：把本文里所有 `python` 换成**它**的完整路径（本机 `& C:\Users\lenovo\anaconda3\python.exe`，换机器换路径） |
| `--codes 000001,600000` 报「代码 '1' 解析不出 6 位数字代码」 | PowerShell 把逗号当数组、`000001` 被当数字变成 1 | 加引号：`--codes "000001,600000"`，或改用 `--codes-file` |
| `Get-Content README.md` 满屏乱码 | PS 默认按 GBK 解 UTF-8 文件 | 用 VS Code 打开，或 `Get-Content -Encoding UTF8 <文件>` |
| 长命令里嵌引号就炸 | PS 的引号转义规则 | 一律 `python -X utf8 脚本名 --参数`，别套 `python -c "..."` |

另外：pytest 必须带 `-p no:cacheprovider`（已写进 `pyproject.toml` 的 addopts，别绕）；本机 `%TEMP%` 不可写，测试临时目录在仓库内 `_pytest_tmp/`。

## 第 0 步 · 体检（GO / NO-GO）

```
python -X utf8 scripts/preflight.py
```
- **该看到**：`判定：GO：依赖/路径/网络/akshare 冒烟 全部通过`，最后一行 `RC=0`。
  **顺手看「解释器」那一行**：必须是**你装依赖的那一个解释器**（本机 `C:\Users\lenovo\anaconda3\python.exe`，换机器换路径 —— 本文里出现绝对路径的只有这一处和本机实测数字）。它下面还会打印 PATH 上另外几个 python —— 那些一个都不许用（`run_all.py` 用当前解释器起 pytest 子进程，混用必出假红）。
- **产出**：`data/raw/ak/_preflight.json`（机读，含每个主机的 DNS/TCP/HTTPS 结果与解析到的 IP）。
- **过**：退出码 0。**退出码不是 0 就别往下走**，1 = 网络或 akshare 冒烟不通，2 = 依赖缺件。
- **卡住**：
  - 看到 `TCP通/HTTP挂` ⇒ 链路被中间设备接管（沙箱/代理黑洞）。先看输出的「代理环境变量」那一行；有 `HTTP_PROXY=...` 就在当前窗口执行 `Remove-Item Env:HTTP_PROXY; Remove-Item Env:HTTPS_PROXY; Remove-Item Env:ALL_PROXY` 后重跑。
  - `所有主机解析到同一个 IP` ⇒ DNS 被改写，换网络（手机热点）再试。
    2026-12-06 两轮实测正是这一档：`preflight` 关键主机 HTTP 6/6 全通、新浪日历 8797 行、新浪日线 21 行，但 akprobe 20 个端点里 8 个每次全拒（`push2his`/`push2`/`datacenter-web` 三条路全拒，`emweb.securities.eastmoney.com` 每次全通）⇒ 结论「有网，是东财拒绝这类请求」，处置 = 慢速 / 换时段 / 换出口，**不是改代码**（第 3 轮 12s 节奏把上一轮被拒的全跑通 ⇒ 优先怀疑限速，见第 1 步）；
- 只想查环境不查网：`--offline`（GO 只覆盖离线面）。
- 耗时：**20 秒以内**。

## 第 1 步 · 实测接口列名（akprobe）

```
python -X utf8 scripts/akprobe.py --sleep 12 --retries 6   # 默认动作：全 21 个端点慢节奏重测（约 15 分钟）；档案并档，不会冲掉别的端点
python -X utf8 scripts/akprobe.py                          # 默认 6s 节奏（第 1、2 轮用 2s/4s 时东财系成片被拒，别再照抄快档）
python -X utf8 scripts/akprobe.py --only hist_raw st_list --max-codes 3   # 只重测可疑端点，每类最多换 3 个样本代码（现在会并档）
python -X utf8 scripts/akprobe.py --only list_sh_main list_sh_kcb delist_sh hist_sina --sleep 12 --retries 6  # 抽签式拒的上交所全局表 + 新浪日线
```
- **该看到**：每个端点一行结论，并且**两类失败分开看**——
  `必需字段缺失` = 真红灯（别名表跟真实接口脱节）。akprobe **没有**临时改列名的开关，故意不给：
  列名解析这件事只有一个真源（`src/w1/ak_io.ALIASES`），在这儿开个口子 = 探测通、装配红，两边对不上；
  `已登记缺失 N 条（missing_ok/empty_ok）` = 端点自己就没这列（missing_ok），或列在但这条样本没记录（empty_ok）：允许通过但逐条打印，**两种缺的判红方向相反**（图例见 `DATA_SOURCES.md` 第二节）；`列名待实测 N 个` = 挂着 `pending_probe` 的新端点，样例只落 `probe_pending/`，`akfetch` 撞上就退出码 3；`须核对 N 条` = 登记为「这张表没这列」的字段在非空样例里**仍然**解析不出 —— 得人工确认它是真没有还是改名了 （反过来：哪天它突然解析得出了，说明接口改版，pytest 会红，登记必须删）。
  另有 `口径警告 N 条`：解析成功了但命中的列口径可疑（例：退市表只有 `暂停上市日期`、市值列叫 `value`），这些必须同步进 `DATA_SOURCES.md`。
- **产出**：`data/raw/ak/_probe.json`（含参数、字段解析、必需字段缺失、口径警告）+ `probe/<接口>.csv`。
  `probe/*.csv` 只在端点**成功**时写：后一轮失败不会覆盖已通过的样例 ⇒ 「先让它通一次、样例常驻」是有意义的第一步。
  这些 csv **同时是 `tests/test_probe_fixtures.py` 的夹具**：列名改版先让 pytest 红，而不是等 akfetch 跑到第 2000 只才炸。
- **档案是并档的（2026-12-06 第 3 轮之后才有这条）**：`_probe.json` 只更新本轮真的探过的端点，其余端点保留旧记录（`档案说明` 写清是哪一轮、哪个节奏留下的），被替换的旧记录进 `_历史`。第 3 轮用 `--only` 时它还是整体覆盖，把 20 端点档案冲成了 4 个，旧内容当时没进 git ⇒ **档案目前仍缺 16 个端点**，`test_probe_json_is_machine_readable` 会一直红到下一次全量 akprobe。这条红**不许手改档案去消**（全过程见 KNOWN_BUGS G）。
- **过**：`必需字段缺失` 为空；返回空表的端点（例：600000 从来没配股）只有登记过原因的字段允许缺。
- **然后必须做**：把实测列名与口径警告抄进 `DATA_SOURCES.md` 第二节（判据 5 真实侧就看这张表）；「拉取时间」只填真正拿到数据那天（探测写 `探测 YYYY-MM-DD`，全量拉完才准写 `全量 YYYY-MM-DD`）。
- **改了 `ak_io.ALIASES` 或 `ALIAS_CAVEATS` 必须**：重跑 akprobe + `python -X utf8 -m pytest -q`（有一条测试专门盯「代码改了、记录册没改」）。
- **卡住**：FAIL 的接口**不要自己猜列名**。把 `_probe.json` 里那条的报错原文贴出来（贴给我/贴给模型）；唯一改法是把实测列名写进 `src/w1/ak_io.ALIASES`（候选顺序 = 口径优先级，旁边写清为什么），然后 `pytest` + 重跑 akprobe。唯一存在的临时出口在装配侧：`python scripts/akbuild.py --alias book_value=<真实列名>`，它只用来把已经拉下来的分片先跑通，**用完必须写回 ALIASES**（脚本会提醒）。akshare 每次升级都要重跑第 1 步。
- 耗时：全 21 个端点、`--sleep 12 --retries 6` 约 **15 分钟**；默认 6s 节奏约 8 分钟。慢是给风控看的——前两轮 2s/4s 的代价是 8 个端点一条样例都没拿到，还得再跑一轮。
- **`列名待实测`（pending_probe）端点的规矩**：`akfetch` 撞上它们直接**拒绝运行，退出码 3**（0 正常 / 2 缺 akshare / 3 列名未实测）。唯一出路四步：`akprobe --only <key>` → 读它打印的真实列名（样例在 `probe_pending/`）→ 写进 `src/w1/ak_io.ALIASES` 并**删掉 `ENDPOINTS` 里的 `pending_probe`** → `pytest`。为什么值得这么麻烦：列名猜错时装配照样能算出一个数且全程不报错，它会一路活到报告里。
- **红色怎么读**：单轮探测的 FAIL 只说明「这一轮没拿到样例」，不说明「这个端点不可用」—— 上交所三条全局表在同一天两轮里通的**不是同几条**（第 1 轮：主板拒 / 科创板通 / 退市表通；第 2 轮：主板通 / 科创板拒 / 退市表拒）。全局表尤其 `delist_sh` 必须跑到至少通一次。
- **第 3 轮读数（2026-12-06，`--sleep 12 --retries 6`）**：四条端点（沪主板、科创板、沪退市表、新浪日线）**全通**，其中两条在 4s 那一轮是被拒的 ⇒ 上一段那句「东财/上交所拒绝这类请求」降级成「这个节奏下被拒」，**优先怀疑限速**。所以第 1 步的默认动作变成：先全量慢节奏重测一次，一条命令同时办三件事 —— 把缺的 16 个端点档案补回来、验证东财 `hist_raw`/`hist_hfq`/`st_list` 在 12s 下到底通不通、把 `hist_sina` 的样例从 `probe_pending/` 升进 `probe/` 成为常驻夹具。
- **第 4 轮读数（2026-12-06 晚，全量 21 端点，`--sleep 12 --retries 6`）**：`hist_raw`（东财不复权日线）**通了**、`hist_sina` 通，但 `hist_hfq`/`hist_qfq` 各试 7 次全拒 —— 同主机同参数只差一个 `adjust` ⇒ 当时读成拒绝精确到参数级（**2026-12-07 作废**：当晚 20:47 的一次 `akfetch` 就拿到了 `hist_hfq/000014.parquet`，见下一条）；上交所三条全局表上一轮全通、这轮全拒 ⇒ 单轮红色仍然读不出「端点不可用」。档案已并档回 21 端点（本轮真实结果覆盖，不是手改）。 下一步就一条链路：`akfetch.py --dry-run` 看计划 → `akfetch.py --start 20150101 --end 20251231 --limit 30 --only trade_calendar list_sz list_bj delist_sz dividend balance_sheet hist_raw --sleep 6 --retries 6` → 有分片了才谈 `akbuild.py --limit 30 --volume-source hist_raw`（这个开关是成交量单位的硬闸）。 判据 3 的地基 `delist_sh` 单独慢节奏重测：`akprobe.py --only delist_sh --sleep 12 --retries 6`；拿不到就照实登记为阻塞，不许用「今天的在市快照」替代宇宙（`require_delist=True` 会当场拒）。
- **第 5 轮（2026-12-07，`--limit 30` 冒样）**：链路真通了 —— `hist_raw` 写出 11 个分片（2 片是空表），但这一轮跑的就是上面那条 `--only`，宇宙里**没有沪市在市 2319 只** ⇒ 这批数据不许进判据 3。同一轮还抓到三个真缺陷（超时门 / 心跳 / 空分片登记都已修进 `akfetch.py`）；另外把盘上的 `hist_hfq/000014.parquet` 和档案对了一次账，发现「`hfq` 参数级拒绝」是错的 —— **判据 2 的厂商后复权对账这条路还活着**，所以冒样命令里必须带上 `hist_hfq`（第 3 步已加）。同一轮还抓到三个真缺陷：无 timeout 导致挂死 56 分钟、`%20` 进度门让 30 只的冒样全程沉默、空分片被续跑当已拉过（都记在 `KNOWN_BUGS.md` H 节）。冒样命令已按第 3 步改全，重跑就好。

## 第 2 步 · 先看计划（dry-run，一个请求都不发）

```
python -X utf8 scripts/akfetch.py --dry-run
```
- **该看到**：
  `宇宙 = N 只`、`本次参与端点 16 个`、`跳过端点 ...`、`全局表：共 9 张，已存在 X 张，本次待发 9-X 张`、
  `逐只：共 N 只 x 5 类 = 5N 格；已存在将跳过 Y 格；本次待发 Z 次请求`、`估算 >= M 分钟（这是下限，不是预测）`。
- **过**：`Z` 和你愿意花的时间匹配。第一次跑时宇宙会是 0（在市/退市清单还没拉），这是正常的——全局表跑完再 dry-run 一次就有 N 了。
- 耗时：10 秒。

## 第 3 步 · 冒样（只拉 30 只，把链路打通）

```
python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231 --limit 30 --only trade_calendar list_sh_main list_sh_kcb list_sz list_bj delist_sh delist_sz dividend balance_sheet hist_raw hist_hfq --sleep 6 --retries 2 --timeout 30 --heartbeat 1 --max-consec-fail 3 --cell-budget 120
python -X utf8 scripts/akfetch.py --dry-run          # 再看一眼：待发请求数应接近 0（已存在的都跳过）
```

- **`--only` 为什么要把六张清单写全**：宇宙 = 在市清单 + 退市清单拼出来的。漏掉 `list_sh_main`/`list_sh_kcb`
  等于把沪市在市 2319 只整体删掉（2026-12-07 踩过：剩下的宇宙 3632 只，里面只有沪市退市股）。
  脚本现在会打「宇宙警告」，但警告不代替你读它 —— 冒样也要用对的宇宙。
- **为什么把 `hist_hfq` 也带上**：判据 2 要有一条独立于自算 TR 的第三方口径，靠的就是它。档案曾经写过它「参数级被拒」，那是错的（盘上就躺着一个 2674 行的成功样本）—— 它只是慢、要重试，不是堵死。
- **`--timeout 30` 是这条命令里最要紧的开关**：akshare 自己不带 timeout，实测一次调用能挂死 56 分钟
  （`KNOWN_BUGS.md` H 节）。没有它，`--retries` 形同虚设。
- **`--max-consec-fail 3` 是止血开关**：同一端点连续 3 只全失败就熔断，本次不再打它，收尾按端点打印失败数。
  为什么必须有：`--retries 6` 时一只全失败光退避就吃 ~6.5 分钟（2/5/10/20/40/80），30 只能纯烧五个小时零产出，
  而屏幕还在打心跳 —— 13:12 那轮就是这么跑成 37807 分钟的假 ETA 的（`KNOWN_BUGS.md` I）。
  **反向陷阱**：要凑「同一批代码 raw + hfq 成对样本」时必须 `--max-consec-fail 0` —— 单只的成败是独立抽奖，
  熔断了就永远凑不成对。下面这条就是干这个的：
```
# 13:12 那次 30 只冒样跑了 5 小时 05 分只出 10 个分片（dividend/balance_sheet 一个没出）=> 东财只能做
# 判据 2 的对账源，不能做主源（KNOWN_BUGS J）。主源候选是 hist_sina；摘牌码已测 4/4 空（K 节），它只覆盖在市股。
python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231 --codes "000001,000002,000004,000017,000018" --only hist_raw hist_hfq --retries 1 --sleep 6 --timeout 30 --max-consec-fail 0
```
  10 次调用、两三分钟，同时回答两个问题：东财此刻的拒绝率大概多少、判据 2 的成对样本能凑到几只。
- **屏幕没输出 ≠ 在干活**。判死两步（都不要求脚本配合）：
  1. `Get-ChildItem data\raw\ak -Recurse -File | Sort-Object LastWriteTime -Descending | Select-Object -First 3`
     —— mtime 还在不在走；
  2. `Get-Process python | Select-Object Id,StartTime,CPU` 隔 5 秒看两次 —— CPU 不涨就是卡在 socket 上。
- **Ctrl+C 随时可以按，安全**：分片是每次调用成功后立刻单独落盘的，已下的都在磁盘上；续跑时 `os.path.exists`
  自动跳过已存在分片。只有 `_failures.json` / `_fetch_meta.json` / `_registry.json` 是收尾才写，中途掐掉会丢
  这一轮的失败明细（分片本身不丢）。
- **该看到**：开头一行 `[超时门] ...`；每只票一行 `[时:分:秒] k/30 只 ...` —— 前 5 只**不报 ETA**
  （第 1 只含着全部重试退避，拿它外推会得出几万分钟的假数字，13:12 实测打出过 37807 分钟）；
  失败立刻打 `!`（同端点最多 8 行），熔断打 `×`；收尾一定打「失败按端点分：…」「本次被熔断的端点：…」。
  **读收尾那两行，别读中间刷屏**：能通/不能通是按端点分层的，一个总数没有信息量。
- **产出**：`data/raw/ak/<端点key>/*.parquet`、`_empties.json`、`_fetch_meta.json`、`_registry.json`。
- **空分片（`shape=(0,0)`）也算已拉过**：续跑会跳过它们。所以别把「文件在」当「有数据」，要看 `_empties.json`。
- **`hist_sina` 躺在默认 `--skip` 清单里**：`--only hist_sina` 单用会被静默拦掉（0 类 0 片，2026-12-16 实测）。要打开新浪日线必须写全 --skip：`--only hist_sina --skip hist_qfq allotment_sina mv_daily index_cons`。现在 --only 与 --skip 点到同一端点时脚本会当场警告。
- **过**：`--dry-run` 显示待发请求数远小于第 2 步；且下面这条不报错：
  `python -X utf8 scripts/akbuild.py --start 20150101 --end 20251231 --limit 30 --allow-snapshot --volume-source hist_raw`
  （这一步只验证装配代码能吃 parquet；`--allow-snapshot` 出来的东西**不许当结论**，宇宙是今日快照。）
- 耗时：链路全通时 **3-8 分钟**；被风控时上限由 `--max-consec-fail` 决定（默认熔断后 <10 分钟）。
- **别拿这一轮的通过率去推全量**：实测东财的通/拒随时段翻转 —— 12-06 19:24 `hist_raw` 一次就通、
  `hist_hfq` 七次全拒；12-07 上午反过来（`hist_raw` 落了 11 片，`hist_hfq` 一片）；13:11:54 同一次循环里
  `hist_hfq/000001` 写盘成功、`hist_raw/000001` 连拒 7 次。同主机、同秒、结果相反 ⇒ 这是按请求的随机拒绝，
  不是「你没网」也不是「某条路被永久封」。所以全量的墙钟只能实测，不能外推。

## 第 4 步 · 正式拉取（选一条路，别两条都要）

宇宙 = 沪主板 + 科创板 + 深主板/创业板 + 北交所 + 退市清单 ≈ **5000-5500 只**，每只 5 类数据（不复权日线 / 后复权日线 / 东财分红 / 新浪分红 / 资产负债表）≈ **2.5-2.7 万次调用**，每次 `--sleep` 默认 **2.0s** + 退避余量 1.6x（旧 0.6s 节奏口径已作废：对正在拒答的 push2his 降速只会更拒，见 KNOWN_BUGS I 节）。

| 方案 | 命令 | 预计 | 结论口径 |
|---|---|---|---|
| A 全宇宙（推荐） | `python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231` | **22-24 小时**（下限；2.6 万格 × sleep 2.0 × 1.6，dry-run 为准） | 最干净，可以做事后检验 |
| B 随机抽样 800 只 | 默认：`python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231 --sample 800`；**FM 续跑（打开新浪价）**：`python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231 --sample 800 --skip hist_qfq allotment_sina mv_daily index_cons` | **约 3.5 小时**（下限；dry-run 按 sleep 2.0 × 1.6 估 ≥213 分钟；旧 0.6s 口径的 65-80 分钟已作废） | 结论只在抽样宇宙内成立，必须在 `KNOWN_BUGS.md` 里写一条 |
| C `--limit 800` | —— | —— | **禁止**。`--limit` 是按代码排序截断，800 只全是深市主板，是有偏样本 |

- **断点续跑**：`Ctrl+C` 或断网之后重跑命令，已存在的分片自动跳过（`--dry-run` 会显示还剩多少格），只有 `--overwrite` 才会重来。注意：**同命令续跑不会自动补缺失类型**——默认 `--skip` 里 `hist_sina` 仍被跳过，push2his 不复活则 `hist_raw` 照拒；要让价格跟 bs 同码下来（判据 6 FM 门），B 路续跑必须显式写全 `--skip hist_qfq allotment_sina mv_daily index_cons` 打开 `hist_sina`，否则只会再堆一批孤儿 bs。
- **已拍板（2026-12-17）：续走路 B**。顺序：先小批在市码探新浪日线覆盖（探通再放 `--sample 800`），命令 `python -X utf8 scripts/akfetch.py --start 20150101 --end 20251231 --sample 800 --skip hist_qfq allotment_sina mv_daily index_cons`。路 A 的 push2his 复测只服务判据 2 两路对账，与判据 6 分开算。
- **抽样名单会被记下来**：`--sample` 会把种子（默认 `w1-universe-v1`）、抽中名单、全宇宙只数与 sha256 前 12 位写进 `data/raw/ak/_universe_sample.json`。这是给别人复查用的，不许手改。
- **过（两道门，别混）**：① 判据 2 价格覆盖门——再跑 `--dry-run`，`本次待发` ≈ 0；`hist_raw` 分片数 ≥ 宇宙只数 90%（两路对账需要东财 raw+hfq）。② 判据 6 FM 门——**价格分片（hist_raw ∪ hist_sina）∩ `balance_sheet` 的只数 ≥ 50**（`min_n=50` 口径；`min_names=20` 横截面另说）。90% 覆盖不等于 FM 做得成，反之亦然；只拉到孤儿 bs（有财务没价格）不算过 FM 门。
- 中途别 sleep 电脑；下载失败的分片会记在日志里，最后统一重跑一次命令补。

## 第 5 步 · 装配 + 三行人工抽查

```
python -X utf8 scripts/akbuild.py --start 20150101 --end 20251231
```
- **产出**：`data/processed/panel.pkl` + `data/processed/BUILD_REPORT.md`。
- **必须人工看 BUILD_REPORT.md 的这三行**（脚本自己填的值，脚本不知道对错）：

| 行 | 该看到 | 看不到怎么办 |
|---|---|---|
| `诚实流水线可跑通` | `是`，且 mom 覆盖率 >70% | 把「说明」列的异常原文抄进 `KNOWN_BUGS.md`，然后修或删因子 |
| `自算TR vs 厂商后复权` | `clean=True`（逐日对账在容差内） | `clean=False` = 分红/送配/除权参考价口径有一处错。**不许调容差**，去查具体标的 |
| 分红相关行（`cash_div_scale` / 分红行数） | 抽查 3 只：去东方财富 F10 找一次除权除息，手算 `每10股派息/10` 与面板里的单日分红对得上 | 对不上就把 `--cash-scale` 记进 KNOWN_BUGS 并查是不是"每10股 vs 每1股" |
| `公司行为记录写入数` 的说明列 | 必须同时写出**两个**除数：`现金红利 ÷10、送转比例 ÷10`。送转那条 2026-12-07 深夜已用真实除权日反证（000008 2015-09-24：送转 20.0 / 前收 26.57 / 当日实收 8.94 ⇒ 只有 ÷10 解释得通） | `--bonus-scale` **不是旋钮，是口径凭证**；要改必须拿新的除权日重新反证 + 重跑 `pytest`（`test_bonus_ratio_is_per_10_shares_measured_on_a_real_ex_date` 会盯死） |
| `剔出宇宙的 B 股` | 一个非零数（2026-12-07 实测 30 只：沪退市 7 只 900xxx + 深退市 23 只 200xxx） | 报 0 只 = 退市清单没读全；面板里出现 900/200 开头代码 = 硬闸被绕过，停下来查 `ak_io.B_SHARE_PREFIXES` |
| `剔掉的缺公告日财务行` | 一个非零小数 + 被剔行的报告期范围（实测：东财早年年报没有 `NOTICE_DATE`） | 报"不知道"= 调用方没把 attrs 传下来，别把它当成 0 |
| `有日线但没有分红表的标的数` | 要么是 0，要么**点名**若干 6 位代码（实测 12 只抽样报 4 只：000004/000005/000016/000018） | 缺分片 != 从不分红：TR 会漏现金红利（偏保守）。按说明里的命令补拉 `--only dividend --codes ...` 再重跑 akbuild；报 0 也要确认 dividend 真的拉过 |
| `日线价格来源与回退` | 东财/新浪只数 + 归一说明；混源时新浪码 volume 已按 ÷100 归一 | 出现「未登记」= 调用方没传 price_source，停下来查 akbuild；新浪码成交量与原始分片比 Should 差 100 倍 |

- **另外两处不许忽略**：`行业分类是否PIT = 否`（今日快照，别拿它做历史行业中性化还不自知）；`厂商前复权列处置 = 已判定为前复权并被拒绝`（这条出现是好事）。
- 耗时：**5-15 分钟**（几千个 parquet 读入 + 面板装配）。

## 第 6 步 · 一键复现（这一步会自动产出真实口径的报告）

```
python -X utf8 run_all.py
```
- **该看到**：
  - `3/5 A 股真实数据回测` 这一段里 `real_backtest [PASS]`，随后 4 页真实报告写到 `reports/real/`；
  - 末尾 `结论：代码/测试侧达成 6/7；真实数据侧未达成判据 = [...]`。
- **产出**：`reports/STATUS.md`（两列状态，机器推导）、`reports/real/{03_survivorship,04_costs,05_execution_lag,06_perf_ic}.md`、`reports/real/fig/fig1_real.png`、`reports/MANIFEST.md`（每个产物的 sha256）、`reports/TESTLOG.md`、`reports/RUNLOG.md`（控制台原文；头部记了完整命令行与退出码——挂着 `--skip-real` 会留痕）。
- **过**：第 3/4/6 项从 FAIL 变 PASS。此时你还差 1（KF）、5（DATA_SOURCES 没填完）、7（MEMO 没写）。
- **真实数据变慢时**：`--skip-real` 只跑合成自检（约 90 秒），但它把真实数据侧一律按未达成记——不许为了"看着绿"长期用它。
- **某页 `[FAIL] 真实口径有一页算不出来`**：把那一行的异常原文（类型名 + 前 200 字）抄进 `KNOWN_BUGS.md`，不要跳过它。

## 第 7 步 · 判据 1：Ken French 对齐（全程离线，卡的是耐心）

1. 到 `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html` 下载 6 个 zip（3 因子日度+月度、5 因子月度、`10_Portfolios_Prior_12_2`、`25_Portfolios_ME_BE_5x5`、动量因子 `F-F_Momentum_Factor`），**原样**放进 `data/raw/kf/`（不许解压后改名）。原清单里的 `MF_dates` / Time Series Breakoffs 公开站点不提供（2026-12-16 核查登记：DATA_SOURCES 第 30/31 行、KNOWN_BUGS T 节），不用追。
2. `python -X utf8 run_all.py --register` → 给 `data/raw/**` 记 sha256（此后改一个字节都会被 stage1 抓到）。
3. `python -X utf8 scripts/kfalign_run.py --list` → 打印 zip 里的**真实表名** + 一段可粘贴的「对齐」声明。
4. 把那段粘进 `config/kf_layout.json`，然后**逐字符核对**表名/列名/轴向。注意 SUGGEST 只是起点：KF 合并文件是多块堆叠（25 表 8744 行、10 表 4792 行），组合表必须声明「块」小节标签，列用 COL_GROUPS 显式列名点名（5x5 是不完整交叉，二维重贴放不下；表名/列名以 --list 实测为准，SUGGEST 里的占位名对不上）。块没声明或切片后日期仍重复 ⇒ 当场 exit 3 拒绝，不许硬跑。
5. `python -X utf8 scripts/kfalign_run.py` → 产出 `reports/kf_alignment.md`，退出码即判定；再 `python -X utf8 run_all.py` 让状态落进 STATUS。
- **过**：corr > 0.999 且月均差 < 5bp 且 beta≈1。对不齐时**先怀疑口径**（月末取样、RF 扣法、 formation 期跳月、NYSE 破断点），别调阈值。
- **预期判定（2026-12-16 实证）**：重建行结构性不可达 —— 官方 SMB/HML 是 2x3 NYSE 30/70 断点构造、官方 Mom 是 6 组合独立排序，公开库不分发构造代码；5x5 切角重建上界 corr SMB 0.78 / HML 0.91 / MOM 0.97。这一步的诚实终态就是 FAIL exit 1（reports/kf_alignment.md + KNOWN_BUGS W 节）：保持红、不改阈值、不换官方目标。
- 耗时：下载 30-60 分钟（看网络），跑 <1 分钟。

## 第 8 步 · 写你唯一该写的两个文件

- `DATA_SOURCES.md`：把 akprobe 的实测列名、真实拉取时间（`20261207` 这种格式）、每条数据的已知偏差填进表里；状态只能用第二节的词表（`未下载`/`探测通`/`探测拒`/`探测空`/`列名待实测`/`已入装配`），含糊占位符判据 5 会直
- `reports/MEMO.md`：六段都得有内容（每段 ≥80 字），并且**至少引用 3 个真实产物**（`RUNLOG.md`、`BUILD_REPORT.md`、`reports/real/06_perf_ic.md`、`kf_alignment.md`…）。里面的数字只能从 `RUNLOG.md` / `reports/real/` 里抄，抄完自己搜一遍能不能搜到。
- `KNOWN_BUGS.md`：这一路上新发现的每一条都要加，尤其：抽样宇宙（若用了 `--sample`）、`--allow-snapshot`、akshare 版本变更、对账不上的那一行。

## 第 9 步 · 提交（现在一个 commit 都没有）

```
git config user.name "你的名字"
git config user.email "你的邮箱"
git add -A
git commit -m "honest-backtest: 真实数据侧（判据 3/4/6/7）+ 抽样与体检脚本"
git branch -M main
git remote add origin https://github.com/<你的ID>/honest-backtest.git
git push -u origin main
```
- 大文件：`data/raw/**/*.parquet` 与 `panel.pkl` 已在 `.gitignore` 里（数据不入库，入库的是**取数脚本 + 登记表 + 报告**）。`reports/` 全部入库。
- 每次重跑 `run_all.py` 之后，把 `RUNLOG.md` 一起提交（README/MEMO 里的每个数字都必须能在 RUNLOG 里搜到）。

## 总耗时预算

| 阶段 | 时间 |
|---|---|
| 0-3 步（体检/探测/冒样） | **约 1 小时** |
| 4 步（全宇宙 A / 抽样 B） | **22-24 小时 / 约 3.5 小时**（sleep 2.0 下限估算） |
| 5-6 步（装配 + run_all） | **0.5 小时** |
| 7 步（KF 六个 zip + 对齐） | **1-2 小时** |
| 8-9 步（写文档 + 提交） | **2-3 小时** |
| 合计 | **约 27-30 小时**（抽样路线约 8 小时） |

一次做完，之后不再动它。判据 1 是唯一可能反复的（口径核对不是一遍就能过）。
