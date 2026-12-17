"""脚本级离线集成测试：造一个假的 data/raw/ak 现场，真跑 akbuild.py / akfetch.py 的纯逻辑。

为什么值得：akfetch/akbuild 是"你只在自己电脑上跑一次、跑挂了当天白干"的那类代码。
这里不联网（akshare 一概不调用），只验证分片读写、清单合并、装配、报告落地、闸门生效。
"""
import io
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_ak_io_build as T  # noqa: E402
from w1 import ak_io as AK  # noqa: E402

PY = sys.executable
BASE = os.path.join(ROOT, "_pytest_tmp", "scripts_e2e")   # 系统 %TEMP% 不可写，一律落在工程内


def fresh(sub: str) -> str:
    d = os.path.join(BASE, sub)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    return d


def write_fake_raw(root: str, with_delist=True) -> str:
    os.makedirs(root, exist_ok=True)
    E = AK.SHARD_EXT

    def put(name, df, code=None):
        if code is None:
            AK.write_any(df, os.path.join(root, name + E), True)
        else:
            d = os.path.join(root, name)
            os.makedirs(d, exist_ok=True)
            AK.write_any(df, os.path.join(d, str(code).zfill(6) + E), True)

    put("trade_calendar", pd.DataFrame({"交易日期": T.IDX.strftime("%Y-%m-%d")}))
    main = T.fake_membership()
    put("list_sh_main", main[~main["退市日期"].notna()].drop(columns=["退市日期"]))
    if with_delist:
        dl = main[main["退市日期"].notna()][["股票代码", "股票简称", "退市日期"]]
        # 真实清单里就掺着 B 股（上交所退市表 7 行 900xxx / 深交所 23 行 200xxx）：夹具必须带上它，
        # 否则 akbuild 会像 2026-12-07 那样崩在 board_of("900935")，而测试还全绿。
        dl = pd.concat([dl, pd.DataFrame({"股票代码": ["900935", "200053"],
                                          "股票简称": ["样例沪B", "样例深B"],
                                          "退市日期": ["2020-01-06", "2021-06-30"]})],
                         ignore_index=True)
        put("delist_sh", dl)
    for code, df in T.fake_raw().items():
        put("hist_raw", df, code)
        put("hist_hfq", pd.DataFrame({"日期": df["日期"],
                                      "收盘": (pd.to_numeric(df["收盘"]) * 3.7).round(4)}), code)
        put("hist_qfq", pd.DataFrame({"日期": df["日期"],
                                      "收盘": (pd.to_numeric(df["收盘"]) * 0.98).round(4)}), code)
        put("balance_sheet", pd.DataFrame({"报告期": ["2019-03-31", "2019-06-30"],
                                          "公告日期": ["2019-05-30", "2019-08-30"],
                                          "净资产": [3e9, 3.2e9]}), code)
        put("mv_daily", pd.DataFrame({"日期": df["日期"],
                                      "总市值": pd.to_numeric(df["收盘"]) * 1.5e9}), code)
    for code, df in T.fake_div().items():
        put("dividend", df, code)
    put("industry_map", T.fake_industry())
    return root


def run_build(raw: str, proc: str, extra=()):
    env = dict(os.environ, W1_RAW_AK=raw, W1_PROC=proc, PYTHONIOENCODING="utf-8")
    return subprocess.run([PY, "-X", "utf8", os.path.join(ROOT, "scripts", "akbuild.py"), *extra],
                          cwd=ROOT, capture_output=True, text=True, env=env, timeout=900)


@pytest.fixture(scope="module")
def built():
    raw = write_fake_raw(fresh("raw"))
    proc = os.path.join(BASE, "proc")
    shutil.rmtree(proc, ignore_errors=True)
    r = run_build(raw, proc)
    return r, raw, proc


def test_akbuild_runs_end_to_end_on_fake_shards(built):
    r, raw, proc = built
    tail = (r.stdout or "")[-1500:] + "\n" + (r.stderr or "")[-1500:]
    assert r.returncode == 0, "akbuild 退出码 %d\n%s" % (r.returncode, tail)
    pkl = os.path.join(proc, "panel.pkl")
    assert os.path.exists(pkl), tail
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "装配事实" in rep and "诚实流水线可跑通" in rep, rep[:400]
    assert "| 是 |" in rep or "否" in rep     # 事实表真的落地了
    import pickle
    panel = pickle.load(open(pkl, "rb"))
    assert panel["close"].shape[1] >= 30, "装配出的宇宙太小：后面 universe 会全空"
    assert panel["_meta"]["industry_is_pit"] is False


def test_akbuild_cross_check_catches_the_dropped_dividend(built):
    r, raw, proc = built
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    line = [l for l in rep.splitlines() if "自算TR vs 厂商后复权" in l]
    assert line, "装配报告里没有交叉核对这一行"
    assert "clean=False" in line[0], ("伪造的厂商后复权故意漏掉一笔分红，交叉核对必须报警：" + line[0])


def test_akbuild_refuses_snapshot_universe_but_allows_explicit_override():
    raw = write_fake_raw(fresh("raw_nodelist"), with_delist=False)
    proc = fresh("proc_nodelist")
    r = run_build(raw, proc)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode != 0, "没有退市表却装配成功了：闸门没生效\n" + out[-800:]
    assert "幸存者" in out, out[-800:]
    r2 = run_build(raw, proc, extra=["--allow-snapshot"])
    assert r2.returncode == 0, (r2.stdout or "")[-800:] + (r2.stderr or "")[-800:]
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "披露" in rep


def test_optional_columns_may_be_missing():
    """列名解析失败时的出口：--alias 能把跑不通变成跑得通，同时提醒写回代码。"""
    raw = fresh("raw_odd")
    AK.write_any(pd.DataFrame({"日期": T.IDX.strftime("%Y-%m-%d")}),
                 os.path.join(raw, "trade_calendar" + AK.SHARD_EXT), True)
    AK.write_any(T.fake_membership()[["股票代码", "股票简称", "上市日期", "板块", "总股本(万股)"]],
                 os.path.join(raw, "list_sh_main" + AK.SHARD_EXT), True)
    for code, df in list(T.fake_raw().items())[:35]:
        d = os.path.join(raw, "hist_raw")
        os.makedirs(d, exist_ok=True)
        weird = df.rename(columns={"成交金额": "turnover_value"})
        AK.write_any(weird, os.path.join(d, code + AK.SHARD_EXT), True)
    r = run_build(raw, fresh("proc_odd"), extra=["--allow-snapshot"])   # 该现场故意不给退市表
    assert r.returncode == 0, (r.stdout or "")[-500:] + (r.stderr or "")[-500:]   # 可选列缺失不影响


def test_akfetch_helpers_offline(monkeypatch):
    """akfetch 里不联网的部分：分片路径与宇宙合并。拉数本身必须在你自己的联网机器上验。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("akfetch", os.path.join(ROOT, "scripts", "akfetch.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.shard_path("hist_raw", "1") .endswith("000001" + AK.SHARD_EXT)
    assert m.shard_path("trade_calendar").endswith("trade_calendar" + AK.SHARD_EXT)
    d = fresh("raw_for_fetch")
    write_fake_raw(d)
    monkeypatch.setattr(m, "OUT", d)          # 分片目录换到临时现场，其余逻辑一行不改
    argv = SimpleNamespace(codes_file=None, codes="600000,000001")
    fails = []
    codes = m.resolve_codes(None, argv, fails, {})
    assert codes == ["000001", "600000"], codes
    assert fails == []
    argv2 = SimpleNamespace(codes_file=None, codes=None)
    got = m.resolve_codes(None, argv2, fails, {})
    assert "600000" in got and len(got) > 30, "宇宙应当来自清单表（含退市表）"


def _load_akfetch(tag):
    """脚本没有包名，只能按路径加载；tag 不同名，避免多次加载互相污染 sys.modules。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("akfetch_" + tag, os.path.join(ROOT, "scripts", "akfetch.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_akfetch_timeout_gate_is_retryable_not_hang():
    """验“超时被翻译成可重试失败”，而不是静默挂死。

    2026-12-07 实测：akshare 底层 requests 不带 timeout，一次 hist_raw 调用半开连接永久阻塞，
    挂死 56 分钟、--retries 完全接不上（它只在抛异常之后才生效）。所以这里必须钉住两件事：
    超时真的被 catch 住并重试到退避结束；最后如实写明是被门掐掉的，不是永久挂死。
    """
    import socket as _sock
    m = _load_akfetch("timeout")
    calls = []

    def always_hang(**kw):
        calls.append(kw)
        raise _sock.timeout("timed out")

    with pytest.raises(RuntimeError) as ei:
        m.fetch(always_hang, {}, 2, 0.001, timeout=7.0)
    msg = str(ei.value)
    assert len(calls) == 3, "超时必须走重试，实际调了 %d 次" % len(calls)
    assert "被 --timeout 门掐掉" in msg, msg
    assert "试了 3 次" in msg, msg


def test_akfetch_universe_warning_when_membership_dropped(monkeypatch):
    """--only 漏带在市/退市清单时必须响：宇宙是这几张表拼出来的，不响就是整块市场静默消失。"""
    m = _load_akfetch("uni")
    msgs = []
    monkeypatch.setattr(m, "log", msgs.append)
    keys = [e for e in AK.ENDPOINTS if e["key"] == "hist_raw"]
    m.universe_warning(SimpleNamespace(only=["hist_raw"]), keys)
    assert any("宇宙警告" in x for x in msgs), msgs
    assert any("list_sh_main" in x for x in msgs), msgs
    msgs2 = []
    monkeypatch.setattr(m, "log", msgs2.append)
    m.universe_warning(SimpleNamespace(only=None), keys)      # 不限定 --only = 清单全部在场，不该告
    assert msgs2 == [], msgs2
    msgs3 = []
    monkeypatch.setattr(m, "log", msgs3.append)
    # 自带 --codes 时宇宙不来自清单，这条警告是假警报
    m.universe_warning(SimpleNamespace(only=["hist_sina"], codes="600000,000002", codes_file=None), keys)
    assert msgs3 == [], msgs3


def test_akfetch_circuit_breaker_stops_a_dead_endpoint():
    """被风控的端点不许把墙钟烧光：连续 N 只全失败就熔断，成功一次复位，阈值 0 = 关掉。

    2026-12-07 实测：--retries 6 时一只全失败要退避 ~6.5 分钟，心跳里外推出 37807 分钟，
    人只能干等着。熔断是止血：连续 3 只不通就判死这条路，把时间留给能通的端点。
    """
    m = _load_akfetch("breaker")
    streak, dead = {}, {}
    assert [m.note_attempt(streak, dead, "hist_raw", False, 3) for _ in range(3)] == [False, False, True]
    assert "hist_raw" in dead and streak["hist_raw"] == 3
    assert m.note_attempt(streak, dead, "hist_raw", False, 3) is False   # 只熔断一次，不重复刷屏
    assert m.note_attempt(streak, dead, "hist_raw", True, 3) is False    # 通了就复位
    assert streak["hist_raw"] == 0
    s2, d2 = {}, {}
    for _ in range(9):
        m.note_attempt(s2, d2, "hist_hfq", False, 0)                     # --max-consec-fail 0
    assert d2 == {}, "阈值 0 必须等于关掉熔断"


def test_akfetch_heartbeat_does_not_extrapolate_eta_from_one_code():
    """第 1 只含着全部超时退避，拿它外推 ETA 会打出几万分钟：冷启动阶段宁可不报。"""
    m = _load_akfetch("eta")
    cold = m.heartbeat_line(1, 30, 380.0, 1, 0)
    assert "剩余约" not in cold, cold
    assert "不报 ETA" in cold, cold
    warm = m.heartbeat_line(10, 30, 600.0, 1, 0)      # 10 只用掉 600 秒 = 1.0 只/分钟，剩 20 只
    assert "剩余约 20 分钟" in warm, warm
    assert "1.0 只/分钟" in warm, warm
    # 旧断言写的是「剩余约 1200」= 把秒当分钟打印，差 60 倍（2026-12-09 实测：6/40、5.8 只/分钟
    # 时打印剩余 351 分钟，真值 6 分钟）。这条测试原来把 bug 钉成了期望值 —— 断言本身也要能被证伪。
    assert "351" not in m.heartbeat_line(6, 40, 62.0, 1, 0), m.heartbeat_line(6, 40, 62.0, 1, 0)
    assert "剩余约 6 分钟" in m.heartbeat_line(6, 40, 62.0, 1, 0), m.heartbeat_line(6, 40, 62.0, 1, 0)


def test_akfetch_classifies_soft_refusal_separately_from_network_refusal():
    """三类失败必须分开：网络拒绝=等一会儿再来，软拒答=同一秒重试也是空，其它=可能接口改版。

    2026-12-07 14:04 起实测：dividend 报 `TypeError: 'NoneType' object is not subscriptable`、
    balance_sheet 报 `KeyError: 'data'`，而同一函数前一天刚成功落盘 14 片 —— 是软拒答不是列名改版。
    混成一类就会把「该等」判成「该改代码」，反之亦然。
    """
    m = _load_akfetch("classify")
    assert m.classify(ConnectionError("(Connection aborted.) RemoteDisconnected(...)")) == "网络拒绝"
    assert m.classify(KeyError("data")) == "软拒答(响应无载荷)"
    assert m.classify(TypeError("'NoneType' object is not subscriptable")) == "软拒答(响应无载荷)"
    assert m.classify(RuntimeError("x（>30s 无响应，被 --timeout 门掐掉：可重试，不是永久挂死）")) == "网络拒绝"
    assert m.classify(AK.SchemaError("端点 x 缺列 code")) == "其它(可能接口改版)", "列名改版不许被算成瞬时错误"
    # 新浪对已摘牌代码回空 body：`JSONDecodeError: No value to decode`，不是接口改版（12-07 19:16 实测 4/4）
    import json as _j
    assert m.classify(_j.JSONDecodeError("No value to decode", "", 0)) == "软拒答(响应无载荷)"
    assert m.classify(ValueError("No JSON object could be decoded")) == "软拒答(响应无载荷)"


def test_akfetch_cell_budget_gives_up_instead_of_burning_thirteen_minutes():
    """一格最坏 780 秒是实测出来的：必须能按墙钟预算放弃这一格，而不是把重试次数跑满。"""
    m = _load_akfetch("budget")
    calls = []

    def refuse(**kw):
        calls.append(1)
        raise ConnectionError("(Connection aborted.) RemoteDisconnected('Remote end closed connection')")

    with pytest.raises(RuntimeError) as ei:
        m.fetch(refuse, {}, 6, 0.1, timeout=30.0, budget=0.05)   # 退避一次就超预算
    assert len(calls) == 1, "超预算后不许把 7 次重试跑满，实际调了 %d 次" % len(calls)
    assert "放弃这一格" in str(ei.value), str(ei.value)
    assert "网络拒绝" in str(ei.value), str(ei.value)           # 失败信息自带分类


def test_akbuild_drops_b_shares_from_the_universe_and_says_so(built):
    """夹具里的 2 只 B 股必须被剔出宇宙，而且数量要落在 stdout + BUILD_REPORT 两处。

    看不见的剔除等于静默修改宇宙：所以这里盯的是"报了几个"，不是"有没有报错"。
    """
    r, raw, proc = built
    out = (r.stdout or "") + (r.stderr or "")
    line = [l for l in out.splitlines() if "B 股" in l]
    assert line, "akbuild 没把剔除 B 股这件事打出来：" + out[-600:]
    assert "2 只" in line[0], line[0]
    rep = io.open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "剔出宇宙的 B 股" in rep, "剔除数量没进装配事实：终端日志会滚掉，报告才是凭证"
    import pickle
    panel = pickle.load(open(os.path.join(proc, "panel.pkl"), "rb"))
    bad = [c for c in panel["close"].columns if str(c).startswith(("900", "200", "420"))]
    assert not bad, "B 股混进了面板：" + str(bad)
    bad2 = [c for c in panel["membership"]["code"] if str(c).startswith(("900", "200", "420"))]
    assert not bad2, "B 股混进了宇宙表：" + str(bad2)


def test_akfetch_failure_kind_survives_the_retry_loop_and_reaches_the_summary():
    """分类必须在异常里传出来。2026-12-08 实测：逐行输出写着 [软拒答(响应无载荷)]，
    收尾统计却按外层异常类型再猜一次记成「其它(可能接口改版)」，连熔断行也跟着报错类别，
    给出的处置建议和真实原因完全相反（该换源 vs 该读 traceback）。"""
    m = _load_akfetch("kind")
    assert m.classify(m.FetchExhausted("x", m.SOFT_KIND, 2, 1.0)) == m.SOFT_KIND
    assert m.classify(m.FetchExhausted("x", m.NET_KIND, 7, 100.0)) == m.NET_KIND
    # 裸 RuntimeError 不许被当成软拒答：外层猜出来的类别不可信，这才是要修的点
    assert m.classify(RuntimeError("TypeError: NoneType ... | 试了 7 次")) == m.UNKNOWN_KIND
    assert issubclass(m.FetchExhausted, RuntimeError), "旧调用点用 pytest.raises(RuntimeError) 兜着，不许改继承"


def test_akfetch_soft_refusal_stops_early_instead_of_backing_off_to_death():
    """软拒答是载荷级的答复：同一秒重试也是空。--retries 6 时一格光退避烧 780 秒（实测），
    233 只退市样本要烧 6.5 小时；这类失败必须按 --soft-retries 收手，把时间留给能通的端点。"""
    m = _load_akfetch("soft")
    calls = []

    def refuse(**kw):
        calls.append(1)
        raise TypeError("NoneType object is not subscriptable")

    with pytest.raises(m.FetchExhausted) as ei:
        m.fetch(refuse, {}, 6, 0.0, timeout=30.0, soft_retries=1)
    assert len(calls) == 2, "软拒答只许首发 + soft_retries 次，实际调了 %d 次" % len(calls)
    assert ei.value.kind == m.SOFT_KIND
    assert ei.value.attempts == 2
    assert "--soft-retries" in str(ei.value), str(ei.value)
    assert m.classify(ei.value) == m.SOFT_KIND, "收尾统计必须还看见软拒答"


def test_akfetch_network_refusal_still_spends_the_whole_retry_budget():
    """收紧只能收软拒答：网络拒绝是真的等一会儿就好，把它的重试也砍掉等于自己丢数据。"""
    m = _load_akfetch("netretry")
    calls = []

    def refuse(**kw):
        calls.append(1)
        raise ConnectionError("(Connection aborted.) RemoteDisconnected('Remote end closed')")

    with pytest.raises(m.FetchExhausted) as ei:
        m.fetch(refuse, {}, 3, 0.0, timeout=30.0, soft_retries=1)
    assert len(calls) == 4, "网络拒绝要跑满 retries+1，实际调了 %d 次" % len(calls)
    assert ei.value.kind == m.NET_KIND
    assert ei.value.attempts == 4

def test_akfetch_summary_separates_this_run_failures_from_the_ledger_carryover():
    """口径 bug：一次零失败的续跑打印出失败 8 条，因为总数把别的端点的历史条目算了进来。

    2026-12-08 15:45 实测：dividend_sina 40 只全部落盘、failures_by_key 是空的，
    收尾仍写失败 8 条，而同一屏的失败按端点分是空的 —— 两行自相矛盾。
    照那个数字行动就是拿错误口径做决定：该补的是 hist_sina / 东财 dividend，不是刚通的分红。
    """
    m = _load_akfetch("carry")
    soft = "软拒答(响应无载荷)"
    ledger = ([{"key": "hist_sina", "code": "600806", "kind": soft}]
              + [{"key": "dividend", "code": "000004", "kind": soft}]) * 4
    kept, carry = m.split_ledger(ledger, ["dividend_sina"])
    assert len(kept) == 8 and carry == {"hist_sina": 4, "dividend": 4}, carry
    line = m.failure_headline(17, 23, 0, len(kept), carry)
    assert "本次失败 0 条" in line, line
    assert "遗留 8 条" in line and "hist_sina=4" in line and "dividend=4" in line, line
    assert "失败 8 条" not in line, line
    # 同一批遗留 + 本次真炸 2 条：两个数同时出现，互不吞掉
    line2 = m.failure_headline(10, 0, 2, len(kept), carry)
    assert "本次失败 2 条" in line2 and "遗留 8 条" in line2, line2


def test_akfetch_ledger_split_drops_only_the_endpoints_this_run_retries():
    """续跑语义：本次参与端点的旧条目作废（这轮重新判）；没参与的必须留着，否则抹掉证据。

    顺带钉住 record_failure：只进登记簿、不进重试循环的失败也要计入本次，否则总数与按端点分对不上。
    """
    m = _load_akfetch("split")
    led = [{"key": "dividend", "code": "000004"}, {"key": "hist_sina", "code": "600806"},
           {"key": "dividend", "code": "000005"}]
    kept, carry = m.split_ledger(led, ["dividend"])
    assert [f["key"] for f in kept] == ["hist_sina"], kept
    assert carry == {"hist_sina": 1}, carry
    kept2, carry2 = m.split_ledger(led, [])
    assert len(kept2) == 3 and carry2 == {"dividend": 2, "hist_sina": 1}, (kept2, carry2)
    fails, by_key = [], {}
    m.record_failure(fails, by_key, "list_sz", "-", ValueError("boom"))
    assert len(fails) == 1 and by_key == {"list_sz": 1}, (fails, by_key)


# ---------------- 价格回退（2026-12-16）：akbuild 路由 + 归一 + 登记 + --skip 撞车警告 ----------------
def _to_sina_shard(raw_root, code):
    """把某只票的 hist_raw 分片换成新浪形状（英文列名、volume=股），返回东财手口径数组。"""
    E = AK.SHARD_EXT
    df = T.fake_raw()[code]
    p_raw = os.path.join(raw_root, "hist_raw", str(code).zfill(6) + E)
    if os.path.exists(p_raw):
        os.remove(p_raw)
    sina = pd.DataFrame({"date": df["日期"], "open": df["开盘"], "close": df["收盘"],
                         "volume": pd.to_numeric(df["成交量"]) * 100,
                         "amount": df["成交金额"]})
    d = os.path.join(raw_root, "hist_sina")
    os.makedirs(d, exist_ok=True)
    AK.write_any(sina, os.path.join(d, str(code).zfill(6) + E), True)
    return pd.to_numeric(df["成交量"]).to_numpy()


def test_akbuild_routes_sina_fallback_and_normalizes_volume():
    """一票一源路由 + 成交量 ÷100 归一 + price_source 登记：混两源日线的三件事，一件都不许少。"""
    import pickle
    raw = write_fake_raw(fresh("raw_price_fb"))
    victims = [T.CODES[0], T.CODES[1], T.CODES[2]]
    lots = {c: _to_sina_shard(raw, c) for c in victims}
    proc = fresh("proc_price_fb")
    r = run_build(raw, proc)
    assert r.returncode == 0, (r.stdout or "")[-1200:] + (r.stderr or "")[-1200:]
    panel = pickle.load(open(os.path.join(proc, "panel.pkl"), "rb"))
    ps = panel["_meta"]["price_source"]
    for c in victims:
        assert ps.get(c) == "hist_sina", "%s 应走新浪回退：%s" % (c, ps.get(c))
        got = panel["volume"][c].dropna().to_numpy()
        assert len(got) == len(lots[c]) and np.allclose(got, lots[c], rtol=1e-9), \
            "%s 新浪 volume=股应 ÷100 回手" % c
    assert all(v == "hist_raw" for k, v in ps.items() if k not in victims)
    assert panel["_meta"]["n_price_sina_fallback"] == 3
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "日线价格来源与回退" in rep and "hist_sina 3" in rep, rep[-2000:]


def test_akbuild_no_price_fallback_keeps_eastmoney_single_source():
    """--no-price-fallback：新浪分片在场也不用，没东财日线的票直接不进面板（而不是悄悄混源）。"""
    import pickle
    raw = write_fake_raw(fresh("raw_nopf"))
    victim = T.CODES[0]
    _to_sina_shard(raw, victim)          # 这只票只剩新浪分片
    proc = fresh("proc_nopf")
    r = run_build(raw, proc, extra=["--no-price-fallback"])
    assert r.returncode == 0, (r.stdout or "")[-1200:] + (r.stderr or "")[-1200:]
    panel = pickle.load(open(os.path.join(proc, "panel.pkl"), "rb"))
    assert victim not in panel["close"].columns, "关了回退就不许拿新浪分片装配"
    assert set(panel["_meta"]["price_source"].values()) == {"hist_raw"}


def test_akfetch_warns_when_only_is_swallowed_by_default_skip(monkeypatch):
    """2026-12-16 实测：--only hist_sina 单用被默认 --skip 静默拦掉（0 类 0 片）。点名即警告。"""
    m = _load_akfetch("skipclash")
    msgs = []
    monkeypatch.setattr(m, "log", msgs.append)
    got = m.skip_clash_warning(SimpleNamespace(only=["hist_sina"],
                                                    skip=["hist_qfq", "hist_sina", "mv_daily"]))
    assert got == ["hist_sina"], got
    assert any("hist_sina" in x for x in msgs), msgs
    assert any("--skip" in x for x in msgs), msgs
    msgs.clear()
    assert m.skip_clash_warning(SimpleNamespace(only=["hist_raw"], skip=["hist_sina"])) == []
    assert msgs == [], "没冲突就不许刷警告"
    assert m.skip_clash_warning(SimpleNamespace(only=None, skip=None)) == []


def test_delist_miss_only_exempts_known_structural_empty_endpoints():
    """退市码已知结构性空载荷 = 已知 miss：豁免端点为东财 F10（dividend/balance_sheet）+ 新浪日线 hist_sina。

    不在豁免内：dividend_sina（新浪分红对退市股有记录）；hist_raw/hist_hfq（push2his 网络拒绝，另算）。
    在市码任何端点都不许豁免，否则风控/口径问题会被误当成已知结构性空载荷，熔断永远不触发。
    """
    m = _load_akfetch("delistmiss")
    assert set(m.DELIST_MISS_KEYS) == {"dividend", "balance_sheet", "hist_sina"}
    assert set(m.F10_DELIST_MISS_KEYS) == set(m.DELIST_MISS_KEYS)  # 旧名兼容
    delisted = {"000611", "000621"}
    assert m.is_delist_miss("dividend", "000611", delisted)
    assert m.is_delist_miss("balance_sheet", "000621", delisted)
    assert m.is_delist_miss("hist_sina", "000611", delisted)
    # 退市股的东财日线 / 新浪分红不豁免
    assert not m.is_delist_miss("hist_raw", "000611", delisted)
    assert not m.is_delist_miss("hist_hfq", "000611", delisted)
    assert not m.is_delist_miss("dividend_sina", "000611", delisted)
    # 在市码的 F10 / 新浪日线不豁免，照常进熔断计数
    assert not m.is_delist_miss("dividend", "000001", delisted)
    assert not m.is_delist_miss("balance_sheet", "000001", delisted)
    assert not m.is_delist_miss("hist_sina", "000001", delisted)


def test_load_delisted_codes_reads_delist_shards(monkeypatch):
    """已知 miss 豁免集来自退市清单分片；清单缺了返回空集，不拦拉取。"""
    m = _load_akfetch("delistload")
    d = fresh("raw_delistload")
    monkeypatch.setattr(m, "OUT", d)
    AK.write_any(pd.DataFrame({"股票代码": ["000611", "000621"],
                                "股票简称": ["退市甲", "退市乙"],
                                "退市日期": ["2020-01-06", "2021-06-30"]}),
                  os.path.join(d, "delist_sz" + AK.SHARD_EXT), True)
    got = m.load_delisted_codes()
    assert got == {"000611", "000621"}, got
    shutil.rmtree(d, ignore_errors=True)
    assert m.load_delisted_codes() == set(), "清单缺失必须返回空集，不许炸"
