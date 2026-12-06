# -*- coding: utf-8 -*-
"""akprobe 落盘的真实接口样例 = 常驻回归夹具（全程离线，不 import akshare、不联网）。

为什么单开一个文件：列名改版是 akfetch"跑到第 2000 只才炸"的头号原因，而它只在联网时暴露。
探测一次就把接口**原样返回的表**留在 data/raw/ak/probe/，这里把它当夹具：
候选列表与真实接口一旦脱节，pytest 先红，而不是半夜的 akfetch 先红。

这些样例由 scripts/akprobe.py 写出，**不许手改**（改了就是在伪造接口返回）。
样例不在（换机器 / 新克隆）时测试整组 skip，但 skip 的原因会明确写出要跑哪条命令。
"""
import json
import os

import pandas as pd
import pytest

from w1 import ak_io as AK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AK_DIR = os.path.join(ROOT, "data", "raw", "ak")
PROBE_DIR = os.path.join(AK_DIR, "probe")
PROBE_JSON = os.path.join(AK_DIR, "_probe.json")
DATA_SOURCES = os.path.join(ROOT, "DATA_SOURCES.md")

SKIP_WHY = ("没有接口样例可测：先跑 python scripts/akprobe.py（联网），"
            "产物 data/raw/ak/probe/*.csv 就是本文件的夹具")


def _read(key):
    p = os.path.join(PROBE_DIR, key + ".csv")
    try:
        return pd.read_csv(p, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame()


SAMPLES = {f[:-4]: _read(f[:-4]) for f in sorted(os.listdir(PROBE_DIR))
           if f.endswith(".csv")} if os.path.isdir(PROBE_DIR) else {}
NON_EMPTY = sorted(k for k, v in SAMPLES.items() if len(v))
EMPTY = sorted(k for k, v in SAMPLES.items() if not len(v))


def load(key):
    if key not in SAMPLES:
        pytest.skip("%s（缺 %s.csv）" % (SKIP_WHY, key))
    return SAMPLES[key]


def ep(key):
    return next(e for e in AK.ENDPOINTS if e["key"] == key)


def missing_ok(key):
    return ep(key).get("missing_ok", {}) or {}


def empty_ok(key):
    return ep(key).get("empty_ok", {}) or {}


PENDING = sorted(e["key"] for e in AK.ENDPOINTS if e.get("pending_probe"))
HAS_EMPTY = sorted(k for k in NON_EMPTY if empty_ok(k))
AKFETCH = os.path.join(ROOT, "scripts", "akfetch.py")
EP_KEYS = {e["key"] for e in AK.ENDPOINTS}


def akfetch_default_skip():
    """从源码里读 akfetch 的 --skip 默认值（不起子进程、也不 import 脚本：它顶部要 akshare）。"""
    import ast
    tree = ast.parse(open(AKFETCH, encoding="utf-8").read())
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
            continue
        if not any(isinstance(a, ast.Constant) and a.value == "--skip" for a in node.args):
            continue
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.List):
                return [e.value for e in kw.value.elts if isinstance(e, ast.Constant)]
    return []


# ---------------------------------------------------------------- 夹具本身
def test_probe_fixture_set_is_not_silently_empty():
    """12 个端点样例是 2026-12-06 那次联网探测换来的：不许悄悄烂成空目录。"""
    assert len(NON_EMPTY) >= 10, ("样例只剩 %d 个（%s）—— %s"
                                 % (len(NON_EMPTY), NON_EMPTY, SKIP_WHY))


def test_probe_json_is_machine_readable():
    if not os.path.exists(PROBE_JSON):
        pytest.skip(SKIP_WHY)
    d = json.load(open(PROBE_JSON, encoding="utf-8"))
    assert d.get("存在性"), "_probe.json 里没有函数存在性结果"
    assert len(d.get("端点", {})) >= 15, "体检只覆盖到 %d 个端点" % len(d.get("端点", {}))
    assert d.get("_probed_at_local"), "_probe.json 没有探测时间：这份体检无法追溯到哪一天"


def test_probe_json_field_rows_are_unique_and_declared():
    """体检 JSON 的「字段解析」：一个字段最多一行，且必须是 ENDPOINTS 里声明过的字段。

    为什么单独盯：某次改动让 empty_ok 那条分支多 append 了一次，同一个字段出两行
    （一行有备注一行没有）—— 读的人无法判断哪个是真的，登记状态当场变得不可信。
    """
    if not os.path.exists(PROBE_JSON):
        pytest.skip(SKIP_WHY)
    d = json.load(open(PROBE_JSON, encoding="utf-8"))
    for key, info in sorted(d.get("端点", {}).items()):
        rows = info.get("字段解析") or []
        got = [r.get("字段") for r in rows]
        dup = sorted({f for f in got if got.count(f) > 1})
        assert not dup, "%s 的字段解析出现重复行：%s" % (key, dup)
        undeclared = sorted(set(got) - set(ep(key).get("fields", [])))
        assert not undeclared, "%s 解析出了没声明过的字段：%s" % (key, undeclared)
        for r in rows:
            assert r.get("列名") in (info.get("columns") or r.get("列名")), (key, r)


# ---------------------------------------------------------------- 解析契约
@pytest.mark.parametrize("key", NON_EMPTY)
def test_every_declared_field_resolves_or_is_registered(key):
    """非空样例里，端点声明的每个字段要么解析得到，要么在 missing_ok 里有解释。

    "登记过"不等于"放过"：登记必须带原因（>=12 字），否则等于开了个藏问题的口子。
    """
    df = load(key)
    okmap = missing_ok(key)
    hard = []
    for f in ep(key).get("fields", []):
        try:
            AK.resolve(df, f, key)
        except AK.SchemaError as exc:
            if f in okmap:
                assert len(str(okmap[f])) >= 12, (key, f, "登记缺失必须写原因，不能只写一个字段名")
            else:
                hard.append((f, str(exc).split(chr(10))[0][:120]))
    assert not hard, "%s 解析不出必需字段：%s" % (key, hard)


def test_empty_samples_only_fail_on_registered_fields():
    """空表样例（例：600000 从来没配股）：只有登记过的字段允许解析不出。

    2026-12-06 起 akprobe 会自动换样本代码（600000 没配股 -> 换 000001 拿到列名），
    所以 probe/ 里暂时没有空表样例。这条不是废测试：一旦再出现「空表 + 没登记原因」的组合，
    它当场红 —— 空表样例照样是接口行为的一种，只是不能拿它当列名的证据。
    """
    if not EMPTY:
        pytest.skip("probe/ 里没有空表样例（akprobe 会自动换样本代码）：出现空表样例时本条生效")
    for key in EMPTY:
        for f in ep(key).get("fields", []):
            assert f in missing_ok(key) or f in empty_ok(key), (
                "%s 返回空表，字段 %s 却没有登记原因（missing_ok 或 empty_ok）" % (key, f))


def test_missing_ok_entries_are_explained_not_loopholes():
    for e in AK.ENDPOINTS:
        for field, reason in (e.get("missing_ok") or {}).items():
            assert field in e.get("fields", []), (e["key"], field, "登记了没声明的字段")
            assert len(str(reason)) >= 12, (e["key"], field, "原因太短，等于没写")
        for field, reason in (e.get("empty_ok") or {}).items():
            assert field in e.get("fields", []), (e["key"], field, "登记了没声明的字段")
            assert len(str(reason)) >= 12, (e["key"], field, "原因太短，等于没写")
        both = set(e.get("missing_ok") or {}) & set(e.get("empty_ok") or {})
        assert not both, (e["key"], sorted(both),
                          "missing_ok=这张表没这列，empty_ok=有这列只是这条样本没记录：不能同时成立")


@pytest.mark.parametrize("key", NON_EMPTY)
def test_registered_missing_fields_are_still_absent(key):
    """missing_ok 说的是「这张表结构上没这列」：非空样例里它必须**仍然**解析不出。

    解析得出了 = 接口加列/改名 ⇒ 登记当场过期。为什么盯这个方向：登记一旦过期还留着，
    akfetch 会一边「合规」一边把真实存在的列丢掉（例：哪天沪市清单开始给股本，
    size 因子就一直走在退化路径上），而且全程没人报错。
    """
    df = load(key)
    leaked = []
    for f in missing_ok(key):
        try:
            leaked.append((f, AK.resolve(df, f, key)))
        except AK.SchemaError:
            pass
    assert not leaked, ("%s 的 missing_ok 登记过期：%s 现在解析得出了 —— "
                        "删掉 ENDPOINTS 里这条登记，把这列改成必需字段" % (key, leaked))


@pytest.mark.parametrize("key", HAS_EMPTY)
def test_registered_empty_fields_resolve_once_there_is_a_record(key):
    """empty_ok 说的是「列在，只是这条样本没记录」：样例一旦非空，这列必须解析得出。

    与上一条方向相反 —— 两种「缺」的判红方向也相反，混在一起用就会两头都放行。
    """
    df = load(key)
    for f in empty_ok(key):
        try:
            col = AK.resolve(df, f, key)
        except AK.SchemaError as exc:
            pytest.fail("%s 样例非空（%d 行）却解析不出 %s，而它登记为 empty_ok（列应存在）：%s"
                        % (key, len(df), f, str(exc).split(chr(10))[0][:160]))
        assert col in df.columns, (key, f, col)


def _load_akprobe():
    """按路径加载 scripts/akprobe.py（它顶层不 import akshare，所以离线可加载）。"""
    import importlib.util
    p = os.path.join(ROOT, "scripts", "akprobe.py")
    spec = importlib.util.spec_from_file_location("w1_akprobe_under_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_fields_two_kinds_of_missing_point_the_opposite_way():
    """akprobe 的判定分向：missing_ok 与 empty_ok 的判红方向相反 —— 这是登记的语义本身。

    四种情况各钉一颗钉子（用真实夹具，不造数据）：
      1) 登记 empty_ok + 非空样例 -> 必须解析得出，且**一个字段只出一行**；
      2) 登记 empty_ok + 空表     -> 算已知缺失（登记类型 empty_ok），不是硬失败；
      3) 登记 missing_ok + 非空却仍解析不出 -> 打「须核对」：要么真没有，要么改名了；
      4) 没登记又解析不出 -> 硬失败，akfetch 会在当场抛 SchemaError。
    """
    AP = _load_akprobe()
    allot, kcb = ep("allotment_sina"), ep("list_sh_kcb")
    sz = ep("list_sz")

    rows, hard, soft = AP.check_fields(load("allotment_sina"), allot)
    assert not hard and not soft, (hard, soft)
    assert [r["字段"] for r in rows] == ["ex_date"], rows

    # 真实接口在这种情况下返回的是 0 行 **0 列**（不是「有列名但没数据」），所以按 0x0 造
    empty = load("allotment_sina").iloc[0:0, 0:0]
    rows, hard, soft = AP.check_fields(empty, allot)
    assert not hard and not rows
    assert [s["登记类型"] for s in soft] == ["empty_ok"], soft

    rows, hard, soft = AP.check_fields(load("list_sh_kcb"), kcb)
    assert not hard, hard
    assert [r["字段"] for r in rows] == ["code", "name", "list_date"], rows
    assert [(s["字段"], s["须核对"], s["登记类型"]) for s in soft] == [
        ("shares_total", True, "missing_ok")], soft

    bare = load("list_sz").iloc[0:0, 0:0]
    rows, hard, soft = AP.check_fields(bare, sz)
    assert hard == ["code", "name", "list_date", "shares_total"], (hard, soft)

# ---------------------------------------------------------------- 夹具与端点清单一一对应
def test_every_fixture_maps_to_a_declared_endpoint():
    """probe/ 里每个样例都得对应一个 ENDPOINTS 的 key：端点改名后残留的旧样例是误导。"""
    orphan = sorted(set(SAMPLES) - EP_KEYS)
    assert not orphan, ("probe/ 里有不属于任何 ENDPOINTS 的样例（端点改名残留？）：%s" % orphan)


def test_pending_probe_endpoints_have_no_fixture_and_akfetch_refuses_them():
    """列名还没实测的端点：① 不许在 probe/ 里有样例（那等于假装测过）；
    ② akfetch 的默认 --skip 必须含它 —— 否则全量拉数会在没实测的列名上白跑几万次。
    """
    skip = akfetch_default_skip()
    assert skip, "读不到 scripts/akfetch.py 的 --skip 默认值，本条测试失去意义"
    for key in PENDING:
        assert key not in SAMPLES, (
            "%s 挂着 pending_probe（列名待实测）却在 probe/ 里有样例：要么写进 ALIASES 删标记，"
            "要么删样例，不许两头都留着" % key)
        assert key in skip, ("%s 是 pending_probe，但 akfetch 默认 --skip 不含它：%s"
                             % (key, skip))


def test_caveat_writers_have_been_updated_for_new_aliases():
    """新增命中列时 DATA_SOURCES.md 必须同步（见下面那条测试），这里先保证清单不为空。

    空清单 = 有人把 ALIAS_CAVEATS 清了空，那会让下面那条测试无条件通过。
    """
    assert len(AK.ALIAS_CAVEATS) >= 3, sorted(AK.ALIAS_CAVEATS)


# ---------------------------------------------------------------- 口径抽查
def test_shenzhen_list_loses_leading_zeros_and_we_restore_them():
    """2026-12-06 实测：深市清单的「A股代码」给成 1/2/6，不是 000001/000002/000006。

    这是那次让装配在第一行就抛 SchemaError 的真 bug。补零是还原，但每次还原都得可见。
    """
    mb = AK.membership_frame(load("list_sz"), what="list_sz")
    assert len(mb) > 0
    assert all(len(c) == 6 and c.isdigit() for c in mb["code"]), list(mb["code"])[:5]
    assert mb.attrs.get("n_code_padded", 0) > 0, "补零数量没带出来：装配事实会写成「不知道」"
    assert mb["code"].str.startswith("0").all(), "深市清单里出现非 0 开头代码：代码列挑错了"
    # 深市清单的股本是"股"不是"万股"（平安银行 1.94e10）：判据必须判成"不乘 1e4"
    assert mb["shares_total"].median() > 1e7


def test_shanghai_delist_table_only_offers_suspension_date():
    """上交所退市表没有终止上市日期，只有暂停上市日期：能装配，但必须挂着口径警告。"""
    df = load("delist_sh")
    col = AK.resolve(df, "delist_date", "delist_sh")
    assert col == "暂停上市日期", ("口径变了：以前只给暂停上市日期，现在给了 " + col + "，改 ALIAS 并更新 DATA_SOURCES")
    assert AK.caveat_for(col), "口径不等价却没了警告"
    dl = AK.delist_frame(df, what="delist_sh")
    assert len(dl) and dl["delist_date"].notna().all()
    assert dl["list_date"].eq(pd.Timestamp("1990-12-19")).all(), "退市表缺上市日时应填哨兵值（KNOWN_BUGS）"


def test_shenzhen_delist_table_has_real_termination_date():
    col = AK.resolve(load("delist_sz"), "delist_date", "delist_sz")
    assert col == "终止上市日期"
    assert AK.caveat_for(col) == "", "深市给的就是终止上市日期，不该挂警告"


def test_balance_sheet_uses_parent_equity_and_notice_date():
    """东财财报是大写英文字段：账面值必须取归母（TOTAL_PARENT_EQUITY），不是含少数股东的 TOTAL_EQUITY。"""
    df = load("balance_sheet")
    assert "TOTAL_EQUITY" in df.columns, "样例里没有 TOTAL_EQUITY，这条测试的前提变了"
    assert AK.resolve(df, "book_value", "balance_sheet") == "TOTAL_PARENT_EQUITY"
    assert AK.resolve(df, "announce_date", "balance_sheet") == "NOTICE_DATE"
    fund = AK.fundamentals_frame(df, what="balance_sheet")
    assert fund["avail_date"].notna().all(), "公告日缺失 = B/M 前视"
    assert (fund["book_value"] > 1e8).all(), "账面权益量级不对（单位/列选错）"
    assert (fund["avail_date"] >= fund["period_end"]).all(), "公告日早于报告期：口径有问题，别直接算 B/M"


def test_dividend_cash_is_per_10_shares_on_both_independent_paths():
    """东财与新浪是两条独立路径，但都必须是"每10股"口径，÷10 才成立。

    这条盯的是具体量级，不是"有没有数"：口径差 10 倍 = 股息率差 10 倍 = 每年几十 bp 的 TR 误差。
    """
    for key, cash_col in (("dividend", "现金分红-现金分红比例"), ("dividend_sina", "派息")):
        df = load(key)
        raw = pd.to_numeric(df[cash_col], errors="coerce").dropna()
        assert raw.max() < 50, (key, "原始值不像每10股口径：", raw.max())
        out = AK.dividend_frame(df, key)
        got = out["cash_per_share"].dropna()
        assert got.between(0, 2).all(), (key, "换算后每股红利不像话：", got.describe())
        assert abs(got.max() - raw.max() / 10.0) < 1e-9, (key, "÷10 没生效")


def test_sina_bonus_ratio_only_captures_bonus_shares():
    """新浪把送转拆成 送股/转增 两列，候选表只能取到 送股 —— 已知低估，只许用来对账。"""
    df = load("dividend_sina")
    col = AK.resolve(df, "bonus_per_share", "dividend_sina")
    assert col == "送股"
    assert "转增" in df.columns and AK.caveat_for(col), "两列并存时只取送股，必须有口径警告"
    # 东财给的是合成好的送转总比例：TR 指数走这条
    assert AK.resolve(load("dividend"), "bonus_per_share", "dividend") == "送转股份-送转总比例"


def test_dividend_frame_survives_missing_announcement_date():
    """东财 预案公告日 早年整列是空（2006 年以前）。所以分红装配**不许**依赖公告日。

    真要靠分红做 PIT（而不是只靠除息日），必须先把公告日补齐，否则这里就该红。
    """
    df = load("dividend").copy()
    df["预案公告日"] = None
    out = AK.dividend_frame(df, "dividend")
    assert len(out) and out.index.notna().all()


def test_market_cap_column_is_bare_value_and_unit_is_unverified():
    """百度总市值只有 date/value 两列，列名不带单位：能解析不等于能用来算 size。"""
    df = load("mv_daily")
    assert AK.resolve(df, "total_mv", "mv_daily") == "value"
    assert AK.caveat_for("value"), "单位没核实之前不许挂警告外的用途（size/容量都要它）"
    p = AK.pick(df, ["date", "total_mv"], "mv_daily")
    v = pd.to_numeric(p["total_mv"], errors="coerce")
    assert v.notna().all() and (v > 0).all()
    assert pd.to_datetime(p["date"]).dt.year.min() < 2020, "市值序列只有近期：日频历史没拿到"


def test_index_constituent_code_column_is_not_the_index_code():
    """成分表同一张表里有 指数代码 和 成分券代码：挑错 = 宇宙变成 8 只指数代码。"""
    df = load("index_cons")
    assert {"指数代码", "成分券代码"} <= set(df.columns)
    assert AK.resolve(df, "code", "index_cons") == "成分券代码"


def test_kcb_list_really_has_no_share_count():
    """科创板清单 6 列里没有股本：这条缺失是登记过的事实，不是解析失败。"""
    df = load("list_sh_kcb")
    with pytest.raises(AK.SchemaError):
        AK.resolve(df, "shares_total", "list_sh_kcb")
    assert "shares_total" in missing_ok("list_sh_kcb")


def test_calendar_fixture_is_the_trading_axis():
    cal = AK.pick(load("trade_calendar"), ["date"], "trade_calendar")
    d = pd.to_datetime(cal["date"])
    assert len(d) >= 8 and d.dt.dayofweek.max() <= 4, "日历里出现周末：接口返回的不是交易日"


# ---------------------------------------------------------------- 记录面
def test_every_alias_caveat_is_written_in_data_sources():
    """口径警告只写在代码里 = 没有警告。DATA_SOURCES.md 必须逐条有对应的字。"""
    if not os.path.exists(DATA_SOURCES):
        pytest.skip("没有 DATA_SOURCES.md")
    txt = open(DATA_SOURCES, encoding="utf-8").read()
    unregistered = [c for c in AK.ALIAS_CAVEATS if c not in txt]
    assert not unregistered, ("这些命中列的口径警告只写在代码里，DATA_SOURCES.md 没登记：%s" % unregistered)
    # 反面同样不许发生：登记册里不许留着代码已经不认识的列名
    known = {c for cands in AK.ALIASES.values() for c in cands}
    stale = [c for c in AK.ALIAS_CAVEATS if c not in known]
    assert not stale, "ALIAS_CAVEATS 里留着候选表已经没有的列名（一边改过一边没改）：%s" % stale
