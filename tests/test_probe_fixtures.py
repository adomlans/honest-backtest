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


@pytest.mark.parametrize("key", EMPTY)
def test_empty_samples_only_fail_on_registered_fields(key):
    """空表样例（例：600000 从来没配股）：只有登记过的字段允许解析不出。"""
    for f in ep(key).get("fields", []):
        assert f in missing_ok(key), "%s 返回空表，字段 %s 却没有登记原因" % (key, f)


def test_missing_ok_entries_are_explained_not_loopholes():
    for e in AK.ENDPOINTS:
        for field, reason in (e.get("missing_ok") or {}).items():
            assert field in e.get("fields", []), (e["key"], field, "登记了没声明的字段")
            assert len(str(reason)) >= 12, (e["key"], field, "原因太短，等于没写")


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
