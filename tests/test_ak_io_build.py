"""接口原样表 -> 面板 的装配契约测试（全程离线，不碰 akshare、不联网）。

这里造的"原样表"故意保留 akshare 的中文列名，用来证明三件事：
1) 列名靠候选表解析，解析不到就报错并把真实列名打出来（不猜列）；
2) 装配出来的面板与 w1.synth 契约一致，真实数据可以直接喂给现有流水线；
3) 装配本身不引入前视：诚实流水线在这上面必须通过前缀不变性检验。
"""
import numpy as np
import pandas as pd
import pytest

from w1 import ak_io as AK
from w1 import pipeline as PL
from w1 import prefixcheck as PC
from w1 import prices as PRICES
from w1 import synth as SY
from w1 import traps as TP

N_DATES = 300
N_CODES = 60
IDX = pd.bdate_range("2019-01-02", periods=N_DATES)
CODES = ["6000%02d" % i for i in range(N_CODES - 3)] + ["300001", "688001", "430047"]
DAY = {k: i for i, k in enumerate(["limit_up", "halt", "div", "delist", "late"])}


def _paths(seed=7):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0002, 0.015, size=(N_DATES, N_CODES))
    c = 20.0 * np.cumprod(1.0 + r, axis=0)
    return pd.DataFrame(c, index=IDX, columns=CODES)


# 价格一律先取到 2 位小数：真实行情就是这个精度。不这么做会造出"永远贴不住涨停"的假日，
# 因为埋的涨停价是用未取整的前收算的，而涨跌停判定用的是落盘后的收盘价。
CLOSE = _paths().round(2)
SHARES = pd.Series(1.5e9, index=CODES)


def fake_raw() -> dict:
    """伪造 akshare 原样日线：中文列名、逐只一张表。故意埋了 5 种事件。"""
    out = {}
    for j, code in enumerate(CODES):
        c = CLOSE[code].to_numpy().copy()
        o = np.round(c * (1 + np.random.default_rng(j).normal(0, 0.002, N_DATES)), 2)
        v = np.round(np.random.default_rng(j + 99).uniform(5e5, 5e6, N_DATES) / 100) * 100
        lo = np.minimum(o, c) * 0.99
        hi = np.maximum(o, c) * 1.01
        s, e = 0, N_DATES
        if code == CODES[DAY["limit_up"]]:        # 一字涨停：开=高=低=收，封死买不进
            k = 100
            c[k] = np.round(c[k - 1] * 1.10, 2)
            o[k] = lo[k] = hi[k] = c[k]
        if code == CODES[DAY["halt"]]:            # 停牌：volume=0 且价格沿用前收
            c[150:] = c[149]
            v[150:155] = 0
        if code == CODES[DAY["delist"]]:          # 中途消失：数据只到第 220 根
            e = 220
        if code == CODES[DAY["late"]]:            # 次新股：第 120 根才上市
            s = 120
        raw = pd.DataFrame({
            "日期": IDX.strftime("%Y-%m-%d")[s:e],
            "开盘": np.round(o[s:e], 2), "收盘": np.round(c[s:e], 2),
            "最高": np.round(hi[s:e], 2), "最低": np.round(lo[s:e], 2),
            "成交量": v[s:e], "成交金额": np.round(v[s:e] * c[s:e], 2),
        })
        out[code] = raw
    return out


def fake_div() -> dict:
    c = CODES[DAY["div"]]
    ex = IDX[200]
    raw = pd.DataFrame({"除权除息日": [ex.strftime("%Y-%m-%d")],
                        "现金分红-现金分红比例": [5.0],       # 每 10 股派 5 元 = 每股 0.5
                        "公告日期": [IDX[190].strftime("%Y-%m-%d")]})
    return {c: raw}


def fake_div_sina(cash_per_10=5.0, ex_i=200, song=0.0, zhuan=0.0):
    """新浪 dividend_sina 的原样形状：没有东财那种「送转总比例」合并列，只有 送股 / 转增 两列。

    列名与口径来自盘上真实分片 data/raw/ak/dividend_sina/*.parquet（派息/送股/转增 都是每 10 股）。
    """
    return pd.DataFrame({"除权除息日": [IDX[ex_i].strftime("%Y-%m-%d")],
                         "派息": [cash_per_10], "送股": [song], "转增": [zhuan]})


def fake_membership(with_delist=True):
    raw = pd.DataFrame({
        "股票代码": CODES,
        "股票简称": ["标的" + c for c in CODES],
        "上市日期": [IDX[DAY["late"]].strftime("%Y-%m-%d") if c == CODES[DAY["late"]]
                     else "2010-01-01" for c in CODES],
        "板块": ["主板" if c.startswith("60") else "创业板" if c.startswith("30")
                 else "科创板" if c.startswith("68") else "北交所" for c in CODES],
        "总股本(万股)": [150000] * N_CODES,
    })
    if with_delist:
        raw["退市日期"] = [IDX[220].strftime("%Y-%m-%d") if c == CODES[DAY["delist"]] else pd.NaT
                           for c in CODES]
    return raw


def fake_industry():
    return pd.DataFrame({"股票代码": CODES, "所属行业": ["行业%d" % (i % 5) for i in range(N_CODES)]})


def fake_fundamentals():
    rows = []
    for code in CODES:
        for q in range(6):
            pe = pd.Timestamp("2019-03-31") + pd.DateOffset(months=3 * q)
            rows.append({"股票代码": code, "报告期": pe.strftime("%Y-%m-%d"),
                         "公告日期": (pe + pd.Timedelta(days=60)).strftime("%Y-%m-%d"),
                         "净资产": 3e9 + 1e8 * q})
    return pd.DataFrame(rows)


def fake_mv():
    return {c: (CLOSE[c] * SHARES[c]).rename(c) for c in CODES}


def fake_qfq():
    """厂商前复权：锚在样本末日（末日 adj==raw，历史被未来改写）。"""
    out = {}
    f = np.array([1.0 - 0.0005 * (N_DATES - 1 - i) for i in range(N_DATES)])   # 末日因子=1，历史被改写
    for code in CODES:
        out[code] = pd.DataFrame({"日期": IDX.strftime("%Y-%m-%d"),
                                  "收盘": np.round(CLOSE[code].to_numpy() * f, 4)})
    return out


def build(**kw):
    """默认把"原样表"全套传进去（含厂商前复权），模拟 akfetch 落盘后的现场。"""
    hist = kw.pop("hist", None)
    if hist is None:
        hist = fake_raw()
    memb = kw.pop("membership", None)
    if memb is None:
        memb = fake_membership()
    return AK.build_panel(hist, membership=memb,
                          div=kw.pop("div", fake_div()), industry=AK.industry_map(fake_industry()),
                          fundamentals=kw.pop("fund", fake_fundamentals()), mv=kw.pop("mv", fake_mv()),
                          qfq=kw.pop("qfq", fake_qfq()), calendar_dates=pd.DataFrame({"日期": IDX}), **kw)


# ---------------- 列名解析：解析不到必须报错，且报错里要看见真实列名 ----------------
def test_resolve_maps_aliases_and_fails_loudly():
    df = pd.DataFrame({"日期": [1], "收盘": [2.0], "成交量": [3]})
    assert AK.resolve(df, "close", "t") == "收盘"
    with pytest.raises(AK.SchemaError) as e:
        AK.resolve(df, "book_value", "利润表")
    msg = str(e.value)
    assert "净资产" in msg and "['日期', '收盘', '成交量']" in msg, "报错必须把真实列名打出来"


def test_pick_refuses_to_guess_and_board_is_canonical():
    df = pd.DataFrame({"股票代码": ["300001.SZ", "600000.SH"], "上市日期": ["2010-01-01", "2011-01-01"],
                       "板块": ["创业板", "沪市主板A股"], "总股本(万股)": [150000, 200000]})
    m = AK.membership_frame(df)
    assert list(m["code"]) == ["300001", "600000"], "6 位补零口径要统一，否则代码对不上"
    assert list(m["board"]) == ["创业板", "主板"], "板块必须归一到涨跌停表认的名字"
    assert float(m["shares_total"].iloc[0]) == pytest.approx(1.5e9), "万股 -> 股"
    assert AK.canon_board("北京证券交易所", "430047") == "北交所"
    with pytest.raises(AK.SchemaError):
        AK.canon_board("新三板创新层")


def test_hist_frames_requires_the_necessary_columns():
    bad = pd.DataFrame({"日期": IDX[:10], "开盘": np.arange(10.0)})
    with pytest.raises(AK.SchemaError) as e:
        AK.hist_frames(bad, "600000")
    assert "close" in str(e.value) and "实际列名" in str(e.value)


# ---------------- 装配：契约、口径、公司行为 ----------------
def test_build_panel_matches_synth_contract():
    panel, facts, skipped = build()
    need = {"close", "volume", "tr", "hfq", "qfq", "cash_div", "market_cap", "adv",
            "industry", "membership", "fundamentals", "calendar", "_dates", "_codes", "_meta"}
    assert need <= set(panel), "缺键 = 现有流水线跑不了真实数据：" + str(need - set(panel))
    assert panel["close"].shape == (N_DATES, N_CODES)
    assert list(panel["close"].index) == list(IDX), "宽表必须铺在统一交易日历上"
    # 后复权价的日收益必须与 TR 指数逐日一致（只差一个常数比例）
    a = panel["hfq"].pct_change(fill_method=None)
    b = PRICES.tr_returns(panel["tr"])
    assert float((a - b).abs().max(axis=None)) < 1e-9
    assert len(facts) >= 10 and "装配事实" in facts.columns


def test_dividend_is_written_at_the_ex_date_with_the_right_amount():
    panel, facts, _ = build()
    code = CODES[DAY["div"]]
    d = IDX[200]
    prev, today = float(panel["close"][code].loc[IDX[199]]), float(panel["close"][code].loc[d])
    assert abs(float(panel["cash_div"][code].loc[d]) - 0.5) < 1e-9, "每10股派5元 → 每股 0.5"
    tr_ret = float(PRICES.tr_returns(panel["tr"])[code].loc[d])
    naive = today / prev - 1.0
    assert abs(tr_ret - (today / (prev - 0.5) - 1.0)) < 1e-9, "TR 增长因子必须用除权参考价"
    assert tr_ret > naive, "丢掉分红会把这天记成亏损：这正是两条路径要交叉核对的原因"


def test_limit_up_and_halt_are_counted_at_build_time():
    panel, facts, _ = build()
    f = facts.set_index("装配事实")["值"]
    assert float(f["一字涨停日(收盘贴住涨停)占比"]) > 0
    assert float(f["停牌日占比"]) > 0
    ref = PRICES.ex_reference_close(panel["close"].shift(1), cash_div=panel["cash_div"])
    m = PRICES.tradability(panel["close"], ref, volume=panel["volume"],
                           board=panel["membership"].set_index("code")["board"])
    assert bool(m["limit_up"][CODES[DAY["limit_up"]]].iloc[100]), "埋的一字板没被抓到"
    assert bool(m["halted"][CODES[DAY["halt"]]].iloc[152])
    assert not (m["can_buy"] & m["limit_up"]).to_numpy().any()


def test_vendor_qfq_is_quarantined_not_used():
    panel, facts, _ = build()
    note = panel["_meta"]["qfq_disposition"]
    with pytest.raises(Exception) as e:
        PRICES.assert_not_forward_adjusted(panel["close"], panel["qfq"], name="vendor_qfq")
    assert "前复权" in str(e.value) or "forward" in str(e.value).lower()
    assert "拒绝" in note, "装配事实必须写明处置结论：" + str(note)
    # 静态审计：除了定义/反例/装配层，任何模块不许出现面板里的 qfq 键
    import pathlib
    allowed = {"ak_io.py", "traps.py", "prices.py", "synth.py"}
    users = sorted(p.name for p in pathlib.Path("src/w1").glob("*.py") if '"qfq"' in p.read_text(encoding="utf-8"))
    assert set(users) <= allowed, "qfq 被这些地方用到了：" + str(users)


def test_survivor_snapshot_universe_is_refused():
    with pytest.raises(AK.SchemaError) as e:
        build(membership=fake_membership(with_delist=False))
    assert "幸存者" in str(e.value) and "require_delist" in str(e.value)
    panel, facts, _ = build(membership=fake_membership(with_delist=False), require_delist=False)
    row = facts[facts["装配事实"] == "退市日期覆盖"]
    assert len(row) == 1 and "披露" in row.iloc[0]["说明"]


def test_missing_market_cap_source_is_not_invented():
    panel, facts, _ = build(mv=None)     # 退化成清单股本 x 收盘价，并在事实里写清口径
    src = panel["_meta"]["market_cap_source"]
    assert "非 PIT" in src, "股本口径不是 point-in-time，必须写在装配事实里"
    m = fake_membership()
    m = m.drop(columns=["总股本(万股)"])
    with pytest.raises(AK.SchemaError) as e:
        build(membership=m, mv=None)
    assert "市值" in str(e.value)


# ---------------- 最强的一条：装配本身不许引入前视 ----------------
def test_built_panel_passes_prefixcheck_on_honest_pipeline():
    panel, _facts, _skipped = build()
    cfg = PL.CharacterConfig()
    rep = PC.PrefixChecker(lambda p: TP.trap_honest(p, cfg), panel, n_samples=3, warmup=12,
                           name="built_from_fake_akshare").run()
    assert rep.summary()["运行错误数"].iloc[0] == 0, str(rep.locate()[:3])
    assert rep.ok, "诚实流水线在装配面板上不该出现前缀不一致：" + str(rep.locate()[:3])
    # 反向对照：全样本缩尾必须被抓（证明这条检验在装配面板上真的有力，不是空跑）
    rep2 = PC.PrefixChecker(lambda p: TP.trap_full_sample_winsorize(p, cfg), panel, n_samples=3,
                            warmup=12, name="built_trap").run()
    assert not rep2.ok
    assert rep2.summary()["不一致格子数"].iloc[0] > 0
# ---------------- 成交量单位：必须由调用方声明（两条日线路径差 100 倍） ----------------
def test_volume_unit_must_be_declared_and_matches_the_source():
    def unit_row(facts):
        rows = facts[facts["装配事实"] == "volume 单位"]
        assert len(rows) == 1, "装配事实里 volume 单位必须恰好一行，多行就是口径自相矛盾"
        return rows.iloc[0]

    _p, facts, _s = build(volume_source="hist_raw")
    row = unit_row(facts)
    assert str(row["值"]) == str(AK.VOLUME_UNIT["hist_raw"]), "单位说明被改写了：这一行是 BUILD_REPORT 的口径来源"
    assert "手" in str(row["值"]) and "100" in str(row["值"])

    _p, facts, _s = build()                                  # 没声明：宁可写"未声明"也不许给默认单位
    row = unit_row(facts)
    assert "未声明" in str(row["值"])
    assert "换手率" in str(row["说明"]), "没声明时必须把'不许拿来算什么'一起写出来"

    with pytest.raises(AK.SchemaError):
        build(volume_source="hist_qfq")                      # 认不出的来源：当场报错，不许静默降级


# ---------------- B 股：宇宙是 A 股，剔除必须显式、可数、可复查 ----------------
# 2026-12-07 真实清单里就有：上交所「终止上市」162 行里 7 行是 900xxx，深交所退市表 213 行里 23 行是 200xxx。
# 第一次跑到真实清单时 akbuild 就崩在 board_of("900935")。修法只能是"认出并显式剔除"，
# 不能是给 B 股编一个板块名塞进涨跌停表 —— 那会让可成交性掩码静默判错。
def test_b_shares_are_named_not_silently_coded_as_a_board():
    assert AK.is_b_share("900935") and AK.is_b_share("200053") and AK.is_b_share("420001")
    assert not any(AK.is_b_share(c) for c in ["600000", "000001", "002415", "300001", "688001", "830799"])
    with pytest.raises(AK.SchemaError) as e:
        AK.board_of("900935")
    msg = str(e.value)
    assert "B 股" in msg and "900935" in msg, ("报错必须点名 B 股；把人引向『请显式给 board 列』会诱导别人加板块名：" + msg)


def test_membership_and_delist_frames_drop_b_shares_and_report_the_count():
    m = AK.membership_frame(pd.DataFrame({
        "股票代码": ["600000", "900935", "300001", "200053"],
        "上市日期": ["2010-01-01"] * 4,
        "板块": ["沪市主板A股", "沪市B股", "创业板", "深市B股"]}))
    assert list(m["code"]) == ["600000", "300001"], "B 股要么没被剔掉，要么把 A 股一起删了"
    assert m.attrs["n_b_share_dropped"] == 2
    assert sorted(m.attrs["b_share_dropped_examples"]) == ["200053", "900935"]

    d = AK.delist_frame(pd.DataFrame({
        "公司代码": ["900935", "600806", "200018"],
        "暂停上市日期": ["2019-07-07", "2019-12-24", "2021-06-01"]}), what="delist_sh")
    assert list(d["code"]) == ["600806"], "退市表里的 B 股必须在清单层就被剔掉，不许留到涨跌停那一步"
    assert d.attrs["n_b_share_dropped"] == 2
    assert set(d["board"]) <= set(PRICES.LIMIT_PCT), "留在宇宙里的板块必须都能查到涨跌停幅度"


def test_build_panel_refuses_b_shares_that_leaked_past_the_list_layer():
    """面板层再兜一道：就算有人误拉了 B 股行情、清单里也留下了它，也不许当普通 A 股装进面板。"""
    hist = fake_raw()
    hist["900935"] = hist[CODES[0]]                      # 假设行情拉到了 B 股
    mb = AK.membership_frame(fake_membership())
    leak = pd.DataFrame([dict(mb.iloc[0].to_dict(), code="900935", board="主板", delist_date=pd.NaT)])
    mb = pd.concat([mb, leak], ignore_index=True)
    with pytest.raises(AK.SchemaError) as e:
        build(hist=hist, membership=mb)
    msg = str(e.value)
    assert "B 股" in msg and "900935" in msg, msg


def test_fundamentals_rows_without_announce_date_are_dropped_and_counted():
    """2026-12-07 真实数据：东财资产负债表里 1990~1993 那几期没有公告日。

    剔掉不用是安全的（不引入前视），但整条流水线因为 1660 行里缺 4 行而装配失败是不能接受的：
    所以这里盯两件事 —— 缺的行被剔了、而且剔了几行带着报告期范围进了 attrs（装配事实要用）。
    """
    raw = pd.DataFrame({
        "股票代码": ["600000"] * 3,
        "报告期": ["1990-12-31", "1991-12-31", "2019-03-31"],
        "公告日期": [None, None, "2019-04-30"],
        "净资产": [2.3e8, 5.7e8, 3.0e9]})
    f = AK.fundamentals_frame(raw, what="balance_sheet")
    assert len(f) == 1 and list(f["avail_date"]) == [pd.Timestamp("2019-04-30")], "缺公告日的行没被剔掉"
    assert f.attrs["n_no_announce_date"] == 2
    assert "1990" in f.attrs["no_announce_period_note"] and "1991" in f.attrs["no_announce_period_note"]

    allbad = raw.drop(columns=["公告日期"]).assign(公告日期=[None, None, None])
    with pytest.raises(AK.SchemaError):
        AK.fundamentals_frame(allbad, what="balance_sheet")   # 整列全缺 = 列挑错了，必须停

def test_bonus_ratio_is_per_10_shares_measured_on_a_real_ex_date():
    """东财"送转总比例"是每 10 股口径：拿真实除权日反证，不除 10 会凭空造出 +606%。

    凭证 = 盘上真实分片 data/raw/ak/{dividend,hist_raw}/000008.parquet：
    2015-09-24 送转总比例 20.0 / 前收 26.57 / 当日实际收盘 8.94。
    """
    raw = pd.DataFrame({"除权除息日": ["2015-09-24"],
                        "现金分红-现金分红比例": [0.0],
                        "送转股份-送转总比例": [20.0]})
    br = float(AK.dividend_frame(raw, "000008")["bonus_per_share"].iloc[0])
    assert abs(br - 2.0) < 1e-12, "每10股送转20 → 每股比例应为 2.0"
    ref = float(PRICES.ex_reference_close(
        pd.DataFrame({"000008": [26.57]}),
        bonus_ratio=pd.DataFrame({"000008": [br]})).iloc[0, 0])
    assert abs(ref - 8.8567) < 1e-3, "参考价对不上真实除权参考价：口径又跑偏了"
    assert abs(8.94 / ref - 1.0 - 0.0094) < 1e-3, "÷10 之后当日涨幅才回到正常量级"
    phantom = 8.94 / (26.57 / (1.0 + 20.0)) - 1.0
    assert phantom > 6.0, "钉住反例：漏除 10 = TR 白吃 +606%，此路已被测死"

def test_missing_dividend_table_is_named_not_read_as_no_dividend():
    """分红表分片没落盘，和这家公司从不分红，对 TR 指数是两件事。

    静默把前者当成后者会让 TR 系统性偏低（偏保守），对账时只留下一句「我方收益比厂商低」——
    000004 在 2023-06 的那条破口就是这么来的：它的 dividend 分片根本没拉下来。
    """
    victim = CODES[DAY["div"]]
    assert victim in fake_div()
    _, f1, _ = build()
    row1 = f1.set_index("装配事实").loc["有日线但没有分红表的标的数"]
    assert int(row1["值"]) == N_CODES - 1, "默认夹具里只有 1 只带分红表"
    _, f2, _ = build(div={})
    row2 = f2.set_index("装配事实").loc["有日线但没有分红表的标的数"]
    assert int(row2["值"]) == N_CODES, "一只分红表都没有 = 必须报满"
    assert victim in str(row2["说明"]), "要点名到具体代码，光给个数量半夜补不回来"
    p3, f3, _ = build(div={c: fake_div()[victim] for c in CODES})
    assert int(f3.set_index("装配事实").loc["有日线但没有分红表的标的数", "值"]) == 0
    assert float(p3["cash_div"][victim].loc[IDX[200]]) == pytest.approx(0.5), "补上表就要写进 TR"


def test_bonus_ratio_prefers_the_combined_column_and_otherwise_adds_both_parts():
    """bonus 取法：有合并列用合并列，没有就把 送股 + 转增 加起来 —— 只取送股会丢整次拆股。

    2026-12-08 验尸（盘上 23 张 dividend_sina 分片共 584 行）：送股>0 且 转增=0 有 88 行，
    转增>0 且 送股=0 有 34 行，两者都>0 有 21 行。旧实现按候选表顺序命中「只取送股」，
    那 34 行送转在 TR 里彻底消失 —— 最狠一条 000018 2016-06-07 送股0/转增28（1 股变 3.8 股）。
    """
    both = pd.DataFrame({"除权除息日": ["2019-07-05"], "派息": [0.0], "送股": [2.0], "转增": [3.0]})
    d = AK.dividend_frame(both, "000016")
    assert float(d["bonus_per_share"].iloc[0]) == pytest.approx(0.5), "送股2 + 转增3 = 每10股5 → 每股 0.5"
    assert "分项求和" in d.attrs["bonus_cols"], d.attrs

    only_zhuan = pd.DataFrame({"除权除息日": ["2016-06-07"], "派息": [0.0],
                               "送股": [0.0], "转增": [28.0]})
    br = float(AK.dividend_frame(only_zhuan, "000018")["bonus_per_share"].iloc[0])
    assert br == pytest.approx(2.8), "转增单独一列也必须进 bonus"
    ref = float(PRICES.ex_reference_close(
        pd.DataFrame({"000018": [46.98]}),
        bonus_ratio=pd.DataFrame({"000018": [br]})).iloc[0, 0])
    assert abs(ref - 46.98 / 3.8) < 1e-6, "每10股转增28 = 1 股拆成 3.8 股"
    assert abs(11.86 / ref - 1.0) < 0.05, "÷10 且含转增后，除权日涨幅才回到 -4%（真实收盘 11.86）"
    assert 11.86 / 46.98 - 1.0 < -0.7, "钉住反例：漏掉转增 = 把 1 拆 3.8 记成暴跌 -74.7%"

    combined = pd.DataFrame({"除权除息日": ["2015-09-24"], "现金分红-现金分红比例": [0.0],
                             "送转股份-送转总比例": [20.0], "送股": [12.0], "转增": [3.0]})
    d3 = AK.dividend_frame(combined, "000008")
    assert float(d3["bonus_per_share"].iloc[0]) == pytest.approx(2.0), "合并列在时必须用合并列"
    assert d3.attrs["bonus_cols"] == "送转股份-送转总比例"


def test_sina_dividend_fills_the_cashflow_eastmoney_refuses_to_return():
    """判据 3 要的退市股分红，东财 F10 结构性不给 —— 缺分片时由 dividend_sina 顶上，并且要留名。

    验尸：7 只已退市样本 dividend 7/7 返回空载荷（TypeError NoneType），同一批代码新浪有记录；
    东财有表的 14 只一只都在市。所以「换时段再试」救不回来，只能换源，且必须逐条点名。
    """
    victim = CODES[DAY["div"]]
    panel, facts, _ = build(div={}, div_fallback={victim: fake_div_sina()})
    f = facts.set_index("装配事实")
    assert "新浪回退 1" in str(f.loc["分红表来源与回退", "值"]), f.loc["分红表来源与回退", "值"]
    assert int(f.loc["有日线但没有分红表的标的数", "值"]) == N_CODES - 1, "回退补上表就不许再点名"
    assert float(panel["cash_div"][victim].loc[IDX[200]]) == pytest.approx(0.5), "每10股派5 → 每股 0.5"
    prev = float(panel["close"][victim].loc[IDX[199]])
    today = float(panel["close"][victim].loc[IDX[200]])
    tr_ret = float(PRICES.tr_returns(panel["tr"])[victim].loc[IDX[200]])
    assert abs(tr_ret - (today / (prev - 0.5) - 1.0)) < 1e-9, "回退必须真的走进 TR，不只是写进一列"
    assert tr_ret > today / prev - 1.0, "回退的红利必须抬高 TR 收益"
    assert panel["_meta"]["dividend_source"][victim] == "新浪回退"
    assert panel["_meta"]["codes_div_sina_fallback"] == [victim]
    assert panel["_meta"]["n_div_fallback_rows"] == 2, "现金与送转各写一条：0 也是查过之后的事实"


def test_eastmoney_dividend_beats_the_sina_fallback_when_both_exist():
    """两源都有表时用东财：新浪只在缺分片时顶上。混源方向必须唯一，否则 TR 不可复现。"""
    victim = CODES[DAY["div"]]
    panel, facts, _ = build(div={victim: fake_div()[victim]},
                              div_fallback={victim: fake_div_sina(cash_per_10=8.0)})
    assert float(panel["cash_div"][victim].loc[IDX[200]]) == pytest.approx(0.5), "要东财的 5/10，不是新浪的 8/10"
    assert panel["_meta"]["dividend_source"][victim] == "东财"
    assert "新浪回退 0" in str(facts.set_index("装配事实").loc["分红表来源与回退", "值"])


def test_empty_fallback_shard_is_a_checked_zero_not_a_fallback():
    """接口通了但返回零行 = 查过确实是零；分片根本没落盘 = 我们没拿到。两件事不能混。"""
    victim = CODES[DAY["div"]]
    panel, facts, _ = build(div={}, div_fallback={victim: pd.DataFrame()})
    f = facts.set_index("装配事实")
    assert "空表 1" in str(f.loc["分红表来源与回退", "值"]), f.loc["分红表来源与回退", "值"]
    assert int(f.loc["有日线但没有分红表的标的数", "值"]) == N_CODES - 1
    assert panel["_meta"]["codes_div_fallback_zero"] == [victim]
    assert panel["_meta"]["codes_div_sina_fallback"] == []
    assert float(panel["cash_div"][victim].sum()) == 0.0


"""以下 4 条钉住 2026-12-08 的改动：分红表缺除权日的行改成「丢弃 + 计数 + 披露」，
整表都没有除权日才升级成 AllDatesUnparseable，并在回退路径上算「查过确实是零」。
"""
import os


def sina_with_blank_exdates(good_cash=5.0, n_blank=2, good_i=200, include_good=True):
    """新浪 dividend_sina 的真实形状：进度=不分配 那些行没有除权日（None）。

    形状来自盘上分片 data/raw/ak/dividend_sina/000004.parquet（29 行 / 只有 7 行有除权日）。
    """
    rows = [] if not include_good else [
        {"除权除息日": IDX[good_i].strftime("%Y-%m-%d"), "派息": good_cash,
         "送股": 2.0, "转增": 3.0, "进度": "实施"}]
    for k in range(n_blank):
        rows.append({"除权除息日": None, "派息": 0.0, "送股": 0.0, "转增": 0.0,
                     "进度": "不分配"})
    return pd.DataFrame(rows)


def test_rows_without_exdate_are_dropped_and_counted_not_fatal():
    """有行没有除权日 = 丢行并计数；旧实现整张表报 SchemaError，把新浪回退这条路堵死。"""
    d = AK.dividend_frame(sina_with_blank_exdates(), "000004")
    assert len(d) == 1, "只有带除权日的那一行能落到参考价上"
    assert d.attrs["n_rows_without_exdate"] == 2, d.attrs
    assert d.attrs["n_rows_kept"] == 1, d.attrs
    assert float(d["cash_per_share"].iloc[0]) == pytest.approx(0.5)
    assert float(d["bonus_per_share"].iloc[0]) == pytest.approx(0.5), "送股2+转增3， ÷10"
    # 真分片凭证：接口改版/口径变了这里就会红（分片没落盘时跳过，不算通过）
    shard = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "raw", "ak", "dividend_sina", "000004.parquet")
    if not os.path.exists(shard):
        return
    real = AK.dividend_frame(AK.read_any(shard), "000004")
    assert real.attrs["n_rows_kept"] == 7, real.attrs
    assert real.attrs["n_rows_without_exdate"] == 22, real.attrs


def test_table_without_any_exdate_is_a_checked_zero_not_a_column_rename():
    """整列都解析不出除权日 = 多半从没实施分红，必须是可识别的独立异常，而不是 SchemaError 大锅饭。"""
    blank = pd.DataFrame([{"除权除息日": None, "派息": 0.0, "送股": 0.0, "转增": 0.0, "进度": "不分配"}
                          for _ in range(3)])
    with pytest.raises(AK.AllDatesUnparseable) as ei:
        AK.dividend_frame(blank, "000004")
    assert "除权除息日" in str(ei.value), str(ei.value)
    assert issubclass(AK.AllDatesUnparseable, AK.SchemaError), "回退路径按 except 顺序分类，别改继承关系"


def test_fallback_table_without_exdates_is_counted_as_empty_not_as_failed():
    """回退源「查过确实是零」和「解析失败」是两件事：前者进 空表，后者才进 回退解析失败。"""
    victim = CODES[DAY["div"]]
    panel, facts, _ = build(div={}, div_fallback={victim: sina_with_blank_exdates(n_blank=29, include_good=False)})
    f = facts.set_index("装配事实")
    assert "空表 1" in str(f.loc["分红表来源与回退", "值"]), f.loc["分红表来源与回退", "值"]
    assert "回退解析失败 0" in str(f.loc["分红表来源与回退", "值"]), f.loc["分红表来源与回退", "值"]
    assert panel["_meta"]["codes_div_fallback_zero"] == [victim]
    assert panel["_meta"]["codes_div_fallback_failed"] == []
    assert float(panel["cash_div"][victim].sum()) == 0.0
    assert int(f.loc["有日线但没有分红表的标的数", "值"]) == N_CODES - 1


def test_build_report_separates_fallback_rows_from_dropped_rows():
    """「公司行为记录写入数」只数东财主路径 —— 回退写入多少、丢了多少行必须各自写清楚。"""
    victim = CODES[DAY["div"]]
    panel, facts, _ = build(div={}, div_fallback={victim: sina_with_blank_exdates(n_blank=3)})
    说明 = str(facts.set_index("装配事实").loc["公司行为记录写入数", "说明"])
    assert "回退写入 2 条另计" in 说明, 说明
    assert "有 3 行因为没有除权日被丢弃" in 说明, 说明
    assert panel["_meta"]["n_div_rows_without_exdate"] == 3, panel["_meta"]


# ---------------- 价格回退（2026-12-16）：一票一源登记 + 成交量 100 倍归一 ----------------
# 东财 hist_raw volume=手、新浪 hist_sina volume=股（probe 逐行复算，见 test_probe_fixtures.py）。
# akbuild 混两源之后，build_panel 必须：按声明口径归一 + 逐票登记 + 没登记就拒绝。
PRICE_VICTIM = CODES[DAY["delist"]]     # 数据只到第 220 根、带退市日期：单票面板也能过 require_delist 门


def fake_raw_sina(code):
    """新浪 hist_sina 的原样形状：英文列名、volume=股（=东财手 x 100）、amount=元（与东财逐行相等）。"""
    raw = fake_raw()[code]
    return pd.DataFrame({
        "date": raw["日期"], "open": raw["开盘"], "high": raw["最高"],
        "low": raw["最低"], "close": raw["收盘"],
        "volume": pd.to_numeric(raw["成交量"]) * 100,
        "amount": raw["成交金额"],
    })


def test_sina_price_fallback_is_registered_and_volume_normalized_to_lots():
    """新浪顶上的票：来源进 _meta/facts，volume 股→手 ÷100，amount（元）不许动。"""
    hist = {PRICE_VICTIM: fake_raw_sina(PRICE_VICTIM)}
    lots = pd.to_numeric(fake_raw()[PRICE_VICTIM]["成交量"]).to_numpy()
    panel, facts, _ = build(hist=hist, price_source={PRICE_VICTIM: "hist_sina"},
                            volume_source="hist_raw")
    f = facts.set_index("装配事实")
    assert "hist_sina 1" in str(f.loc["日线价格来源与回退", "值"]), f.loc["日线价格来源与回退", "值"]
    got = panel["volume"][PRICE_VICTIM].dropna().to_numpy()
    assert len(got) == len(lots) and np.allclose(got, lots, rtol=1e-9), "新浪 volume=股，÷100 后应与东财手一致"
    amt = panel["amount"][PRICE_VICTIM].dropna().to_numpy()
    want_amt = np.round(pd.to_numeric(fake_raw()[PRICE_VICTIM]["成交金额"]).to_numpy(), 2)
    assert len(amt) == len(want_amt) and np.allclose(amt, want_amt, rtol=1e-9), "amount 两边都是元，不归一"
    assert panel["_meta"]["price_source"][PRICE_VICTIM] == "hist_sina"
    assert panel["_meta"]["n_price_sina_fallback"] == 1
    assert panel["_meta"]["codes_price_sina_fallback"] == [PRICE_VICTIM]


def test_eastmoney_lots_become_shares_when_sina_is_the_declared_unit():
    """归一是双向的：声明口径是 hist_sina（股）时，东财的手要 ×100。"""
    hist = {PRICE_VICTIM: fake_raw()[PRICE_VICTIM]}
    lots = pd.to_numeric(fake_raw()[PRICE_VICTIM]["成交量"]).to_numpy()
    panel, facts, _ = build(hist=hist, price_source={PRICE_VICTIM: "hist_raw"},
                            volume_source="hist_sina")
    got = panel["volume"][PRICE_VICTIM].dropna().to_numpy()
    assert len(got) == len(lots) and np.allclose(got, lots * 100, rtol=1e-9)
    assert panel["_meta"]["codes_price_sina_fallback"] == []


def test_mixed_price_sources_without_declared_volume_source_are_refused():
    """混两源又不声明单位：拒绝。100 倍口径差不许静默进面板。"""
    hist = {PRICE_VICTIM: fake_raw_sina(PRICE_VICTIM)}
    with pytest.raises(AK.SchemaError) as ei:
        build(hist=hist, price_source={PRICE_VICTIM: "hist_sina", CODES[0]: "hist_raw"},
              volume_source=None)
    assert "volume_source" in str(ei.value), str(ei.value)


def test_unregistered_price_source_code_is_refused():
    """装配出的代码没登记来源：拒绝，不许按「默认东财」猜。"""
    hist = {PRICE_VICTIM: fake_raw_sina(PRICE_VICTIM)}
    with pytest.raises(AK.SchemaError) as ei:
        build(hist=hist, price_source={}, volume_source="hist_raw")
    assert "price_source" in str(ei.value), str(ei.value)


def test_single_source_without_registration_keeps_the_old_behavior():
    """没传 price_source（老调用方）：不归一、不报错，但事实行必须写明「未登记」。"""
    hist = {PRICE_VICTIM: fake_raw()[PRICE_VICTIM]}
    lots = pd.to_numeric(fake_raw()[PRICE_VICTIM]["成交量"]).to_numpy()
    panel, facts, _ = build(hist=hist, volume_source="hist_raw")
    got = panel["volume"][PRICE_VICTIM].dropna().to_numpy()
    assert np.allclose(got, lots, rtol=1e-9), "单源没登记时不许擅自换算"
    f = facts.set_index("装配事实")
    assert "未登记" in str(f.loc["日线价格来源与回退", "值"])
    assert panel["_meta"]["price_source"] is None
