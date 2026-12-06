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
