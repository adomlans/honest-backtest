# -*- coding: utf-8 -*-
"""因子/组合/成本/统计层的不变量与手算对照。

原则：能被手算的绝不用"接近 0.99"糊过去；需要用统计量的地方，
一律拿独立实现（statsmodels）或植入已知真值的合成数据做交叉验证。
"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from w1 import costs as CO
from w1 import factors as F
from w1 import kfalign as KA
from w1 import lag
from w1 import metrics as MT
from w1 import pipeline as PL
from w1 import portfolio as PF
from w1 import prices as PR


def test_winsorize_and_zscore_are_prefix_invariant(tiny_panel):
    raw = tiny_panel["market_cap"].reindex(tiny_panel["calendar"].month_ends())
    for fn in (lambda x: F.winsorize_by_date(x, 0.05, 0.95), lambda x: F.zscore_by_date(x)):
        full = fn(raw)
        for cut in (5, 9, 13):
            np.testing.assert_allclose(fn(raw.iloc[:cut]).to_numpy(), full.iloc[:cut].to_numpy(),
                                       rtol=0, atol=0)


def test_full_sample_winsorize_is_not_prefix_invariant(tiny_panel):
    """对照组：这条写法在真实项目里就是一句 df.clip(全样本分位数)，必须能被抓到。"""
    raw = tiny_panel["market_cap"].reindex(tiny_panel["calendar"].month_ends())
    a = raw.to_numpy(dtype=float)
    ok = np.isfinite(a)
    lo, hi = np.quantile(a[ok], [0.05, 0.95])
    full = raw.clip(lower=lo, upper=hi)
    cut = len(raw) // 2
    b = raw.iloc[:cut].to_numpy(dtype=float)
    okb = np.isfinite(b)
    lo2, hi2 = np.quantile(b[okb], [0.05, 0.95])
    part = raw.iloc[:cut].clip(lower=lo2, upper=hi2)
    assert not np.allclose(part.to_numpy(), full.iloc[:cut].to_numpy())


def test_pit_wide_respects_announce_date():
    code, pe, av, v = [], [], [], []
    rows = pd.DataFrame([
        {"code": "X", "period_end": "2019-12-31", "avail_date": "2020-04-20", "bv": 100.0},
        {"code": "X", "period_end": "2020-03-31", "avail_date": "2020-06-25", "bv": 110.0},
    ])
    dates = pd.date_range("2020-01-31", "2020-12-31", freq="ME")
    vals, avail, rep = F.pit_wide(rows, dates, "bv", max_stale_days=None)
    assert np.isnan(float(vals.loc["2020-01-31", "X"]))  # 年报还没公告，不许有值
    assert float(vals.loc["2020-04-30", "X"]) == 100.0
    assert float(vals.loc["2020-05-31", "X"]) == 100.0   # 季报还没公告
    assert float(vals.loc["2020-06-30", "X"]) == 110.0   # 6/25 公告，6/30 这一天才允许有值
    assert pd.Timestamp(avail.loc["2020-05-31", "X"]) == pd.Timestamp("2020-04-20")
    F.assert_no_future_vintage(avail, dates)
    assert len(rep) == 9


def test_pit_wide_drops_stale_reports():
    rows = pd.DataFrame([{"code": "X", "period_end": "2015-12-31", "avail_date": "2016-04-20", "bv": 100.0}])
    dates = pd.date_range("2016-04-30", "2020-12-31", freq="ME")
    fresh, _a, rep = F.pit_wide(rows, dates, "bv", max_stale_days=545)
    assert fresh["X"].notna().sum() > 0
    assert bool(fresh["X"].isna().any()), "五年以上的旧报告必须被丢掉"
    assert float(rep.set_index("项")["值"].loc["因报告过旧被丢弃的占比"]) > 0
    loose, _a2, rep2 = F.pit_wide(rows, dates, "bv", max_stale_days=None)
    assert loose["X"].notna().all(), "max_stale_days=None 是显式降级选项，必须真的放宽"


def test_vintage_audit_catches_claiming_earlier_knowledge(tiny_panel):
    me = tiny_panel["calendar"].month_ends()
    vals, avail, _rep = F.pit_wide(tiny_panel["fundamentals"], me, "book_value", max_stale_days=545)
    F.assert_no_future_vintage(avail, me)
    # 把公告日整体往前挪 = "假装我们更早就知道这个数字"（按报告期末生效就是这一类）
    pretend_earlier = avail.apply(lambda col: col + pd.Timedelta(days=180))
    assert F.vintage_audit(pretend_earlier, me) > 0
    with pytest.raises(lag.LookAheadError):
        F.assert_no_future_vintage(pretend_earlier, me)


def test_neutralize_residuals_are_orthogonal_to_size(tiny_panel):
    me = tiny_panel["calendar"].month_ends()
    size = F.zscore_by_date(tiny_panel["market_cap"].reindex(me))
    x = F.winsorize_by_date(tiny_panel["market_cap"].reindex(me).pipe(np.log).pipe(pd.DataFrame))
    res = F.neutralize_by_date(x, size=size, industry=tiny_panel["industry"].reindex(me), min_n=20)
    corrs = []
    for d in res.index:
        a, b = res.loc[d], size.loc[d]
        m = a.notna() & b.notna()
        if int(m.sum()) > 25:
            corrs.append(abs(float(np.corrcoef(a[m].to_numpy(), b[m].to_numpy())[0, 1])))
    assert corrs, "截面样本太少，这个测试没有内容"
    assert float(np.mean(corrs)) < 0.05


def test_quantile_weights_additivity_and_min_names(panel):
    cfg = PL.CharacterConfig()
    w = PL.build_weights(panel, cfg)
    gross = w.abs().sum(axis=1)
    assert np.allclose(gross.loc[gross > 0].to_numpy(), 2.0, atol=1e-9)
    longs = w.clip(lower=0).sum(axis=1)
    shorts = w.clip(upper=0).sum(axis=1)
    assert np.allclose(longs.loc[gross > 0].to_numpy(), 1.0, atol=1e-9)
    assert np.allclose(shorts.loc[gross > 0].to_numpy(), -1.0, atol=1e-9)
    sig = PL.build_characters(panel, cfg)["mom"]
    tiny = PF.quantile_weights(sig, n_q=5, min_names=10 ** 6)
    assert float(tiny.abs().sum(axis=1).sum()) == 0.0, "凑不满 min_names 的期必须整期为空"


def test_turnover_definition():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    w = pd.DataFrame([[0.5, -0.5], [0.5, -0.5], [0.0, 0.0]], index=idx, columns=["A", "B"])
    t = PF.turnover(w)
    assert abs(float(t.iloc[0]) - 0.5) < 1e-12      # 建仓 sum|dw| = 1 -> 单边 0.5
    assert float(t.iloc[1]) == 0.0
    assert abs(float(t.iloc[2]) - 0.5) < 1e-12      # 平仓 sum|dw| = 1 -> 单边 0.5
    assert abs(float(PF.turnover(w, one_way=False).iloc[2]) - 1.0) < 1e-12
    assert abs(float(PF.turnover(w, one_way=False).iloc[0]) - 1.0) < 1e-12


def test_realizability_blocks_limit_up_buys():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    tgt = pd.DataFrame([[0.0, 0.0], [0.4, 0.2]], index=idx, columns=["A", "B"])
    prev = pd.DataFrame([[0.0, 0.0], [0.0, 0.0]], index=idx, columns=["A", "B"])
    masks = {
        "can_buy": pd.DataFrame([[True, True], [False, True]], index=idx, columns=["A", "B"]),
        "can_sell": pd.DataFrame([[True, True], [True, True]], index=idx, columns=["A", "B"]),
    }
    w, dev = PF.apply_realizability(tgt, prev, masks)
    assert float(w.loc[idx[1], "A"]) == 0.0, "一字涨停买不进，不许按目标权重成交"
    assert float(w.loc[idx[1], "B"]) == 0.2
    assert abs(float(dev.loc[idx[1], "blocked_weight_abs"]) - 0.4) < 1e-12


def test_cost_series_is_hand_checkable():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    t = pd.Series([0.0, 0.25], index=idx)
    m = CO.CostModel(name="t", commission_bps=3.0, exchange_fees_bps=0.1, impact_bps=6.9,
                     stamp_sell_bps=5.0)
    c = m.cost_series(t)
    expect = 2 * 0.25 * (10.0 / 1e4) + 0.25 * (5.0 / 1e4)
    assert abs(float(c.iloc[1]) - expect) < 1e-15
    assert float(c.iloc[0]) == 0.0
    assert m.one_sided_bps == 10.0
    zero = CO.CostModel(name="z", commission_bps=0, exchange_fees_bps=0, impact_bps=0, stamp_sell_bps=0)
    assert float(zero.cost_series(t).sum()) == 0.0

# ---------------- 统计层：与独立实现交叉验证 ----------------
def _toy_hac_data():
    rng = np.random.default_rng(0)
    n = 240
    x = rng.normal(size=n)
    e = np.zeros(n)
    u = rng.normal(size=n)
    for i in range(n):
        e[i] = (0.5 * e[i - 1] + u[i]) if i else u[i]
    return 0.01 + 1.3 * x + e, x


@pytest.mark.parametrize("small_sample", [False, True])
def test_ols_hac_matches_statsmodels(small_sample):
    y, x = _toy_hac_data()
    ours = MT.ols_hac(y, x[:, None], lags=4, add_const=True, small_sample=small_sample)
    fit = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": small_sample}
    )
    np.testing.assert_allclose(ours["se"], fit.bse, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ours["t"], fit.tvalues, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ours["beta"], fit.params, rtol=0, atol=1e-10)
    assert ours["lags"] == 4


def test_annualized_and_drawdown_hand_computed():
    r = pd.Series([0.10, -0.05])
    assert abs(MT.annualized_return(r, ppy=2) - (1.10 * 0.95 - 1.0)) < 1e-12
    assert abs(MT.annualized_return(r, ppy=4) - ((1.10 * 0.95) ** 2 - 1.0)) < 1e-12
    # 净值 1.10 -> 1.045 -> 0.836，峰到谷 = 0.836/1.10 - 1 = -24%（回撤算在净值上，不是单期收益上）
    assert MT.max_drawdown(pd.Series([0.10, -0.05, -0.20])) == pytest.approx(-0.24, abs=1e-12)
    assert MT.max_drawdown(pd.Series([0.01, 0.02, 0.03])) == pytest.approx(0.0, abs=1e-12)
    assert MT.annualized_return(pd.Series([], dtype=float)) != MT.annualized_return(pd.Series([], dtype=float))


def test_deflated_t_threshold_is_monotone_and_sane():
    t1 = MT.deflated_t_threshold(1)
    assert abs(t1 - 1.959964) < 1e-4
    assert MT.deflated_t_threshold(10) > MT.deflated_t_threshold(2) > t1
    assert MT.deflated_t_threshold(200) > 3.2


def test_variant_log_reports_n_and_best_rank():
    v = MT.VariantLog("分位组数敏感性")
    for n_q, sharpe in ((3, 1.1), (5, 1.9), (10, 0.7)):
        v.log("n_q=%d" % n_q, "Sharpe", sharpe, t=sharpe * 1.3)
    tab = v.table()
    assert len(tab) == 3
    summ = v.summary("Sharpe")
    d = summ.set_index("口径")["值"]
    assert float(d["变体数 N(必须披露)"]) == 3
    assert float(d["最好值"]) == 1.9
    assert float(d["中位数(更接近真实期望)"]) == pytest.approx(1.1)  # {0.7,1.1,1.9} 的中位数就是 1.1，不是最好值 1.9
    assert float(d["按 N 抬高后的 |t| 门槛"]) > MT.deflated_t_threshold(1)
    assert str(d["最好值是否过门槛"]) in ("是", "否")


def test_fama_macbeth_recovers_planted_momentum(panel):
    """植入强度 mom_k 是已知真值：横截面回归必须把它取回来，且符号为正。"""
    me = panel["calendar"].month_ends()
    tr_m = panel["tr"].reindex(me)
    raw = panel["close"].pct_change(21, fill_method=None)
    sig = F.zscore_by_date(F.winsorize_by_date(raw, 0.01, 0.99)).reindex(me)
    fm = MT.fama_macbeth({"mom": sig}, MT.fwd_return(tr_m, 1), lags=1, min_n=40)
    row = fm.set_index("系数").loc["mom"]
    assert float(row["t(FM-HAC)"]) > 2.0, "取不出植入的动量，说明因子或日历对不齐"
    assert float(row["均值"]) > 0
    assert float(row["同期同号占比"]) > 0.5


def test_ic_series_sign_matches_planted_signal(panel):
    me = panel["calendar"].month_ends()
    tr_m = panel["tr"].reindex(me)
    sig = F.zscore_by_date(panel["close"].pct_change(21, fill_method=None)).reindex(me)
    ic = MT.ic_series(sig, MT.fwd_return(tr_m, 1), method="spearman")
    assert float(ic.mean()) > 0.02
    summ = MT.ic_summary(ic, ppy=12, label="IC").iloc[0]
    assert float(summ["t(NW)"]) > 2.0
    assert 0.0 <= float(summ["IC>0 占比"]) <= 1.0


def test_fwd_return_is_a_label_not_a_signal():
    idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    s = pd.Series([100.0, 110.0, 99.0, 108.9], index=idx)
    f = MT.fwd_return(s.to_frame("x"), 1)["x"]
    assert abs(float(f.iloc[0]) - 0.10) < 1e-12
    assert abs(float(f.iloc[2]) - 0.10) < 1e-12   # 108.9/99 - 1
    assert pd.isna(float(f.iloc[3]))
    with pytest.raises(ValueError):
        MT.fwd_return(s.to_frame("x"), 0)
    got = float(MT.fwd_return_over(s.to_frame("x"), 1, 1)["x"].iloc[0])
    assert abs(got - (-0.10)) < 1e-12  # 99/110-1：跳过 1 期后再看 1 期


# ---------------- KF 因子构造：手算对照 + 方向 ----------------
def _kf_5x5():
    cols, vals = [], []
    for m in range(1, 6):
        for s in range(1, 6):
            cols.append("M %d | SIZE %d" % (m, s))
            vals.append(100.0 * m + s)
    idx = pd.date_range("2019-01-31", periods=6, freq="ME")
    return pd.DataFrame(np.tile(np.asarray(vals, dtype=float), (6, 1)), index=idx, columns=cols)


def test_kf_spread_math_is_hand_checkable():
    f = _kf_5x5()
    mom = KA.build_mom(f, n_top=3, n_bottom=3, score_axis=0)
    smb = KA.build_smb(f, size_axis=1, n_low=1, n_high=1)
    hml = KA.build_hml(f, value_axis=0, n_value=2, n_growth=1)
    # 单元值 100m+s：动量维 top3(3,4,5) 均值 403 减 bottom3(1,2,3) 均值 203
    assert abs(float(mom.series.iloc[0]) - 200.0) < 1e-12
    # 规模维 s=1 均值 301 减 s=5 均值 305
    assert abs(float(smb.series.iloc[0]) - (-4.0)) < 1e-12
    # 价值维 top2(4,5) 均值 453 减 bottom1(1) 均值 103
    assert abs(float(hml.series.iloc[0]) - 350.0) < 1e-12
    assert mom.n_cols_used == 30 and smb.n_cols_used == 10
    assert "被减组" in mom.spec


def test_kf_direction_convention_is_not_silently_flipped():
    """符号约定：被减组 - 减数组。动量/价值为正，规模（小减大）为负。
    这个约定一旦反过来，判据 1 的相关系数会变成 -1，整条流水线全废——所以写死在测试里。"""
    f = _kf_5x5()
    assert float(KA.build_mom(f).series.mean()) > 0
    assert float(KA.build_hml(f).series.mean()) > 0
    assert float(KA.build_smb(f).series.mean()) < 0


def test_kf_builder_rejects_too_few_groups():
    f = _kf_5x5()[["M 1 | SIZE 1", "M 1 | SIZE 2", "M 2 | SIZE 1", "M 2 | SIZE 2"]]
    with pytest.raises(KA.KFDataError):
        KA.build_mom(f)
    with pytest.raises(KA.KFDataError):
        KA.build_smb(f[["M 1 | SIZE 1", "M 2 | SIZE 1"]])


def test_alignment_report_passes_on_copy_and_fails_on_shift():
    idx = pd.date_range("2010-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(1)
    official = pd.Series(rng.normal(0.0005, 0.04, len(idx)), index=idx)
    assert MT.ols_hac is not None
    ok = KA.alignment_report(official.copy(), official, label="copy")
    assert str(ok.iloc[0]["判定"]) == "PASS"
    shift = KA.alignment_report(official + 0.004, official, label="shift40bp")
    assert str(shift.iloc[0]["判定"]) == "FAIL"
    scale = KA.alignment_report(official * 1.05, official, label="scale")
    assert str(scale.iloc[0]["判定"]) == "FAIL"
    short = KA.alignment_report(official.iloc[:12], official.iloc[:12], label="short")
    assert str(short.iloc[0]["判定"]) == "FAIL"
    flip = KA.alignment_report(-official, official, label="signflip")
    assert str(flip.iloc[0]["判定"]) == "FAIL"


def test_fama_macbeth_refuses_when_no_crosssection_reaches_min_n():
    """没有任何一期横截面达到 min_n：必须报「共几期/最宽一期几只/门槛多少」的明确错误，
    而不是含糊的「样本数不足：n=0 k=1」。

    2026-12-16 现场：真实面板 33 只、bm 只覆盖 14 只 => FM 全部 132 期低于门槛。
    门槛 min_n=50 不许为了让它跑起来而放宽 —— 这条测试钉死「做不成就说清楚」的行为。
    """
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    codes = ["%06d" % i for i in range(10)]
    sig = pd.DataFrame(np.arange(60, dtype=float).reshape(6, 10), index=idx, columns=codes)
    fwd = pd.DataFrame(np.arange(60, dtype=float).reshape(6, 10) / 100.0, index=idx, columns=codes)
    with pytest.raises(ValueError) as ei:
        MT.fama_macbeth({"mom": sig, "bm": sig}, fwd, lags=1, min_n=50)
    msg = str(ei.value)
    assert "一期都没做成" in msg
    assert "共 6 期" in msg
    assert "最宽的一期横截面只有 10 个标的" in msg
    assert "min_n=50" in msg
    assert "样本数不足" not in msg
