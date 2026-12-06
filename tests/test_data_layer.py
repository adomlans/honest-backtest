# -*- coding: utf-8 -*-
"""数据层不变量：价格口径、日历、可成交性、时点规则。

这一层错了，后面所有统计量都是精确地错。所以这里的断言全部是手算值或者
"必须报错"，不写"接近即可"。
"""
import numpy as np
import pandas as pd
import pytest

from w1 import calendar as CAL
from w1 import lag
from w1 import pipeline as PL
from w1 import prices as PR
from w1 import universe as UN


def _frame(values, dates=None, codes=None):
    if dates is None:
        dates = pd.date_range("2020-01-01", periods=len(values), freq="B")
    dates = pd.DatetimeIndex(dates)
    codes = list(codes or (["A"] * len(values[0])))
    return pd.DataFrame(np.asarray(values, dtype=float), index=dates, columns=codes)


def test_ex_reference_close_matches_hand_computed():
    d = pd.DatetimeIndex(["2020-01-02"])
    prev = _frame([[10.0]], dates=d)
    ref = PR.ex_reference_close(prev, cash_div=_frame([[0.5]], dates=d),
                                bonus_ratio=_frame([[0.4]], dates=d),
                                allot_price=_frame([[8.0]], dates=d),
                                allot_ratio=_frame([[0.2]], dates=d))
    # (10 + 8*0.2 - 0.5) / (1 + 0.4 + 0.2) = 11.1 / 1.6
    assert abs(float(ref.iloc[0, 0]) - 11.1 / 1.6) < 1e-12


def test_ex_reference_close_no_events_is_prev_close():
    prev = _frame([[10.0], [11.0]])
    ref = PR.ex_reference_close(prev)
    assert np.allclose(ref.to_numpy(), prev.to_numpy())


def test_total_return_index_handles_pure_cash_dividend():
    """除息日：裸价跌 5%，但那 0.5 元是投资者真实收到的钱，TR 指数不许把它算成亏损。"""
    close = _frame([[10.0], [9.5], [9.7]])
    div = _frame([[0.0], [0.5], [0.0]])
    tr = PR.total_return_index(close, events={"cash_div": div})
    assert abs(float(tr.iloc[1, 0]) / float(tr.iloc[0, 0]) - 1.0) < 1e-12
    assert abs(float(tr.iloc[2, 0]) / float(tr.iloc[1, 0]) - 9.7 / 9.5) < 1e-12
    # 同一段裸价的涨幅（漏掉分红事件）应当显著更低 = 分红被吃掉
    tr_naive = PR.total_return_index(close)
    assert float(tr.iloc[2, 0]) > float(tr_naive.iloc[2, 0])


def test_cross_check_catches_a_dropped_dividend():
    close = _frame([[10.0], [9.5], [9.7], [9.9]])
    div_good = _frame([[0.0], [0.5], [0.0], [0.0]])
    div_lost = div_good.copy()
    div_lost.iloc[1, 0] = 0.0
    a = PR.total_return_index(close, events={"cash_div": div_good})
    b = PR.total_return_index(close, events={"cash_div": div_lost})
    rep = PR.cross_check_returns(a, b, tol=1e-6, top=5)
    assert len(rep) >= 1
    assert PR.is_clean(PR.cross_check_returns(a, a, tol=1e-6)) is True
    assert PR.is_clean(rep) is False


def test_limit_prices_round_to_tick():
    ref = _frame([[10.0], [10.03]])
    up, dn = PR.limit_prices(ref, 0.10)
    assert abs(float(up.iloc[0, 0]) - 11.00) < 1e-12
    assert abs(float(dn.iloc[0, 0]) - 9.00) < 1e-12
    assert abs(float(up.iloc[1, 0]) - 11.03) < 1e-12


def test_limit_pct_by_board():
    assert PR.limit_pct_for("主板") == 0.10
    assert PR.limit_pct_for("创业板") == 0.20
    assert PR.limit_pct_for("北交所") == 0.30
    assert PR.limit_pct_for("主板", is_st=True) == 0.05
    with pytest.raises(KeyError):
        PR.limit_pct_for("新三板精选层")


def test_planted_limit_up_and_halt_days_are_detected(panel):
    masks = PL.build_masks(panel)
    planted = panel["_meta"]["n_limit_up_days"]
    assert int(masks["limit_up"].to_numpy().sum()) > 0
    assert int(masks["halted"].to_numpy().sum()) > 0
    # 检测到的<=植入：部分涨停发生在除权日（参考价≠前收）或创业板 20% 口径下不算贴板
    assert int(masks["limit_up"].to_numpy().sum()) <= planted
    assert (masks["can_buy"] & masks["limit_up"]).to_numpy().sum() == 0


def test_snapshot_membership_is_rejected(panel):
    snap = panel["membership"].copy()
    snap["delist_date"] = pd.NaT
    with pytest.raises(UN.UniverseError):
        UN.assert_not_snapshot(snap)
    UN.assert_not_snapshot(panel["membership"])


def test_universe_never_contains_names_before_listing(panel):
    masks = PL.build_masks(panel)
    uni = UN.tradable_universe(panel["calendar"].days, panel["close"].columns,
                               panel["membership"], masks, min_history_days=60,
                               exclude_first_n_days=15,
                               history_dates=panel["calendar"].days)
    list_date = panel["membership"].set_index("code")["list_date"]
    bad = 0
    for code in uni.columns:
        d = uni.index[uni[code].to_numpy()]
        if len(d):
            bad += int((d < pd.Timestamp(list_date.loc[code])).sum())
    assert bad == 0


def test_month_ends_are_actually_month_ends(panel):
    days = panel["calendar"].days
    me = CAL.month_end_dates(days)
    # 逐月取最后一个交易日：样本最后一个自然月的月末还没到，取到的就是样本末日
    per = pd.Series(days).groupby(pd.DatetimeIndex(days).to_period("M")).last()
    assert len(me) == len(per) == len(set(pd.DatetimeIndex(days).to_period("M")))
    assert set(me) == set(pd.DatetimeIndex(per.values))
    assert panel["calendar"].month_ends().equals(me)
    tail = pd.DatetimeIndex([d for d in days if d.month == days[-1].month])
    assert me[-1] == tail[-1]


def test_trade_dates_drops_tail_signals(panel):
    cal = panel["calendar"]
    info = panel["calendar"].month_ends()
    td = lag.trade_dates(info, cal, lag.RULE_T1_CLOSE)
    assert td.attrs["n_dropped_tail"] >= 1
    assert (pd.DatetimeIndex(td.to_numpy()) > pd.DatetimeIndex(td.index)).all()
    with pytest.raises(lag.LookAheadError):
        lag.trade_dates(info, cal, lag.RULE_T1_CLOSE, drop_tail=False)


def test_same_day_close_fill_is_not_executable():
    with pytest.raises(lag.LookAheadError):
        lag.require_executable(lag.RULE_T0_CLOSE)
    assert lag.RULE_T1_CLOSE.usable_for_backtest is True
    with pytest.raises(lag.LookAheadError):
        lag.assert_disjoint_window(signal_last_used_offset=0, trade_offset=0, price_at="close")
    lag.assert_disjoint_window(signal_last_used_offset=0, trade_offset=1, price_at="open")

def test_cross_check_is_not_diluted_by_a_wide_panel():
    """5000 格里坏 1 格、且坏的那一格幅度很大：占比阈值放行，绝对破口口径必须拦下。"""
    idx = pd.date_range("2020-01-31", periods=30)
    # 121 只票 x 30 天 = 3509 个可比格子：一笔被丢掉的分红只破 2 格 = 0.06%，占比阈值看不见
    base = pd.DataFrame(100.0, index=idx, columns=["A"] * 1 + ["C%04d" % i for i in range(120)])
    a = base.copy()
    b = a.copy()
    b.loc[idx[10], "A"] = a.loc[idx[10], "A"] * 1.02      # A 的某一天差 2%：一笔分红被丢掉
    rep = PR.cross_check_returns(a, b, tol=1e-4)
    tot = rep[rep["code"] == "TOTAL"].iloc[0]
    assert float(tot["share_break"]) < 0.001, "占比确实被稀释了（这正是旧口径的问题）"
    assert int(tot["n_material"]) >= 1
    assert PR.is_clean(rep) is False, "大面板稀释掉了单个标的的数据错误 = 假干净"
    assert PR.is_clean(PR.cross_check_returns(a, a, tol=1e-4)) is True
    tiny = PR.cross_check_returns(a, a * 1.0 + 1e-9, tol=1e-4)   # 1e-9 级别的舍入噪声：允许
    assert PR.is_clean(tiny) is True
