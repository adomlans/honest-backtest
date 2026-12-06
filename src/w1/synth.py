"""测试夹具（SYNTHETIC）。只用于单元测试与前缀检测器自检。

铁律：任何进 reports/ 的实证数字都不许来自本模块。
report.py 里有机器执行的检查（SYNTH_MARK 与作用域），不是靠自觉。

夹具里刻意埋了真实数据本来就有的结构，否则测试等于自娱自乐：
- 中途退市的票（退市前最后一日计提大幅亏损，而不是"凭空消失"）
- 停牌日（价格不动 + 成交量 0）、一字涨停日（收盘正好贴在涨停下限）
- 财务报告期与公告日不一致，且有的晚披露几百天（用来测陈旧度过滤）
- 行业分类在某一天发生重分类（用今日分类回溯就会错）
- 动量信号被造进收益里（k_mom 元数据），这样"因子有效"的断言才有内容可测
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import Calendar
from . import prices as PRICES

SYNTH_MARK = "SYNTHETIC-CLIP"


def _months_blocks(dates: pd.DatetimeIndex):
    per = dates.to_period("M")
    blocks = []
    for p in pd.unique(per):
        idx = np.where(per == p)[0]
        blocks.append((p, idx))
    return blocks


def _planted_returns(dates, codes, rng, vol_daily=0.018, mom_k=0.0009):
    """按月推进：每个月的下月期望收益 = 板块漂移 + k x 过去6个月动量的横截面 z 值。

    先算出"真实"动量再影响下一段收益，这是因果方向，不是把未来贴到过去。
    """
    n_dates, n_codes = len(dates), len(codes)
    ret = np.zeros((n_dates, n_codes))
    drift = rng.normal(0.0002, 0.0004, n_codes)
    idio = rng.normal(0.0, vol_daily, size=(n_dates, n_codes))
    level = np.ones(n_codes)
    levels = [np.ones(n_codes)]
    for bi, (_p, rows) in enumerate(_months_blocks(dates)):
        if bi >= 7:
            r6 = levels[-1] / levels[-7] - 1.0
            z = (r6 - r6.mean()) / (r6.std() + 1e-12)
            mu = drift + mom_k * z
        else:
            mu = drift
        ret[rows] = mu[None, :] + idio[rows]
        level = level * np.prod(1.0 + ret[rows], axis=0)
        levels.append(level.copy())
    return ret, {"vol_daily": vol_daily, "mom_k": mom_k}


def _halt_days(dates, codes, rng, share=0.010):
    """停牌：整段连续停牌（真实数据里停牌是按周的，不是按日撒盐）。"""
    n_dates, n_codes = len(dates), len(codes)
    halt = np.zeros((n_dates, n_codes), dtype=bool)
    n_events = max(3, int(share * n_codes))
    for c in rng.choice(n_codes, size=n_events, replace=False):
        for _ in range(rng.integers(1, 3)):
            st = int(rng.integers(10, max(11, n_dates - 30)))
            ln = int(rng.integers(5, 20))
            halt[st:min(st + ln, n_dates), c] = True
    return halt


def _limit_up_days(dates, codes, rng, share=0.004):
    n_dates, n_codes = len(dates), len(codes)
    lim = np.zeros((n_dates, n_codes), dtype=bool)
    n_ev = int(share * n_dates * n_codes)
    rows = rng.integers(1, n_dates, size=n_ev)
    cols = rng.integers(0, n_codes, size=n_ev)
    lim[rows, cols] = True
    return lim

def make_panel(
    n_dates: int = 520,
    n_codes: int = 90,
    seed: int = 0,
    n_delist: int = 8,
    n_late_list: int = 10,
    n_div: int = 140,
    mom_k: float = 0.0009,
    delist_recovery: float = 0.30,
) -> dict:
    """造一个"脏"的日度面板。返回 dict，直接作为 PrefixChecker 的 panel。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", periods=int(n_dates), freq="B")
    codes = pd.Index(["S%03d" % i for i in range(int(n_codes))])
    ret, planted = _planted_returns(dates, codes, rng, mom_k=mom_k)

    halt = _halt_days(dates, codes, rng)
    ret[halt] = 0.0                                   # 停牌期间价格不动
    lim = _limit_up_days(dates, codes, rng)
    ret[lim] = 0.10                                    # 一字涨停：收盘正好贴在涨停价

    div = np.zeros((len(dates), len(codes)))
    for _ in range(int(n_div)):
        c = int(rng.integers(0, len(codes)))
        d = int(rng.integers(20, len(dates)))
        div[d, c] += float(np.round(rng.uniform(0.1, 0.9), 2))

    # 由总收益反推裸价：P_t = P_{t-1} x (1 + r_total,t) - 每股现金红利
    close = np.zeros((len(dates), len(codes)))
    close[0] = np.round(rng.uniform(6, 40, len(codes)), 2)
    for t in range(1, len(dates)):
        close[t] = close[t - 1] * (1.0 + ret[t]) - div[t]
    close = np.maximum(close, 0.5)

    list_off = np.zeros(len(codes), dtype=int)
    late = rng.choice(len(codes), size=int(n_late_list), replace=False)
    list_off[late] = rng.integers(int(n_dates * 0.25), int(n_dates * 0.70), size=int(n_late_list))
    last_valid = np.full(len(codes), len(dates) - 1, dtype=int)
    del_pool = np.setdiff1d(np.arange(len(codes)), late)
    del_idx = rng.choice(del_pool, size=int(n_delist), replace=False)
    last_valid[del_idx] = rng.integers(int(n_dates * 0.35), int(n_dates * 0.90), size=int(n_delist))

    raw = close.copy()
    for c in del_idx:                                  # 退市不是消失：最后一日按回收率计提亏损
        lv = int(last_valid[c])
        raw[lv, c] = raw[lv - 1, c] * float(delist_recovery)
    C = np.full((len(dates), len(codes)), np.nan)
    for c in range(len(codes)):
        s, e = int(list_off[c]), int(last_valid[c])
        C[s : e + 1, c] = raw[s : e + 1, c]
    close_df = pd.DataFrame(C, index=dates, columns=codes)

    vol = np.exp(rng.normal(16.0, 1.2, size=(len(dates), len(codes))))
    vol = np.where(halt, 0.0, vol)
    vol = np.where(np.isnan(C), np.nan, vol)
    volume = pd.DataFrame(vol, index=dates, columns=codes)

    div_df = pd.DataFrame(np.where(np.isnan(C), 0.0, div), index=dates, columns=codes)
    tr = PRICES.total_return_index(close_df, events={"cash_div": div_df})
    hfq = PRICES.backward_adjusted_close(close_df, tr)
    qfq = tr.mul(close_df.ffill().iloc[-1] / tr.ffill().iloc[-1])      # 锚在最后一日 = 前复权

    shares = rng.uniform(2e8, 4e9, size=len(codes))
    market_cap = close_df * pd.Series(shares, index=codes) * 1.0
    adv = (close_df * volume).rolling(20, min_periods=5).mean()

    meta = dict(planted)
    meta.update(
        {
            SYNTH_MARK: True,
            "n_delist": int(n_delist),
            "n_late_list": int(n_late_list),
            "delist_recovery": float(delist_recovery),
            "n_div_events": int(n_div),
            "n_limit_up_days": int(lim.sum()),
            "n_halt_days": int(halt.sum()),
        }
    )
    return {
        "close": close_df,
        "volume": volume,
        "tr": tr,
        "hfq": hfq,
        "qfq": qfq,
        "cash_div": div_df,
        "market_cap": market_cap,
        "adv": adv,
        "_meta": meta,
        "_dates": dates,
        "_codes": codes,
        "_list_off": list_off,
        "_last_valid": last_valid,
        "_del_idx": del_idx,
        "_rng": rng,
    }

INDUSTRIES = ["银行", "电子", "医药", "机械", "化工", "地产", "食品饮料", "军工", "计算机", "公用"]
BOARDS = ["主板", "创业板", "科创板"]


def make_membership(panel: dict, board_probs=(0.70, 0.20, 0.10)) -> pd.DataFrame:
    dates, codes = panel["_dates"], panel["_codes"]
    list_off, last_valid, del_idx = panel["_list_off"], panel["_last_valid"], set(int(x) for x in panel["_del_idx"])
    rng = np.random.default_rng(11)
    board = rng.choice(len(BOARDS), size=len(codes), p=np.array(board_probs) / np.sum(board_probs))
    rows = []
    for i, code in enumerate(codes):
        rows.append(
            {
                "code": code,
                "list_date": dates[int(list_off[i])],
                "delist_date": dates[int(last_valid[i])] if i in del_idx else pd.NaT,
                "board": BOARDS[int(board[i])],
            }
        )
    return pd.DataFrame(rows)


def make_industry(panel: dict, reclass_frac: float = 0.25, seed: int = 2, n_reclass: int = 3) -> pd.DataFrame:
    """date x code 的行业表，样本内多次重分类。

    只改一次的话，"用今日行业回溯中性化"这个坑在样本后半段是不可见的（后半段的今日分类
    恰好就等于当期分类），前缀检测自然抓不到。真实的行业分类每年都会动，所以这里
    在样本的 25% / 45% / 70% 三处各改一批，任何一个历史时点都和终点不完全一致。
    """
    rng = np.random.default_rng(seed)
    dates, codes = panel["_dates"], panel["_codes"]
    ind0 = rng.choice(INDUSTRIES, size=len(codes))
    frame = pd.DataFrame(np.tile(ind0, (len(dates), 1)), index=dates, columns=codes, dtype=object)
    cuts = [int(len(dates) * f) for f in (0.25, 0.45, 0.70)][: max(0, int(n_reclass))]
    when = []
    for cut in cuts:
        pool = rng.choice(len(codes), size=len(codes), replace=False)[: max(1, int(len(codes) * reclass_frac))]
        frame.iloc[cut:, pool] = rng.choice(INDUSTRIES, size=len(pool))
        when.append(dates[cut])
    frame.attrs["reclass_dates"] = when
    return frame


def make_fundamentals(
    panel: dict,
    lag_lo: int = 55,
    lag_hi: int = 200,
    late_share: float = 0.06,
    late_lag_days: int = 640,
    missing_share: float = 0.03,
    seed: int = 1,
) -> pd.DataFrame:
    """年报长表：报告期末 period_end 与公告日 avail_date 不一致，且有晚披露与缺报。

    有晚披露（>max_stale_days）才谈得上"陈旧度过滤"；有缺报才谈得上覆盖率。
    """
    rng = np.random.default_rng(seed)
    dates, codes = panel["_dates"], panel["_codes"]
    y0, y1 = dates[0].year - 2, dates[-1].year
    rows = []
    for code in codes:
        mc = panel["market_cap"][code].dropna()
        if len(mc) == 0:
            continue
        bv = float(mc.iloc[0]) * float(rng.uniform(0.3, 1.2))
        for year in range(y0, y1 + 1):
            if rng.random() < missing_share:
                continue
            lag = int(rng.integers(lag_lo, lag_hi))
            if rng.random() < late_share:
                lag = int(late_lag_days)
            bv = bv * (1.0 + float(rng.normal(0.06, 0.06)))
            pe = pd.Timestamp(year=year, month=12, day=31)
            rows.append(
                {
                    "code": code,
                    "period_end": pe,
                    "avail_date": pe + pd.Timedelta(days=lag),
                    "book_value": bv,
                }
            )
    return pd.DataFrame(rows)


def make_full_panel(**kw) -> dict:
    """日度面板 + 宇宙表 + 行业表 + 财务长表 + 日历：PrefixChecker 与全部单测的输入。"""
    p = make_panel(**kw)
    p["membership"] = make_membership(p)
    p["industry"] = make_industry(p)
    p["fundamentals"] = make_fundamentals(p)
    p["calendar"] = Calendar(p["_dates"], "synth")
    return p


def month_ends(panel: dict) -> pd.DatetimeIndex:
    """从日历现推月末，不放进 panel：放进去就等于给流水线一张"未来调仓日"清单。"""
    return panel["calendar"].month_ends()
