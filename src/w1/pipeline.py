"""P0 · 参考流水线：把 w1 各层接成一条可复现的链。

同一套代码先在 Ken French 数据上对齐官方因子，再原封不动跑 A 股。
这不是"复用代码"的洁癖：换数据不换代码，代码里若藏着前视，两个数据集都会露馅，
而只跑单一数据集时你分不清是数据的问题还是代码的问题。

约定（整个项目一致）：
- build_* 输出的索引一律是**信息日**（月末收盘后的那个交易日），列是因子名。
  信息日 -> 交易日的映射只发生在 weights_by_trade_date，由 LagRule 控制。
- build_* 必须前缀不变。违反就会被 prefixcheck 抓住，这是设计目标而不是事故。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import factors as F
from . import lag
from . import portfolio as PF
from . import prices as PRICES
from . import universe as UN


@dataclasses.dataclass(frozen=True)
class CharacterConfig:
    mom_lookback: int = 6
    mom_skip: int = 1
    max_stale_days: int | None = 545
    winsor: tuple = (0.01, 0.99)
    n_q: int = 5
    rule: lag.LagRule = lag.RULE_T1_CLOSE
    min_names: int = 20
    min_universe: int = 30


def wide_fields(fields: dict, index=None, columns=None) -> pd.DataFrame:
    """dict[因子名 -> 宽表(信息日 x 标的)] -> 一张 MultiIndex 列宽表。

    列 = (field, code) 两层。前缀检测器要在同一张表上同时比所有因子，
    不一致时列名直接暴露是哪个因子哪个标的，比"某个因子第几行错了"好定位。
    """
    names = list(fields)
    first = fields[names[0]]
    idx = first.index if index is None else pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(index)))
    cols = first.columns if columns is None else pd.Index(columns)
    arr = np.concatenate(
        [fields[n].reindex(index=idx, columns=cols).to_numpy(dtype=float) for n in names], axis=1
    )
    out = pd.DataFrame(
        arr, index=idx, columns=pd.MultiIndex.from_product([names, cols], names=["field", "code"])
    )
    return out


def _month_ctx(panel: dict, cfg: CharacterConfig):
    cal = panel["calendar"]
    me = cal.month_ends()
    tr_m = panel["tr"].reindex(me)
    mc_m = panel["market_cap"].reindex(me)
    return cal, me, tr_m, mc_m


def build_characters(panel: dict, cfg: CharacterConfig | None = None) -> pd.DataFrame:
    """诚实版特征。逐期横截面、按公告日取财务、行业用当期分类、成交假设可执行。

    输出列：
      mom_raw / bm_raw / size_raw        原始特征（未缩尾未中性化）
      mom / bm                           缩尾 + 对市值与行业中性化后的可用信号
      n_book_avail                       当期有账面权益的标的数（覆盖率线索）
    """
    cfg = cfg or CharacterConfig()
    _cal, me, tr_m, mc_m = _month_ctx(panel, cfg)
    lag.require_executable(cfg.rule)
    mom = F.momentum(tr_m, lookback=cfg.mom_lookback, skip=cfg.mom_skip, rule=cfg.rule, enforce=True)
    book, avail, _rep = F.pit_wide(
        panel["fundamentals"], me, "book_value", max_stale_days=cfg.max_stale_days, what="合成账面权益"
    )
    F.assert_no_future_vintage(avail, me)
    bm = F.book_to_market(book, mc_m)
    size = np.log(mc_m.where(mc_m > 0))
    ind_m = panel["industry"].reindex(me)
    size_nb = F.zscore_by_date(size)
    out = wide_fields(
        {
            "mom_raw": mom,
            "bm_raw": bm,
            "size_raw": size,
            "mom": F.neutralize_by_date(
                F.winsorize_by_date(mom, *cfg.winsor), size=size_nb, industry=ind_m, min_n=cfg.min_names
            ),
            "bm": F.neutralize_by_date(
                F.winsorize_by_date(bm, *cfg.winsor), size=size_nb, industry=ind_m, min_n=cfg.min_names
            ),
        },
        index=me,
    )
    return out


def build_weights(panel: dict, cfg: CharacterConfig | None = None, signal: str = "mom") -> pd.DataFrame:
    """信息日 -> 分位组合目标权重（多头 +1 / 空头 -1）。"""
    cfg = cfg or CharacterConfig()
    chars = build_characters(panel, cfg)
    cal, _me, _tr_m, mc_m = _month_ctx(panel, cfg)
    uni = UN.tradable_universe(
        chars.index,
        chars[signal].columns,
        panel["membership"],
        masks=None,
        min_history_days=60,
        exclude_first_n_days=15,
        history_dates=panel["calendar"].days,
    )
    sig = chars[signal].where(uni)
    w = PF.quantile_weights(sig, n_q=cfg.n_q, direction="long_short", min_names=cfg.min_universe)
    return w


def build_masks(panel: dict) -> dict:
    """可成交性掩码（日度）。参考价用除权除息参考价，不是裸前收。"""
    close = panel["close"]
    ref = PRICES.ex_reference_close(close.shift(1), cash_div=panel.get("cash_div"))
    board = panel["membership"].set_index("code")["board"] if "membership" in panel else None
    return PRICES.tradability(close, ref, volume=panel.get("volume"), board=board)


def run_backtest(panel: dict, cfg: CharacterConfig | None = None, signal: str = "mom", use_realizability: bool = True) -> dict:
    """特征 -> 目标权重 -> 交易日权重 -> 可成交权重 -> 组合收益 + 换手。"""
    cfg = cfg or CharacterConfig()
    daily = panel["calendar"].days
    w_info = build_weights(panel, cfg, signal=signal)
    w_trade = PF.weights_by_trade_date(w_info, panel["calendar"], cfg.rule)
    masks = build_masks(panel)
    if use_realizability:
        tgt_daily = PF.align_weights_daily(w_trade, daily)
        prev_daily = lag.shift_rows(tgt_daily, 1).fillna(0.0)
        w_real_daily, dev = PF.apply_realizability(tgt_daily, prev_daily, masks)
        # 只在调仓日替换：其余日子沿用已实现的持仓（调不动就一直带着）
        is_reb = pd.Series(False, index=daily)
        is_reb.loc[w_trade.index.intersection(daily)] = True
        w_daily = pd.DataFrame(0.0, index=daily, columns=w_info.columns)
        cur = pd.Series(0.0, index=w_info.columns)
        dev_rows = []
        for d in daily:
            if bool(is_reb.loc[d]):
                wrow = w_real_daily.loc[d]
                dev_rows.append({"date": d, "blocked": float((tgt_daily.loc[d] - wrow).abs().sum())})
                cur = wrow
            w_daily.loc[d] = cur.values
    else:
        w_daily = PF.align_weights_daily(w_trade, daily)
        dev_rows = []
    ret = PRICES.tr_returns(panel["tr"])
    r = PF.portfolio_returns(w_daily, ret)
    to = PF.turnover(PF.align_weights_daily(w_trade, daily))
    return {
        "chars": build_characters(panel, cfg),
        "w_info": w_info,
        "w_trade": w_trade,
        "w_daily": w_daily,
        "ret": r,
        "turnover": to,
        "blocked": pd.DataFrame(dev_rows),
        "masks": masks,
    }
