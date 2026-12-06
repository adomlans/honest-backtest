"""L6 · 组合构造：从信号到"某一天的真实持仓"。

坑6 权重与收益的日期错位（最贵的一格）。w[t] 用 t 日收盘信息算出，
   而 r[t] 是 t-1 到 t 的收益。直接 w.mul(r).sum(axis=1) 就是拿今天的信号赚昨天的钱，
   动量类信号这样做的年化虚高能到十几个点。本模块把错位次数固定为一位，
   且这一位只由 lag.shift_rows 产生，别处写不出来。

另外三件必须处理的事：
- 权重要落到交易日（信息日 -> 交易日由 lag/LagRule 决定），不是信息日。
- 涨/跌停与停牌当日调不进调不出：把"想调但调不动"的权重记成偏离量，而不是假装成交。
- 缺收益（停牌/退市）怎么算收益是一个假设，不是技术细节：显式参数 + 报告里写清。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import lag


class PortfolioError(ValueError):
    pass


def quantile_weights(
    signal: pd.DataFrame,
    n_q: int = 5,
    direction: str = "long_short",
    higher_is_better: bool = True,
    min_names: int = 20,
) -> pd.DataFrame:
    """逐期分位组合权重。多头合计 +1，空头合计 -1（direction=long 时无空头）。

    只用当日截面信息，因此前缀不变。分位内等权：加权方案留给敏感性分析，不在这里顺手改。
    """
    if direction not in ("long", "long_short"):
        raise PortfolioError("direction 只能是 long 或 long_short")
    n_q = int(n_q)
    if n_q < 2:
        raise PortfolioError("n_q 至少为 2")
    s = signal if higher_is_better else -signal
    r = s.rank(axis=1, method="first")
    n = s.count(axis=1)
    k = (n // n_q).clip(lower=1) if hasattr(n, "clip") else n.apply(lambda x: max(int(x // n_q), 1))
    k = pd.Series(k).astype(int)
    have = s.notna().to_numpy()
    top = (r.gt(n - k, axis=0)).to_numpy() & have
    bot = (r.le(k, axis=0)).to_numpy() & have
    if (top & bot).any():
        raise PortfolioError("分位重叠：可投标的数少于 2*n_q，先把 n_q 降下来")
    w = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    w.iloc[:, :] = top.astype(float)
    cnt_l = pd.Series(top.sum(axis=1), index=signal.index).replace(0, np.nan)
    w = w.div(cnt_l, axis=0)
    if direction == "long_short":
        ws = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
        ws.iloc[:, :] = -bot.astype(float)
        cnt_s = pd.Series(bot.sum(axis=1), index=signal.index).replace(0, np.nan)
        w = w + ws.div(cnt_s, axis=0)
    w[n < int(min_names)] = np.nan
    return w


def weights_by_trade_date(w_info: pd.DataFrame, calendar, rule=lag.RULE_T1_OPEN) -> pd.DataFrame:
    """信息日索引 -> 交易日索引。信息日到交易日必须一一对应，撞车就报错。"""
    rule = lag.require_executable(rule)
    td = lag.trade_dates(w_info.index, calendar, rule)
    if pd.DatetimeIndex(td.values).duplicated().any():
        raise PortfolioError("多个信息日映射到同一交易日：调仓频率高于可交易日间隔，先降频")
    kept = td.index
    dropped = len(w_info.index) - len(kept)
    if dropped:
        w_info = w_info.loc[kept]
    out = w_info.copy()
    out.index = pd.DatetimeIndex(td.values)
    out.attrs["n_dropped_tail"] = int(dropped)
    return out


def align_weights_daily(w_trade: pd.DataFrame, daily_dates) -> pd.DataFrame:
    """把调仓日权重铺到每个交易日：只许 ffill（持仓延续），首日之前为空仓。"""
    d = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(daily_dates)))
    w = w_trade.reindex(w_trade.index.union(d)).sort_index().ffill().reindex(d)
    first = w_trade.index[0]
    w.loc[w.index < first] = 0.0
    return w.fillna(0.0)


def apply_realizability(w_target: pd.DataFrame, w_current_prev: pd.DataFrame, masks: dict | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把目标权重改成"真的能成交"的权重。

    加仓需要 can_buy，减仓需要 can_sell；调不动就维持原权重，差额计入偏离量。
    w_target / w_current_prev 都是 date x code（同一套日期、同一套列）。
    """
    if masks is None:
        return w_target, pd.DataFrame(0.0, index=w_target.index, columns=w_target.columns)
    can_b = masks["can_buy"].reindex(index=w_target.index, columns=w_target.columns).fillna(False)
    can_s = masks["can_sell"].reindex(index=w_target.index, columns=w_target.columns).fillna(False)
    prev = w_current_prev.reindex(index=w_target.index, columns=w_target.columns).fillna(0.0)
    tgt = w_target.fillna(0.0)
    want_up = tgt > prev
    want_dn = tgt < prev
    blocked = (want_up & ~can_b) | (want_dn & ~can_s)
    w_real = tgt.where(~blocked, prev)
    dev = (tgt - w_real).abs().sum(axis=1).to_frame("blocked_weight_abs")
    return w_real, dev


def portfolio_returns(
    w_daily: pd.DataFrame,
    ret: pd.DataFrame,
    assume_return_when_missing: float = 0.0,
    enforce: bool = True,
) -> pd.Series:
    """组合收益 = 上一交易日的持仓 x 当日收益。整个项目只有这一处对权重做位移。

    assume_return_when_missing：停牌/退市无报价时的收益假设。0 是常用但偏乐观的假设
    （停牌期间不涨不跌、退市不减值），所以把它做成参数并要求写进报告。
    """
    if enforce:
        lag.assert_monotonic_index(w_daily, "w_daily")
        lag.assert_monotonic_index(ret, "ret")
    if not w_daily.columns.equals(ret.columns):
        raise PortfolioError("w_daily 与 ret 列不一致：先统一到同一宇宙")
    w_lag = lag.shift_rows(w_daily, 1)
    r = ret.fillna(float(assume_return_when_missing))
    out = (w_lag * r).sum(axis=1)
    out.name = "port_ret"
    return out


def turnover(w: pd.DataFrame, one_way: bool = True, build_at_start: bool = True) -> pd.Series:
    """换手率。one_way=True 时是单边换手 = 0.5 x sum|dw|（与主流文献/成本模型口径一致）。"""
    prev = lag.shift_rows(w, 1)
    dw = (w - prev).abs().sum(axis=1)
    if build_at_start and len(w):
        dw.iloc[0] = float(w.iloc[0].abs().sum())
    t = 0.5 * dw if one_way else dw
    t.name = "turnover"
    return t
