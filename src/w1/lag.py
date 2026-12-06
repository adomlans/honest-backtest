"""L2 · 时点规则的唯一来源：全工程只许在这里出现 shift / lag / 日期偏移。

回测里绝大多数致命错误是"用了当时还不知道的信息"，而它在代码里的表现形式非常朴素：
某个地方多 shift 了一位，或者把"报告期"当成了"已知日"。
把时点规则收拢到一个文件，评审只需要读这一个文件。

三条铁律
1. 信息日(info date) 与 交易日(trade date) 永远成对出现，不许混用同一个日期。
2. 信号窗口与持仓窗口不许重叠：t 日收盘算出的信号，最早只能用 t+1 日的价格成交。
   用 t 日收盘价建仓需要在收盘前下单，而那一刻你并不知道 t 日收盘价。
3. 财务/宏观数据的已知日是公告日（披露日），不是报告期末。本模块不猜滞后天数：
   没有公告日的数据一律丢弃，不许"统一往后挪 120 天"糊过去。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FORBIDDEN_LAG_GUESS = (
    "不许硬编码财务数据滞后天数（例如统一 shift 120 天 / shift(4) 个季度）。"
    "要么由数据源给出真实公告日，要么丢弃该样本并把损失计入覆盖率报告。"
)


class LookAheadError(RuntimeError):
    """检测到"使用了当时还不知道的信息"或"不可执行的成交假设"。"""

@dataclass(frozen=True)
class LagRule:
    name: str
    trade_offset: int
    price_at: str
    usable_for_backtest: bool = True

    def __post_init__(self) -> None:
        if self.price_at not in ("open", "close"):
            raise ValueError("price_at 只能是 open 或 close")
        if int(self.trade_offset) != self.trade_offset:
            raise ValueError("trade_offset 必须是整数个交易日")
        if self.trade_offset < 0:
            raise ValueError("trade_offset 不能为负：不能在过去成交")


RULE_T1_OPEN = LagRule("信息日收盘出信号 -> 次一交易日开盘成交（默认）", 1, "open")
RULE_T1_CLOSE = LagRule("信息日收盘出信号 -> 次一交易日收盘成交", 1, "close")
RULE_T0_CLOSE = LagRule("当日收盘成交（不可执行，仅用于诊断泄漏）", 0, "close", False)


def require_executable(rule: LagRule) -> LagRule:
    if not rule.usable_for_backtest:
        raise LookAheadError(
            "不可执行的成交假设：" + rule.name
            + "。用 t 日收盘价建仓需要在收盘前下单，而那一刻 t 日收盘价还不存在。"
        )
    return rule


def shift_rows(obj, n: int):
    """全工程唯一的 shift 出口，只许向过去（n>=0）。"""
    n = int(n)
    if n < 0:
        raise LookAheadError(
            "shift_rows 只许向过去（n>=0），收到 n=" + str(n) + "：负数 shift 就是把未来搬到今天。"
        )
    return obj.shift(n)


def assert_monotonic_index(obj, name: str = "frame") -> None:
    idx = obj.index if hasattr(obj, "index") else obj
    if not idx.is_monotonic_increasing:
        raise LookAheadError(name + " 索引未递增：所有 as-of / ffill 对齐都会错位")
    if idx.has_duplicates:
        raise LookAheadError(name + " 索引有重复：ffill 会静默取到错误的一天")


def as_pd_dates(dates) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Index(dates)))

def trade_dates(info_dates, calendar, rule: LagRule = RULE_T1_OPEN, drop_tail: bool = True) -> pd.Series:
    """信息日 -> 可交易日（信息日之后第 trade_offset 个交易日）。索引=信息日。

    样本尾巴上的信号找不到成交日：默认整条丢弃并记下条数（attrs["n_dropped_tail"]）。
    drop_tail=False 时改成报错，用来在测试里证明这道门真的存在。
    """
    info = as_pd_dates(info_dates)
    td = pd.DatetimeIndex(np.asarray(calendar.next_days(info, rule.trade_offset)))
    if bool(td.isna().any()) and not drop_tail:
        assert_signal_precedes_trade(info, td, rule)
    keep = ~np.asarray(td.isna())
    out = pd.Series(td[keep], index=info[keep], name="trade_date")
    out.attrs["n_dropped_tail"] = int((~keep).sum())
    assert_signal_precedes_trade(out.index, out.to_numpy(), rule)
    return out


def assert_signal_precedes_trade(info_dates, trade_date_values, rule: LagRule) -> None:
    info = as_pd_dates(info_dates)
    if len(info) == 0:
        return
    td = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(trade_date_values)).values))
    missing = int(td.isna().sum())
    if missing:
        raise LookAheadError(
            "有 " + str(missing) + " 个信号在日历上找不到成交日（样本尾巴）。"
            "尾巴信号必须整条丢弃，不许用 NaN 或末值顶替——那会让最后一期收益虚高或虚低。"
        )
    if rule.price_at == "close":
        bad = int((td <= info).sum())
        why = "收盘成交必须严格晚于信息日，否则等于用尚未产生的价格成交"
    else:
        bad = int((td < info).sum())
        why = "开盘成交可以落在信息日当天，但那样信号只能用更早的收盘价（见 assert_disjoint_window）"
    if bad:
        raise LookAheadError("有 " + str(bad) + " 个信号的成交日不满足时点要求。" + why)


def assert_disjoint_window(*, signal_last_used_offset: int, trade_offset: int, price_at: str = "open", what: str = "信号") -> None:
    """信号窗口的最后一根 K 线与成交时点不许重叠。

    signal_last_used_offset: 信号用到的最后一根 K 线相对信息日的偏移
        （用 t 日收盘价算信号 = 0；只用 t-1 及更早 = -1）。
    trade_offset: 成交日相对信息日的偏移。要求 trade_offset > signal_last_used_offset，
    因为 t 日收盘价在 t 日开盘之前并不存在（open 与 close 两种成交都同一条件）。
    """
    if int(trade_offset) <= int(signal_last_used_offset):
        raise LookAheadError(
            what + "窗口与持仓窗口重叠：信号用到偏移 "
            + str(signal_last_used_offset) + " 的收盘价，却在偏移 "
            + str(trade_offset) + " 以" + ("开盘" if price_at == "open" else "收盘") + "价成交。"
            "典型症状：动量 skip=0，把成交日自己的收益算进了动量，同期噪声会把收益推高。"
        )


def require_announce_date(df: pd.DataFrame, col: str = "avail_date", what: str = "财务数据") -> pd.DataFrame:
    """没有公告日就不许用。宁可丢样本，不许猜。"""
    if col not in df.columns:
        raise LookAheadError(what + " 缺少公告日列 " + col + "。" + FORBIDDEN_LAG_GUESS)
    s = pd.to_datetime(df[col], errors="coerce")
    n_bad = int(s.isna().sum())
    if n_bad:
        raise LookAheadError(
            what + " 有 " + str(n_bad) + " 行（" + format(n_bad / max(len(df), 1), ".1%")
            + "）缺公告日，这些行必须剔除，不许用报告期末或猜测滞后顶替。"
        )
    return df
