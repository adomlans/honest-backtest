"""L1 · 交易日历：所有"上一个/下一个交易日""最近可得"的定义都收在这里。

为什么需要独立的日历对象：
- "最近可知的值"(as-of backward) 与"下一交易日"(forward) 是两类完全不同的对齐。
  用 reindex/shift 手搓最容易出的错就是把 forward 当成 backward 用（或反过来）。
- 前缀不变性检测要能切日历（slice(t)），所以日历必须是对象，不是一列日期。
- 停牌、退市、长假会让"按行号 shift(1)"与"按日历偏移 1 个交易日"给出不同答案，
  而只有后者是对的。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def asof_positions(cal_days: np.ndarray, targets) -> np.ndarray:
    """对每个 target 返回"最后一个 <= target 的交易日"下标；没有则 -1。"""
    t = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(targets))).values
    pos = np.searchsorted(cal_days, t, side="right") - 1
    pos[np.isnat(t)] = -1
    return pos


class Calendar:
    """一个市场的交易日序列。所有对齐都基于它，而不是自然日或行号。"""

    def __init__(self, days, name: str = "") -> None:
        d = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(days))).normalize().unique()
        if len(d) == 0:
            raise ValueError("空日历")
        self.name = name
        self.days = d.sort_values()

    def __len__(self) -> int:
        return len(self.days)

    def __repr__(self) -> str:
        return "Calendar(%s, n=%d, %s..%s)" % (
            self.name or "cal", len(self.days), self.days[0].date(), self.days[-1].date(),
        )

    def slice(self, end) -> "Calendar":
        """前缀日历：只保留 <= end 的交易日。前缀不变性检测靠它。"""
        return Calendar(self.days[self.days <= pd.Timestamp(end)], (self.name + "_le" + str(pd.Timestamp(end).date())))

    def positions(self, targets) -> np.ndarray:
        return asof_positions(self.days.values, targets)

    def asof(self, targets) -> pd.DatetimeIndex:
        """最后一个 <= target 的交易日（target 非交易日则往前找）。"""
        pos = self.positions(targets)
        vals = np.full(len(pos), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        ok = pos >= 0
        if ok.any():
            vals[ok] = self.days.values.take(pos[ok])
        return pd.DatetimeIndex(vals)

    def next_days(self, targets, n: int = 1) -> pd.DatetimeIndex:
        """target 之后第 n 个交易日；越过日历末尾给 NaT（不许静默截断或末值顶替）。"""
        n = int(n)
        if n < 0:
            raise ValueError("next_days 的 n 不能为负（往过去请改用 asof）")
        pos = self.positions(targets)
        tgt = pos + n
        ok = (pos >= 0) & (tgt < len(self.days))
        out = np.full(len(pos), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        good = np.where(ok)[0]
        if len(good):
            out[good] = self.days.values.take(tgt[good])
        return pd.DatetimeIndex(out)

    def is_trading_day(self, targets) -> np.ndarray:
        a = self.asof(targets)
        t = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(targets))).normalize()
        return np.asarray(a) == np.asarray(t)

    def window_available(self, targets, n_back: int) -> np.ndarray:
        """target 之前（含）是否有足够 n_back+1 个交易日历史。缺历史的样本要显式剔除。"""
        return self.positions(targets) >= int(n_back)

    def month_ends(self) -> pd.DatetimeIndex:
        """每月最后一个交易日（不是自然月末）。"""
        s = pd.Series(self.days, index=self.days.to_period("M"))
        return pd.DatetimeIndex(s.groupby(level=0).last().sort_index().values)

    def gaps(self, top: int = 5) -> pd.DataFrame:
        """日历上最大的几个间隔：长假正常，异常间隔通常意味着日历源缺了一段。"""
        prev, nxt = self.days[:-1], self.days[1:]
        df = pd.DataFrame({"from_day": prev, "to_day": nxt, "gap_calendar_days": (nxt.normalize() - prev.normalize()).days})
        return df.sort_values("gap_calendar_days", ascending=False).head(int(top)).reset_index(drop=True)

    def coverage_vs(self, other_dates, label: str = "对照日历") -> pd.DataFrame:
        """与另一套日历（如 KF 的日期）比覆盖：日期口径不一致是相关系数上不去的第一嫌疑。"""
        a = set(self.days.normalize())
        b = set(pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(other_dates))).normalize())
        return pd.DataFrame(
            [
                {"项": "mine n", "值": len(a)},
                {"项": label + " n", "值": len(b)},
                {"项": "只在 mine", "值": len(a - b)},
                {"项": "只在 " + label, "值": len(b - a)},
                {"项": "交集 n", "值": len(a & b)},
            ]
        )


def last_known(values: pd.DataFrame, target_dates) -> pd.DataFrame:
    """把"按可得日记录"的宽表按 as-of backward 铺到目标日（只用过去，前缀不变）。

    用途：财务数据按公告日落地，要铺到每一个交易日。
    禁止用 bfill / interpolate(method='bfill')：那是把未来搬回今天。
    """
    t = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(target_dates)))
    idx = values.index.union(t)
    return values.reindex(idx).ffill().reindex(t)


def month_end_dates(dates) -> pd.DatetimeIndex:
    return Calendar(dates).month_ends()


def to_month(dates) -> pd.PeriodIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates))).to_period("M")


def years(dates) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates))).year.values
