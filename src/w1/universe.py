"""L4 · 宇宙（universe）：谁有资格进入某一天的样本。

坑5 幸存者偏差。用“今天还在的票”当历史宇宙，等于自动剔除全部退市股——
   而退市股退市前的收益分布极端，动量/小市值策略的账面收益里有相当一块就是它们贡献的。
对策（写死成函数，不靠自觉）：
- 宇宙由“上市/退市日期”表逐日重建（point-in-time），不接受当前快照。
- 必须报告：窗口内新上市数、中途消失数、“最后一根 K 线不在样本末”的标的数（退市探测器）。
- 结果必须给两组：剔除中途消失者 vs 保留，并报差额。差额本身就是结论的一部分。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class UniverseError(ValueError):
    pass


def normalize_membership(membership: pd.DataFrame) -> pd.DataFrame:
    m = membership.copy()
    for col in ("code", "list_date"):
        if col not in m.columns:
            raise UniverseError("membership 缺少列 " + col)
    if "delist_date" not in m.columns:
        raise UniverseError(
            "membership 没有 delist_date 列：这说明宇宙来自今日在市快照，幸存者偏差无法处理。"
            "要么补退市表，要么在报告首页写明本结果含幸存者偏差，不许默默做下去。"
        )
    m["list_date"] = pd.to_datetime(m["list_date"], errors="coerce")
    m["delist_date"] = pd.to_datetime(m["delist_date"], errors="coerce")
    if m["list_date"].isna().any():
        raise UniverseError("有 " + str(int(m["list_date"].isna().sum())) + " 条记录缺上市日：逐条补齐或剔除")
    dup = int(m["code"].duplicated().sum())
    if dup:
        raise UniverseError("有 " + str(dup) + " 个 code 出现多次：需要 (code, 上市事件) 唯一，"
                            "借壳重新上市要按事件拆成多行")
    return m


def listed_mask_wide(membership: pd.DataFrame, dates, codes=None) -> pd.DataFrame:
    """point-in-time 在市掩码：list_date <= d <= delist_date（delist_date 视作最后可交易日）。"""
    m = normalize_membership(membership).set_index("code")
    dates = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates)))
    codes = pd.Index(codes) if codes is not None else m.index
    m = m.reindex(codes)
    known = m["list_date"].notna().values
    ld = m["list_date"].fillna(pd.Timestamp("2262-01-01")).values
    dd = m["delist_date"].fillna(pd.Timestamp("2262-01-01")).values
    d = dates.values[:, None]
    mask = (d >= ld[None, :]) & (d <= dd[None, :])
    out = pd.DataFrame(mask, index=dates, columns=codes)
    out.loc[:, ~known] = False
    return out


def assert_not_snapshot(membership: pd.DataFrame, min_delist_obs: int = 1) -> None:
    m = normalize_membership(membership)
    n = int(m["delist_date"].notna().sum())
    if n < min_delist_obs:
        raise UniverseError("membership 里没有任何退市记录（delist_date 全空）：宇宙来自今日快照。")


def count_vanishing(close: pd.DataFrame, tol_days: int = 5) -> pd.DataFrame:
    """退市/数据消失探测器：最后一根有效 K 线远早于样本末的标的。"""
    last = pd.to_datetime(pd.Series(close.apply(lambda s: s.last_valid_index())))
    end = close.index[-1]
    out = pd.DataFrame({"last_price_date": last, "days_before_end": (end - last).dt.days})
    out["vanished"] = out["days_before_end"] > int(tol_days)
    return out

def survivorship_report(membership: pd.DataFrame, close: pd.DataFrame, tol_days: int = 5) -> pd.DataFrame:
    """把幸存者偏差变成一组可核对的数字，而不是写在注释里的一句话。"""
    m = normalize_membership(membership)
    start, end = close.index[0], close.index[-1]
    dd = m["delist_date"].fillna(pd.Timestamp("2262-01-01"))
    in_window = m[(m["list_date"] <= end) & (dd >= start)]
    delisted_in = in_window[in_window["delist_date"].notna() & (in_window["delist_date"] <= end)]
    first_obs = pd.to_datetime(pd.Series(close.apply(lambda s: s.first_valid_index())))
    van = count_vanishing(close, tol_days)
    rows = [
        ("窗口内曾上市标的数", int(len(in_window))),
        ("窗口内已退市标的数", int(len(delisted_in))),
        ("最后一根K线不在样本末的标的数（中途消失）", int(van["vanished"].sum())),
        ("面板中不在 membership 里的标的数", int((~close.columns.isin(m["code"])).sum())),
        ("面板中不在 membership 且已消失的标的数", int(van.loc[~van.index.isin(m["code"]), "vanished"].sum())),
        ("样本中途才出现且有价格的标的数（次新）", int((first_obs > start + pd.Timedelta(days=180)).sum())),
        ("面板标的数", int(close.shape[1])),
        ("面板交易日数", int(close.shape[0])),
    ]
    return pd.DataFrame([{"项": k, "值": v} for k, v in rows])


def tradable_universe(
    dates,
    codes,
    membership: pd.DataFrame,
    masks: dict | None = None,
    min_history_days: int = 120,
    exclude_first_n_days: int = 15,
    market_cap: pd.DataFrame | None = None,
    min_cap_value: float | None = None,
    min_cap_rank: int | None = None,
    history_dates=None,
) -> pd.DataFrame:
    """某一天的可选集：在市 & 过了次新期 & 有足够历史 &（可选）剔小市值尾部 &（可选）可成交。

    min_history_days 用的是“在市天数”（listed_mask 的累计和），不是“数据行数”：
    停牌期不计入历史，避免把一个停牌两年的票当成有历史。
    """
    dates = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates)))
    codes = pd.Index(codes)
    lm = listed_mask_wide(membership, dates, codes)
    m = normalize_membership(membership).set_index("code").reindex(codes)
    ld = m["list_date"].fillna(pd.Timestamp("2262-01-01")).values
    age = (dates.values[:, None] - ld[None, :]) / np.timedelta64(1, "D")
    mask = lm & pd.DataFrame(age >= float(exclude_first_n_days), index=dates, columns=codes)
    if min_history_days > 0:
        if history_dates is None:
            # 没有日线日历可用时退化为"在市自然日年龄"：口径不同，报告里必须写明是哪一种
            mask = mask & pd.DataFrame(age >= float(min_history_days), index=dates, columns=codes)
            mask.attrs["history_basis"] = "listed_calendar_days(no history_dates given)"
        else:
            hd = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(history_dates)))
            n_in = listed_mask_wide(membership, hd, codes).cumsum()
            n_in = n_in.reindex(hd.union(dates), method="ffill").reindex(dates).fillna(0)
            mask = mask & (n_in >= int(min_history_days))
            mask.attrs["history_basis"] = "listed_trading_days"
        mask.attrs["min_history_days"] = int(min_history_days)
    if masks is not None:
        mask = mask & masks["can_buy"].reindex(index=dates, columns=codes).fillna(False)
    if market_cap is not None and min_cap_value is not None:
        mc = market_cap.reindex(index=dates, columns=codes)
        mask = mask & (mc >= float(min_cap_value)).fillna(False)
    if market_cap is not None and min_cap_rank is not None:
        mc = market_cap.reindex(index=dates, columns=codes)
        keep = mc.rank(axis=1, ascending=False) <= int(min_cap_rank)
        mask = mask & keep.fillna(False)
    return mask


def universe_size(mask: pd.DataFrame) -> pd.DataFrame:
    """宇宙规模随时间的变化。<500 只就不许做显著性检验（README 反判据 3）。"""
    n = mask.sum(axis=1).to_frame("n_eligible")
    n["year"] = n.index.year
    out = n.groupby("year")["n_eligible"].agg(["min", "median", "max"]).reset_index()
    out["min_below_500"] = out["min"] < 500
    return out


def keep_only_survivors(mask: pd.DataFrame, close: pd.DataFrame, tol_days: int = 5) -> pd.DataFrame:
    """构造“只有活到样本末的票”的宇宙，用来量化幸存者偏差的幅度（不是用来出结果）。"""
    van = count_vanishing(close, tol_days)
    survivors = van.index[~van["vanished"]]
    out = mask.copy()
    out.loc[:, ~out.columns.isin(survivors)] = False
    return out
