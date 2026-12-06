"""L5 · 特征工程：全部横截面操作必须逐期做，财务数据必须按公告日取。

坑3 全样本统计量。用全样本分位数做 winsorize、用全样本均值方差做 zscore，
   等于把 2024 年的信息塞进 2010 年的信号里。前缀不变性检测一抓一个准。
坑4 用今天的行业分类回溯中性化。行业重分类、公司改主营都是未来信息。
   对策：中性化只允许用 industry.loc[当天]。
坑2' 分母年份错配。B/M 里分子取旧年报、分母取当期市值不是错（标准做法就是这样），
   错的是把"报告期"当成分子的可得日：3 月 31 日看到的年报应该是去年 4 月公告的那份，
   而不是报表日 12 月 31 日那份（那时还没公告）。对策见 pit_wide 与 vintage_audit。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import lag


class FactorError(ValueError):
    pass


def winsorize_by_date(df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99, min_n: int = 20) -> pd.DataFrame:
    """逐期横截面缩尾。分位数只用该行（当日）的数据，因此前缀不变。"""
    lo = df.quantile(lower, axis=1)
    hi = df.quantile(upper, axis=1)
    out = df.clip(lower=lo, upper=hi, axis=0)
    n = df.count(axis=1)
    out.loc[n < int(min_n)] = np.nan
    return out


def zscore_by_date(df: pd.DataFrame, min_n: int = 20) -> pd.DataFrame:
    """逐期横截面标准化。禁止 (df-mean(all))/std(all)。"""
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=1)
    out = df.sub(mu, axis=0).div(sd, axis=0)
    out.loc[df.count(axis=1) < int(min_n)] = np.nan
    return out


def rank_by_date(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, method="average")


def normal_score_by_date(df: pd.DataFrame) -> pd.DataFrame:
    """横截面秩 -> 反正态分位（Blundell-Lovegrove 式回归常用）。只用当日秩，前缀不变。"""
    r = df.rank(axis=1, method="average")
    n = df.count(axis=1)
    u = r.div(n + 1.0, axis=0)
    out = pd.DataFrame(norm.ppf(u.values), index=df.index, columns=df.columns)
    return out


def _ols_resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def neutralize_by_date(
    char: pd.DataFrame,
    size: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    add_size_squared: bool = True,
    min_n: int = 30,
) -> pd.DataFrame:
    """逐期横截面回归取残差：对市值与行业中性化。

    关键：industry 必须是 date x code 的宽表，逐期取当天那一行。
    传"今天的行业分类"进来（用同一个 Series 广播到每一天）就是把未来信息请进门，
    tests/test_lookahead.py 里的陷阱 neutralize_today_industry 会演示这个错怎么被抓住。
    """
    out = pd.DataFrame(np.nan, index=char.index, columns=char.columns)
    for d in char.index:
        base = pd.DataFrame({"y": char.loc[d]})
        if size is not None:
            base["size"] = size.loc[d]
        if industry is not None:
            base["ind"] = industry.loc[d]
        data = base.dropna(subset=["y"])
        if len(data) < int(min_n):
            continue
        cols = [np.ones((len(data), 1))]
        if size is not None:
            s = pd.to_numeric(data["size"], errors="coerce")
            if s.notna().all() and s.std() > 0:
                cols.append(s.values[:, None])
                if add_size_squared and (s**2).std() > 0:
                    cols.append((s.values**2)[:, None])
        if industry is not None:
            dum = pd.get_dummies(data["ind"].astype(str), drop_first=True)
            if dum.shape[1] > 0:
                cols.append(dum.values.astype(float))
        X = np.hstack(cols)
        if not np.isfinite(X).all():
            continue
        res = _ols_resid(data["y"].values.astype(float), X)
        out.loc[d, data.index] = res
    return out

def pit_wide(
    long: pd.DataFrame,
    dates,
    value: str,
    code: str = "code",
    avail: str = "avail_date",
    max_stale_days: int | None = 545,
    what: str = "财务数据",
):
    """把"按公告日记录"的长表铺成 date x code 宽表，只用公告日 <= 当天的记录。

    返回 (values, avail_wide, report)：
      values     当期可得值（as-of backward，绝不 bfill）
      avail_wide 该值对应的公告日，用于 vintage_audit 复核
      report     覆盖率/陈旧度审计表，直接进 memo

    max_stale_days：允许沿用的最旧报告年龄。None 表示允许无限陈旧——
    那会让十年前的账面价值撑着今天的 B/M，属于自设偏差，必须显式选择才生效。
    """
    df = long.copy()
    lag.require_announce_date(df, avail, what)
    df[avail] = pd.to_datetime(df[avail])
    piv = df.pivot_table(index=avail, columns=code, values=value, aggfunc="last", sort=True).sort_index()
    if piv.index.has_duplicates:
        raise FactorError("公告日索引仍有重复：pivot 之后应当唯一，检查数据源")
    t = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates)))
    union = piv.index.union(t)
    raw = piv.reindex(union).ffill().reindex(t)
    stamp = pd.DataFrame(
        np.repeat(piv.index.values[:, None], piv.shape[1], axis=1), index=piv.index, columns=piv.columns
    )
    avail_wide = stamp.reindex(union).ffill().reindex(t)
    cov_raw = float(raw.reindex(columns=raw.columns).notna().mean().mean())
    vals, dropped = raw, 0.0
    stale = pd.DataFrame(np.nan, index=t, columns=raw.columns)
    if max_stale_days is not None:
        age = pd.DataFrame(
            (t.values[:, None] - avail_wide.values) / np.timedelta64(1, "D"), index=t, columns=raw.columns
        )
        stale = age
        fresh = age <= float(max_stale_days)
        vals = raw.where(fresh)
        dropped = cov_raw - float(vals.notna().mean().mean())
    ages = stale.where(stale.notna() & raw.notna()).to_numpy().ravel()
    ages = ages[np.isfinite(ages)]
    report = pd.DataFrame(
        [
            ("记录数", int(len(df))),
            ("公告日范围", str(piv.index[0].date()) + " ~ " + str(piv.index[-1].date())),
            ("标的数", int(piv.shape[1])),
            ("铺值后覆盖率(陈旧过滤前)", round(cov_raw, 4)),
            ("铺值后覆盖率(陈旧过滤后)", round(float(vals.notna().mean().mean()), 4)),
            ("因报告过旧被丢弃的占比", round(float(dropped), 4)),
            ("报告年龄中位数(天)", round(float(np.median(ages)), 1) if len(ages) else np.nan),
            ("报告年龄p95(天)", round(float(np.percentile(ages, 95)), 1) if len(ages) else np.nan),
            ("max_stale_days", "None(危险：允许无限陈旧)" if max_stale_days is None else int(max_stale_days)),
        ],
        columns=["项", "值"],
    )
    return vals, avail_wide, report


def vintage_audit(avail_wide: pd.DataFrame, dates) -> int:
    """数出有多少个格子用到了"公告日晚于该日"的值：>0 就是前视泄漏。"""
    t = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates)))
    a = avail_wide.reindex(t)
    return int((a.values > t.values[:, None]).sum())


def assert_no_future_vintage(avail_wide: pd.DataFrame, dates) -> None:
    n = vintage_audit(avail_wide, dates)
    if n:
        raise lag.LookAheadError(
            "有 " + str(n) + " 个格子用到公告日晚于当日的财务值：财务数据被按报告期而不是公告日使用了。"
        )


def return_over(tr: pd.DataFrame, n_back: int, skip: int = 1) -> pd.DataFrame:
    """跳过 skip 期、回看 n_back 期的累计收益。shift 只经 lag.shift_rows，方向不可写反。"""
    num = lag.shift_rows(tr, skip)
    den = lag.shift_rows(tr, skip + n_back)
    return num / den - 1.0


def momentum(tr: pd.DataFrame, lookback: int = 12, skip: int = 1, rule=lag.RULE_T1_OPEN, enforce: bool = True) -> pd.DataFrame:
    """J=12, K=1 式动量。面板频率由传入的 tr 决定（月度面板传月度）。

    enforce=True 时做两道门：成交假设可执行 + 信号窗口与持仓窗口不重叠。
    把 rule 换成 RULE_T0_CLOSE，或把 skip 设成 0 再用当日收盘成交，都会被拦下。
    """
    if enforce:
        lag.require_executable(rule)
        lag.assert_disjoint_window(
            signal_last_used_offset=-int(skip),
            trade_offset=rule.trade_offset,
            price_at=rule.price_at,
            what="动量(回看" + str(lookback) + " 跳过" + str(skip) + ")",
        )
    return return_over(tr, n_back=int(lookback), skip=int(skip))


def book_to_market(book: pd.DataFrame, market_cap: pd.DataFrame) -> pd.DataFrame:
    """B/M = 账面权益 / 市值。分子必须来自 pit_wide（按公告日），分母用当日市值。"""
    b = book.reindex(index=market_cap.index, columns=market_cap.columns)
    return b / market_cap


def coverage(char: pd.DataFrame, universe_mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """特征在可选宇宙内的覆盖率。覆盖率低于 90% 的因子，横截面均值本身就是噪声。"""
    ok = char.notna()
    if universe_mask is not None:
        u = universe_mask.reindex(index=ok.index, columns=ok.columns).fillna(False)
        num = (ok & u).sum(axis=1)
        den = u.sum(axis=1)
    else:
        num = ok.sum(axis=1)
        den = ok.shape[1] + 0 * np.ones(len(ok))
    out = pd.DataFrame({"n_covered": num, "n_universe": den})
    out["coverage"] = (out["n_covered"] / out["n_universe"].replace(0, np.nan)).astype(float)
    return out
