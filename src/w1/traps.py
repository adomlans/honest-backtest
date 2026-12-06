"""仅测试用：把几种典型"作弊写法"各实现一遍，用来证明检测器真的抓得住。

这些函数永远不许出现在 reports/ 的任何数字里；它们唯一的用途是验证
prefixcheck / prices.assert_not_forward_adjusted / lag 三道门不是装饰。

同时记录一条能力边界，这条比"我们抓到了 N 个错"更有价值：
前缀不变性检测只能抓**在流水线里现算出来的未来依赖**。
如果数据源交付的历史本身已被未来污染（厂商前复权价：每次分红后重写全部历史），
截断重算用的是同一份被污染的列，检测器看不见。所以必须有第二道门：
溯源检查 assert_not_forward_adjusted。trap_vendor_qfq 与 trap_recomputed_qfq 各演示一种。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import factors as F
from . import pipeline as PL
from . import prices as PRICES

CFG = PL.CharacterConfig()


def _ctx(panel, cfg=CFG):
    me = panel["calendar"].month_ends()
    return me, panel["tr"].reindex(me), panel["market_cap"].reindex(me)


def _pool_winsor(df: pd.DataFrame, cfg=CFG) -> pd.DataFrame:
    a = df.to_numpy(dtype=float)
    ok = np.isfinite(a)
    lo, hi = np.quantile(a[ok], [cfg.winsor[0], cfg.winsor[1]])
    return df.clip(lower=lo, upper=hi)


def _pool_zscore(df: pd.DataFrame) -> pd.DataFrame:
    a = df.to_numpy(dtype=float)
    ok = np.isfinite(a)
    return (df - float(np.mean(a[ok]))) / float(np.std(a[ok]))


def _finish(me, mom, bm, size, ind_m, cfg=CFG, extra=None):
    size_nb = F.zscore_by_date(size)
    def win(x):
        return F.winsorize_by_date(x, *cfg.winsor)

    fields = {
        "mom_raw": mom,
        "bm_raw": bm,
        "size_raw": size,
        "mom": F.neutralize_by_date(win(mom), size=size_nb, industry=ind_m, min_n=cfg.min_names),
        "bm": F.neutralize_by_date(win(bm), size=size_nb, industry=ind_m, min_n=cfg.min_names),
    }
    if extra:
        fields.update(extra)
    return PL.wide_fields(fields, index=me)


def _book_announce(panel, me, cfg=CFG) -> pd.DataFrame:
    return F.pit_wide(panel["fundamentals"], me, "book_value", max_stale_days=cfg.max_stale_days, what="合成账面权益")[0]


def _book_period_end(panel, me) -> pd.DataFrame:
    """坑：拿报告期末当已知日。真实项目里就是一行的事：groupby 报告期而不是公告日。"""
    d = panel["fundamentals"]
    piv = d.pivot_table(index="period_end", columns="code", values="book_value", aggfunc="last").sort_index()
    return piv.reindex(piv.index.union(me)).ffill().reindex(me)


def _book_bfill(panel, me) -> pd.DataFrame:
    """坑：bfill 补财务缺失 = 允许今天的缺口由明年的报告填上。"""
    d = panel["fundamentals"]
    piv = d.pivot_table(index="avail_date", columns="code", values="book_value", aggfunc="last").sort_index()
    return piv.reindex(piv.index.union(me)).bfill().reindex(me)


def _qfq_now(close: pd.DataFrame) -> pd.DataFrame:
    """在 build 内部现算前复权：锚在样本最后一天。样本尾巴一变，整段历史被改写。"""
    tr = PRICES.total_return_index(close)
    return tr.mul(close.ffill().iloc[-1] / tr.ffill().iloc[-1])


def _size(mc_m: pd.DataFrame) -> pd.DataFrame:
    return np.log(mc_m.where(mc_m > 0))


def trap_honest(panel, cfg=CFG) -> pd.DataFrame:
    """对照组：与 pipeline.build_characters 同一条链，用于确认 trap 之间只差被替换的那一步。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_announce(panel, me, cfg), mc_m)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg)


def trap_full_sample_winsorize(panel, cfg=CFG) -> pd.DataFrame:
    """坑1：全样本分位数缩尾（分位数里含未来）。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = _pool_winsor(F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip), cfg)
    bm = _pool_winsor(F.book_to_market(_book_announce(panel, me, cfg), mc_m), cfg)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg)


def trap_full_sample_zscore(panel, cfg=CFG) -> pd.DataFrame:
    """坑2：全样本标准化。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = _pool_zscore(F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip))
    bm = _pool_zscore(F.book_to_market(_book_announce(panel, me, cfg), mc_m))
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg)


def trap_book_on_period_end(panel, cfg=CFG) -> pd.DataFrame:
    """坑3：财务按报告期末使用，而不是公告日。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_period_end(panel, me), mc_m)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg)


def trap_book_bfill(panel, cfg=CFG) -> pd.DataFrame:
    """坑4：bfill 补缺失财务。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_bfill(panel, me), mc_m)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg)


def trap_industry_from_today(panel, cfg=CFG) -> pd.DataFrame:
    """坑5：用今天的行业分类回溯中性化。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_announce(panel, me, cfg), mc_m)
    today = panel["industry"].iloc[-1]
    ind_today = pd.DataFrame(
        np.tile(today.reindex(panel["close"].columns).values, (len(me), 1)), index=me, columns=panel["close"].columns
    )
    return _finish(me, mom, bm, _size(mc_m), ind_today, cfg)


def trap_survivor_snapshot(panel, cfg=CFG) -> pd.DataFrame:
    """坑6：只保留"全程都有数据"的标的 = 幸存者宇宙（dropna(axis=1) 一句搞定那种）。"""
    p = dict(panel)
    keep = panel["close"].dropna(axis=1).columns
    p["close"] = panel["close"][keep]
    p["tr"] = panel["tr"][keep]
    p["market_cap"] = panel["market_cap"][keep]
    p["industry"] = panel["industry"][keep]
    p["fundamentals"] = panel["fundamentals"][panel["fundamentals"]["code"].isin(keep)]
    return trap_honest(p, cfg)


def trap_recomputed_qfq(panel, cfg=CFG) -> pd.DataFrame:
    """坑7：在 build 里现算前复权并用作价格水平类特征（52 周高点占比）。前缀检测必抓。"""
    me, tr_m, mc_m = _ctx(panel, cfg)
    qfq = _qfq_now(panel["close"])
    hi52 = qfq.rolling(63, min_periods=30).max()
    level = (qfq / hi52).reindex(me)
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_announce(panel, me, cfg), mc_m)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg, extra={"level_hi52": level})


def trap_vendor_qfq(panel, cfg=CFG) -> pd.DataFrame:
    """坑8：直接用交付时就已被未来改写的厂商前复权列做水平类特征。
    前缀检测抓不到（截断后仍用同一份被污染的列），靠溯源门 assert_not_forward_adjusted 拦下。
    """
    me, tr_m, mc_m = _ctx(panel, cfg)
    qfq = panel["qfq"]
    hi52 = qfq.rolling(63, min_periods=30).max()
    mom = F.return_over(tr_m, cfg.mom_lookback, cfg.mom_skip)
    bm = F.book_to_market(_book_announce(panel, me, cfg), mc_m)
    return _finish(me, mom, bm, _size(mc_m), panel["industry"].reindex(me), cfg, extra={"level_hi52": (qfq / hi52).reindex(me)})
