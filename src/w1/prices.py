"""L3 · 价格与复权：A 股回测偏差最集中的一层。

四个坑，每个对应一个函数 + 一个测试：
坑1 前复权当已知数据用。前复权价 = 用"未来的分红/送配信息"改写历史价，
    拿它回测等于每一步都在偷看未来，而且价格被改写的时间点本身也是未来信息。
    对策：只用后复权或收益率拼接；入口处自动检测并直接抛错（assert_not_forward_adjusted）。
坑2 不复权。除息日凭空出现一笔"下跌"，动量、波动率、回撤全部失真。
坑3 复权口径不一致（有的源只算分红，有的算分红+送转，有的用累计因子）。
    对策：两条独立路径算总收益，逐日对比，对不上就是有权息事件丢了（cross_check_returns）。
坑4 把停牌/涨跌停当成可成交。停牌日价格不动会压低波动率、抬高 Sharpe；
    涨停买不进却按成交价计入收益，等于凭空捡到 alpha。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class PriceDataError(ValueError):
    pass


def assert_not_forward_adjusted(
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    tol: float = 1e-4,
    min_share: float = 0.5,
    name: str = "adj_close",
) -> pd.DataFrame:
    """检测"前复权"：前复权锚定在最后一日（末日 adj==raw，历史被改写），
    后复权锚定在第一日（首日 adj==raw，未来被外推）。
    前复权一律拒绝：它把未来的公司行为写进了过去的价格里。
    """
    common = raw_close.columns.intersection(adj_close.columns)
    if len(common) == 0:
        raise PriceDataError("raw 与 adj 没有共同列，无法判断复权口径")
    raw, adj = raw_close[common], adj_close[common]
    d0, d1 = raw.index[0], raw.index[-1]
    r0, a0 = raw.loc[d0], adj.loc[d0]
    r1, a1 = raw.loc[d1], adj.loc[d1]
    ok = r0.notna() & r1.notna() & a0.notna() & a1.notna() & (r0.abs() > 0) & (r1.abs() > 0)
    last_eq = ((a1 - r1).abs() / r1.abs() <= tol) & ok
    first_eq = ((a0 - r0).abs() / r0.abs() <= tol) & ok
    differs = ok & (((a0 - r0).abs() / r0.abs() > tol) | ((a1 - r1).abs() / r1.abs() > tol))
    n_ref = int(differs.sum())
    s_last, s_first = float(last_eq[ok].mean()) if ok.any() else 0.0, float(first_eq[ok].mean()) if ok.any() else 0.0
    rep = pd.DataFrame(
        [
            {"项": "可比标的数", "值": n_ref},
            {"项": "末日 adj==raw 占比", "值": format(s_last, ".1%")},
            {"项": "首日 adj==raw 占比", "值": format(s_first, ".1%")},
            {"项": "判定", "值": ""},
        ]
    )
    if s_last >= min_share and s_last > s_first:
        rep.iloc[3, 1] = "前复权（拒绝）"
        raise PriceDataError(
            name + " 疑似前复权：" + format(s_last, ".1%") + " 的标的末日 adj 价等于未复权价、"
            "但首日不等，说明历史价格被后来的分红送配改写。改用后复权或收益率拼接（total_return_index）。"
        )
    rep.iloc[3, 1] = "后复权/可接受" if s_first >= min_share else "无法判定（窗口内几乎无公司行为）"
    return rep

def _w(df, index, columns, fill=0.0):
    """把可选的事件宽表对齐到价格面板；None 给常数 fill。"""
    if df is None:
        return pd.DataFrame(fill, index=index, columns=columns)
    out = df.reindex(index=index, columns=columns)
    return out if fill is None else out.fillna(fill)


def ex_reference_close(prev_close, cash_div=None, bonus_ratio=None, allot_price=None, allot_ratio=None):
    """除权除息参考价 = (前收 + 配股价x配股比例 - 每股现金红利) / (1 + 送转股比例 + 配股比例)。

    涨跌停判定和总收益拼接都必须以它为基础，而不是裸前收。
    只用 t-1 及更早的价格与本日公告的公司行为，前缀不变。
    """
    idx, cols = prev_close.index, prev_close.columns
    cd = _w(cash_div, idx, cols, 0.0)
    br = _w(bonus_ratio, idx, cols, 0.0)
    ar = _w(allot_ratio, idx, cols, 0.0)
    ap = _w(allot_price, idx, cols, 0.0)
    num = prev_close + ap * ar - cd
    den = 1.0 + br + ar
    return num / den


def total_return_index(close_raw: pd.DataFrame, events=None, eps: float = 1e-12) -> pd.DataFrame:
    """收益率拼接构造总收益指数（TR index）。这是本项目唯一认可的"复权"做法。

    第 t 日增长因子 = P_t / 除权参考价_t，参考价由 t-1 收盘与 t 日公司行为算出。
    无公司行为的交易日参考价就是前收，于是增长因子 = 普通日收益 + 1。
    events 传 None 时退化为"裸价收益"（没有分红数据时的显式降级，必须在报告里披露）。
    """
    events = events or {}
    ref = ex_reference_close(
        close_raw.shift(1),
        cash_div=events.get("cash_div"),
        bonus_ratio=events.get("bonus_ratio"),
        allot_price=events.get("allot_price"),
        allot_ratio=events.get("allot_ratio"),
    )
    ref = ref.where(ref.abs() > eps)
    growth = close_raw / ref
    n_missing = int(growth.iloc[1:].isna().sum().sum())
    growth = growth.fillna(1.0)
    growth.iloc[0] = 1.0
    tr = growth.cumprod()
    tr.attrs["n_growth_filled"] = n_missing
    tr.attrs["has_events"] = bool(events)
    return tr


def tr_returns(tr: pd.DataFrame) -> pd.DataFrame:
    return tr.pct_change()


def backward_adjusted_close(close_raw: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """后复权价：adj_t = 首个有效 raw / tr_首 x tr_t。
    日收益率与 TR 指数逐日完全一致；与厂商后复权只差一个常数值比例，对收益无影响。
    """
    base = close_raw.ffill().iloc[0]
    return tr.mul(base / tr.iloc[0])


def cross_check_returns(tr_a: pd.DataFrame, tr_b: pd.DataFrame, tol: float = 1e-4, top: int = 8,
                        material: float = 0.005) -> pd.DataFrame:
    """两条独立路径算总收益，逐日对比。对不上 -> 有权息事件丢了或口径不一致。

    只看相关系数是没用的：两条几乎相同的路径相关性必然极高。要看的是逐日差值的绝对水平。

    为什么要有 material 这一栏：5000 只票的面板里，某只票整笔分红丢了，摊到全样本
    只有 0.006%，用"占比>阈值"这种口径永远判干净。所以另外单记"幅度超过 material
    （默认 50bp，红利税级别的差异到不了这个量级）的破口个数"，一个都不许有。
    """
    cols = tr_a.columns.intersection(tr_b.columns)
    ra, rb = tr_a[cols].pct_change(), tr_b[cols].pct_change()
    d = (ra - rb).abs()
    both = ra.notna() & rb.notna()
    d = d.where(both)
    rows = []
    for c in cols:
        s = d[c].dropna()
        if len(s) == 0:
            continue
        rows.append(
            {
                "code": c,
                "n": len(s),
                "n_break": int((s > tol).sum()),
                "share_break": float((s > tol).mean()),
                "n_material": int((s > material).sum()),
                "max_abs_diff": float(s.max()),
                "worst_date": s.idxmax(),
            }
        )
    rep = pd.DataFrame(rows)
    if rep.empty:
        raise PriceDataError("cross_check_returns：两条路径没有共同标的或共同日期")
    total = {
        "code": "TOTAL",
        "n": int(rep["n"].sum()),
        "n_break": int(rep["n_break"].sum()),
        "share_break": float(rep["n_break"].sum() / max(rep["n"].sum(), 1)),
        "n_material": int(rep["n_material"].sum()),
        "max_abs_diff": float(rep["max_abs_diff"].max()),
        "worst_date": rep.loc[rep["max_abs_diff"].idxmax(), "worst_date"],
    }
    worst = rep.sort_values("max_abs_diff", ascending=False).head(top)
    return pd.concat([worst, pd.DataFrame([total])], ignore_index=True)


def is_clean(cross_check_report: pd.DataFrame, max_share: float = 0.001, max_material: int = 0) -> bool:
    """两条路径算不算对得上：占比阈值 + 绝对破口个数，两个都要过。

    只有占比阈值会被大面板稀释（一笔分红丢了在 5000 只票里连 0.1% 都不到），
    所以只要有一个 50bp 级别的破口就判不干净，逼你去查是哪只票哪一天。
    """
    tot = cross_check_report.loc[cross_check_report["code"] == "TOTAL"].iloc[0]
    return bool(tot["share_break"] <= max_share and int(tot["n_material"]) <= max_material)

LIMIT_PCT = {"主板": 0.10, "创业板": 0.20, "科创板": 0.20, "北交所": 0.30}
ST_LIMIT_PCT_MAIN = 0.05


def limit_pct_for(board: str, is_st: bool = False) -> float:
    """涨跌幅限制。制度本身随年代变过（创业板 2020-08 起 20%、ST 规则也调过），
    这里用单一制度近似，误差已写进 KNOWN_BUGS，不许假装它不存在。
    """
    b = str(board)
    if b not in LIMIT_PCT:
        raise KeyError("未知板块 " + b + "，可选：" + "/".join(sorted(LIMIT_PCT)))
    if is_st and b == "主板":
        return ST_LIMIT_PCT_MAIN
    return LIMIT_PCT[b]


def limit_prices(ref_close: pd.DataFrame, pct, tick: float = 0.01):
    """涨/跌停价 = 参考价 x (1 +- pct)，四舍五入到最小报价单位。
    pct 可以是标量，也可以是与 ref_close 同形状的宽表（不同板块/ST 不同限制）。
    """
    up = (ref_close * (1.0 + pct)).round(2) if tick == 0.01 else np.round(ref_close * (1.0 + pct) / tick) * tick
    dn = (ref_close * (1.0 - pct)).round(2) if tick == 0.01 else np.round(ref_close * (1.0 - pct) / tick) * tick
    return up, dn


def halt_mask(volume: pd.DataFrame | None = None, close: pd.DataFrame | None = None) -> pd.DataFrame:
    """停牌判定：成交量<=0 或价格缺失。
    注意：部分数据源把停牌日填上前收且 volume=0，也有源直接留空。两种都要覆盖。
    """
    if volume is None and close is None:
        raise PriceDataError("halt_mask 需要 volume 或 close 至少一个")
    m = None
    if volume is not None:
        m = volume.isna() | (volume <= 0)
    if close is not None:
        m = close.isna() if m is None else (m | close.isna())
    return m


def tradability(
    close_raw: pd.DataFrame,
    ref_close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    board=None,
    is_st=None,
    pct_default: float = 0.10,
) -> dict:
    """可成交性掩码：listed / not_halted / can_buy(未一字涨停) / can_sell(未一字跌停)。

    口径说明（必须写进报告）：只有日线时，我们用"收盘价是否贴住涨/跌停"近似
    "当日是否无法成交"。这偏乐观：盘中打开又封住的票当日未必买得进。
    要做严必须用分钟线，本项目不做，并在 KNOWN_BUGS 里记一条。
    """
    idx, cols = close_raw.index, close_raw.columns
    if board is None:
        pct = pd.DataFrame(float(pct_default), index=idx, columns=cols)
    else:
        bs = pd.Series(board).reindex(cols).astype(str)
        base = bs.map(lambda x: LIMIT_PCT[x]).astype(float).values
        pct = pd.DataFrame(np.tile(base, (len(idx), 1)), index=idx, columns=cols)
        if is_st is not None:
            stf = is_st.reindex(index=idx, columns=cols).fillna(False).astype(bool)
            main = pd.DataFrame(np.tile((bs == "主板").values, (len(idx), 1)), index=idx, columns=cols)
            pct = pct.mask(stf & main, ST_LIMIT_PCT_MAIN)
    up, dn = limit_prices(ref_close, pct)
    halted = halt_mask(volume, close_raw)
    listed = close_raw.notna()
    at_up = (close_raw + 1e-9 >= up) & listed
    at_dn = (close_raw - 1e-9 <= dn) & listed
    out = {
        "listed": listed,
        "halted": halted,
        "limit_up": at_up,
        "limit_dn": at_dn,
        "can_buy": listed & ~halted & ~at_up,
        "can_sell": listed & ~halted & ~at_dn,
    }
    out["_pct"] = pct
    return out


def tradability_report(masks: dict) -> pd.DataFrame:
    n = int(masks["listed"].size)
    rows = [
        ("标的日总数(含未上市)", n),
        ("停牌日占比", float(masks["halted"].mean().mean())),
        ("收盘封涨停占比", float(masks["limit_up"].mean().mean())),
        ("收盘封跌停占比", float(masks["limit_dn"].mean().mean())),
        ("可买占比", float(masks["can_buy"].mean().mean())),
        ("可卖占比", float(masks["can_sell"].mean().mean())),
    ]
    return pd.DataFrame([{"项": k, "值": v} for k, v in rows])
