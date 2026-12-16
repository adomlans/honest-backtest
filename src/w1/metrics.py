"""L8 · 统计推断与业绩度量。核心主张：横截面收益自相关 -> 普通 OLS 标准误系统性偏小。

组合策略的残差在时间上有正相关（动量、风格暴露都有惯性），
普通 t = mean/se 会把 t 虚推到 3~5 倍。因此本项目所有显著性一律用 Newey-West HAC，
lags 由一个显式规则给出并写进报告（lags 也是可调参数，调它就是在调 t）。

另外：显著性必须与"试了多少个变体"一起报告。测了 20 个变体只报最好的那个，
真实的 5% 水平相当于 27% 的假阳性率。见 VariantLog 与 deflated_t_threshold。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from . import lag
from scipy.stats import norm


def newey_west_lags_default(n: int) -> int:
    """Newey-West 滞后阶默认规则：floor(4*(n/100)^(2/9))（Stock-Watson / statsmodels 默认）。
    这个规则必须写死并在报告里给出来，否则读者无法复现你的 t。
    """
    return int(np.floor(4.0 * (max(int(n), 1) / 100.0) ** (2.0 / 9.0)))


def ols_hac(y, X, lags: int | None = None, small_sample: bool = False, add_const: bool = False) -> dict:
    """OLS + Newey-West(HAC, Bartlett 核) 协方差。

    Var(b) = (X'X)^-1 * S * (X'X)^-1，S = sum_j w_j sum_t u_t u_{t-j} x_t x_{t-j}'
    （S 不除 n；小样本修正 small_sample=True 时乘 n/(n-k)）。
    与 statsmodels cov_type='hac' 对齐见 tests/test_metrics.py。
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    if n <= k:
        raise ValueError("样本数不足：n=%d k=%d" % (n, k))
    keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[keep], X[keep]
    n = len(y)
    if lags is None:
        lags = newey_west_lags_default(n)
    lags = int(min(max(int(lags), 0), n - k - 1))
    XtX = X.T @ X
    XtXi = np.linalg.pinv(XtX)
    b = XtXi @ (X.T @ y)
    u = y - X @ b
    Z = X * u[:, None]                      # x_t * u_t
    S = Z.T @ Z
    for j in range(1, lags + 1):
        wj = 1.0 - j / (lags + 1.0)
        G = Z[j:].T @ Z[:-j]                # sum_{t>=j} u_t u_{t-j} x_t x'_{t-j}
        S = S + wj * (G + G.T)
    V = XtXi @ S @ XtXi
    if small_sample:
        V = V * (n / float(n - k))
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    return {
        "beta": b,
        "se": se,
        "t": b / np.where(se > 0, se, np.nan),
        "lags": lags,
        "n": n,
        "k": k,
        "resid": u,
        "vcov": V,
    }


def t_stat(r, ppy: int = 1, lags: int | None = None, small_sample: bool = False) -> float:
    """均收益是否显著异于 0（Newey-West）。r 为持有期收益序列。"""
    r = pd.Series(np.asarray(r, dtype=float)).dropna().values
    if len(r) < 5:
        return float("nan")
    out = ols_hac(r, np.ones((len(r), 1)), lags=lags, small_sample=small_sample)
    return float(out["t"][0])


def annualized_return(r, ppy: int = 252) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    if len(r) == 0:
        return float("nan")
    total = float((1.0 + r).prod())
    if total <= 0:
        return -1.0
    return total ** (ppy / len(r)) - 1.0


def arithmetic_annualized(r, ppy: int = 252) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    return float(r.mean() * ppy) if len(r) else float("nan")


def sharpe(r, ppy: int = 252, rf_annual: float = 0.0) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    if len(r) < 3 or r.std(ddof=1) == 0:
        return float("nan")
    return float((r.mean() - rf_annual / ppy) / r.std(ddof=1) * np.sqrt(ppy))


def sortino(r, ppy: int = 252) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    dn = r[r < 0]
    if len(dn) < 2:
        return float("nan")
    return float(r.mean() / dn.std(ddof=1) * np.sqrt(ppy))


def max_drawdown(r) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    w = (1.0 + r).cumprod()
    return float((w / w.cummax() - 1.0).min())


def hit_rate(r) -> float:
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    return float((r > 0).mean()) if len(r) else float("nan")


def perf_table(r, ppy: int = 252, label: str = "策略", rf_annual: float = 0.0, lags: int | None = None) -> pd.DataFrame:
    """收益必须与波动、回撤、显著性、样本长度一起出现。只报 Sharpe 的报告不做评审。"""
    r = pd.Series(np.asarray(r, dtype=float)).dropna()
    n = len(r)
    return pd.DataFrame(
        [
            {"方案": label, "期数": n, "每期均收益": round(float(r.mean()), 6),
             "年化(几何)": round(annualized_return(r, ppy), 4),
             "年化(算术)": round(arithmetic_annualized(r, ppy), 4),
             "年化波动": round(float(r.std(ddof=1) * np.sqrt(ppy)), 4),
             "Sharpe": round(sharpe(r, ppy, rf_annual), 3),
             "Sortino": round(sortino(r, ppy), 3),
             "最大回撤": round(max_drawdown(r), 4),
             "胜率": round(hit_rate(r), 3),
             "t(NW)": round(t_stat(r, 1, lags), 2),
             "NW_lags": newey_west_lags_default(n) if lags is None else int(lags),
             "偏度": round(float(r.skew()), 3),
             "峰度": round(float(r.kurt()), 3),
            }
        ]
    )

def ic_series(signal: pd.DataFrame, fwd_ret: pd.DataFrame, method: str = "spearman") -> pd.Series:
    """逐期横截面 IC。spearman=秩相关（默认，抗极值），pearson=普通相关。
    注意：fwd_ret 必须是"下一期"收益，其构造里已经含了 lag 规则；本函数不做任何位移。
    """
    cols = signal.columns.intersection(fwd_ret.columns)
    s, r = signal[cols], fwd_ret[cols]
    if method == "spearman":
        s, r = s.rank(axis=1), r.rank(axis=1)
    out = {}
    for d in s.index:
        a, b = s.loc[d], r.loc[d]
        ok = a.notna() & b.notna()
        if int(ok.sum()) < 10:
            continue
        a, b = a[ok], b[ok]
        if a.std() == 0 or b.std() == 0:
            continue
        out[d] = float(np.corrcoef(a.values, b.values)[0, 1])
    return pd.Series(out, dtype=float, name="IC")


def ic_summary(ic: pd.Series, ppy: int = 12, label: str = "IC") -> pd.DataFrame:
    ic = pd.Series(ic).dropna()
    if len(ic) < 3:
        raise ValueError("IC 期数太少，不足以做推断")
    t = t_stat(ic.values, lags=None)
    return pd.DataFrame(
        [
            {"指标": label, "期数": len(ic), "均值": round(float(ic.mean()), 4),
             "标准差": round(float(ic.std(ddof=1)), 4),
             "ICIR(均值/标准差)": round(float(ic.mean() / ic.std(ddof=1)), 3),
             "年化ICIR": round(float(ic.mean() / ic.std(ddof=1) * np.sqrt(ppy)), 2),
             "t(NW)": round(t, 2), "IC>0 占比": round(float((ic > 0).mean()), 3),
             "首末区间": str(ic.index.min()) + " ~ " + str(ic.index.max())}
        ]
    )


def fama_macbeth(
    chars: dict,
    fwd_ret: pd.DataFrame,
    lags: int | None = None,
    min_n: int = 50,
    with_const: bool = True,
) -> pd.DataFrame:
    """Fama-MacBeth：逐期横截面回归取系数，再对系数序列做 HAC 推断。

    为什么系数序列要用 HAC：相邻两期的横截面回归用了重叠的收益窗口，
    系数序列本身是自相关的，用普通 SE 会把 t 虚推。
    """
    names = list(chars.keys())
    idx = fwd_ret.index
    for nm in names:
        idx = idx.intersection(pd.DatetimeIndex(chars[nm].index))
    coefs = []
    best_n = 0
    for d in idx:
        y = fwd_ret.loc[d]
        base = pd.DataFrame({"y": y})
        for nm in names:
            base[nm] = chars[nm].loc[d]
        data = base.dropna()
        best_n = max(best_n, len(data))
        if len(data) < int(min_n):
            continue
        X = data[names].values.astype(float)
        if with_const:
            X = np.column_stack([np.ones(len(data)), X])
        ok = np.isfinite(X).all(axis=1) & np.isfinite(data["y"].values)
        if ok.sum() < int(min_n) or np.linalg.matrix_rank(X[ok]) < X.shape[1]:
            continue
        b, *_ = np.linalg.lstsq(X[ok], data["y"].values.astype(float)[ok], rcond=None)
        coefs.append(b)
    if not coefs:
        raise ValueError(
            ("Fama-MacBeth 一期都没做成：共 %d 期，最宽的一期横截面只有 %d 个标的同时有全部特征与 y"
             "（门槛 min_n=%d，每期至少要这么多）。门槛不放宽——扩宇宙或补特征覆盖是唯一出路；"
             "算不出来是数据事实，必须披露，不是可以绕过的检查。")
            % (len(idx), best_n, int(min_n))
        )
    labels = (["const"] if with_const else []) + names
    C = pd.DataFrame(coefs, columns=labels)
    rows = []
    for nm in labels:
        s = C[nm].values
        out = ols_hac(s, np.ones((len(s), 1)), lags=lags)
        rows.append(
            {"系数": nm, "均值": float(np.mean(s)), "SE(FM-HAC)": float(out["se"][0]),
             "t(FM-HAC)": float(out["t"][0]), "同期同号占比": float(np.mean(np.sign(s) == np.sign(np.mean(s)))),
             "期数": len(s), "NW_lags": out["lags"]}
        )
    return pd.DataFrame(rows)


def style_regression(rs: pd.Series, factors: pd.DataFrame, lags: int | None = None, small_sample: bool = True) -> pd.DataFrame:
    """收益对风格因子回归：alpha 与其 t 值、因子暴露、R2、残差波动。
    没有这一步，"策略赚的是什么钱"就无从谈起。
    """
    df = pd.concat([rs.rename("y"), factors], axis=1, join="inner").dropna()
    if len(df) < max(24, 3 * factors.shape[1]):
        raise ValueError("重叠样本太少，做不了风格回归")
    y = df["y"].values
    X = df.drop(columns=["y"]).values
    out = ols_hac(y, X, lags=lags, small_sample=small_sample, add_const=True)
    fitted = X @ out["beta"][1:] + out["beta"][0]
    resid = y - fitted
    r2 = 1.0 - resid.var() / y.var() if y.var() > 0 else np.nan
    rows = [{"项": "const(alpha/期)", "系数": out["beta"][0], "SE": out["se"][0], "t(NW)": out["t"][0]}]
    for j, nm in enumerate(factors.columns):
        rows.append({"项": "beta:" + str(nm), "系数": out["beta"][1 + j], "SE": out["se"][1 + j], "t(NW)": out["t"][1 + j]})
    rows.append({"项": "R2", "系数": r2, "SE": np.nan, "t(NW)": np.nan})
    rows.append({"项": "残差年化波动", "系数": float(resid.std(ddof=1) * np.sqrt(252)), "SE": np.nan, "t(NW)": np.nan})
    rows.append({"项": "样本期数", "系数": len(df), "SE": np.nan, "t(NW)": np.nan})
    return pd.DataFrame(rows)

def yearly_table(r: pd.Series, ppy_map=None) -> pd.DataFrame:
    """分年度业绩。全样本一个 Sharpe 会掩盖"只在某两年赚钱"。"""
    r = pd.Series(r).dropna()
    yr = pd.DatetimeIndex(r.index).year
    rows = []
    for y, g in r.groupby(yr):
        rows.append(
            {"年": int(y), "期数": len(g), "收益": round(float((1 + g).prod() - 1), 4),
             "年化波动": round(float(g.std(ddof=1) * np.sqrt(len(g))), 4) if len(g) > 1 else np.nan,
             "Sharpe": round(float(g.mean() / g.std(ddof=1) * np.sqrt(len(g))), 2) if len(g) > 1 else np.nan,
             "最大回撤": round(max_drawdown(g), 4)}
        )
    return pd.DataFrame(rows)


def subsample_table(r: pd.Series, splits=(0.0, 0.25, 0.5, 0.75, 1.0), ppy: int = 252) -> pd.DataFrame:
    """按时间等分的子样本。把"参数一分段就翻号"的情况暴露出来。"""
    r = pd.Series(r).dropna()
    n = len(r)
    rows = []
    prev = 0
    for q in splits[1:]:
        i = int(round(q * n))
        seg = r.iloc[prev:i]
        if len(seg) < 4:
            prev = i
            continue
        rows.append(
            {"区间": str(seg.index.min())[:10] + "~" + str(seg.index.max())[:10],
             "期数": len(seg), "年化": round(annualized_return(seg, ppy), 4),
             "Sharpe": round(sharpe(seg, ppy), 3), "t(NW)": round(t_stat(seg.values), 2)}
        )
        prev = i
    return pd.DataFrame(rows)


def block_bootstrap_mean_ci(r, block: int = 6, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """移动块自助法：均收益的置信区间。与 HAC 互为交叉验证（两条路不一致说明有段异常）。"""
    x = np.asarray(pd.Series(r).dropna().values, dtype=float)
    n = len(x)
    b = int(block)
    if n < 2 * b:
        raise ValueError("样本太短，块自助不可用")
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / b))
    starts = rng.integers(0, n - b + 1, size=(int(n_boot), nblocks))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(int(n_boot), -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(np.mean(x)), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def capacity_report(
    weights: pd.DataFrame,
    adv: pd.DataFrame,
    participation: float = 0.05,
    spread_bps: float = 5.0,
    k_sqrt: float = 0.5,
    sigma_daily: float = 0.02,
    rebal_per_year: int = 12,
    n_names_min: int = 5,
) -> pd.DataFrame:
    """容量与冲击成本（显式模型，不是拍脑袋）。

    约束：单次调仓对某只票的成交额 |dw| x AUM <= participation x ADV_i
      => AUM 上限 = min_i (participation x ADV_i / |dw_i|)（取分位数而非最小值，防单点噪声）
    冲击：单边 bps = spread/2 + k_sqrt x sigma_daily x sqrt(order/ADV) x 1e4（平方根定律）
    两个模型的参数都是公开经验值，不是本策略拟合出来的；参数写在这里就是要被质疑的。
    """
    w = weights
    dw = w.diff().abs()
    dw.iloc[0] = w.abs().iloc[0]
    a = adv.reindex(index=w.index, columns=w.columns)
    per_name = pd.DataFrame(np.where(dw.values > 0, participation * a.values / np.where(dw.values > 0, dw.values, np.nan), np.nan),
                            index=w.index, columns=w.columns)
    cap = per_name.quantile(0.10, axis=1).to_frame("AUM容量上限(元)")
    order_share = (dw / a).replace([np.inf, -np.inf], np.nan)
    impact = (spread_bps / 2.0 + k_sqrt * float(sigma_daily) * np.sqrt(order_share.clip(lower=0)) * 1e4).mean(axis=1)
    out = cap.copy()
    out["单次调仓估计单边冲击bp"] = impact.round(2)
    out["有约束的票数"] = (dw > 0).sum(axis=1)
    out = out[(out["有约束的票数"] >= int(n_names_min))].dropna(how="all")
    if len(out) == 0:
        return pd.DataFrame([{"提示": "换手为 0 或 ADV 缺失，容量无法估计"}])
    return pd.DataFrame(
        [
            {"口径": "AUM容量上限(元) 中位数", "值": round(float(out["AUM容量上限(元)"].median()), 0)},
            {"口径": "AUM容量上限(元) 10分位", "值": round(float(out["AUM容量上限(元)"].quantile(0.10)), 0)},
            {"口径": "参与率假设", "值": participation},
            {"口径": "调仓频率(次/年)", "值": rebal_per_year},
            {"口径": "该容量下估计单边冲击bp", "值": round(float(out["单次调仓估计单边冲击bp"].median()), 2)},
            {"口径": "有约束票数 中位数", "值": round(float(out["有约束的票数"].median()), 1)},
        ]
    )

def deflated_t_threshold(n_trials: int, alpha: float = 0.05) -> float:
    """试过 n 个变体后，报告"最好那个"所需的最小 |t|（Bonferroni 化，Harvey-Liu-Zhu 2016 的思想）。

    这是独立近似：变体之间高度相关时它偏保守（门槛偏高）。
    精确的 DSR 需要变体间相关结构，本项目的数据量撑不起那个估计，所以用偏保守的下界，
    并在报告里写清"这个门槛是近似的、偏严"。
    """
    return float(norm.ppf(1.0 - float(alpha) / (2.0 * max(int(n_trials), 1))))


class VariantLog:
    """变体登记簿。反判据 5 的执行机制：只许在记录完整的前提下报最好值。

    用法：每次跑一个变体就 log 一次；报告里必须打印 summary()，
    它给出 N、最好值、中位数、最好值的排名，以及按 N 抬高后的门槛。
    """

    def __init__(self, name: str = "实验") -> None:
        self.name = name
        self.rows: list[dict] = []

    def log(self, variant: str, metric: str, value: float, t: float | None = None, note: str = "") -> None:
        self.rows.append({"变体": variant, "指标": metric, "值": float(value), "t": None if t is None else float(t), "备注": note})

    def table(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=["变体", "指标", "值", "t", "备注"])
        df = pd.DataFrame(self.rows)
        return df.sort_values(["指标", "值"], ascending=[True, False]).reset_index(drop=True)

    def summary(self, metric: str, better: str = "max") -> pd.DataFrame:
        df = self.table()
        df = df[df["指标"] == metric]
        if df.empty:
            raise ValueError("没有指标 " + metric + " 的记录")
        n = len(df)
        best = df["值"].max() if better == "max" else df["值"].min()
        rank = int((df["值"] > best).sum() + 1) if better == "max" else int((df["值"] < best).sum() + 1)
        bt = df.loc[df["值"].idxmax() if better == "max" else df["值"].idxmin(), "t"]
        thr = deflated_t_threshold(n)
        bt = float(bt) if bt is not None and not pd.isna(bt) else float("nan")
        return pd.DataFrame(
            [
                {"口径": "实验名", "值": self.name},
                {"口径": "指标", "值": metric},
                {"口径": "变体数 N(必须披露)", "值": n},
                {"口径": "最好值", "值": round(float(best), 4)},
                {"口径": "中位数(更接近真实期望)", "值": round(float(df["值"].median()), 4)},
                {"口径": "最差值", "值": round(float(df["值"].min() if better == "max" else df["值"].max()), 4)},
                {"口径": "最好值的 t", "值": round(bt, 2) if np.isfinite(bt) else None},
                {"口径": "按 N 抬高后的 |t| 门槛", "值": round(thr, 2)},
                {"口径": "最好值是否过门槛", "值": "是" if np.isfinite(bt) and abs(bt) >= thr else "否"},
            ]
        )

    def markdown(self) -> str:
        return self.table().to_markdown(index=False)


def fwd_return(tr, n: int = 1):
    """评估专用：t 之后 n 期的收益（用于 IC / 因子回归的因变量）。

    这是全工程唯一允许出现"向未来取数"的地方，而且它只返回**因变量**，
    不参与任何信号构造：factors / pipeline / portfolio 里 import 它就是前视 bug。
    写在这一层是有意的——评审只要 grep 这个函数名就知道未来收益出现在哪。
    """
    n = int(n)
    if n <= 0:
        raise ValueError("fwd_return 需要 n>=1，收到 " + str(n))
    past = tr / lag.shift_rows(tr, n) - 1.0
    return past.shift(-n)


def fwd_return_over(tr, n_back: int = 1, skip: int = 1):
    """t 之后 skip 期开始、跨度 n_back 的未来收益（避免"用明天收盘成交"的口径歧义）。"""
    n_back, skip = int(n_back), int(skip)
    if n_back < 1 or skip < 0:
        raise ValueError("需要 n_back>=1 且 skip>=0")
    end = tr.shift(-(skip + n_back))
    start = tr.shift(-skip)
    return end / start - 1.0
