"""L9 · 前缀不变性检测：本项目最重要的一个文件。

原理一句话：诚实的流水线在 t 日的输出只能依赖 t 及更早的数据。
所以把数据截断到 t 再重跑，在 t 日的结果必须与全样本运行完全一致（逐位相等，不是近似）：

    build(truncate(data, t))[t]  ==  build(data)[t]      对任意 t 成立

任何不等，都精确地指出一条可复现的前视泄漏，而且能定位到列（=到因子/模块）。

比"人工检查代码"强在哪：人工检查只能想到自己想得到的错；
这个检测器对"写错的 winsorize""按报告期用财务数据""用今天的行业分类"
"宇宙用今日快照""bfill 补缺失"一视同仁，全部现原形。

关键的诚实点：截断必须彻底。只切价格面板的行、不按公告日过滤财务长表、
不按上市日过滤宇宙，检测器自己就是瞎的。所以 restrict_panel 是这个文件的一部分，
而不是测试里的一个随手 lambda。
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import pandas as pd

from .calendar import Calendar

AVAIL_COL_DEFAULT = "avail_date"


def _cut(obj, t):
    """按语义选择截断方式。规则表在这里，不散落在各处。"""
    if isinstance(obj, Calendar):
        return obj.slice(t)
    if isinstance(obj, pd.Series):
        obj = obj.to_frame("value")
    if not isinstance(obj, pd.DataFrame):
        return obj
    if AVAIL_COL_DEFAULT in obj.columns:
        return obj[pd.to_datetime(obj[AVAIL_COL_DEFAULT]) <= pd.Timestamp(t)].copy(deep=True)
    if isinstance(obj.index, pd.DatetimeIndex):
        return obj.loc[:pd.Timestamp(t)].copy(deep=True)
    if "list_date" in obj.columns:
        return obj[pd.to_datetime(obj["list_date"]) <= pd.Timestamp(t)].copy(deep=True)
    return obj.copy(deep=True)


def restrict_panel(panel: dict, t) -> dict:
    """把数据面板截成"t 日收盘后能看到的世界"。"""
    t = pd.Timestamp(t)
    out = {}
    for k, v in panel.items():
        if isinstance(v, dict):
            out[k] = {kk: _cut(vv, t) for kk, vv in v.items()}
        else:
            out[k] = _cut(v, t)
    return out


def sample_dates(dates, n: int = 20, warmup: int = 12):
    d = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates)))
    n = int(max(1, min(int(n), len(d))))
    # warmup 是"开头至少跳过几期"，不是"只准在尾段抽样"：
    # 抽样必须铺开，否则前缀检测只看了样本最后三分之一，行业重分类那类坑根本进不了样本。
    lo = max(0, min(int(warmup), len(d) - n))
    idx = np.unique(np.linspace(lo, len(d) - 1, num=n).astype(int))
    return pd.DatetimeIndex(d.values[idx])


@dataclasses.dataclass
class Mismatch:
    date: pd.Timestamp
    column: str
    full: float
    prefix: float

    @property
    def abs_diff(self) -> float:
        a, b = self.full, self.prefix
        if a is None or b is None:
            return float("inf")
        return float(abs(a - b))


class PrefixReport:
    def __init__(self, name: str) -> None:
        self.name = name
        self.samples: list[pd.Timestamp] = []
        self.mismatches: list[Mismatch] = []
        self.cells_checked = 0
        self.errors: list[str] = []

    @property
    def ok(self) -> bool:
        return not self.mismatches and not self.errors

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"流水线": self.name, "抽样时点数": len(self.samples),
                 "检查格子数": self.cells_checked,
                 "不一致格子数": len(self.mismatches),
                 "运行错误数": len(self.errors),
                 "判定": "通过（未发现前视泄漏）" if self.ok else "不通过：存在前视泄漏"},
            ]
        )

    def worst(self, top: int = 15) -> pd.DataFrame:
        if not self.mismatches:
            return pd.DataFrame(columns=["date", "column", "全样本值", "截断重算值", "绝对差"])
        rows = [
            {"date": m.date, "column": m.column, "全样本值": m.full, "截断重算值": m.prefix, "绝对差": m.abs_diff}
            for m in sorted(self.mismatches, key=lambda x: (0 if np.isfinite(x.abs_diff) else 1, -abs(x.abs_diff) if np.isfinite(x.abs_diff) else 0))
        ]
        return pd.DataFrame(rows).head(int(top))

    def to_text(self) -> str:
        s = self.summary().iloc[0]
        lines = [
            "前缀不变性检测 · " + self.name,
            "  抽样时点数 %d / 检查格子数 %d / 不一致 %d / 运行错误 %d"
            % (s["抽样时点数"], s["检查格子数"], s["不一致格子数"], s["运行错误数"]),
            "  判定：" + s["判定"],
        ]
        w = self.worst()
        if len(w):
            lines.append("  最严重的几处（列名=定位线索，通常直接对应因子名）：")
            for r in w.to_dict("records"):
                lines.append(
                    "    %s  %-22s 全样本=%s 截断重算=%s |d|=%s"
                    % (str(r["date"])[:10], str(r["column"])[:22], r["全样本值"], r["截断重算值"], r["绝对差"])
                )
        for e in self.errors:
            lines.append("  错误：" + e)
        return "\n".join(lines)

class PrefixChecker:
    """对同一条流水线跑全样本与 N 个截断样本，比较在抽样时点上的输出。

    build(panel) -> DataFrame：索引必须是 DatetimeIndex，且**只能用到 t 及更早的信息**
    （这就是"信号只落在信息日"这条纪律的来源：成交日映射发生在 portfolio 层，
    所以 build 的输出天然是信息日上的值，截断后完全可比）。
    """

    def __init__(
        self,
        build: Callable[[dict], pd.DataFrame],
        panel: dict,
        dates=None,
        n_samples: int = 20,
        warmup: int = 12,
        samples=None,
        restrict: Callable[[dict, pd.Timestamp], dict] = restrict_panel,
        tol: float = 0.0,
        name: str = "pipeline",
    ) -> None:
        self.build = build
        self.panel = panel
        self.dates = pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(dates))) if dates is not None else None
        self.n_samples = int(n_samples)
        self.warmup = int(warmup)
        self.samples = None if samples is None else pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(samples)))
        self.restrict = restrict
        self.tol = float(tol)
        self.name = name

    def _dates(self, out: pd.DataFrame) -> pd.DatetimeIndex:
        if self.dates is not None:
            return self.dates
        return pd.DatetimeIndex(pd.to_datetime(pd.DatetimeIndex(out.index)))

    def run(self, raise_on_fail: bool = False) -> PrefixReport:
        rep = PrefixReport(self.name)
        full = self.build(self.panel)
        if not isinstance(full, pd.DataFrame):
            rep.errors.append("build 必须返回 DataFrame，实际 " + type(full).__name__)
            return rep
        dates = self._dates(full)
        samples = self.samples if self.samples is not None else sample_dates(dates, self.n_samples, self.warmup)
        for t in samples:
            t = pd.Timestamp(t)
            if t not in full.index:
                rep.errors.append("抽样时点 " + str(t.date()) + " 不在输出索引里：build 丢了行")
                continue
            try:
                pre = self.build(self.restrict(self.panel, t))
            except Exception as exc:  # 截断版跑不动本身就是结论
                rep.errors.append("截断到 %s 后流水线报错：%s: %s" % (str(t.date()), type(exc).__name__, exc))
                continue
            if t not in pre.index:
                rep.errors.append("截断到 %s 后输出里没有该时点" % str(t.date()))
                continue
            a, b = full.loc[t], pre.loc[t]
            cols = a.index.intersection(b.index)
            extra = a.index.difference(b.index).union(b.index.difference(a.index))
            if len(extra):
                rep.errors.append("截断后列集合变了：多了/少了 " + str(list(extra)[:5]))
            af = a.reindex(cols).to_numpy(dtype=float)
            bf = b.reindex(cols).to_numpy(dtype=float)
            na, nb = np.isnan(af), np.isnan(bf)
            same_nan = na == nb
            diff = np.abs(af - bf)
            bad = (~same_nan) | (~na & ~nb & (diff > self.tol))
            rep.samples.append(t)
            rep.cells_checked += int(len(cols))
            for j in np.where(bad)[0]:
                rep.mismatches.append(
                    Mismatch(date=t, column=str(cols[j]), full=None if na[j] else float(af[j]), prefix=None if nb[j] else float(bf[j]))
                )
        if raise_on_fail and not rep.ok:
            raise AssertionError(rep.to_text())
        return rep


def _lvl(c):
    """MultiIndex 列名取第一层（因子名），单层列名原样返回。"""
    return c[0] if isinstance(c, tuple) else str(c)


def locate(report: PrefixReport, owner: dict) -> pd.DataFrame:
    """把不一致的列映射到"该谁负责"。评审最关心的问题：错在哪个模块。"""
    w = report.worst(top=10 ** 6)
    if w.empty:
        return pd.DataFrame(columns=["column", "负责模块", "绝对差合计"])
    w["负责模块"] = w["column"].map(lambda c: owner.get(_lvl(c), owner.get("_default", "未知：请把列名加进 owner")))
    return w.groupby(["负责模块"], as_index=False).agg(
        不一致格子数=("column", "size"), 绝对差合计=("绝对差", "sum")
    ).sort_values("绝对差合计", ascending=False)
