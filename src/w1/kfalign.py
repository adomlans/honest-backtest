"""L9-KF · 对齐层：自建 SMB / HML / MOM 组合收益，与 Ken French 官方序列逐月对齐。

README 硬判据 1 的执行者。这一步不是"跑个相关系数看看"，而是把
"我的组合构造代码有没有错"变成一个外人能否证的数字：相关系数、均值差、
差值的 Newey-West t、beta、alpha、日期覆盖，六个数一起看。

分组口径全部做成参数并写进输出。对不齐时先看口径，别看代码。
"""
from __future__ import annotations

import dataclasses
import os
import re

import numpy as np
import pandas as pd

from . import metrics as MT
from .kf import KFDataError, KFTable

SEP = " | "

# 布局表单一事实源：2026-12-16 起从证据目录 data/raw/kf/ 搬到 config/kf_layout.json。
# io_raw 的门只豁免登记表自己：派生配置落 raw 目录必报 UNREGISTERED，假报警会杀死门。
# 正解是搬文件，不是给门开豁免（削弱门 = 禁止）。
LAYOUT_REL = os.path.join("config", "kf_layout.json")


def split_labels(columns) -> list[tuple]:
    out = []
    for c in columns:
        parts = [p.strip() for p in str(c).split(SEP)]
        if len(parts) == 1:
            parts = parts + [""]
        out.append(tuple(parts))
    return out


def _level_positions(labels: list[tuple], axis: int) -> np.ndarray:
    """把某一维的标签按数值排序，返回每列在该维里的名次（0 = 最小）。"""
    def key(s: str) -> float:
        m = re.findall(r"-?\d+(?:\.\d+)?", str(s))
        return float(m[0]) if m else np.nan

    vals = np.array([key(l[axis]) for l in labels], dtype=float)
    if np.isnan(vals).any():
        raise KFDataError(
            "第 " + str(axis) + " 维标签里取不到数字，无法排序分级。先跑 kf.inspect 看真实列名，"
            "再在 layout.json 里确认哪一维是什么。"
        )
    order = pd.Series(vals).rank(method="dense").to_numpy() - 1.0
    return order


def _pick(order: np.ndarray, n_groups: int, ranks: list[int]) -> list[int]:
    want = {int(r) for r in ranks}
    pos = [i for i, o in enumerate(order) if int(o) in want]
    if not pos:
        raise KFDataError("分组秩 " + str(sorted(want)) + " 在该维里不存在（该维共 " + str(n_groups) + " 组）")
    return pos


@dataclasses.dataclass
class SpreadBuild:
    name: str
    series: pd.Series
    spec: str
    n_cols_used: int


def _spread(frame: pd.DataFrame, axis: int, first_ranks: list[int], second_ranks: list[int], name: str) -> SpreadBuild:
    labels = split_labels(frame.columns)
    order = _level_positions(labels, axis)
    ng = int(order.max()) + 1
    lo = _pick(order, ng, first_ranks)
    hi = _pick(order, ng, second_ranks)
    # 方向约定：返回 mean(被减组) - mean(减数组)。调用方负责哪一组该排在前面，
    # 符号搞反时 alignment_report 会给出 corr 接近 -1 的结果（判据 1 直接不过）。
    s = frame.iloc[:, lo].mean(axis=1) - frame.iloc[:, hi].mean(axis=1)
    s.name = name
    spec = "被减组秩 %s 减 减数组秩 %s，该维共 %d 组，用到 %d 列" % (
        sorted(first_ranks), sorted(second_ranks), ng, len(lo) + len(hi)
    )
    return SpreadBuild(name=name, series=s, spec=spec, n_cols_used=len(lo) + len(hi))


def build_smb(frame: pd.DataFrame, size_axis: int = 1, n_low: int = 1, n_high: int = 1) -> SpreadBuild:
    """SMB：size 维最小 n_low 组均值 减 最大 n_high 组均值（5x5 表默认两端各 1 行）。"""
    labels = split_labels(frame.columns)
    ng = int(_level_positions(labels, size_axis).max()) + 1
    if ng < 2:
        raise KFDataError("size 维只有 %d 组，做不了规模价差" % ng)
    return _spread(frame, size_axis, list(range(n_low)), list(range(ng - n_high, ng)), "SMB")


def build_hml(frame: pd.DataFrame, value_axis: int = 0, n_value: int = 2, n_growth: int = 1) -> SpreadBuild:
    """HML：B/M 维最高 n_value 组均值 减 最低 n_growth 组均值。

    官方 2x3 口径是价值侧 2 组、成长侧 1 组；5 分位表沿用同一比例只是近似，
    对不齐时先改这两个参数，再怀疑代码。
    """
    labels = split_labels(frame.columns)
    ng = int(_level_positions(labels, value_axis).max()) + 1
    if ng < 3:
        raise KFDataError("价值维只有 %d 组，做不了价值价差" % ng)
    return _spread(frame, value_axis, list(range(ng - n_value, ng)), list(range(n_growth)), "HML")


def build_mom(frame: pd.DataFrame, n_top: int = 3, n_bottom: int = 3, score_axis: int = 0) -> SpreadBuild:
    """MOM：过去 12-2 月排名最高的 n_top 组均值 减 最低 n_bottom 组均值（十分位默认 3/3）。"""
    labels = split_labels(frame.columns)
    ng = int(_level_positions(labels, score_axis).max()) + 1
    if ng < 4:
        raise KFDataError("动量维只有 %d 组，十分位动量至少需要 4 组" % ng)
    return _spread(frame, score_axis, list(range(ng - n_top, ng)), list(range(n_bottom)), "MOM")


def _resolve_cols(frame: pd.DataFrame, names: list, what: str) -> list:
    """把一串列名逐个解析：精确匹配；为空/重复/不存在都报错，绝不猜。"""
    if not names:
        raise KFDataError("%s 为空：显式列名必须人工逐个确认，这正是不许猜的地方" % what)
    out, seen = [], set()
    for nm in names:
        got = [c for c in frame.columns if str(c) == str(nm)]
        if not got:
            raise KFDataError(
                "%s：列 %r 不存在。这张表的真实列名：%s"
                % (what, nm, " | ".join(map(str, list(frame.columns))))
            )
        if len(got) > 1:
            raise KFDataError("%s：列 %r 命中 %d 列（表内重名），无法定位" % (what, nm, len(got)))
        c = got[0]
        if c in seen:
            raise KFDataError("%s：列 %r 在清单里出现两次" % (what, nm))
        seen.add(c)
        out.append(c)
    return out


def build_col_groups(frame: pd.DataFrame, 被减列=None, 减列=None, name: str = "显式价差") -> SpreadBuild:
    """显式列名价差：mean(被减列组) - mean(减列组)。

    为什么需要它：5x5 表的 25 列是不完整交叉（2+3+5+5+5+3+2），n1 x n2 = 25 拆不出整数，
    relabel_two_dims 的二维重贴放不进去；而官方 2x3 构造库里不分发，只能用 5x5 的角做近似。
    所以每个因子用哪些列，人工逐列写死在 kf_layout.json 里——列名对不上立刻报错，不猜。
    """
    a = _resolve_cols(frame, list(被减列 or []), "被减列组")
    b = _resolve_cols(frame, list(减列 or []), "减列组")
    s = frame[a].mean(axis=1) - frame[b].mean(axis=1)
    s.name = name
    spec = "被减 %d 列 %s 减 %d 列 %s" % (len(a), a, len(b), b)
    return SpreadBuild(name=name, series=s, spec=spec, n_cols_used=len(a) + len(b))


def build_official_col(frame: pd.DataFrame, 列=None, name: str = "") -> SpreadBuild:
    """直接取官方因子表的一列作为"自建"序列——用于跨文件互校（如 3FF SMB vs 5FF 2x3 SMB）。

    这个构造不产出新因子，只是把官方列本身放进同一套审计流水线，
    让报告直接给出两个文件之间该列的互校结论（corr / 均值差 / beta）。
    """
    if not 列:
        raise KFDataError("build_official_col：列为空：必须写明取哪一列")
    got = [c for c in frame.columns if str(c) == str(列)]
    if len(got) != 1:
        raise KFDataError(
            "build_official_col：列 %r 定位失败（命中 %d 个）。真实列名：%s"
            % (列, len(got), " | ".join(map(str, list(frame.columns))))
        )
    s = frame[got[0]].astype(float).rename(name or str(列))
    return SpreadBuild(name=name or str(列), series=s,
                       spec="官方列直取：%s" % 列, n_cols_used=1)


BUILDERS = {"SMB": build_smb, "HML": build_hml, "MOM": build_mom,
            "COL_GROUPS": build_col_groups, "OFFICIAL_COL": build_official_col}


def alignment_report(
    mine,
    official,
    label: str = "factor",
    corr_threshold: float = 0.999,
    max_mean_diff_bp: float = 5.0,
    beta_tolerance: float = 0.02,
    ppy: int = 12,
) -> pd.DataFrame:
    """自建序列 vs 官方序列的对齐审计（一行一个因子）。

    只看相关系数是不够的：两条完全同步但整体偏移 30bp 的序列 corr=1.0。
    所以同时看：corr、均值差(bp)、差值的 NW t、回归 beta 与 alpha、日期覆盖。
    """
    a = pd.Series(mine).dropna()
    b = pd.Series(official).dropna()
    a.index = pd.DatetimeIndex(pd.to_datetime(a.index))
    b.index = pd.DatetimeIndex(pd.to_datetime(b.index))
    j = pd.concat([a.rename("mine"), b.rename("official")], axis=1).dropna()
    n = int(len(j))
    notes = []
    if n < 24:
        return pd.DataFrame(
            [{"因子": label, "重叠期数": n, "判定": "FAIL", "说明": "重叠期数不足 24，无法判定"}]
        )
    d = (j["mine"] - j["official"]).to_numpy(dtype=float)
    corr = float(np.corrcoef(j["mine"], j["official"])[0, 1])
    mdiff_bp = float(d.mean() * 1e4)
    # 差值方差为 0（完全一致的副本）时 NW t 是 0/0，报出来会是 1e16 这种荒谬数字
    t_diff = float(MT.t_stat(d, ppy=ppy)) if float(np.std(d)) > 1e-12 else 0.0
    reg = MT.ols_hac(j["official"].to_numpy(dtype=float), j["mine"].to_numpy(dtype=float)[:, None], add_const=True)
    beta, alpha = float(reg["beta"][1]), float(reg["beta"][0])
    t_alpha = float(reg["t"][0]) if float(np.std(reg["resid"])) > 1e-12 else float("nan")
    cover = n / float(max(len(a), 1))
    if cover < 0.98:
        notes.append("只重叠 %.1f%% 的自建样本：先查日历口径" % (cover * 100))
    if abs(beta - 1.0) > 0.02:
        notes.append("beta=%.4f 偏离 1：多半是分组或加权口径不同" % beta)
    if abs(alpha) * 1e4 > max_mean_diff_bp:
        notes.append("alpha=%.1fbp/期：官方序列整体更高，检查是否漏了退市收益" % (alpha * 1e4))
    ok = (
        corr >= float(corr_threshold)
        and abs(mdiff_bp) <= float(max_mean_diff_bp)
        and abs(beta - 1.0) <= float(beta_tolerance)
    )
    return pd.DataFrame(
        [
            {
                "因子": label,
                "重叠期数": n,
                "覆盖": round(cover, 4),
                "相关系数": round(corr, 6),
                "均值差bp": round(mdiff_bp, 3),
                "t_NW(差值)": round(t_diff, 3),
                "beta": round(beta, 5),
                "alpha_bp每期": round(alpha * 1e4, 3),
                "t_alpha": round(t_alpha, 3),
                "corr阈值": corr_threshold,
                "beta容差": beta_tolerance,
                "均值差阈值bp": max_mean_diff_bp,
                "判定": "PASS" if ok else "FAIL",
                "说明": "; ".join(notes) if notes else "",
            }
        ]
    )


def alignment_pass(report: pd.DataFrame) -> bool:
    if report is None or len(report) == 0 or "判定" not in report.columns:
        return False
    return bool((report["判定"] == "PASS").all())


def write_layout_template(path: str, tables: dict) -> str:
    """把每张 KF 表的真实列名写成 layout.json 模板，让用户确认哪一维是什么。

    这一步不许跳过：列名是解析出来的猜测，分组轴向猜错了因子就废了。
    """
    import json
    import os

    payload = {}
    for name, tb in tables.items():
        labels = split_labels(tb.frame.columns)
        payload[name] = {
            "freq": tb.freq,
            "n_rows": int(tb.frame.shape[0]),
            "n_cols": int(tb.frame.shape[1]),
            "col_dim2_examples": sorted({l[1] for l in labels})[:8],
            "col_dim1_examples": sorted({l[0] for l in labels})[:8],
            "dim1_is": "",
            "dim2_is": "",
            "group_counts": {},
            "notes": tb.notes,
        }
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path
