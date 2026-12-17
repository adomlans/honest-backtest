# -*- coding: utf-8 -*-
"""L10 · Ken French 数据库解析 + 与官方因子序列对齐（README 硬判据 1）。

为什么第一关是这个：自建流水线的常见错误（缺失值标记、月末口径、退市收益、
分组断点、缩尾）在 A 股数据上无法证伪——你没有标准答案。
KF 数据库给出 1926 年至今公开的官方因子序列，是免费的标准答案。
自建 MOM/HML/SMB 若不能把相关系数推到 0.999 以上，后面所有结论都不知建立在什么之上。

不硬编码列名的原因：KF 的分组合并文件表头有TXT（两行表头、2 个以上空格分列）和
CSV（单行表头、逗号分隔）两种写法，版本之间列名与断点标签也变过。
所以流程是：先 inspect，再在 layout.json 里人工确认列名，解析器只在"确认过的映射"上下注。
猜错列名却静默跑出结果，是最糟糕的一类错误。
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

MISSING_MARKERS = (-99.99, -99.999, -99.9999)
_DATE6 = re.compile(r"^\d{6}$")
_DATE8 = re.compile(r"^\d{8}$")
_YEAR4 = re.compile(r"^\d{4}$")


class KFDataError(ValueError):
    pass


@dataclasses.dataclass
class KFTable:
    name: str
    frame: pd.DataFrame          # 索引=日期，值已换算成小数（原始数据是百分数）
    freq: str                    # 'M' | 'D'
    units: str
    missing: int
    notes: list
    delim: str = "ws"            # 'ws' = TXT 的两空格分列；'csv' = 逗号分隔
    raw_header: list = dataclasses.field(default_factory=list)
    raw: str = ""                # 原文：多块堆叠文件要先按小节标签切块再解析，切块需要原文

    def describe(self) -> str:
        lines = [
            "表 %s: %d 行 x %d 列, 频率 %s, 分隔 %s, 单位 %s, 缺失标记转 NaN 共 %d 个"
            % (self.name, len(self.frame), self.frame.shape[1], self.freq, self.delim, self.units, self.missing),
            "日期范围: %s ~ %s" % (self.frame.index[0].date(), self.frame.index[-1].date()),
            "列: " + " | ".join(map(str, list(self.frame.columns)[:30])),
        ]
        lines += ["备注: " + n for n in self.notes]
        return "\n".join(lines)


def _split_fields(line: str, csv: bool = False) -> list[str]:
    """TXT 用 2 个以上空格分列（单个空格属于列名内部，如 '0 - 20 Value'）；CSV 用逗号。"""
    s = line.strip()
    if csv:
        return [p.strip() for p in s.split(",")]
    return [p.strip() for p in re.split(r"\s{2,}", s)]


def _first_token(line: str) -> str:
    s = line.strip()
    return re.split(r"[,\s]+", s, maxsplit=1)[0] if s else ""


def _is_date(tok: str) -> bool:
    return bool(_DATE6.match(tok) or _DATE8.match(tok))


def parse_kf_text(text: str, name: str = "kf") -> KFTable:
    """鲁棒解析：跳过表头噪声、支持 TXT/CSV 两种分隔、支持两行表头、识别 -99.99、百分数转小数。"""
    lines = text.splitlines()
    i0 = None
    for i, ln in enumerate(lines):
        if _is_date(_first_token(ln)):
            i0 = i
            break
    if i0 is None:
        raise KFDataError(name + "：找不到以 YYYYMM/YYYYMMDD 开头的数据行，可能不是 KF 时序文件")
    first = lines[i0].strip()
    is_csv = "," in first and len(first.split(",")) >= 2
    delim = "csv" if is_csv else "ws"

    notes: list[str] = []
    units = "percent per period -> 已除以 100"
    for ln in lines[:i0]:
        low = ln.lower()
        if "missing" in low:
            notes.append(ln.strip())
        if "percent" in low and "annual" in low:
            units = "percent annualized -> 已除以 100，未去年化"
            notes.append("注意：该表为年化百分数，与其他表比较前要先换算")
    if is_csv:
        notes.append("逗号分隔（CSV 版）：表头按逗号切分")

    data_rows, bad = [], 0
    for ln in lines[i0:]:
        if not ln.strip():
            continue
        toks = _split_fields(ln, is_csv)
        if not _is_date(toks[0]):
            if toks[0].startswith("*") or toks[0].lower().startswith("acknowledg"):
                break
            bad += 1
            continue
        data_rows.append(toks)
    if bad:
        notes.append("有 %d 行非数据行被跳过" % bad)
    if not data_rows:
        raise KFDataError(name + "：定位到数据区但没解析出任何一行")
    ncol = len(data_rows[0]) - 1
    ragged = [i for i, r in enumerate(data_rows) if len(r) - 1 != ncol]
    if ragged:
        raise KFDataError(
            name + "：第 %s 行的列数与首行不一致（%d vs %d）——分隔符判断错了还是表里有换行续行？"
            % (ragged[:3], len(data_rows[ragged[0]]) - 1, ncol)
        )
    freq = "D" if _DATE8.match(data_rows[0][0]) else "M"

    pre = [ln for ln in lines[:i0] if ln.strip()]
    label_rows: list[list[str]] = []
    def _hdr(ln):
        """把一行表头切成 ncol 个字段；带 Date 前导列时去掉它。切不出 ncol 个就返回 None。"""
        f = _split_fields(ln, True)
        if len(f) == ncol + 1 and f[0].lower() in ("date", ""):
            f = f[1:]
        return f if len(f) == ncol else None

    if is_csv:
        # CSV 版：表头是数据区上方最后一条能切成 ncol 字段的行；
        # 若它上面还有一条同样 ncol 字段、且含空格子（跨列合并的断点标签）的行，就是两行表头。
        for k in range(len(pre) - 1, -1, -1):
            f = _hdr(pre[k])
            if f is None:
                continue
            if k > 0:
                up = _hdr(pre[k - 1])
                if up is not None and any(x == "" for x in up):
                    label_rows = [up, f]
                else:
                    label_rows = [f]
            else:
                label_rows = [f]
            break
    else:
        cands = [ln for ln in pre if len(_split_fields(ln)) == ncol]
        label_rows = [_split_fields(ln) for ln in cands[-2:]]

    axis_names = [ln.strip() for ln in pre
                  if not any(ln.strip() == " ".join(r) or _split_fields(ln) == r or _split_fields(ln, True) == r
                             for r in label_rows)]

    if len(label_rows) >= 2:
        # 两行表头：每个维度各自沿列方向向前填充（KF 的断点标签是跨列合并写的）
        cols, carry = [], [""] * len(label_rows)
        for j in range(ncol):
            parts = []
            for k, row in enumerate(label_rows):
                f = row[j]
                if f:
                    carry[k] = f
                parts.append(f if f else carry[k])
            cols.append(" | ".join([p for p in parts if p]))
        notes.append("两行表头：列名 = 维度1 | 维度2（请在 kf_layout.json 里确认哪一维是什么）")
    elif len(label_rows) == 1:
        cols = list(label_rows[0])
        notes.append("单行表头：列名直接取表头；两维合并名（如 '1 - 20 Value 0 - 20'）需要人工拆维")
    else:
        cols = ["col_%d" % (j + 1) for j in range(ncol)]
        notes.append("未找到表头行，列名为占位名：必须人工确认后才能用")
    if len(cols) != ncol:
        notes.append("表头字段数 %d 与数据列数 %d 不一致：列名不可信，先跑 inspect" % (len(cols), ncol))
        cols = ["col_%d" % (j + 1) for j in range(ncol)]

    idx = pd.to_datetime([r[0] for r in data_rows], format=("%Y%m%d" if freq == "D" else "%Y%m"))
    vals = np.array([[np.nan if float(x) in MISSING_MARKERS else float(x) / 100.0 for x in r[1:]]
                     for r in data_rows])
    df = pd.DataFrame(vals, index=idx, columns=cols)
    df.index.name = "date"
    if axis_names:
        notes.append("轴/说明行: " + " / ".join(axis_names[:3]))
    return KFTable(name=name, frame=df, freq=freq, units=units, missing=int(np.isnan(vals).sum()),
                   notes=notes, delim=delim, raw_header=list(cols), raw=text)


_SECTION_LINE = re.compile(r"^\s{2,}\S")


def section_labels(text: str) -> list:
    """找多块堆叠文件里的小节标签行：[(行号(0基), 标签文本)]。

    规则：行以 >=2 个空格开头且后跟非空白，且首 token 不是 6/8 位日期、不是 4 位年份。
    年份排除是必须的：年度数据行形如 '  1927,  46.8119, ...'（2 空格缩进），
    不排除会把它们当标签——25 表实测 222 个伪标签 vs 正确的 24 个。
    表头行以 ',' 开头、无前导空格，不匹配本规则。
    """
    out = []
    for i, ln in enumerate(text.splitlines()):
        if not _SECTION_LINE.match(ln):
            continue
        tok = ln.strip().split(",")[0].strip()
        first = re.split(r"\s+", tok, maxsplit=1)[0] if tok else ""
        if _is_date(first) or _YEAR4.match(first):
            continue
        out.append((i, ln.strip()))
    return out


def parse_kf_section(text: str, label: str, name: str = "kf") -> KFTable:
    """按小节标签从多块堆叠文件里切出单独一块再解析。

    KF 的合并文件把多张表叠在同一段文本里（价值加权/等权/公司数/市值/BE-ME/OP/投资…），
    整表一次解析会把所有块的日期拼在一起（25 表 8744 行 = 6x1204 + 2x760）。
    切片 = 标签行 -> 下一标签行（不含），整段交 parse_kf_text（自动找首日期行 + 回溯表头）。
    标签匹配：子串命中，先大小写敏感、再忽略大小写；0 处或多处命中都报错，绝不猜。
    """
    lines = text.splitlines()
    labels = section_labels(text)
    hits = [(i, lb) for i, lb in labels if label in lb]
    if not hits:
        hits = [(i, lb) for i, lb in labels if label.lower() in lb.lower()]
    if not hits:
        raise KFDataError(
            name + "：找不到小节标签 %r。该文件的全部小节标签：%s"
            % (label, " / ".join("L%d %s" % (i + 1, lb) for i, lb in labels)))
    if len(hits) > 1:
        raise KFDataError(
            name + "：小节标签 %r 命中 %d 处（L%s）：切块标签必须唯一，请写得更完整"
            % (label, len(hits), ", ".join("L%d" % (i + 1) for i, _ in hits)))
    i0, lb = hits[0]
    nxt = len(lines)
    for i, _ in labels:
        if i > i0:
            nxt = i
            break
    seg = "\n".join(lines[i0 + 1:nxt])
    tb = parse_kf_text(seg, name)
    tb.notes.insert(0, "切块：标签 L%d %r，切片到下一标签行为止（不含）" % (i0 + 1, lb))
    return tb


def relabel_two_dims(table: KFTable, dim1: list, dim2: list, major: str = "dim1") -> KFTable:
    """按人工声明的两组标签重贴二维列名，彻底绕开"猜表头"。

    KF 的 5x5 分组合并文件有两种排布（先走完一个价值组再换规模组 / 反之），
    两种排布下同一列的含义完全不同，而表头本身分不清——所以这里要求人显式声明：
      dim1/dim2 = 两个维度的标签（顺序与文件里的出现顺序一致）
      major     = "dim1" 表示 dim1 变化慢（外层循环），"dim2" 表示 dim2 变化慢。
    列数对不上直接报错，不许默默截断。
    """
    n1, n2 = len(dim1), len(dim2)
    ncols = int(table.frame.shape[1])
    if n1 * n2 != ncols:
        raise KFDataError(
            "声明的标签组合 %d x %d = %d 列，与表里的 %d 列不符：先跑 --list 核对"
            % (n1, n2, n1 * n2, ncols))
    if major not in ("dim1", "dim2"):
        raise KFDataError('major 只能是 "dim1" 或 "dim2"')
    if major == "dim1":
        cols = ["%s | %s" % (dim1[i // n2], dim2[i % n2]) for i in range(ncols)]
    else:
        cols = ["%s | %s" % (dim1[i % n1], dim2[i // n1]) for i in range(ncols)]
    fr = table.frame.copy()
    fr.columns = cols
    notes = list(table.notes) + ["列名按 kf_layout.json 的显式声明重贴：major=%s, dim1=%s, dim2=%s"
                                 % (major, dim1, dim2)]
    return dataclasses.replace(table, frame=fr, notes=notes)


def read_kf_zip(path: str, keyword: str | None = None) -> dict:
    """读 zip 里的所有 CSV/TXT（或单个 member）。keyword 用来筛表名。

    同一张表常常同时有 .CSV 和 .TXT 两个版本：两个都读，键不同，正好互相交叉验证。
    """
    out = {}
    with zipfile.ZipFile(path) as z:
        for nm in z.namelist():
            base = nm.rsplit("/", 1)[-1]
            if "__MACOSX" in nm or base.startswith(".") or base.startswith("._"):
                continue
            if not nm.lower().endswith((".csv", ".txt")):
                continue
            if keyword and keyword.lower() not in nm.lower():
                continue
            try:
                out[nm] = parse_kf_text(z.read(nm).decode("latin-1"), name=nm)
            except KFDataError as exc:
                # 说明文件/无表头的杂项文件读不出很正常，但不能吞掉真表：打出来让人自己判断
                print("    跳过 %s：%s" % (nm, exc))
    if not out:
        raise KFDataError(path + " 里没有可解析的 CSV/TXT（keyword=" + str(keyword) + "）")
    return out


def inspect(path: str, keyword: str | None = None) -> str:
    tables = read_kf_zip(path, keyword)
    return "\n\n".join(t.describe() for t in tables.values())


def write_layout(path: str, tables: dict, alignments=None) -> str:
    """把已确认的 layout（含 对齐 段落）写盘。kfalign_run 用它做初稿。"""
    payload = {k: {"freq": tb.freq, "n_rows": int(tb.frame.shape[0]),
                   "n_cols": int(tb.frame.shape[1]), "delim": tb.delim,
                   "columns": [str(c) for c in tb.frame.columns]}
               for k, tb in tables.items()}
    if alignments is not None:
        payload["_说明"] = "对齐 段落里每条的表名/列名必须与上面登记的表名逐字符一致"
        payload["对齐"] = alignments
    d = os.path.abspath(path)
    if os.path.dirname(d):
        os.makedirs(os.path.dirname(d), exist_ok=True)
    with open(d, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return d
