"""L10 · 报告层：机器强制的防伪造闸门 + markdown 表输出。

为什么要有这个模块：上一版报告的毛病不是算错，是"拿模拟数字当真实结论"。
人写的纪律会被自己绕过，所以把纪律写成代码：

- kind="synthetic"：只能写到 reports/selftest/ 下，正文必须带 SYNTHETIC-CLIP 标记；
- kind="real"：正文里出现 SYNTHETIC-CLIP 直接报错；
- 任何写出动作都追加到 reports/MANIFEST.md（文件名 / 口径 / 时间 / 内容摘要）。

这样"这份数字是模拟的还是真实的"不靠读者的信任，靠文件系统的位置和一个字符串。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import os

import numpy as np
import pandas as pd

SYNTH_MARK = "SYNTHETIC-CLIP"
KINDS = ("synthetic", "real")


class FabricationError(RuntimeError):
    pass


def md_table(df: pd.DataFrame, floatfmt: str = "%.6g") -> str:
    """DataFrame -> markdown 表。不引 tabulate：少一个依赖，少一个坏掉的地方。"""
    if df is None:
        return "_(空)_"
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [" / ".join(str(x) for x in c) for c in d.columns]
    if isinstance(d.index, pd.MultiIndex):
        d.index = [" / ".join(str(x) for x in i) for i in d.index]
    d = d.reset_index() if d.index.name is not None or not isinstance(d.index, pd.RangeIndex) else d
    def fmt(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else floatfmt % float(v)
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, pd.Timestamp):
            return str(v.date())
        return str(v)

    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


@dataclasses.dataclass
class Written:
    path: str
    kind: str
    sha: str
    n_bytes: int


class ReportWriter:
    """按口径分流的报告写入器。规则见模块 docstring，违反就抛 FabricationError。"""

    def __init__(self, root: str, kind: str) -> None:
        if kind not in KINDS:
            raise FabricationError("kind 只能是 " + "/".join(KINDS))
        self.root = os.path.abspath(root)
        self.kind = kind
        self.written: list[Written] = []

    def _check(self, relpath: str, body: str) -> None:
        rel = str(relpath).replace("\\", "/")
        if self.kind == "synthetic":
            if not rel.startswith("selftest/"):
                raise FabricationError("模拟数据的产物只能落在 selftest/ 下，收到 " + rel)
            if SYNTH_MARK not in body:
                raise FabricationError("模拟报告正文必须带 " + SYNTH_MARK + " 标记：" + rel)
        else:
            if rel.startswith("selftest/"):
                raise FabricationError("selftest/ 是模拟数据专用目录，真实结果不许写进去：" + rel)
            if SYNTH_MARK in body:
                raise FabricationError(
                    "真实数据报告正文里出现了 " + SYNTH_MARK + "：模拟数字混进结论，拒绝写出 " + rel
                )

    def write(self, relpath: str, body: str) -> Written:
        self._check(relpath, body)
        path = os.path.join(self.root, str(relpath).replace("/", os.sep))
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(body)
        raw = body.encode("utf-8")
        w = Written(path=path, kind=self.kind, sha=hashlib.sha256(raw).hexdigest()[:12], n_bytes=len(raw))
        self.written.append(w)
        self._manifest(w, relpath)
        return w

    def write_doc(self, relpath: str, title: str, blocks, stamp: str | None = None) -> Written:
        """blocks = [(小节标题, DataFrame 或 markdown 字符串), ...]。"""
        parts = ["# " + title, ""]
        if stamp:
            parts += ["> 口径标记：" + stamp, ""]
        for head, obj in blocks:
            parts += ["## " + head, ""]
            parts += [obj if isinstance(obj, str) else md_table(obj), ""]
        return self.write(relpath, "\n".join(parts))

    def _manifest(self, w: Written, relpath: str) -> None:
        path = os.path.join(self.root, "MANIFEST.md")
        head = "# 产物登记（每次写出自动追加）\n\n| 文件 | 口径 | sha256前12 | 字节 | 时间 |\n|---|---|---|---|---|\n"
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(head)
        line = "| %s | %s | %s | %d | %s |\n" % (
            relpath, w.kind, w.sha, w.n_bytes, dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)

    def try_real_with_synth_mark(self) -> bool:
        """自检：确认闸门真的会拦住混入口径的写法。返回 True 表示闸门有效。"""
        try:
            self._check("memo.md", "x " + SYNTH_MARK + " y")
            return False
        except FabricationError:
            return True


MEMO_SKELETON = """# 一页 memo（作品①）

## 1. 结论
一句话说清：这条流水线现在能证明什么、不能证明什么。不许写"策略有效"。

## 2. 数据与偏差
数据源、区间、宇宙口径、复权口径、退市处理、财务公告日口径。
每条都指到 DATA_SOURCES.md 的哪一行。

## 3. 结果
因子对齐表 / 收益与换手 / 成本敏感性 / 容量。收益与换手必须并列。

## 4. 稳健性
执行时点（T0 vs T1）、分位组数、winsor 口径、样本分段、剔小市值。
测了几个变体就写几个（反判据 5：只报最好的那一个判不合格）。

## 5. 与文献不符的三条解释
写出至少三条**具体**的、可被数据否证的解释，并说明用什么检验能区分它们。

## 6. 已知缺陷（不少于 5 条，与 KNOWN_BUGS.md 同步）
包括"不知道怎么测"的那一类。
"""


def memo_skeleton() -> str:
    return MEMO_SKELETON
