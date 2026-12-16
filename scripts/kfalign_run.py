# -*- coding: utf-8 -*-
"""判据 1 的执行者：自建 SMB/HML/MOM 与 Ken French 官方序列对齐。

一件事先说清楚：**官方因子序列就在你下载的那几个 zip 里**（3FF/5FF 包里的 FactorsMonthly 表），
对齐这一步不需要联网。run_all.py 里那句"需要联网拉官方序列"是错的，这个脚本就是它的更正。

流程（每一步都不许猜）：
  1. python scripts/kfalign_run.py --list     看清 zip 里到底有哪些表、表名长什么样
  2. 把 --list 打出来的 "对齐" 段落粘进 config/kf_layout.json，逐条核对表名/列名/轴向
  3. python scripts/kfalign_run.py            跑对齐，产物 reports/kf_alignment.md，退出码即判定

"对齐" 段落缺失时本脚本**拒绝运行**（退出码 2）而不是自动猜表名：
猜对轴向前后相关系数都能有 0.95，只有人工确认才能区分"对上了"和"对错了但看不出来"。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import pandas as pd  # noqa: E402

from w1 import kf as KF  # noqa: E402
from w1 import kfalign as KA  # noqa: E402
from w1 import report as RP  # noqa: E402

RAW_KF = os.path.join(ROOT, "data", "raw", "kf")
LAYOUT = os.path.join(ROOT, KA.LAYOUT_REL)  # 单一事实源 w1.kfalign.LAYOUT_REL（config/kf_layout.json）
REPORTS = os.path.join(ROOT, "reports")
ALIGN_KEY = "对齐"
OUT_REL = "kf_alignment.md"

# --list 用的启发式：只负责"建议"，最终由人核对后写进 kf_layout.json
SUGGEST = [
    ("SMB", "25_Portfolios_ME_BE_5x5", "SMB", {"size_axis": 1},
     "5x5 表规模维两端各 1 组（官方 3F 是 2x3 口径，先跑，不齐再动 n_low/n_high）",
     "3FF_FactorsMonthly", "SMB"),
    ("HML", "25_Portfolios_ME_BE_5x5", "HML", {"value_axis": 0, "n_value": 2, "n_growth": 1},
     "价值侧 2 组减成长侧 1 组（照抄官方 2x3 的比例；5 分位表上是近似）",
     "3FF_FactorsMonthly", "HML"),
    ("MOM", "10_Portfolios_P10_Reverse2", "MOM", {"score_axis": 0, "n_top": 3, "n_bottom": 3},
     "12-2 月动量十分位取高 3 减低 3 = 官方 X-Mom 口径",
     "3FF_FactorsMonthly", "Mom"),
]


def zips_in(d: str) -> list:
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".zip")) \
        if os.path.isdir(d) else []


def collect_tables(zip_paths: list) -> dict:
    """zip -> {表名: KFTable}。表名跨 zip 撞名时加 "<zip>::" 前缀，保证键唯一且可打印。"""
    tables, dup = {}, {}
    for z in zip_paths:
        base = os.path.basename(z)
        for member, tb in KF.read_kf_zip(z).items():
            key = member
            if key in tables:
                dup[key] = dup.get(key, 1) + 1
            tables.setdefault(key, (base, tb))
        print("  读了 %s" % base)
    out = {}
    for key, (base, tb) in tables.items():
        out[key if dup.get(key, 0) == 0 else base + "::" + key] = tb
    return out


def find_table(tables: dict, spec: str, what: str):
    """表名：先精确，再唯一子串；对不上就把全部候选打出来，绝不返回"最像的那个"。"""
    if spec in tables:
        return tables[spec]
    hits = [k for k in tables if spec.lower() in k.lower()]
    if len(hits) == 1:
        return tables[hits[0]]
    raise KF.KFDataError(
        "%s 的表名 %r 在 zip 里%s（候选：%s）。跑 --list 看真实表名，改 kf_layout.json"
        % (what, spec, "找不到" if not hits else "匹配到 %d 个：%s" % (len(hits), hits),
           " / ".join(sorted(tables)))
    )


def pick_col(frame: pd.DataFrame, name: str, what: str) -> str:
    got = [c for c in frame.columns if str(c).strip() == name.strip()]
    if len(got) == 1:
        return got[0]
    low = {str(c).strip().lower(): c for c in frame.columns}
    got = [low[k] for k in low if k == name.strip().lower()]
    if len(got) == 1:
        return got[0]
    raise KF.KFDataError(
        "%s 的列名 %r 定位失败（命中 %d 个）。这张表的真实列名是：%s"
        % (what, name, len(got), " | ".join(map(str, list(frame.columns)[:40])))
    )


def spec_payload(tables: dict) -> str:
    """生成可以直接粘进 kf_layout.json 的 对齐 段落（建议值，必须人工核对）。"""
    rows = []
    for factor, port, builder, params, note, off_tbl, off_col in SUGGEST:
        rows.append({
            "因子": factor, "组合表": port, "构造": builder, "参数": params,
            "官方表": off_tbl, "官方列": off_col, "口径备注": note,
        })
    return json.dumps({ALIGN_KEY: rows}, ensure_ascii=False, indent=2)


def apply_labels(tb, cfg: dict):
    """kf_layout.json 里给了 列标签 就按人工声明重贴二维列名；没给就用解析器读到的列名。

    5x5 合并文件的两种排布（价值组在外 / 规模组在外）从表头上分不清，
    排布猜错 = 因子含义完全错位但相关系数照样 0.9x，所以这里偏向让人写清楚。
    """
    lab = cfg.get("列标签") or {}
    if not lab:
        return tb
    d1 = list(lab.get("维度1") or [])
    d2 = list(lab.get("维度2") or [])
    if not d1 or not d2:
        raise KF.KFDataError("因子 %s 声明了 列标签 但 维度1/维度2 有空：要么写全，要么整段删掉"
                             % cfg.get("因子"))
    return KF.relabel_two_dims(tb, d1, d2, str(lab.get("主序", "dim1")))


def build_mine(tables: dict, cfg: dict):
    tb = apply_labels(find_table(tables, str(cfg["组合表"]), "组合表"), cfg)
    builder = KA.BUILDERS.get(str(cfg.get("构造", "")))
    if builder is None:
        raise KF.KFDataError("构造 %r 不认识，只能是 %s" % (cfg.get("构造"), sorted(KA.BUILDERS)))
    params = dict(cfg.get("参数") or {})
    if not params:
        raise KF.KFDataError("因子 %s 的 参数 为空：轴向（size_axis/value_axis/score_axis）必须人工确认"
                             % cfg.get("因子"))
    return tb.frame, builder(tb.frame, **params)


def official_series(tables: dict, cfg: dict) -> pd.Series:
    tb = find_table(tables, str(cfg["官方表"]), "官方序列来源表")
    col = pick_col(tb.frame, str(cfg["官方列"]), "因子 " + str(cfg.get("因子")))
    return tb.frame[col].rename(str(cfg["因子"]))


def run_alignments(tables: dict, specs: list, corr: float, bp: float, beta: float):
    rows, specs_out = [], []
    for cfg in specs:
        frame, sb = build_mine(tables, cfg)
        off = official_series(tables, cfg)
        rep = KA.alignment_report(sb.series, off, label=str(cfg["因子"]),
                                 corr_threshold=corr, max_mean_diff_bp=bp, beta_tolerance=beta)
        rows.append(rep)
        specs_out.append(pd.DataFrame([{
            "因子": sb.name, "组合表": cfg.get("组合表"), "构造": cfg.get("构造"),
            "参数": json.dumps(cfg.get("参数"), ensure_ascii=False),
            "用到列数": sb.n_cols_used, "口径": cfg.get("口径备注", ""),
            "列标签": ("显式声明 " + json.dumps(cfg.get("列标签"), ensure_ascii=False)) if cfg.get("列标签") else "用解析器读到的列名",
            "构造说明": sb.spec,
            "官方表": cfg.get("官方表"), "官方列": cfg.get("官方列"),
            "官方期数": int(len(off.dropna())), "自建期数": int(len(sb.series.dropna())),
        }]))
    report = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    stab = pd.concat(specs_out, ignore_index=True) if specs_out else pd.DataFrame()
    return report, stab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW_KF)
    ap.add_argument("--layout", default=LAYOUT)
    ap.add_argument("--list", action="store_true", help="只列表名 + 打印可粘贴的 对齐 段落")
    ap.add_argument("--corr", type=float, default=0.999)
    ap.add_argument("--bp", type=float, default=5.0)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--out", default=OUT_REL)
    ap.add_argument("--reports", default=REPORTS, help="报告根目录（测试用临时目录，别污染 reports/）")
    argv = ap.parse_args()

    zp = zips_in(argv.raw)
    if not zp:
        print("拒绝运行：%s 里没有 zip。按 DATA_SOURCES.md 第 1 组下载后重试。" % argv.raw)
        return 2
    print("[1/3] 读取 zip")
    tables = collect_tables(zp)
    print("  共 %d 张表" % len(tables))
    if argv.list:
        print("")
        print("可用表名（写进 kf_layout.json 的 组合表/官方表 时必须一模一样）：")
        for k, tb in sorted(tables.items()):
            print("  %-46s %s 行 x %s 列 频率 %s" % (k, len(tb.frame), tb.frame.shape[1], tb.freq))
            print("      列（前 12）: " + " | ".join(map(str, list(tb.frame.columns)[:12])))
        print("")
        print("把下面这段粘进 %s 的顶层，逐条核对表名/列名/轴向之后再跑：" % argv.layout)
        print(spec_payload(tables))
        return 0

    if not os.path.exists(argv.layout):
        print("拒绝运行：缺 %s。先跑 python run_all.py 生成骨架，再用 --list 的建议填 对齐 段落。" % argv.layout)
        return 2
    layout = json.load(open(argv.layout, encoding="utf-8"))
    specs = layout.get(ALIGN_KEY) or []
    if not specs:
        print("拒绝运行：%s 里没有 \"%s\" 段落（或为空）。\n猜表名对齐是自欺欺人的最快方法，所以这里不许猜。\n"
              "跑：python scripts/kfalign_run.py --list  拿到建议段落，核对后粘进去。" % (argv.layout, ALIGN_KEY))
        return 2
    print("[2/3] 按 kf_layout.json 的 %d 条对照构造自建序列" % len(specs))
    try:
        report, stab = run_alignments(tables, specs, argv.corr, argv.bp, argv.beta)
    except KF.KFDataError as exc:
        print("拒绝运行（表名/列名/轴向对不上，绝不返回\"最像的那个\"）：\n  " + str(exc))
        return 3
    ok = KA.alignment_pass(report)
    print("[3/3] 对齐审计")
    print(RP.md_table(stab))
    print("")
    print(RP.md_table(report))
    os.makedirs(argv.reports, exist_ok=True)
    body = (
        "# 判据 1 · 自建因子 vs Ken French 官方序列对齐\n\n"
        "> 数据：Ken French Data Library（公开数据，口径见 DATA_SOURCES.md 第 1 组）。\n"
        "> 复现：`python scripts/kfalign_run.py`（映射来自 config/kf_layout.json，人工确认过）。\n"
        "> 阈值：corr >= %.3f 且 |均值差| <= %.1fbp/期 且 |beta-1| <= %.3f。\n\n"
        % (argv.corr, argv.bp, argv.beta)
        + "## 1. 每条对照的构造口径（写死在这里，防止事后改口径）\n\n"
        + RP.md_table(stab)
        + "\n\n## 2. 对齐审计\n\n" + RP.md_table(report)
        + "\n\n## 3. 判定\n\n" + ("**PASS**：判据 1 通过，后面的自建因子结论可以建立在同一套口径上。\n"
                                 if ok else
                                 "**FAIL**：判据 1 未通过 ⇒ 项目禁止进入\"用自建因子谈收益\"的阶段。\n"
                                 "先看第 1 节的口径（分组数、加权、月末口径、退市收益），别看代码。\n")
        + "\n## 4. 这次没能覆盖的东西\n\n"
        + "- 对齐的是**月度**序列；日频口径（停牌日处理、RET vs RET_Deli）另有一判，未做。\n"
        + "- 官方 SMB/HML 是 2x3 口径，本表用 5x5 分组的近似去拟合，均值差在几个 bp 内属预期；"
          "超过阈值时要先怀疑轴向而不是先怀疑这个近似。\n"
    )
    RP.ReportWriter(argv.reports, "real").write(argv.out, body)
    print("\n判定：%s ；产物 %s" % ("PASS" if ok else "FAIL", os.path.join(argv.reports, argv.out)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
