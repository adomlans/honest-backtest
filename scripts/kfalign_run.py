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
# 2026-12-16：表名/块名/列名全部按 data/raw/kf 实盘文件核实（标签行逐字节对过），不再是占位名。
# 前 3 行是重建行：官方 SMB/HML 是 2x3 NYSE 30/70 断点构造、官方 Mom 是 6 组合独立排序，
# 库内只分发 5x5 切角与单排序十分位 ⇒ 重建行实证 0.999 结构性不可达（KNOWN_BUGS W 节），保持红。
# 后 4 行是跨文件互校行：OFFICIAL_COL 直取 3FF 列 vs 5FF 2x3 同名列，量化官方序列自身的文件间差异。
SUGGEST = [
    ("SMB", "25_Portfolios_5x5.csv", "COL_GROUPS",
     {"被减列": ["SMALL LoBM", "SMALL HiBM"], "减列": ["BIG LoBM", "BIG HiBM"], "name": "SMB"},
     "Average Value Weighted Returns -- Monthly",
     "2026-12-16 实证：0.999 结构性不可达（corr≈0.78，数字见 KNOWN_BUGS W 节）。官方 SMB 是 2x3 NYSE 30/70 断点构造，库只分发 5x5 切角：这里取规模两端组各 2 列均值近似，审计保持红，不改阈值",
     "F-F_Research_Data_Factors.csv", "SMB"),
    ("HML", "25_Portfolios_5x5.csv", "COL_GROUPS",
     {"被减列": ["SMALL HiBM", "ME2 BM5", "ME3 BM5", "ME4 BM5", "BIG HiBM"],
      "减列": ["SMALL LoBM", "ME2 BM1", "ME3 BM1", "ME4 BM1", "BIG LoBM"],
      "name": "HML"},
     "Average Value Weighted Returns -- Monthly",
     "2026-12-16 实证：0.999 结构性不可达（corr≈0.91，数字见 KNOWN_BUGS W 节）。官方 HML 是 2x3 构造、库内不分发；BM5-BM1 的 5 分位切角是现有数据里最接近的近似",
     "F-F_Research_Data_Factors.csv", "HML"),
    ("MOM", "10_Portfolios_Prior_12_2.csv", "COL_GROUPS",
     {"被减列": ["PRIOR 8", "PRIOR 9", "Hi PRIOR"], "减列": ["Lo PRIOR", "PRIOR 2", "PRIOR 3"], "name": "MOM"},
     "Value Weight Returns -- Monthly",
     "2026-12-16 实证：0.999 结构性不可达（corr≈0.97，数字见 KNOWN_BUGS W 节）。动量文件自述：按规模 x 前期收益单排序的十分位，与官方 Mom 的 6 组合独立排序结构不同",
     "F-F_Momentum_Factor.csv", "Mom"),
    ("SMB(官方互校)", "F-F_Research_Data_Factors.csv", "OFFICIAL_COL",
     {"列": "SMB", "name": "3FF SMB"}, "",
     "跨文件互校（非重建）：3FF 的 SMB 列直取 vs 5FF 2x3 包的 SMB 列。实证两个官方文件自身不一致：200102 为 -0.64 vs +2.87；563/760 月差 >10bp、最大 351bp ⇒ 本项目目标钉死 3FF",
     "F-F_Research_Data_5_Factors_2x3.csv", "SMB"),
    ("HML(官方互校)", "F-F_Research_Data_Factors.csv", "OFFICIAL_COL",
     {"列": "HML", "name": "3FF HML"}, "",
     "跨文件互校：3FF vs 5FF 2x3 的 HML 列，实证逐位相同（max|diff|=0，corr=1.0），本行应 PASS",
     "F-F_Research_Data_5_Factors_2x3.csv", "HML"),
    ("Mkt-RF(官方互校)", "F-F_Research_Data_Factors.csv", "OFFICIAL_COL",
     {"列": "Mkt-RF", "name": "3FF Mkt-RF"}, "",
     "跨文件互校：实证 corr≈0.999999、max|diff|=7bp、平均|差|0.30bp（94/760 月 >1bp，无 >10bp），数据 vintage 差异所致，应 PASS",
     "F-F_Research_Data_5_Factors_2x3.csv", "Mkt-RF"),
    ("RF(官方互校)", "F-F_Research_Data_Factors.csv", "OFFICIAL_COL",
     {"列": "RF", "name": "3FF RF"}, "",
     "跨文件互校：3FF vs 5FF 2x3 的 RF 列，实证逐位相同（max|diff|=0），本行应 PASS",
     "F-F_Research_Data_5_Factors_2x3.csv", "RF"),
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
    for factor, port, builder, params, block, note, off_tbl, off_col in SUGGEST:
        row = {"因子": factor, "组合表": port, "构造": builder, "参数": params}
        if block:
            row["块"] = block
        row["口径备注"] = note
        row["官方表"] = off_tbl
        row["官方列"] = off_col
        rows.append(row)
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
    tb = find_table(tables, str(cfg["组合表"]), "组合表")
    if cfg.get("块"):
        # 多块堆叠文件：先按小节标签切块再构造。整表解析会把多张表的日期拼在一起
        # （25 表 8744 行 = 6x1204 + 2x760；10 表 4792 行 = 4x1198）。
        tb = KF.parse_kf_section(tb.raw, str(cfg["块"]), tb.name)
    tb = apply_labels(tb, cfg)
    if tb.frame.index.has_duplicates:
        # KF 合并文件整表解析 = 多块日期拼一起（25 表 8744 行 = 6x1204 + 2x760），
        # 对出来的相关系数是垃圾。当场拒绝并指向「块」机制，不要等到 concat
        # 才抛 cannot reindex on an axis with duplicate labels 崩掉。
        dup = tb.frame.index[tb.frame.index.duplicated()].unique()[:3]
        raise KF.KFDataError(
            "因子 %s 的组合表 %s %s：日期重复，同一日期出现多行（如 %s）。"
            "KF 合并文件是多块堆叠（25 表 8744 行 = 6x1204 + 2x760；10 表 4792 行 = 4x1198），"
            "整表解析会把多张表的日期拼在一起，对出来的相关系数是垃圾。"
            "在 kf_layout.json 给该表声明「块」小节标签，只取需要的那一块。"
            % (cfg.get("因子"), cfg.get("组合表"),
               "切块之后仍重复：标签切片跨了块，或文件本身异常" if cfg.get("块") else "且没有声明块",
               ", ".join(str(d.date()) for d in dup)))
    builder = KA.BUILDERS.get(str(cfg.get("构造", "")))
    if builder is None:
        raise KF.KFDataError("构造 %r 不认识，只能是 %s" % (cfg.get("构造"), sorted(KA.BUILDERS)))
    params = dict(cfg.get("参数") or {})
    if not params:
        raise KF.KFDataError("因子 %s 的 参数 为空：轴向（size_axis/value_axis/score_axis）或显式列名（被减列/减列/列）必须人工确认"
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
            "块": cfg.get("块") or "",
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
                                 "先看第 1 节的口径（分组数、加权、月末口径、退市收益），别看代码。\n"
                                 "第 1 节的口径备注若已写明结构性不可达（官方构造库内不分发、只能取近似角），\n"
                                 "则此 FAIL 是数据边界而不是配置错误：保持红、不改阈值、不换官方目标。\n")
        + "\n## 4. 这次没能覆盖的东西\n\n"
        + "- 对齐的是**月度**序列；日频口径（停牌日处理、RET vs RET_Deli）另有一判，未做。\n"
        + "- 2026-12-16 实证：重建行的 0.999 **结构性不可达**（SMB≈0.78 / HML≈0.91 / MOM≈0.97，"
          "数字与原因见 KNOWN_BUGS W 节）。官方 SMB/HML 是 2x3 NYSE 30/70 断点构造、官方 Mom 是 6 组合独立排序，"
          "库内只分发 5x5 切角与单排序十分位；重建行按数据边界保持红，不改阈值、不换官方目标。\n"
        + "- 官方序列跨文件互校（见因子名带「官方互校」的行）：HML/RF 在 3FF 与 5FF 2x3 两文件逐位相同，"
          "Mkt-RF 最大差 7bp（数据 vintage 差异）；SMB 两个官方文件自身不一致（200102: -0.64 vs +2.87，"
          "563/760 月差 >10bp）⇒ 本项目对齐目标钉死 3FF 月表。\n"
    )
    RP.ReportWriter(argv.reports, "real").write(argv.out, body)
    print("\n判定：%s ；产物 %s" % ("PASS" if ok else "FAIL", os.path.join(argv.reports, argv.out)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
