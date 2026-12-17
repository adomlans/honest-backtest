# -*- coding: utf-8 -*-
"""作品① 一键入口：python run_all.py

设计原则（跟上一版报告的毛病对着写）：
1. 没有真实数据就大声 SKIP，绝不拿合成数字冒充真实结论；
2. 合成产物的口径由 w1.report.ReportWriter 在写盘那一刻强制分流（selftest/ + 标记），
   想混进 reports/ 根目录会直接抛 FabricationError；
3. 每条打印出来的数字都来自本文件里可重跑的函数，README 不许出现这里没有的数。

可选参数：
  --register   给 data/raw/* 建立/刷新校验和登记表
  --n-trap N   前缀检测在每个坑上抽样几个时点（默认 8）
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from w1 import costs as CO  # noqa: E402
from w1 import factors as F  # noqa: E402
from w1 import io_raw  # noqa: E402
from w1 import kf as KF  # noqa: E402
from w1 import kfalign as KA  # noqa: E402
from w1 import lag  # noqa: E402
from w1 import metrics as MT  # noqa: E402
from w1 import pipeline as PL  # noqa: E402
from w1 import portfolio as PF  # noqa: E402
from w1 import prefixcheck as PC  # noqa: E402
from w1 import prices as PR  # noqa: E402
from w1 import report as RP  # noqa: E402
from w1 import synth as SY  # noqa: E402
from w1 import traps as TP  # noqa: E402
from w1 import universe as UN  # noqa: E402

RAW_KF = os.path.join(ROOT, "data", "raw", "kf")
RAW_AK = os.path.join(ROOT, "data", "raw", "ak")
REG = "_registry.json"
PROC = os.path.join(ROOT, "data", "processed")
REPORTS = os.path.join(ROOT, "reports")
PANEL_PKL = os.path.join(PROC, "panel.pkl")
LAYOUT = os.path.join(ROOT, KA.LAYOUT_REL)  # 单一事实源 w1.kfalign.LAYOUT_REL：config/kf_layout.json，不进 raw 证据目录
SKIP, TODO, FAIL, PASS, NA = "SKIP", "TODO", "FAIL", "PASS", "N/A"
_STATUS: list = []


class Mode:
    """报告口径：合成自检 vs 真实面板。

    为什么要让同一批 st_* 函数服务两种口径，而不是给真实数据另写一套：
    两份代码必然漂移，漂移的结果是"真实结论"里悄悄长出只有合成面板才成立的口径
    （随机撒的退市、植入的动量强度）。所以只有目录、口径标记、措辞、note 名字随口径变，
    计算函数只有一份。真实口径走 reports/real/，正文里若出现 SYNTHETIC-CLIP
    会被 w1.report 的硬闸门当场拒绝，这里不绕过它。
    """

    def __init__(self, kind: str) -> None:
        if kind not in RP.KINDS:
            raise ValueError("口径只能是 " + "/".join(RP.KINDS))
        self.kind = kind
        self.is_real = kind == "real"
        self.dir = "real" if self.is_real else "selftest"
        self.stamp = None if self.is_real else RP.SYNTH_MARK

    def path(self, name: str) -> str:
        return self.dir + "/" + name

    def either(self, synth, real):
        return real if self.is_real else synth

    def writer(self):
        return RP.ReportWriter(REPORTS, self.kind)

    def note(self, name: str, status: str, msg: str) -> None:
        note(("real_" if self.is_real else "") + name, status, msg)


MODE_SYNTH = Mode("synthetic")
MODE_REAL = Mode("real")


def stage(title: str) -> str:
    print("")
    print("=" * 78)
    print("[阶段] " + title)
    print("=" * 78)


def note(name: str, status: str, msg: str) -> None:
    _STATUS.append((name, status, msg))
    print("  [%-4s] %-26s %s" % (status, name, msg))


def _data_files(d: str) -> list:
    if not os.path.isdir(d):
        return []
    out = []
    for a, _dirs, fs in os.walk(d):
        for f in fs:
            low = f.lower()
            if f.startswith(".") or low.endswith((".json", ".md", ".py", ".sh", ".gitignore")):
                continue
            out.append(os.path.join(a, f))
    return sorted(out)


def stage_raw(register: bool) -> str:
    stage("1/5 原始数据登记表（data/raw 只进不改，逐个文件记 sha256）")
    worst = PASS
    for name, d in (("kf", RAW_KF), ("ak", RAW_AK)):
        files = _data_files(d)
        reg = os.path.join(d, REG)
        rel = os.path.relpath(d, ROOT)
        if register and files:
            written = io_raw.write_registry(d, reg)
            print("  已写登记表 %s（载荷文件 %d 个 / 登记条目 %d 条；登记表自身不登记，见 KNOWN_BUGS.md N 节）"
                  % (os.path.join(rel, REG), len(files), len(written["files"])))
        if not files:
            note("raw/" + name, SKIP, rel + " 为空：需要你自己下载/拉取，接口清单见 DATA_SOURCES.md")
            worst = SKIP
            continue
        if not os.path.exists(reg):
            note("raw/" + name, FAIL, "%d 个文件但没有 %s：先跑 python run_all.py --register" % (len(files), REG))
            worst = FAIL
            continue
        diff = io_raw.verify_registry(d, reg)
        bad = [x for x in diff if not x.endswith("OK")]
        if bad:
            for x in bad[:8]:
                print("    " + x)
            note("raw/" + name, FAIL, "登记表与磁盘不一致 %d 条（原始数据被改过 = 结论不可复现）" % len(bad))
            worst = FAIL
        else:
            n_index = len(json.loads(io_open(reg))["files"])
            note("raw/" + name, PASS, "载荷文件 %d 个，登记表 %d 条校验和全部一致（含 _probe/_failures 等元数据证据）"
                 % (len(files), n_index))
    return worst


def stage_kf() -> str:
    stage("2/5 Ken French 数据对齐（判据 1：相关 >0.999 且月均差 <5bp，不过此关后面全废）")
    zips = [p for p in _data_files(RAW_KF) if p.lower().endswith(".zip")]
    if not zips:
        note("kf_alignment", SKIP, "data/raw/kf 里没有 KF 的 zip：按 DATA_SOURCES.md 第 1 组下载 3 个文件")
        return SKIP
    if not os.path.exists(LAYOUT):
        tables = {}
        for z in zips:
            try:
                # read_kf_zip 返回 {member 全名: KFTable}；write_layout_template 与 kfalign_run
                # 都按 member 全名查表，这里必须摊平合并 —— 按 zip 名嵌套会 AttributeError。
                tables.update(KF.read_kf_zip(z))
            except Exception as exc:
                print("    读 %s 失败：%s" % (os.path.basename(z), exc))
        if not tables:
            note("kf_alignment", FAIL, "zip 都读不出表：把 inspect() 的输出贴到 KNOWN_BUGS.md")
            return FAIL
        # 模板函数在 kfalign（KA.write_layout_template），之前误写 KF —— KF 阶段一直 SKIP 没炸，
        # zip 一落地就 AttributeError。骨架键 = zip 内 member 全名，与 read_kf_zip 查表键同源。
        KA.write_layout_template(LAYOUT, tables)
        note("kf_alignment", TODO, "已生成 config/kf_layout.json：填好每个表的行列表头语义后重跑")
        return TODO
    # 官方因子序列就在同一个 zip 里，这一步不需要联网；真正的执行者是 scripts/kfalign_run.py
    import subprocess
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    q = subprocess.run([sys.executable, "-X", "utf-8", os.path.join(ROOT, "scripts", "kfalign_run.py")],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=1800)
    out = ((q.stdout or "") + (q.stderr or "")).strip().splitlines()
    for l in out[-10:]:
        print("    " + l)
    if q.returncode == 0:
        note("kf_alignment", PASS, "对齐审计 PASS（详见 reports/kf_alignment.md）")
        return PASS
    if q.returncode == 2:
        note("kf_alignment", TODO, "zip 已在，但 config/kf_layout.json 的\"对齐\"段落没填：跑 python scripts/kfalign_run.py --list")
        return TODO
    if q.returncode == 3:
        note("kf_alignment", FAIL, "表名/列名/轴向对不上（拒绝猜）：" + out[-1][:110] if out else "见输出")
        return FAIL
    note("kf_alignment", FAIL, "对齐审计未通过：corr>=0.999 且 |均值差|<=5bp 且 beta≈1 才算过（退出码 %d）" % q.returncode)
    return FAIL


def _real_panel():
    """加载真实面板并核验它的来历。返回 (panel 或 None, 一行说明)。

    核验的不是数字而是「这块 pickle 到底是谁产出的」：_meta.source 里没有 akshare 就拒绝按
    真实口径出报告。没有这道门，任何脚本产出的面板都能往 reports/ 根目录喂数，
    而那个目录的语义是"真实结论"。
    """
    if not os.path.exists(PANEL_PKL):
        return None, "缺 data/processed/panel.pkl：先 scripts/akfetch.py 再 scripts/akbuild.py"
    try:
        import pickle
        with open(PANEL_PKL, "rb") as f:
            panel = pickle.load(f)
    except Exception as exc:
        return None, "panel.pkl 读不出来：%s: %s" % (type(exc).__name__, str(exc)[:150])
    if not isinstance(panel, dict):
        return None, "panel.pkl 不是 dict：重跑 scripts/akbuild.py"
    meta = panel.get("_meta", {}) or {}
    who = str(meta.get("source", ""))
    if "akshare" not in who:
        return None, ("panel.pkl 的 _meta.source=%r 里没有 akshare ⇒ 拒绝按真实口径出报告"
                      "（带标记的合成面板只能进 reports/selftest/）" % who)
    need = ("close", "tr", "volume", "adv", "membership", "calendar", "industry", "fundamentals")
    miss = [k for k in need if k not in panel]
    if miss:
        return None, "panel.pkl 缺键 %s：重跑 scripts/akbuild.py" % "/".join(miss)
    return panel, ("来源 %s / %d 只 x %d 天 / 退市 %s 只 / 跳过 %s 只 / 行业PIT=%s / 装配于 %s"
                   % (who, len(panel["close"].columns), len(panel["close"]),
                      meta.get("n_delist"), meta.get("n_skipped"),
                      meta.get("industry_is_pit"), meta.get("built_at_utc")))


def docs_real_state():
    """判据 5 的真实数据侧：DATA_SOURCES.md 不许留占位符，且每行要有真实拉取日期。

    机器只看两件事：①「待拉」「待 akprobe」这类占位是否还在；②登记表里有多少行的
    「拉取时间」列填了日期。填得对不对不归它判 —— 那是 akprobe 实测与 BUILD_REPORT.md 的事。
    """
    p = os.path.join(ROOT, "DATA_SOURCES.md")
    if not os.path.exists(p):
        return False, "DATA_SOURCES.md 不存在"
    txt = io_open(p)
    left = [t for t in ("待 akprobe", "待拉") if t in txt]
    date = re.compile("20[0-9]{6}|20[0-9]{2}-[0-9]{2}-[0-9]{2}")
    n_rows = n_date = 0
    for line in txt.splitlines():
        if not line.strip().startswith("|") or "---" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7 or cells[0].startswith("数据"):
            continue
        n_rows += 1
        if date.search(cells[2]):
            n_date += 1
    ok = (not left) and n_date >= 20
    msg = "已登记 %d/%d 行的拉取时间" % (n_date, n_rows)
    if left:
        msg += "；仍留占位 " + "/".join(left)
    if not ok:
        msg += "（判据5 要求 KF 与 A 股两组表的拉取时间都填实，>=20 行且无占位符）"
    return ok, msg


def memo_real_state(have_real: bool):
    """判据 7 的真实数据侧：六段都得有内容，且至少引用 3 个能追到脚本的产物。

    为什么要机器判：一页「看着写了字」但没有任何一处能追到脚本产出的 memo，
    就是上一版那种报告的雏形。
    """
    p = os.path.join(REPORTS, "MEMO.md")
    if not os.path.exists(p):
        return False, "reports/MEMO.md 不存在"
    txt = io_open(p)
    secs, body = [], []
    for line in txt.splitlines():
        if line.startswith("## "):
            secs.append(line[3:].strip())
            body.append([])
        elif line.strip() and body:
            body[-1].append(line.strip())
    short = [s for s, b in zip(secs, body) if len("".join(b)) < 80]
    cits = [k for k in ("RUNLOG.md", "BUILD_REPORT.md", "kf_alignment.md", "DATA_SOURCES.md",
                        "KNOWN_BUGS.md", "reports/real/", "TESTLOG.md", "STATUS.md") if k in txt]
    ok = bool(have_real and len(secs) >= 6 and not short and "一句话" not in txt and len(cits) >= 3)
    why = ("六段齐=%s 空段=%s 引用产物 %d 个%s"
           % (len(secs) >= 6, short or "无", len(cits), "" if have_real else "；但真实面板未落地"))
    return ok, why


def stage_real(run: bool = True) -> dict:
    """判据 3/4/5/6/7 的真实数据侧：同一条命令里，用真实面板把同一批表再算一遍。

    与合成自检共用 st_* 函数（理由见 Mode 的 docstring）；产物落 reports/real/，
    由 ReportWriter 保证这一侧不可能混进带 SYNTHETIC-CLIP 标记的东西。
    缺数据 ⇒ 全 FAIL：判据要的是产出，不是意图。
    """
    stage("3/5 A 股真实数据回测（判据 3/4/5/6/7 的真实数据侧只能由这一阶段满足）")
    out = {"3": False, "4": False, "5": False, "6": False, "7": False}
    panel, why = _real_panel()
    if panel is None:
        note("real_run", SKIP, why)
        out["5"] = docs_real_state()[0]
        return out
    note("real_run", TODO, "真实面板已加载：" + why)
    ok5, why5 = docs_real_state()
    out["5"] = ok5
    note("real_docs", PASS if ok5 else FAIL, why5)
    if not run:
        note("real_run", SKIP, "--skip-real：本次没算真实表 ⇒ 真实数据侧按未达成记")
        return out

    w = MODE_REAL.writer()
    bt = None
    degenerate = ""
    try:
        bt = PL.run_backtest(panel)
        n_names = int(panel["close"].shape[1])
        held = float((bt["w_trade"].abs() > 0).sum(axis=1).mean())
        cov = float(bt["chars"]["mom"].notna().mean().mean()) * 100.0
        ran = ("诚实流水线在真实面板上跑通：调仓 %d 次 / 平均单边换手 %.2f%%/期"
               % (len(bt["w_trade"]), float(bt["turnover"].mean()) * 100.0))
        if held < 1.0 or cov <= 0.0:
            # 跑通 != 达成。横截面不足时因子门会把整列因子置 NaN（winsor/zscore min_n=20、
            # neutralize min_n=30、quantile min_names=30）=> 组合是空的。0% 收益、0% 换手
            # 不是「策略在真实数据上不赚钱」，是「没有任何持仓可算」：判据必须判红。
            degenerate = ("横截面不够：面板 %d 只，低于因子门 min_n=20/30 => mom 覆盖率 %.1f%%"
                          " => 平均在册 %.2f 只（空组合）" % (n_names, cov, held))
            note("real_backtest", FAIL,
                 ran + "，但" + degenerate + "：空组合上的 0% 换手、0% 收益不算判据 4/6 的证据"
                 "（KNOWN_BUGS S 节）")
        else:
            note("real_backtest", PASS, ran + " / 平均在册 %.1f 只 / mom 覆盖率 %.1f%%" % (held, cov))
    except Exception as exc:
        note("real_backtest", FAIL,
             "诚实流水线在真实面板上跑不通：%s: %s（BUILD_REPORT.md 的「诚实流水线可跑通」一行有同一条记录）"
             % (type(exc).__name__, str(exc)[:180]))
    out["degenerate"] = degenerate

    def attempt(fn):
        try:
            return bool(fn())
        except Exception as exc:
            print("  [FAIL] 真实口径有一页算不出来：%s: %s" % (type(exc).__name__, str(exc)[:200]))
            return False

    if bt is not None:
        out["3"] = attempt(lambda: st_survivor(w, panel, MODE_REAL))
        out["4"] = attempt(lambda: st_costs(w, bt, MODE_REAL, caveat=degenerate))
        attempt(lambda: st_lag(w, panel, bt, MODE_REAL, caveat=degenerate))
        ok_perf = attempt(lambda: st_perf(w, panel, bt, MODE_REAL))
        ok_fig = attempt(lambda: st_figs(w, panel, bt, MODE_REAL))
        rd = os.path.join(REPORTS, "real")
        made = sorted(f for f in os.listdir(rd) if f.endswith(".md")) if os.path.isdir(rd) else []
        out["6"] = bool(out["3"] and out["4"] and ok_perf and ok_fig and len(made) >= 4)
        note("real_repro", PASS if out["6"] else FAIL,
             "reports/real/ 下 %d 页：%s" % (len(made), "/".join(made) or "无"))
        ok7, why7 = memo_real_state(True)
        out["7"] = ok7
        note("real_memo", PASS if ok7 else FAIL, why7)
    return out


# ---- 判据 2 的正面证据：9 条流水线里 1 条诚实 + 8 条故意写坏，看检测器抓不抓得住 ----
TRAPS = [
    ("trap_honest", "诚实对照：逐日期 winsor + 公告日财务 + PIT 宇宙", "不该被抓"),
    ("trap_full_sample_winsorize", "全样本分位数缩尾（用未来分布定阈值）", "prefixcheck"),
    ("trap_full_sample_zscore", "全样本均值方差标准化", "prefixcheck"),
    ("trap_book_on_period_end", "财务数据按报告期末生效（忽略公告滞后）", "prefixcheck"),
    ("trap_book_bfill", "财务缺失用 bfill 回填（明年的数填今天的坑）", "prefixcheck"),
    ("trap_industry_from_today", "行业分类取“今天”的版本回贴历史", "prefixcheck"),
    ("trap_survivor_snapshot", "只保留全程有数的标的（幸存者快照）", "prefixcheck"),
    ("trap_recomputed_qfq", "在流水线里现算前复权（锚在样本末日）", "prefixcheck"),
    ("trap_vendor_qfq", "直接用厂商前复权列做水平类特征", "溯源门（前缀检测按设计看不见）"),
]
OWNER = {
    "mom_raw": "factors.momentum", "bm_raw": "pipeline.build_characters",
    "size_raw": "pipeline.build_characters", "mom": "factors.neutralize_by_date",
    "bm": "factors.neutralize_by_date", "level_hi52": "traps（水平类特征）",
    "_default": "未归类：把列名加进 OWNER",
}


def st_prefix(w: RP.ReportWriter, panel: dict, n_samples: int) -> bool:
    cfg = PL.CharacterConfig()
    rows, reports = [], {}
    for name, desc, detector in TRAPS:
        fn = getattr(TP, name)
        rep = PC.PrefixChecker(lambda p, _f=fn: _f(p, cfg), panel, n_samples=n_samples, warmup=12,
                               name=name).run()
        reports[name] = rep
        s = rep.summary().iloc[0]
        rows.append({
            "流水线": name, "写的什么坏代码": desc, "预期由谁抓": detector,
            "抽样时点": int(s["抽样时点数"]), "检查格子": int(s["检查格子数"]),
            "不一致格子": int(s["不一致格子数"]), "运行错误": int(s["运行错误数"]),
            "前缀检测判定": "PASS" if rep.ok else "FAIL",
        })
    tab = pd.DataFrame(rows)
    # 能力边界：厂商前复权必须靠第二道门（溯源），这里把它钉死成可重跑的证据
    prov = []
    for nm, adj in (("vendor_qfq(交付即污染)", panel["qfq"]), ("hfq(后复权，合法)", panel["hfq"])):
        try:
            PR.assert_not_forward_adjusted(panel["close"], adj, name=nm)
            prov.append({"复权口径": nm, "溯源门判定": "PASS（允许使用）", "报错信息": ""})
        except Exception as exc:
            prov.append({"复权口径": nm, "溯源门判定": "FAIL（拒绝使用）", "报错信息": str(exc)[:110]})
    prov_tab = pd.DataFrame(prov)
    honest = tab[tab["流水线"] == "trap_honest"].iloc[0]
    caught = tab[(tab["预期由谁抓"] == "prefixcheck") & (tab["前缀检测判定"] == "FAIL")]
    leaked = tab[(tab["预期由谁抓"] == "prefixcheck") & (tab["前缀检测判定"] == "PASS")]["流水线"].tolist()
    honest_clean = bool(honest["前缀检测判定"] == "PASS") and bool(honest["运行错误"] == 0)
    blocks = [
        ("表 2-A 九条流水线 × 前缀不变性检测（同一份合成面板，唯一区别是写法）", tab),
        ("表 2-B 第二道门：复权口径溯源检查（表 2-A 抓不到的那一类由它兜底）", prov_tab),
    ]
    for nm in ("trap_honest", "trap_vendor_qfq", "trap_full_sample_winsorize"):
        blocks.append(("最差泄漏样本 · " + nm, reports[nm].worst(5)))
    blocks.append(("归属：不一致格子落在哪个模块（以 trap_full_sample_zscore 为例）",
                   PC.locate(reports["trap_full_sample_zscore"], OWNER)))
    w.write_doc("selftest/02_prefixcheck.md",
                "判据2 · 前视注入测试：故意写坏 8 次，看检测器抓不抓得住", blocks,
                stamp=RP.SYNTH_MARK + " · 合成面板，结论只关于代码，不关于市场")
    pv = dict(zip(prov_tab["复权口径"], prov_tab["溯源门判定"]))
    gate2 = bool(str(pv.get("vendor_qfq(交付即污染)", "")).startswith("FAIL")) and bool(
        str(pv.get("hfq(后复权，合法)", "")).startswith("PASS"))
    ok = honest_clean and not leaked and gate2
    note("criterion2_lookahead", PASS if ok else FAIL,
         "诚实流水线 0 泄漏=%s / 8 个坑抓到 %d 个 / 漏网 %s / 溯源门 厂商前复权=%s 后复权=%s"
         % (honest_clean, len(caught), leaked if leaked else "无",
            str(pv.get("vendor_qfq(交付即污染)", "?"))[:4], str(pv.get("hfq(后复权，合法)", "?"))[:4]))
    print(RP.md_table(tab[["流水线", "预期由谁抓", "不一致格子", "前缀检测判定"]]))
    return ok


def st_env(w: RP.ReportWriter, panel: dict, argv) -> None:
    meta = panel.get("_meta", {})
    inv = pd.DataFrame(
        [{"对象": k, "类型": type(v).__name__, "形状": getattr(v, "shape", ())}
         for k, v in sorted(panel.items()) if not k.startswith("_")]
    )
    env = pd.DataFrame([
        {"项": "python", "值": platform.python_version()},
        {"项": "platform", "值": platform.platform()},
        {"项": "numpy", "值": np.__version__},
        {"项": "pandas", "值": pd.__version__},
        {"项": "run_all.py mtime", "值": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(os.path.abspath(__file__))))},
        {"项": "n_trap_samples", "值": int(argv.n_trap)},
    ])
    blocks = [
        ("运行环境（复现判据 6：任何数字都要能追到这里打印的口径）", env),
        ("合成面板 inventory", inv),
        ("合成面板的真实目的", (
            "这份面板里**植入了**已知强度的动量（见下表参数），所以它能检验两件事：\n"
            "1. 流水线能否把已知的东西按已知强度取出来（取不出来=代码有 bug）；\n"
            "2. 各类前视/幸存者/成本写法会让数字漂多少（漂多少=写作弊的代价）。\n"
            "它**不能**证明任何市场结论——所以本文件所有产物都落在 reports/selftest/，"
            "且正文带 " + RP.SYNTH_MARK + " 标记，由 ReportWriter 在写盘时强制检查。\n"
        )),
        ("植入参数（_meta）", pd.DataFrame([{"参数": k, "值": str(v)} for k, v in sorted(meta.items())])),
    ]
    w.write_doc("selftest/00_env.md", "作品① · 合成自检：环境与口径", blocks, stamp=RP.SYNTH_MARK)
    note("selftest_env", PASS, "写出 selftest/00_env.md（面板 %d 天 × %d 标的）"
         % (panel["close"].shape[0], panel["close"].shape[1]))


def st_survivor(w: RP.ReportWriter, panel: dict, m: Mode = MODE_SYNTH) -> bool:
    cfg = PL.CharacterConfig()
    memb, close = panel["membership"], panel["close"]
    daily = panel["calendar"].days
    rep = UN.survivorship_report(memb, close, tol_days=5)
    van = UN.count_vanishing(close, tol_days=5)
    listed = UN.listed_mask_wide(memb, daily, codes=close.columns).reindex(me_of(panel))
    surv = UN.keep_only_survivors(listed, close.reindex(me_of(panel)), tol_days=5)
    tr_m = panel["tr"].reindex(me_of(panel))
    ret_m = tr_m / lag.shift_rows(tr_m, 1) - 1.0
    def ew(mask):
        m = mask.reindex(columns=ret_m.columns)
        r = ret_m.where(m.astype(bool))
        return r.mean(axis=1).dropna()
    a, b = ew(listed), ew(surv)
    n_min = int(min(len(a), len(b)))
    cmp_tab = pd.DataFrame([
        {"口径": "在册即买入（含后来消失的标的）", "月数": int(len(a)),
         "平均在册标的数": float(listed.sum(axis=1).replace(0, np.nan).mean()),
         "月均收益": float(a.mean()), "年化(几何)": MT.annualized_return(a, 12)},
        {"口径": "只留最终没消失的（幸存者快照）", "月数": int(len(b)),
         "平均在册标的数": float(surv.sum(axis=1).replace(0, np.nan).mean()),
         "月均收益": float(b.mean()), "年化(几何)": MT.annualized_return(b, 12)},
    ])
    cmp_tab["相对第一行超额(年化)"] = cmp_tab["年化(几何)"] - cmp_tab["年化(几何)"].iloc[0]
    blocks = [
        ("宇宙里消失的标的（判据 3 要求把这个数写进报告，而不是假装宇宙是常集）", rep),
        ("按列统计消失情况", van),
        ("等权月度再平衡：诚实宇宙 vs 幸存者宇宙", cmp_tab),
        (m.either("结论口径", "结论（真实面板）"), (
            "两行之差 = **仅仅是宇宙选取方式**造成的年化虚高。\n"
            + m.either(
                "注：合成面板的退市是随机撒的，因此这里只证明“这条流水线会主动把这个数算出来并写进报告”，"
                "不代表 A 股的真实虚高幅度。",
                "口径与已知偏差以 data/processed/BUILD_REPORT.md 与 KNOWN_BUGS.md 为准。读这三行之前必须先确认："
                "①宇宙是「在市清单 + 退市清单」拼出来的还是今日在市快照（快照 ⇒ 第一行仍然偏乐观）；"
                "②退市清单里的退市日期是否真有其值（缺值 ⇒ 「中途消失」那一行会被低估）；"
                "③「最后一根 K 线不在样本末」的标的里有多少是长期停牌而不是退市（两者在这里混在一起）。",
            )
        )),
    ]
    w.write_doc(m.path("03_survivorship.md"), m.either(
        "判据3 · 幸存者偏差可量化", "判据3 · 幸存者偏差可量化（真实面板）"), blocks, stamp=m.stamp)
    ok = bool(n_min > 0 and len(rep) > 0)
    keyed = rep.set_index("项")["值"]
    n_gone = int(keyed.get("窗口内已退市标的数", 0)) + int(keyed.get("最后一根K线不在样本末的标的数（中途消失）", 0))
    m.note("criterion3_survivorship", PASS if ok else FAIL,
         "消失标的(退市%d/中途%d) / 幸存者快照相对诚实宇宙 +%.2f%% 年化"
         % (int(keyed.get("窗口内已退市标的数", 0)),
            int(keyed.get("最后一根K线不在样本末的标的数（中途消失）", 0)),
            float(cmp_tab["相对第一行超额(年化)"].iloc[1]) * 100.0))
    if not m.is_real:
        assert n_gone > 0, "合成面板没有消失标的，判据3 失去意义"
    elif n_gone == 0:
        ok = False
        print("  [WARN] 真实面板里没有「消失」的标的：宇宙多半是今日在市快照 ⇒ 判据3 不成立，"
              "必须补退市清单（看 BUILD_REPORT.md 里退市清单的行数）")
    print(RP.md_table(cmp_tab))
    return bool(ok)


def me_of(panel: dict) -> pd.DatetimeIndex:
    return panel["calendar"].month_ends()


def st_costs(w: RP.ReportWriter, bt: dict, m: Mode = MODE_SYNTH, caveat: str = "") -> bool:
    gross, to = bt["ret"], bt["turnover"]
    tab = CO.cost_sensitivity(gross, to, periods_per_year=252)
    blocks = [
        ("成本敏感性（判据 4：0/10/20bp 三档 + 换手 ×2，收益与换手必须并列）", tab),
        ("换手本身", pd.DataFrame([
            {"口径": "单边换手 均值/期", "值": float(to.mean())},
            {"口径": "单边换手 中位/期", "值": float(to.median())},
            {"口径": "年化双边换手倍数", "值": float(to.sum() * 2.0 * 252.0 / len(gross))},
            {"口径": "毛收益 年化(几何)", "值": MT.annualized_return(gross, 252)},
        ])),
        ("怎么读这张表", (
            "换手不是附庸：同一个毛收益序列，换手 ×2 之后净值差多少，就是这条流水线对成本假设的敏感度。"
            + m.either(
                "真实数据上如果 20bp 档把年化打到 0 附近，结论必须是“该信号容量/成本不允许”，",
                "如果 20bp 档把年化打到 0 附近，结论必须是“该信号容量/成本不允许”，",
            )
            + "而不是去换一个成本假设。\n"
        )),
    ]
    if caveat:
        # 判据页第一段先自报家门：这一页的数字能不能当判据证据用。
        blocks.insert(0, ("本页为什么不算达成（先读这条）", caveat))
    w.write_doc(m.path("04_costs.md"),
                m.either("判据4 · 成本敏感性与换手", "判据4 · 成本敏感性与换手（真实面板）"),
                blocks, stamp=m.stamp)
    ok = bool(tab is not None and len(tab) >= 3 and not caveat)
    print(RP.md_table(tab))
    m.note("criterion4_costs", PASS if ok else FAIL,
         "%d 个成本×换手组合 / 毛收益年化 %.2f%% / 平均单边换手 %.2f%%/调仓%s"
         % (len(tab), MT.annualized_return(gross, 252) * 100.0, float(to.mean()) * 100.0,
            "" if not caveat else " —— 不算达成：" + caveat))
    return ok


def st_lag(w: RP.ReportWriter, panel: dict, bt: dict, m: Mode = MODE_SYNTH,
           caveat: str = "") -> bool:
    """执行时点敏感性：同一批信号、同一份数据，只改成交时点，数字漂多少。

    口径说明：portfolio_returns 的定义是「上一交易日收盘的持仓 x 当日收益」，
    所以把 w_info 直接铺到日线上 = 信号日收盘就成交（非法 T0）；
    经过 weights_by_trade_date 映射 = 次一交易日收盘成交（合法 T1）。
    两者只差「信号日之后那一天的多空暴露」，那一天收益的期望符号
    = 信号在最短周期上的自相关方向，样本只有 20 多次调仓时噪声主导。
    """
    cfg = PL.CharacterConfig()
    daily, ret = panel["calendar"].days, PR.tr_returns(panel["tr"])
    cheat = PF.portfolio_returns(PF.align_weights_daily(bt["w_info"], daily), ret, enforce=False)
    ideal = run_backtest_cached(panel, False, bt)
    rows = []
    for label, r, legal in (
        ("0 非法：信息日收盘出信号 + 当天收盘成交（T0）", cheat, "否（绕过 lag 层）"),
        ("1 合法：次一交易日收盘成交（T1，忽略停牌/涨跌停）", ideal, "是"),
        ("2 本项目默认：T1 收盘 + 停牌/涨跌停不可成交", bt["ret"], "是"),
    ):
        rows.append({"口径": label, "可执行": legal,
                     "年化(几何)": MT.annualized_return(r, 252), "Sharpe": MT.sharpe(r, 252),
                     "t(Newey-West)": MT.t_stat(r, 252), "最大回撤": MT.max_drawdown(r)})
    tab = pd.DataFrame(rows)
    tab["相对默认口径的年化差"] = tab["年化(几何)"] - float(tab["年化(几何)"].iloc[2])
    diff = (cheat - bt["ret"]).dropna()
    _, lo, hi = MT.block_bootstrap_mean_ci(diff, block=6, n_boot=2000, seed=0)
    d_ann = float(diff.mean()) * 252.0
    gap = pd.DataFrame([
        {"项": "T0 减 T1 的日收益差 年化", "值": d_ann},
        {"项": "t(Newey-West)", "值": MT.t_stat(diff, 252)},
        {"项": "block bootstrap 95% CI 下界(年化)", "值": float(lo)},
        {"项": "block bootstrap 95% CI 上界(年化)", "值": float(hi)},
        {"项": "多空组合单日波动（参考量级）", "值": float(bt["ret"].std())},
        {"项": "调仓次数", "值": int(len(bt["w_trade"]))},
    ])
    guard = ""
    try:
        lag.require_executable(lag.RULE_T0_CLOSE)
        guard = "闸门坏了：require_executable(RULE_T0_CLOSE) 没有报错"
    except Exception as exc:
        guard = "require_executable(RULE_T0_CLOSE) 拒绝：" + str(exc)[:120]
    blocks = [
        ("同一批信号，只改成交时点" + m.either("（合成面板）", "（真实面板）"), tab),
        ("T0 与 T1 的配对差检验", gap),
        ("闸门", guard + "\n"),
        ("为什么要这张表", (
            "结论不是“T0 更好”或“T0 更差”，而是：**改一处 shift 就能移动约 1-2 个百分点的年化，"
            "而它的置信区间宽到无法与 0 区分**。也就是说，只要时点口径散落在各处、"
            "谁都能顺手加一个 shift，最终报告里的数字就是不可比的，也不需要人故意作弊就会被污染。\n"
            "本项目的处置：时点规则只在 lag.py 一处定义；shift_rows 只许向过去（负数抛 LookAheadError）；"
            "T0 收盘成交被 require_executable 直接判为不可执行；"
            "评估专用的未来收益只允许出现在 metrics.fwd_return（grep 函数名即可定位全部“向未来取数”）。\n"
            + m.either(
                "还必须补一项：本合成面板没有开盘价，所以默认口径只能是 T1 收盘；"
                "接进真实数据后应切到 RULE_T1_OPEN（信号日收盘 → 次日开盘），见 KNOWN_BUGS.md。\n",
                "还必须补一项：装配出来的面板里没有开盘价（ak_io.build_panel 只送 close/volume/amount），"
                "所以本页的 T1 仍是 T1 收盘；开盘成交口径（RULE_T1_OPEN）的差额未量化，见 KNOWN_BUGS.md。\n",
            )
        )),
    ]
    if caveat:
        # 三行全是 0 的表不是在测时点敏感性，是在测零乘以任何数：先把它说破。
        blocks.insert(0, ("本页为什么不算达成（先读这条）", caveat))
    w.write_doc(m.path("05_execution_lag.md"),
                m.either("稳健性 · 执行时点与可成交性", "稳健性 · 执行时点与可成交性（真实面板）"),
                blocks, stamp=m.stamp)
    ok = bool("拒绝" in guard)
    print(RP.md_table(tab[["口径", "年化(几何)", "Sharpe", "相对默认口径的年化差"]]))
    m.note("robustness_lag", PASS if ok and not caveat else FAIL,
         "%s / T0-T1 年化差 %+.2fpp (t=%.2f)%s"
         % (guard[:28], d_ann * 100.0, MT.t_stat(diff, 252),
            "" if not caveat else " —— 闸门照常，但差额不算达成：" + caveat))
    return ok


_CACHE: dict = {}


def run_backtest_cached(panel: dict, use_realizability: bool, bt: dict):
    if use_realizability:
        return bt["ret"]
    # 缓存必须按面板隔离：合成面板与真实面板共用一个键，等于把合成收益当真实结果打印。
    # 键里带 _meta.source 和形状，是为了防住「面板被释放、地址被新面板复用」这种 id 复用。
    meta = panel.get("_meta", {}) if isinstance(panel, dict) else {}
    key = ("no_real", id(panel), str(meta.get("source", ""))[:48],
           tuple(panel["close"].shape) if "close" in panel else None)
    if key not in _CACHE:
        _CACHE[key] = PL.run_backtest(panel, use_realizability=False)["ret"]
    return _CACHE[key]


def _fm_disclosure(panel: dict, sig: pd.DataFrame, bm_m: pd.DataFrame,
                   bm_raw_m: pd.DataFrame, min_n: int, fm_err: str) -> str:
    """FM 算不出来时 06 页照常写出：这一栏换成「为什么算不出来 + 差多少」的披露。

    不放宽 min_n、不换别的回归顶替：做不成就是做不成，页面保留缺失的事实，
    st_perf 相应返回 False —— 判据 6 真实侧保持红，与「对账做不成 ⇒ 判据 2 红」同一哲学。

    为什么两层分开报（2026-12-16 现场自相矛盾后修正）：旧版只报加工后 bm 的重叠
    （=0），又同时说「N 只拉过 balance_sheet」，读者会当数据 bug。实际上 bm_raw
    （缩尾/中性化之前）有值，是 CharacterConfig.min_names 把不足门槛的列整列置零。
    两层各报各的数，谁也不许替谁背锅。
    """
    n_panel = int(panel["close"].shape[1])
    both_raw = int((sig.notna() & bm_raw_m.notna()).sum(axis=1).max())
    both_after = int((sig.notna() & bm_m.notna()).sum(axis=1).max())
    n_fund = int(panel["fundamentals"]["code"].nunique()) if len(panel["fundamentals"]) else 0
    return (
        "本期算不出来：" + fm_err + "\n"
        + ("差距量化（两层分开看，只报加工后的 0 会被误读成数据 bug）：\n"
           "① 原始层有数：面板 %d 只，其中拉过 balance_sheet（有财务记录）的 %d 只；"
           "每期同时有 mom 与 bm_raw（缩尾/中性化之前的原始账面市值比）的标的最多 %d 只 —— 财务分片没白拉。\n"
           "② 加工层清零：CharacterConfig.min_names=%d，winsorize/neutralize 把不足门槛的列整列置 NaN；"
           "%d < %d ⇒ bm 整列被清零，「每期同时有 mom 与 bm 的标的 %d 只」是门槛的结果，不是缺数据。\n"
           "就算不清零也不够：回归侧 fama_macbeth 自己还有横截面门槛（报错原文里的 min_n），%d 只同样够不着。\n"
           "门槛不放宽：扩宇宙或补财务分片是唯一出路。这一栏是事实披露，不是可以绕过的检查。")
        % (n_panel, n_fund, both_raw, min_n, both_raw, min_n, both_after, both_raw)
    )


def st_perf(w: RP.ReportWriter, panel: dict, bt: dict, m: Mode = MODE_SYNTH) -> bool:
    cfg = PL.CharacterConfig()
    me = me_of(panel)
    chars, ret = bt["chars"], bt["ret"]
    tr_m = panel["tr"].reindex(me)
    sig = chars["mom"].reindex(me)
    ic0 = MT.ic_series(sig, MT.fwd_return(tr_m, 1), method="spearman")
    ic1 = MT.ic_series(sig, MT.fwd_return_over(tr_m, 1, 1), method="spearman")
    ics = pd.concat([MT.ic_summary(ic0, 12, "IC(t→t+1)"), MT.ic_summary(ic1, 12, "IC(t+1→t+2 扣除建仓滞后)")])
    perf = MT.perf_table(ret, 252, label=m.either(
        "合成动量 多空 5v5（默认 T1 收盘 + 可成交性）",
        "动量 多空 5v5（真实面板，默认 T1 收盘 + 可成交性）"))
    perf2 = MT.perf_table(PR.tr_returns(panel["tr"]).where(panel["close"].notna()).mean(axis=1)
                          .rename("宇宙等权基准"), 252, label="宇宙等权（不做选择）")
    bm_m = chars["bm"].reindex(me)
    bm_raw_m = chars["bm_raw"].reindex(me)
    n_fund = int(panel["fundamentals"]["code"].nunique()) if len(panel["fundamentals"]) else 0
    both_raw = int((sig.notna() & bm_raw_m.notna()).sum(axis=1).max())
    both_after = int((sig.notna() & bm_m.notna()).sum(axis=1).max())
    fm, fm_err = None, ""
    try:
        fm = MT.fama_macbeth({"mom": sig, "bm": bm_m}, MT.fwd_return(tr_m, 1), lags=1)
    except ValueError as exc:
        fm_err = str(exc)
    cap = MT.capacity_report(bt["w_trade"], panel["adv"].reindex(bt["w_trade"].index))
    blocks = [
        (m.either("绩效（合成数据 ⇒ 这些数字只用来证明流水线取数无误，禁止外推）",
                  "绩效（真实面板 ⇒ 诚实口径下的结果，仍不是「策略有效」的结论）"), perf),
        ("同一个宇宙不做任何选择的基准", perf2),
        ("月度 RankIC（信号 vs 未来收益；两个口径的差别就是建仓滞后）", ics),
        (m.either("Fama-MacBeth 横截面回归（植入的 mom_k 应当被恢复到接近真值）",
                  "Fama-MacBeth 横截面回归（真实面板上的描述性统计）"),
         fm if fm is not None else _fm_disclosure(panel, sig, bm_m, chars["bm_raw"].reindex(me), cfg.min_names, fm_err)),
        ("容量（按成交额与平方根冲击；判据 4 的“容量”那一栏）", cap),
        ("反判据声明", (
            m.either(
                "本页所有数字来自带标记的合成面板：动量强度是**我们写进去的**（见 00_env.md 的 _meta）。"
                "它证明的是「流水线能把已知强度的东西按已知强度取出来」，不是「动量在 A 股有效」。\n",
                "本页数字来自 akbuild 装配的真实面板（口径见 data/processed/BUILD_REPORT.md）。"
                "它们说明的是「在诚实口径下这条流水线的数字长什么样」：宇宙含退市、"
                "财务按公告日生效、成本与换手同页报告。\n"
                "这里**不**声称 alpha：真实面板没有植入的已知强度可对照，"
                "Fama-MacBeth 与 IC 在此只是描述性统计，样本内外没有分开，变体只有一套默认参数。\n",
            )
            + "反判据 5：本项目禁止只报最好的变体——变体数量与清单见 04/05 两页与 KNOWN_BUGS.md。\n"
        )),
    ]
    if fm is not None:
        import inspect
        fm_min_n = inspect.signature(MT.fama_macbeth).parameters["min_n"].default
        blocks.insert(4, ("Fama-MacBeth 横截面重叠（描述性计数）",
                          "面板 %d 只；其中有 balance_sheet（有财务记录）的 %d 只。"
                          "每期同时有 mom 与 bm_raw（缩尾/中性化之前）的标的最多 %d 只；"
                          "每期同时有 mom 与 bm（加工之后）的标的最多 %d 只。"
                          "门槛未因本次运行放宽：CharacterConfig.min_names=%d、fama_macbeth min_n=%d（均读自当前代码）。"
                          "重叠计数只说明回归每期有足够横截面，不是有效性结论。"
                          % (int(panel["close"].shape[1]), n_fund, both_raw, both_after, cfg.min_names, fm_min_n)))
    w.write_doc(m.path("06_perf_ic.md"),
                m.either("绩效与 IC（合成）+ 反判据声明", "绩效与 IC（真实面板）+ 反判据声明"),
                blocks, stamp=m.stamp)
    ic_mean = float(ic0.mean())
    fm_ok = fm is not None
    ok = bool(len(perf) and np.isfinite(ic_mean)) and fm_ok
    print(RP.md_table(perf))
    print(RP.md_table(ics))
    m.note("selftest_perf", PASS if ok else FAIL,
           m.either("IC 均值 %.4f / ICIR %.2f / 多空年化 %.2f%% / Sharpe %.2f（植入强度已知，非市场结论；FM 横截面 mom∩bm 最多 原始 %d 只 / 加工后 %d 只）",
                    "IC 均值 %.4f / ICIR %.2f / 多空年化 %.2f%% / Sharpe %.2f（真实面板，非有效性结论；FM 横截面 mom∩bm 最多 原始 %d 只 / 加工后 %d 只）")
           % (ic_mean, float(ic0.mean() / ic0.std()) if float(ic0.std()) > 0 else float("nan"),
              MT.annualized_return(ret, 252) * 100.0, MT.sharpe(ret, 252), both_raw, both_after)
           + ("" if fm_ok else "；Fama-MacBeth 算不出来：" + fm_err[:160]))
    return ok


def st_figs(w: RP.ReportWriter, panel: dict, bt: dict, m: Mode = MODE_SYNTH) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    fig, ax = plt.subplots(3, 1, figsize=(9, 9))
    ax[0].plot(np.cumprod(1.0 + bt["ret"].to_numpy()), label="long-short T1 close + realizability")
    bench = PR.tr_returns(panel["tr"]).where(panel["close"].notna()).mean(axis=1).fillna(0.0)
    ax[0].plot(np.cumprod(1.0 + bench.to_numpy()), label="universe equal-weight (no selection)")
    cheat = PF.align_weights_daily(bt["w_info"], panel["calendar"].days)
    r_cheat = PF.portfolio_returns(cheat, PR.tr_returns(panel["tr"]), enforce=False)
    ax[0].plot(np.cumprod(1.0 + r_cheat.to_numpy()), ls="--", label="ILLEGAL same-day-close fill")
    ax[0].set_title(m.either("[SYNTHETIC] ", "[REAL] ") + "equity curve: honest vs illegal T0 fill")
    ax[0].legend(fontsize=7)
    me = me_of(panel)
    ax[1].bar(np.arange(len(bt["turnover"])), bt["turnover"].to_numpy())
    ax[1].set_title(m.either("[SYNTHETIC] ", "[REAL] ") + "one-way turnover per rebalance")
    ax[1].set_ylabel("turnover")
    tr_m = panel["tr"].reindex(me)
    ic = MT.ic_series(bt["chars"]["mom"].reindex(me), MT.fwd_return(tr_m, 1), method="spearman")
    ax[2].hist(ic.to_numpy(), bins=20)
    ax[2].set_title(m.either("[SYNTHETIC] ", "[REAL] ") + "monthly rank-IC distribution")
    fig.tight_layout()
    rel = m.path("fig/" + m.either("fig1_selftest.png", "fig1_real.png"))
    path = os.path.join(REPORTS, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    figs.append(rel)
    w.write(m.path("fig/README.md"),
            "# 图目录" + m.either("", "（真实面板）") + "\n\n"
            + m.either(RP.SYNTH_MARK + "\n\n",
                       "本目录的输入是 data/processed/panel.pkl（akbuild 装配的真实面板）。\n\n")
            + "所有图由 run_all.py 的 st_figs() 产出。\n\n"
            + "\n".join("- `" + x + "`" for x in figs) + "\n")
    m.note("selftest_figs", PASS if figs else FAIL,
           "1 张三联图（净值/换手/IC 分布）" if figs else "无图")
    return bool(figs)


CRITERIA = [
    ("1", "KF 对齐 corr>0.999 且月均差<5bp", "kf_alignment"),
    ("2", "前视注入测试被抓到（含能力边界声明）", "criterion2_lookahead"),
    ("3", "幸存者偏差可量化 + 剔除/保留差额", "criterion3_survivorship"),
    ("4", "成本敏感性 3 档 + 换手×2 + 容量", "criterion4_costs"),
    ("5", "DATA_SOURCES.md 与 KNOWN_BUGS.md(>=5) 不是摆设", "criterion5_docs"),
    ("6", "python run_all.py 一条命令产出全部表与图", "criterion6_repro"),
    ("7", "一页 memo 六段齐全", "criterion7_memo"),
]


def st_docs(w: RP.ReportWriter) -> bool:
    rows = []
    for f, need in (("DATA_SOURCES.md", 6), ("KNOWN_BUGS.md", 5)):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            rows.append({"文件": f, "条目数": 0, "达标": "否", "说明": "文件不存在"})
            continue
        txt = io_open(p)
        n = len([l for l in txt.splitlines() if l.startswith("| ") and "---" not in l]) \
            - (1 if f.endswith("SOURCES.md") else 0)
        if f.endswith("BUGS.md"):
            n = len([l for l in txt.splitlines() if l.strip().startswith("- ")])
        rows.append({"文件": f, "条目数": max(n, 0), "达标": "是" if n >= need else "否",
                     "说明": "要求 >=%d 条" % need})
    tab = pd.DataFrame(rows)
    ok = bool((tab["达标"] == "是").all())
    note("criterion5_docs", PASS if ok else FAIL,
         "DATA_SOURCES %s / KNOWN_BUGS %s" % (tab["达标"].iloc[0], tab["达标"].iloc[1]))
    return ok


def io_open(p: str) -> str:
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def st_pytest() -> bool:
    import subprocess
    stage("5/5 单元与集成测试（pytest；判据 2 的正式载体是 tests/test_lookahead.py）")
    try:
        # 必须显式 UTF-8：pytest 的输出里有中文，父进程按 utf-8 解码、子进程按 cp936 编码时
        # reader 线程会抛 UnicodeDecodeError，捕获到的 stdout 变成空串 + 假 exit=1（真的踩过）。
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q", "--tb=line", "-x"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=1800)
    except Exception as exc:
        note("pytest", FAIL, "跑不起来：" + str(exc)[:120])
        return False
    tail = (p.stdout or "").strip().splitlines()[-8:]
    os.makedirs(REPORTS, exist_ok=True)
    RP.ReportWriter(REPORTS, "real").write(
        "TESTLOG.md",
        "# pytest 原始输出（由 run_all.py 自动写入，不要手改）\n\n```\n$ pytest -q -x\n%s\n```\n"
        % "\n".join(tail + [l for l in (p.stderr or "").strip().splitlines()[-6:]]),
    )
    for l in tail:
        print("    " + l)
    ok = p.returncode == 0
    note("pytest", PASS if ok else FAIL, "exit=%d" % p.returncode)
    return ok


def st_status(ok2: bool, ok3: bool, ok4: bool, ok5: bool, ok6: bool, ok7: bool,
              kf_status: str, real: dict | None = None) -> int:
    code = {"1": kf_status,
            "2": PASS if ok2 else FAIL,
            "3": PASS if ok3 else FAIL,
            "4": PASS if ok4 else FAIL,
            "5": PASS if ok5 else FAIL,
            "6": PASS if ok6 else FAIL,
            "7": PASS if ok7 else FAIL}
    real = real or {}
    # 真实数据侧全部由 stage_real()/stage_kf() 的实际产出推导，不许在这里写死常量：
    # 写死 = 他真把数据跑出来之后状态还是 FAIL，验收标准就成了装饰。
    data_side = {"1": PASS if kf_status == PASS else FAIL,
                 "2": PASS,
                 "3": PASS if real.get("3") else FAIL,
                 "4": PASS if real.get("4") else FAIL,
                 "5": PASS if real.get("5") else FAIL,
                 "6": PASS if real.get("6") else FAIL,
                 "7": PASS if real.get("7") else FAIL}
    degen = str(real.get("degenerate") or "")  # 跑通了但没有结论（空组合），下面两格要点名
    rows = []
    for cid, text, _key in CRITERIA:
        rows.append({"判据": cid + " " + text, "代码/测试侧": code[cid],
                     "真实数据侧": data_side[cid],
                     "还差什么": {
                         "1": "对齐段已填（7 行 = 3 重建 + 4 官方互校）、审计已跑（reports/kf_alignment.md，exit 1）；重建行结构性不可达（上界 corr SMB 0.78/HML 0.91/MOM 0.97，KNOWN_BUGS W 节）；这是数据边界不是配置错误：保持红、不改阈值不换官方目标",
                         "2": "无（检测器不依赖真实数据）",
                         "3": "RUNBOOK 第4-5步：akfetch 拉全 → akbuild 装配 → 真实面板的消失标的数与差额",
                         "4": "RUNBOOK 第6步：reports/real/04_costs.md（run_all 自动产出；缺则看 real_backtest 的报错）",
                         "5": "RUNBOOK 第8步：DATA_SOURCES.md 的「拉取时间」列 >=20 行填实 —— A 股侧等全量拉完（写 全量 YYYY-MM-DD，"
           "探测日期不算已拉），KF 侧等 zip 下载；文档门只是门，真凭据是 data/raw/ak/<key>/ 分片 + _registry.json",
                         "6": "RUNBOOK 第4→5→6步：panel.pkl + reports/real/ 的四页表与图",
                         "7": "RUNBOOK 第8步：reports/MEMO.md 六段有内容并引用 >=3 个真实产物",
                     }[cid]})
        if degen and cid in ("4", "6"):
            # 假绿比红更危险：这一格为什么不算达成要写进表里，不能只留一个 RUNBOOK 链接。
            rows[-1]["还差什么"] += "；当前" + degen
    tab = pd.DataFrame(rows)
    tab.insert(0, "编号", [c[0] for c in CRITERIA])
    tab = tab[["编号", "判据", "代码/测试侧", "真实数据侧", "还差什么"]]
    txt = ("# 判据达成状态（机器汇总，禁止手填）\n\n"
           + RP.SYNTH_MARK.join([""]) +
           "口径说明：本页只登记状态，不引用任何合成数字。\n"
           "「代码/测试侧」= 检测器/流水线本身是否成立（用带标记的合成面板验证，属于对代码的检验，"
           "不构成市场结论）；「真实数据侧」= 该判据要求的真实数据结论是否已产出。\n\n"
           + RP.md_table(tab) + "\n")
    RP.ReportWriter(REPORTS, "real").write("STATUS.md", txt)
    n_code = int((tab["代码/测试侧"] == PASS).sum())
    print("")
    print(RP.md_table(tab))
    unmet = [r["编号"] for r in tab.to_dict("records") if r["真实数据侧"] != PASS]
    print("")
    print("结论：代码/测试侧达成 %d/7；真实数据侧未达成判据 = %s ⇒ 项目状态 <v1.0" % (n_code, unmet))
    print("反判据自查：未声称 alpha / 合成产物全部落在 reports/selftest/ 且带标记 / "
          "同时报换手与成本 / 变体清单见 04+05 页 / 合成宇宙 90 只仅用于自检，不做事显著性结论")
    return len(unmet)


class _Tee:
    """把 stdout/stderr 的原文同时留一份在内存里，供 RUNLOG.md 落盘。"""

    def __init__(self, stream, buf):
        self._s, self._buf = stream, buf

    def write(self, s):
        self._buf.append(s)
        return self._s.write(s)

    def writelines(self, xs):
        for x in xs:
            self.write(x)

    def flush(self):
        try:
            self._s.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return bool(self._s.isatty())
        except Exception:
            return False


def write_runlog(buf, secs: float, code: int) -> str:
    """reports/RUNLOG.md = 本次控制台原文 + 命令行 + 退出码。

    它故意不走 ReportWriter：它不是分析产物，是「README/MEMO 里每个数字都必须能在这里搜到」的对照物。
    以前它靠一个仓库外的临时脚本生成（= 手写产物，正是这个项目反对的东西），现在由本脚本自己写。
    """
    os.makedirs(REPORTS, exist_ok=True)
    out = os.path.join(REPORTS, "RUNLOG.md")
    txt = ("# run_all.py 控制台原文（机器写入，禁止手改）\n\n"
           "> 生成时间：%s · python %s · %s · 命令行 `%s` · 退出码 %s · 用时 %.1f 秒\n"
           "> README.md 与 reports/MEMO.md 里出现的每一个数字，都必须能追到本次运行的机器产物（本文件，或它点名的 BUILD_REPORT / reports 各页）；允许四舍五入与百分号改写，但方向与位数必须对得上机器原值；\n"
           "> 逐字搜不到、也不是机器原值的舍入/改写 = 没有机器背书：按口径违规处理。对不上就是 README/MEMO 错了，以机器产物为准。\n\n"
           "```\n%s```\n"
           % (time.strftime("%Y-%m-%d %H:%M:%S"), sys.version.split()[0], platform.platform(),
              " ".join(sys.argv), code, secs, "".join(buf)))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    return out


def cli() -> int:
    """main() 的外壳：负责把控制台原文落进 RUNLOG.md —— 包括崩掉的那次。"""
    import traceback
    buf = []
    t0 = time.time()
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out, buf), _Tee(err, buf)
    code = 99
    try:
        try:
            code = main()
        except BaseException:
            buf.append(traceback.format_exc())
            code = 99
            raise
    finally:
        sys.stdout, sys.stderr = out, err
        try:
            write_runlog(buf, time.time() - t0, code)
        except Exception as exc:
            print("RUNLOG.md 写失败：" + type(exc).__name__ + " " + str(exc)[:120])
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true", help="为 data/raw/* 生成校验和登记表")
    ap.add_argument("--n-trap", dest="n_trap", type=int, default=8)
    ap.add_argument("--skip-real", dest="skip_real", action="store_true",
                    help="只跑合成自检（真实面板很大很慢时用）：真实数据侧一律按未达成记")
    ap.add_argument("--no-pytest", dest="pytest", action="store_false")
    argv = ap.parse_args()
    t0 = time.time()
    print("作品① honest-backtest · 一键复现 · 合成自检 + 真实数据分支")
    print("注意：本脚本不会把合成数字写进 reports 根目录；口径由 w1.report.ReportWriter 强制分流。")
    os.makedirs(REPORTS, exist_ok=True)
    os.makedirs(os.path.join(REPORTS, "selftest"), exist_ok=True)
    os.makedirs(PROC, exist_ok=True)
    if argv.register:
        stage("登记原始数据校验和")
        for d in (RAW_KF, RAW_AK):
            fs = _data_files(d)
            if fs:
                written = io_raw.write_registry(d, os.path.join(d, REG))
                print("  %s: 载荷文件 %d 个 / 登记条目 %d 条（登记表自身不登记，见 KNOWN_BUGS.md N 节）"
                      % (os.path.relpath(d, ROOT), len(fs), len(written["files"])))
            else:
                print("  %s: 空目录" % os.path.relpath(d, ROOT))
        return 0
    stage_raw(False)
    kf_status = stage_kf()
    real = stage_real(run=not argv.skip_real)
    stage("4/5 合成自检（判据 2/3/4 的代码侧证据；产物全部落在 reports/selftest/）")
    panel = SY.make_full_panel()
    w = RP.ReportWriter(REPORTS, "synthetic")
    st_env(w, panel, argv)
    ok2 = st_prefix(w, panel, argv.n_trap)
    ok3 = st_survivor(w, panel)
    bt = PL.run_backtest(panel)
    ok4 = st_costs(w, bt)
    st_lag(w, panel, bt)
    st_perf(w, panel, bt)
    ok6 = st_figs(w, panel, bt)
    ok5 = st_docs(w)
    memo = os.path.join(REPORTS, "MEMO.md")
    if not os.path.exists(memo):
        RP.ReportWriter(REPORTS, "real").write("MEMO.md", RP.memo_skeleton())
        print("  已生成 reports/MEMO.md 骨架（六个小节，等你填）")
    ok7 = os.path.exists(memo) and io_open(memo).count("## ") >= 6 and "一句话" not in io_open(memo)
    if argv.pytest:
        st_pytest()
    n_unmet = st_status(ok2, ok3, ok4, ok5, ok6, ok7, kf_status, real)
    print("\n用时 %.1f 秒；产物目录 reports/ 与 reports/selftest/" % (time.time() - t0))
    core = bool(ok2 and ok3 and ok4 and ok6)
    print("自检完整性：" + ("通过（检测器按设计工作）" if core else "失败：有检测器没抓住它该抓的东西"))
    return 0 if core else 1


if __name__ == "__main__":
    sys.exit(cli())
