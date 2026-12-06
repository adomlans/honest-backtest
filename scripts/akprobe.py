#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""接口体检：把 akshare 每个端点的真实列名打出来，并当场试解析逻辑字段。

为什么必须先跑这个：akshare 每个版本改列名、删函数，任何"照着博客写列名"的代码都是幻觉。
这个脚本不产出研究数据，只产出一份能粘进 DATA_SOURCES.md 的体检报告 + 一批原样样例
（data/raw/ak/probe/<key>.csv）。那批样例同时是 tests/test_probe_fixtures.py 的回归夹具：
列名改版这种事第二次出现时应该是**测试先红**，而不是 akfetch 跑到第 2000 只时才炸。

    python scripts/akprobe.py                                  # 全量体检（联网）
    python scripts/akprobe.py --only st_list hist_raw          # 只重测坏掉的几个
    python scripts/akprobe.py --sleep 4 --retries 4            # 被限流时放慢 + 多退避
    python scripts/akprobe.py --offline                        # 不联网：只验函数存在性与签名

产物：data/raw/ak/_probe.json + data/raw/ak/probe/<key>.csv
退出码：0 = 体检跑完（有 FAIL 也返回 0，判读由测试和你来做）；2 = 缺 akshare。

三条不妥协的规矩：
1) 只对"瞬时网络错误"重试（东财会随机掐连接），列名/口径问题第一次就记下来 —— 重试一万次列名也不会变；
2) 端点之间默认停 2 秒、退避 2s/5s/10s 加抖动。连续 20 个端点零间隔猛敲是把自己打进风控名单；
3) 接口返回空表时**换样本代码再看一次**（例：600000 从来没有配股，配股接口自然 0 列），
   拿不到列名就是"不知道"：登记成 empty_ok（列在、这条样本没记录）并写清原因，绝不许照博客猜一个列名；结构上就没这列才用 missing_ok。两种缺的判红方向相反。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from w1 import ak_io as AK  # noqa: E402
from preflight import is_transient  # noqa: E402  瞬时/非瞬时判定只有一份实现（tests/test_preflight.py 钉着）

OUT_DIR = os.path.join(ROOT, "data", "raw", "ak")
PROBE_DIR = os.path.join(OUT_DIR, "probe")
# pending_probe 端点（列名还没实测）的样例落这里：它们不是契约，不能当回归夹具用。
PENDING_DIR = os.path.join(OUT_DIR, "probe_pending")

# 指数退避：本机实测东财 RemoteDisconnected 之后立刻重试（1s/2s）基本还是拒，2s 起跳更稳。
BACKOFF_S = (2.0, 5.0, 10.0, 20.0)


def log(msg):
    print(msg, flush=True)


def backoff(i: int) -> float:
    return BACKOFF_S[min(i, len(BACKOFF_S) - 1)] * (1.0 + random.random() * 0.3)


def fill_kwargs(e, code, ak):
    """把 ENDPOINTS 里的占位参数换成真参数（占位符只有这 5 个，别处不许自造）。"""
    kw = dict(e["kwargs"])
    for k, v in list(kw.items()):
        if v == "<code>":
            kw[k] = code
        elif v == "<start>":
            kw[k] = "20150101"
        elif v == "<end>":
            kw[k] = time.strftime("%Y%m%d")
        elif v == "<MKT+code>":
            kw[k] = ("SH" if str(code).startswith("6") else "SZ") + str(code)
        elif v == "<mkt+code>":       # 新浪要小写前缀（preflight 冒烟实测 sh600000 可用）
            c = str(code).zfill(6)
            kw[k] = ("sh" if c[0] == "6" else "sz" if c[0] in "03" else "bj") + c
        elif v == "<行业名>":
            try:
                names = ak.stock_board_industry_name_em()
                kw[k] = str(names.iloc[0]["板块名称"])
            except Exception:
                kw[k] = "小金属"      # 拿不到列表就退到一个确定存在过的板块名
    return kw


def call_with_retry(fn, kw, retries, key):
    """返回 (df, 尝试记录, 最终异常)。只重试瞬时错误；非瞬时第一次就返回。"""
    att, df, last = [], None, None
    for i in range(max(0, retries) + 1):
        try:
            return fn(**kw), att, None
        except Exception as exc:
            att.append("第%d次 %s: %s" % (i + 1, type(exc).__name__, str(exc)[:90]))
            last = exc
            if not is_transient(exc) or i == retries:
                return None, att, exc
            time.sleep(backoff(i))
def merge_reports(prev, cur):
    """把本轮（可能只测了 4 个端点的）结果并回档案，而不是把整份档案覆盖掉。

    2026-12-06 踩过：第三轮 --only 只测 4 个端点，_probe.json 里另外 16 个端点的列名档案当场没了，
    tests/test_probe_fixtures.py 那条「体检至少覆盖 15 个端点」直接变红 —— 而更糟的是没有任何提示
    说明「覆盖没了」这件事发生过。并档之后：本轮探到的覆盖旧值，没探到的原样留着；
    但 --offline 的桩（没有列名）不许覆盖实测过的记录 —— 那种覆盖和删档案没区别。
    """
    ep = dict((prev or {}).get("端点") or {})
    for k, v in (cur.get("端点") or {}).items():
        old = ep.get(k)
        if (v.get("status") == "offline" and old
                and old.get("status") not in (None, "offline")):
            continue          # --offline 的桩不许覆盖联网实测过的列名档案
        ep[k] = v
    out = dict(cur)
    out["端点"] = ep
    out["_历史"] = (list((prev or {}).get("_历史") or []) + list(cur.get("_历史") or []))[-20:]
    return out


    return None, att, last

def pending_endpoints(report):
    """哪些端点的列名还没实测。判据是记录里的 列名待实测 标记，不是 status 字符串：
    第 3 轮体检探到了 hist_sina 待实测，但结论区比的是 status == "OK 列名待实测"，而 status
    从来没被写成那个值 —— 于是这条信息只在逐行日志里出现过一次，结论区一声不吭。"""
    return sorted(k for k, v in report.get("端点", {}).items() if v.get("列名待实测"))


def stale_fields(report):
    """须核对清单：字段名带上端点名，且去重（两个端点缺同一列时以前会打出两条一模一样的字）。"""
    return sorted({"%s@%s" % (s["字段"], k) for k, v in report.get("端点", {}).items()
                   for s in v.get("缺失已登记原因", []) if s.get("须核对")})



def check_fields(df, e):
    """逐字段解析 -> (映射行, 必需缺失, 已登记原因的缺失)。

    两种登记含义相反，判红方向也相反（ENDPOINTS 开头有说明）：
      missing_ok 命中 + 非空样例 -> 仍打「须核对」：这一列可能是改名了；除非它同时挂在
      missing_ok_confirmed 里（那时全列名已实测过，判红测试会盯着它不许解析得出）;
      empty_ok   命中（列在，只是这条样本没记录）-> 只在**空表**时算已知缺失，非空样例里解析不出就是硬失败。

    分两桶：不在 missing_ok 里的缺失 = 硬失败；在 missing_ok 里的 = "已登记缺失"，
    照样打印出来并把原因带进 JSON（登记不等于放过 —— tests/test_probe_fixtures.py 要求
    每条登记都有解释，DATA_SOURCES.md 里也得有对应说明）。
    接口这次返回了非空表却仍然缺登记的那一列时，额外打一条"须核对"：
    该列可能不是本来没有，而是改名了，两者处置完全不同。已在 missing_ok_confirmed 里记过全列名的不再打这条：
    改没改名已经用全列名排除过了，反复报警只会让人学会忽略报警。
    """
    rows, hard, soft = [], [], []
    ok_map = e.get("missing_ok", {}) or {}
    emp_map = e.get("empty_ok", {}) or {}
    conf = e.get("missing_ok_confirmed", {}) or {}
    empty = len(df) == 0
    for f in e.get("fields", []):
        try:
            col = AK.resolve(df, f, e["key"])
        except AK.SchemaError:
            if f in emp_map and empty:
                soft.append({"字段": f, "原因": emp_map[f], "须核对": False,
                             "接口是否返回空表": True, "登记类型": "empty_ok"})
            elif f in ok_map:
                sure = f in conf
                soft.append({"字段": f, "原因": ok_map[f], "须核对": (not empty) and not sure,
                             "接口是否返回空表": empty, "全列名凭证": conf.get(f, ""),
                             "登记类型": "missing_ok(全列名已实测)" if sure else "missing_ok"})
            else:
                hard.append(f)
            continue
        if f in emp_map:                     # 同一字段只准出一行：两行会让 _probe.json 自相矛盾
            rows.append({"字段": f, "列名": col, "口径警告": AK.caveat_for(col),
                         "备注": "登记为 empty_ok：这条样本有记录，列名已实测"})
        else:
            rows.append({"字段": f, "列名": col, "口径警告": AK.caveat_for(col)})
    return rows, hard, soft


def write_sample(df, path):
    """样例分片：先 .tmp 再改名，别让半截 CSV 变成回归夹具。只存前 8 行。"""
    tmp = path + ".tmp"
    df.head(8).to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="只体检这些 key（见 ak_io.ENDPOINTS）")
    ap.add_argument("--sample-codes", default="600000,000001,600030,300750",
                    help="per_code 端点用的样本代码，逗号分隔；返回空表时按顺序换下一个")
    ap.add_argument("--max-codes", type=int, default=3,
                    help="单个端点最多换几个样本代码（只在返回空表时才换）")
    ap.add_argument("--offline", action="store_true", help="不联网：只验函数是否存在/签名")
    ap.add_argument("--retries", type=int, default=3,
                    help="只对瞬时网络错误重试；列名/解析问题第一次就记下来")
    ap.add_argument("--sleep", type=float, default=6.0,
                    help="端点之间的固定间隔（秒）。0 会让东财把你当爬虫，别设 0；2026-12-06 第 3 轮实测：间隔 12s 时前面两轮全被拒的 4 个端点 4/4 通过")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "_probe.json"))
    argv = ap.parse_args()
    os.makedirs(PROBE_DIR, exist_ok=True)
    os.makedirs(PENDING_DIR, exist_ok=True)

    try:
        import akshare as ak
    except ImportError:
        log("缺 akshare：pip install akshare --upgrade   （装完重跑本脚本）")
        return 2

    report = {"_akshare_version": getattr(ak, "__version__", "?"),
              "_python": sys.version.split()[0],
              "_probed_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
              "_参数": {"retries": argv.retries, "sleep_s": argv.sleep, "max_codes": argv.max_codes,
                       "sample_codes": argv.sample_codes},
              "存在性": {}, "端点": {}}

    log("\n[1/2] 函数存在性（版本升级后先看这里，别信文档）")
    for n in AK.CANDIDATE_FUNCS:
        ok = hasattr(ak, n)
        report["存在性"][n] = "有" if ok else "无"
        if not ok:
            log("  缺失  " + n)

    samples = [c.strip() for c in argv.sample_codes.split(",") if c.strip()]
    todo = [e for e in AK.ENDPOINTS if not argv.only or e["key"] in argv.only]
    log("\n[2/2] 端点体检（%d 个，端点间隔 %.1fs，瞬时错误退避 %s）" % (len(todo), argv.sleep, "/".join(str(int(x)) for x in BACKOFF_S)))
    for idx, e in enumerate(todo):
        fn = getattr(ak, e["func"], None)
        if fn is None:
            report["端点"][e["key"]] = {"status": "函数不存在"}
            log("  %-18s 函数不存在 -> 换端点" % e["key"])
            continue
        rec = {"status": "offline", "func": e["func"], "kwargs": e["kwargs"], "gives": e["gives"],
               "pit": e["pit"], "criterion": e["criterion"]}
        if argv.offline:
            report["端点"][e["key"]] = rec
            continue
        cands = samples[:max(1, argv.max_codes)] if e["scope"] == "per_code" else [None]
        empties = []
        for ci, code in enumerate(cands):
            kw = fill_kwargs(e, code, ak)
            t0 = time.time()
            df, att, exc = call_with_retry(fn, kw, argv.retries, e["key"])
            if df is None:
                rec.update({"status": "调用失败", "样本代码": code,
                            "error": type(exc).__name__ + ": " + str(exc)[:200],
                            "尝试": att, "瞬时错误": is_transient(exc),
                            "耗时秒": round(time.time() - t0, 2)})
                log("  %-18s 失败（试了 %d 次，瞬时=%s）%s"
                    % (e["key"], len(att), is_transient(exc), str(exc)[:80]))
                break
            if len(df) == 0 and ci + 1 < len(cands):
                empties.append(code)
                log("  %-18s 样本 %s 返回空表 -> 换 %s 再看列名" % (e["key"], code, cands[ci + 1]))
                continue
            cols = [str(c) for c in df.columns]
            if e.get("pending_probe"):
                rows, hard, soft = [], [], []
                csv = os.path.join(PENDING_DIR, e["key"] + ".csv")
            else:
                rows, hard, soft = check_fields(df, e)
                csv = os.path.join(PROBE_DIR, e["key"] + ".csv")
            try:
                write_sample(df, csv)
            except Exception as wexc:
                log("  %-18s 样例落盘失败（不影响体检结论）：%s" % (e["key"], str(wexc)[:60]))
            rec.update({"status": "OK", "shape": list(df.shape), "columns": cols,
                        "尝试次数": len(att) + 1,
                        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
                        "字段解析": rows, "必需字段缺失": hard, "缺失已登记原因": soft,
                        "耗时秒": round(time.time() - t0, 2), "空表样本": empties,
                        "样例句": df.head(2).to_dict("records"),
                        "列名待实测": bool(e.get("pending_probe")),
                        "样例文件": os.path.relpath(csv, ROOT), "样本代码": code,
                        "探测时间": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "akshare版本": report["_akshare_version"]})
            log("  %-18s %-9s shape=%s 必需缺失=%s%s"
                % (e["key"], "OK 列名待实测" if e.get("pending_probe") else "OK",
                   df.shape, hard or ("无（本端点列名未登记，不参与判红）" if e.get("pending_probe") else "无"),
                   ("  已登记缺失=%s" % [s["字段"] for s in soft]) if soft else ""))
            if e.get("pending_probe"):
                log("      列名待实测，样例已落 %s：%s" % (os.path.relpath(csv, ROOT), cols[:9]))
                log("      下一步：把上面这些真实列名写进 ak_io.ALIASES（probe_pending 里的样例不是证据，也不许手抄进 probe/），再删掉这个端点的 pending_probe 并跑 pytest"
                )
            for s_ in soft:
                if s_.get("全列名凭证"):
                    log("      已确认结构缺失 %s（全列名已实测）：%s"
                        % (s_["字段"], s_["全列名凭证"][:78]))
                else:
                    log("      已登记缺失 %s：%s"
                        % (s_["字段"], s_["原因"][:70]))
                    if s_["须核对"]:
                        log("          <- 这次返回了非空表却仍没有这一列：可能真没有，也可能改名了，打开 样例文件 看全部列名")
            break
        report["端点"][e["key"]] = rec
        if argv.sleep > 0 and idx < len(todo) - 1:
            time.sleep(argv.sleep)

    report["_历史"] = [{"at": report["_probed_at_local"],
                        "only": list(argv.only) if argv.only else "全量",
                        "参数": report["_参数"],
                        "本轮探测": sorted(report["端点"])}]
    prev = {}
    if os.path.exists(argv.out):
        try:
            prev = json.load(open(argv.out, encoding="utf-8"))
        except Exception as rerr:
            log("旧档案读不出来（%s）：本次结果单独成档，旧内容不再可信" % type(rerr).__name__)
    archive = merge_reports(prev, report)
    stale_ver = sorted(k for k, v in archive["端点"].items()
                       if v.get("akshare版本") and v["akshare版本"] != report["_akshare_version"])
    never = sorted(e["key"] for e in AK.ENDPOINTS if e["key"] not in archive["端点"])
    log("\n档案：本轮更新 %d 个端点，档案里共 %d 个；akshare 版本不是 %s 的 %d 个；从没探过的 %d 个"
        % (len(report["端点"]), len(archive["端点"]), report["_akshare_version"],
           len(stale_ver), len(never)))
    if never:
        log("  从没探过：%s  <- 别把缺档案当成接口不通" % ", ".join(never))
    if stale_ver:
        log("  旧版本探测：%s  <- akshare 升级后这些列名要重测" % ", ".join(stale_ver))

    tmp = argv.out + ".tmp"
    os.makedirs(os.path.dirname(argv.out), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(archive, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, argv.out)

    bad = [k for k, v in report["端点"].items() if v.get("status") not in ("OK", "offline")]
    hard = [k for k, v in report["端点"].items() if v.get("必需字段缺失")]
    warn = [(k, c["列名"], c["口径警告"]) for k, v in report["端点"].items()
            for c in v.get("字段解析", []) if c.get("口径警告")]
    log("\n体检结论：akshare %s" % report["_akshare_version"])
    log("  调用异常端点   %s" % (bad or "无"))
    log("  必需字段缺失   %s  <- 这些不修好，akfetch 会在当场抛 SchemaError" % (hard or "无"))
    soft_n = sum(len(v.get("缺失已登记原因", [])) for v in report["端点"].values())
    log("  已登记缺失     %d 条（每条都得在 ak_io.ENDPOINTS 的 missing_ok/empty_ok 有原因 + DATA_SOURCES.md 有说明）" % soft_n)
    pending = pending_endpoints(report)
    if pending:
        log("  列名待实测     %s  <- 样例在 probe_pending/，实测列名写进 ALIASES 后才能进 akfetch" % ", ".join(pending))
    stale = stale_fields(report)
    if stale:
        log("  须核对         %s  <- 返回了非空表却仍缺登记的那一列：可能不是没有，是改名了"
            % ", ".join(stale))
    log("  口径警告       %d 条（每条都得在 DATA_SOURCES.md 有对应说明）" % len(warn))
    for k, col, note in warn:
        log("    %-18s 用了 %s：%s" % (k, col, note[:78]))
    if argv.offline:
        n_ok = sum(1 for v in report["端点"].values() if v.get("status") == "offline")
        log("离线模式：只验到 %d 个端点函数存在，列名/口径必须联网再跑一次" % n_ok)
    log("已写 %s" % os.path.relpath(argv.out, ROOT))
    log("下一步：DATA_SOURCES.md 的「列名实测」按 _probe.json 的 字段解析 填（别手抄列名），然后跑 tests/test_probe_fixtures.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
