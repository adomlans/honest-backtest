#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拉数：按端点清单把接口原样返回的表落到 data/raw/ak/，可断点续拉。

先跑 scripts/akprobe.py。这个脚本假定列名未知也无所谓：它不改列名、不做任何口径加工，
原样落盘（raw 层是证据现场，加工只发生在 akbuild 装配阶段）。

    python scripts/akfetch.py --start 20150101 --end 20251201 --limit 30   # 先小样本跑通
    python scripts/akfetch.py --start 20150101 --end 20251201              # 全量（很慢，会显示 ETA）
    python scripts/akfetch.py --only hist_raw dividend                     # 只补某几类
    python scripts/akfetch.py --codes-file my_codes.txt                    # 自定义宇宙

纪律：一个文件只写一次；要重拉加 --overwrite（并会提醒你必须重跑 run_all.py --register）。
列名还没实测的端点（ENDPOINTS 里挂着 pending_probe）拒绝运行：退出码 3。

退出码：0 正常 / 2 缺 akshare / 3 端点列名未实测（先跑 akprobe）。
"""
from __future__ import annotations

import argparse
import json
import io
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from w1 import ak_io as AK  # noqa: E402
from w1 import io_raw  # noqa: E402

OUT = os.path.join(ROOT, "data", "raw", "ak")
FAIL_PATH = os.path.join(OUT, "_failures.json")
META_PATH = os.path.join(OUT, "_fetch_meta.json")
LIST_KEYS = ("list_sh_main", "list_sh_kcb", "list_sz", "list_bj", "delist_sh", "delist_sz")


def log(m):
    print(m, flush=True)


def shard_path(key: str, code=None) -> str:
    ext = AK.SHARD_EXT
    if code is None:
        return os.path.join(OUT, key + ext)
    d = os.path.join(OUT, key)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, str(code).zfill(6) + ext)


def fetch(fn, kw, retries, base_sleep):
    last = None
    for i in range(retries + 1):
        try:
            return fn(**kw)
        except Exception as exc:                        # 接口失败是常态：退避重试，最后如实记录
            last = type(exc).__name__ + ": " + str(exc)[:180]
            time.sleep(base_sleep * (2 ** i) + random.uniform(0, base_sleep))
    raise RuntimeError(last or "unknown")


def resolve_codes(ak, argv, failures):
    codes = []
    if argv.codes_file:
        with open(argv.codes_file, encoding="utf-8") as f:
            try:
                codes = [AK.norm_code(x) for x in f.read().replace(",", "\n").split() if x.strip()]
            except AK.SchemaError as exc:
                raise SystemExit("%s\n  提示：%s 里有解析不出的代码，先把它洗干净（一行一个 6 位代码）。" % (exc, argv.codes_file))
    if argv.codes:
        try:
            codes += [AK.norm_code(x) for x in argv.codes.split(",") if x.strip()]
        except AK.SchemaError as exc:
            raise SystemExit(
                "%s\n  提示：PowerShell 会把没加引号的逗号列表当数字数组（000001 变成 1）。"
                "写成 --codes \"600000,000001\" 或改用 --codes-file 文件。" % exc)
    if codes:
        log("使用外部宇宙 %d 只" % len(codes))
        return sorted(set(codes))
    for k in LIST_KEYS:
        p = shard_path(k)
        if not os.path.exists(p):
            continue
        try:
            df = AK.read_any(p)
            codes += [AK.norm_code(x) for x in AK.pick(df, ["code"], k)["code"]]
        except Exception as exc:
            failures.append({"key": k, "code": "-", "error": "清单解析失败 " + str(exc)[:120]})
    codes = sorted(set(codes))
    log("从在市/退市清单得到宇宙 %d 只（在市清单是今日快照，退市清单已并入）" % len(codes))
    return codes


def apply_sample(codes, argv, log):
    """--limit 是排序后取前 N（打通链路用）；--sample 才是随机抽样宇宙。
    两者都记进 data/raw/ak/_universe_sample.json：谁被抽中、种子是什么、全宇宙多大，必须可审计。"""
    if argv.limit:
        codes = codes[: argv.limit]
    picked = list(codes)
    if argv.sample and len(codes) > argv.sample:
        rng = random.Random("%s|%d" % (argv.sample_seed, argv.sample))
        picked = sorted(rng.sample(list(codes), argv.sample))
        log("随机抽样宇宙 %d / 全宇宙 %d（种子 %s）" % (len(picked), len(codes), argv.sample_seed))
    if argv.sample or argv.limit:
        try:
            import hashlib
            with io.open(os.path.join(OUT, "_universe_sample.json"), "w", encoding="utf-8") as f:
                json.dump({"种子": argv.sample_seed, "抽样数": argv.sample, "截断数limit": argv.limit,
                           "全宇宙只数": len(codes), "全宇宙sha256前12": hashlib.sha256(
                               "|".join(sorted(codes)).encode("utf-8")).hexdigest()[:12],
                           "本次名单": picked}, f, ensure_ascii=False, indent=1)
        except Exception as exc:
            log("抽名单落盘失败（不影响拉取）：%s" % type(exc).__name__)
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default=time.strftime("%Y%m%d"))
    ap.add_argument("--codes", default=None)
    ap.add_argument("--codes-file", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="只拉排序后的前 N 只：这只用来打通链路，**不许当研究宇宙**（按代码排序取前 N = 整段深市主板，偏）")
    ap.add_argument("--sample", type=int, default=0,
                    help="从全宇宙按固定种子随机抽 N 只作为研究宇宙（>=500 才允许做显著性，见 README 反判据）")
    ap.add_argument("--sample-seed", default="w1-universe-v1",
                    help="抽样种子（字符串种子，换机器可复现）；抽中的名单写进 _universe_sample.json 供审计")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*",
                    default=["hist_qfq", "hist_sina", "allotment_sina", "mv_daily", "index_cons"],
                    help="默认跳过：前复权只存档、配股与百度市值慢、指数成分不是宇宙。hist_sina 是日线第二路径（列名已实测、复权口径未实证），要打开它就把本项写全：--skip hist_qfq mv_daily index_cons")
    ap.add_argument("--sleep", type=float, default=2.0,
                    help="每次调用后的最小间隔（秒）。2026-12-06 实测：0.6s 与 4s 节奏下东财 hist 全被拒，12s 节奏下同批端点 4/4 通过 —— 先小样本慢节奏跑通再说全量")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="一个请求都不发：把本次到底要发多少次、跳过多少已存在分片、要多久打出来")
    argv = ap.parse_args()

    try:
        import akshare as ak
    except ImportError:
        log("缺 akshare：pip install akshare --upgrade")
        return 2

    keys = [e for e in AK.ENDPOINTS
            if (not argv.only or e["key"] in argv.only) and e["key"] not in (argv.skip or [])]
    if "hist_qfq" in [e["key"] for e in keys]:
        log("注意：hist_qfq 只是反面教材存档，不参与装配；不需要就 --skip hist_qfq")
    pend = [e["key"] for e in keys if e.get("pending_probe")]
    if pend:
        log("拒绝运行：这些端点的列名**还没实测**（ENDPOINTS 里挂着 pending_probe）：%s" % ", ".join(pend))
        log("  先跑：python scripts/akprobe.py --only %s   （样例落 data/raw/ak/probe_pending/）" % " ".join(pend))
        log("  然后把真实列名写进 src/w1/ak_io.ALIASES + 删掉 pending_probe + 跑 pytest。")
        log("  为什么不让先拉：列名猜错时装配照样能跑出一个数，而且没人报错 —— 那是最贵的一类错。")
        return 3
    os.makedirs(OUT, exist_ok=True)
    failures = json.load(open(FAIL_PATH, encoding="utf-8")) if os.path.exists(FAIL_PATH) else []
    failures = [f for f in failures if not (f["key"] in [e["key"] for e in keys])]

    if argv.dry_run:                              # 不联网、不写盘：只把计划摊开
        codes = apply_sample(resolve_codes(ak, argv, []), argv, log)
        glob_keys = [e for e in keys if e["scope"] == "once"]
        per_keys = [e for e in keys if e["scope"] == "per_code"]
        g_have = [e["key"] for e in glob_keys if os.path.exists(shard_path(e["key"]))]
        pend = skip = 0
        for code in codes:
            for e in per_keys:
                if os.path.exists(shard_path(e["key"], code)) and not argv.overwrite:
                    skip += 1
                else:
                    pend += 1
        mins = pend * argv.sleep * 1.6 / 60.0
        log("\n[dry-run] 一个请求都没发。计划如下：")
        log("  宇宙 = %d 只（来源：%s）" % (len(codes), "外部 --codes/--codes-file"
            if (argv.codes or argv.codes_file) else "data/raw/ak 里已有的在市+退市清单，先跑全局表才有宇宙"))
        log("  本次参与端点 %d 个：%s" % (len(keys), ", ".join(e["key"] for e in keys)))
        log("  跳过端点 %s" % (", ".join(argv.skip or []) or "无"))
        log("  全局表：共 %d 张，已存在 %d 张（%s），本次待发 %d 张"
            % (len(glob_keys), len(g_have), ", ".join(g_have) or "无", len(glob_keys) - len(g_have)))
        log("  逐只：共 %d 只 x %d 类 = %d 格；已存在将跳过 %d 格；本次待发 %d 次请求"
            % (len(codes), len(per_keys), len(codes) * len(per_keys), skip, pend))
        log("  按 --sleep %.2f + 退避余量 1.6x 估算：>= %.0f 分钟（这是下限，不是预测）" % (argv.sleep, mins))
        log("  先小样本：加 --limit 30 再 dry-run 一次；确认无误后去掉 --dry-run 真跑")
        return 0

    t_start = time.time()
    written = skipped = 0

    def call(e, code=None, extra=None):
        fn = getattr(ak, e["func"], None)
        if fn is None:
            raise RuntimeError("akshare 里没有 " + e["func"])
        kw = dict(e["kwargs"])
        for k, v in list(kw.items()):
            if v == "<code>":
                kw[k] = str(code).zfill(6)
            elif v == "<MKT+code>":
                kw[k] = ("SH" if str(code).startswith("6") else "SZ") + str(code).zfill(6)
            elif v == "<mkt+code>":       # 新浪日线路径：小写市场前缀
                c = str(code).zfill(6)
                kw[k] = ("sh" if c[0] == "6" else "sz" if c[0] in "03" else "bj") + c
            elif v == "<start>":
                kw[k] = argv.start
            elif v == "<end>":
                kw[k] = argv.end
            elif v == "<行业名>":
                kw[k] = extra or "小金属"
        return fetch(fn, kw, argv.retries, argv.sleep)

    # 1) 全局表（once / industry）
    glob_keys = [e for e in keys if e["scope"] in ("once",)]
    log("\n[1/3] 全局表 %d 个" % len(glob_keys))
    for e in glob_keys:
        p = shard_path(e["key"])
        if os.path.exists(p) and not argv.overwrite:
            skipped += 1
            continue
        try:
            df = call(e)
            if AK.write_any(df, p, argv.overwrite):
                written += 1
            log("  %-18s %s" % (e["key"], str(df.shape)))
        except Exception as exc:
            failures.append({"key": e["key"], "code": "-", "error": str(exc)[:200]})
            log("  %-18s 失败 %s" % (e["key"], str(exc)[:80]))
        time.sleep(argv.sleep)

    # 2) 行业成分（逐行业，很慢；--only 里点名才做）
    if "industry_cons_em" in [e["key"] for e in keys]:
        e = next(x for x in keys if x["key"] == "industry_cons_em")
        names_e = next((x for x in AK.ENDPOINTS if x["key"] == "industry_name_em"), None)
        rows = []
        try:
            names = AK.pick(call(names_e), ["industry"], "行业名")["industry"].astype(str).tolist()
        except Exception as exc:
            names = []
            failures.append({"key": "industry_name_em", "code": "-", "error": str(exc)[:200]})
        log("\n[2/3] 行业成分：%d 个板块（非 PIT，只作快照，见 KNOWN_BUGS）" % len(names))
        for i, nm in enumerate(names):
            try:
                df = call(e, extra=nm)
                df["所属行业"] = nm
                rows.append(df)
                if i % 20 == 0:
                    log("  %d/%d %s" % (i + 1, len(names), nm))
            except Exception as exc:
                failures.append({"key": e["key"], "code": nm, "error": str(exc)[:150]})
            time.sleep(argv.sleep)
        if rows:
            import pandas as pd
            AK.write_any(pd.concat(rows, ignore_index=True), shard_path("industry_map"), argv.overwrite)

    # 3) 逐只
    codes = apply_sample(resolve_codes(ak, argv, failures), argv, log)
    per_keys = [e for e in keys if e["scope"] == "per_code"]
    n = len(codes) * max(len(per_keys), 1)
    log("\n[3/3] 逐只拉取：%d 只 x %d 类 = %d 次调用，预计 ≥ %.0f 分钟"
        % (len(codes), len(per_keys), n, n * argv.sleep * 1.6 / 60))
    done = 0
    for code in codes:
        for e in per_keys:
            p = shard_path(e["key"], code)
            if os.path.exists(p) and not argv.overwrite:
                skipped += 1
                continue
            try:
                df = call(e, code)
                if AK.write_any(df, p, argv.overwrite):
                    written += 1
            except Exception as exc:
                failures.append({"key": e["key"], "code": str(code), "error": str(exc)[:200]})
            time.sleep(argv.sleep * random.uniform(0.5, 1.5))
        done += 1
        if done % 20 == 0:
            el = time.time() - t_start
            rate = done / max(el, 1e-9)
            log("  %d/%d 只；%.1f 只/分钟；剩余约 %.0f 分钟；失败 %d" %
                (done, len(codes), rate * 60, (len(codes) - done) / max(rate, 1e-9), len(failures)))

    with open(FAIL_PATH, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)
    meta = {"start": argv.start, "end": argv.end, "keys": [e["key"] for e in keys],
            "n_codes": len(codes), "written": written, "already_there": skipped,
            "failures": len(failures), "akshare": getattr(ak, "__version__", "?"),
            "elapsed_sec": round(time.time() - t_start, 1),
            "at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "原样落盘，未改列名/未去重/未排序；加工只发生在 akbuild.py"}
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    io_raw.write_registry(OUT, os.path.join(OUT, "_registry.json"))
    log("\n写入 %d 个分片，跳过已存在 %d 个，失败 %d 条（明细 data/raw/ak/_failures.json）"
        % (written, skipped, len(failures)))
    log("登记表已更新：data/raw/ak/_registry.json")
    log("下一步：python scripts/akbuild.py --start %s --end %s" % (argv.start, argv.end))
    if failures:
        log("有失败项：先修端点/参数再补拉（这个脚本会自动跳过已存在的分片，重跑即续传）")
    hd = os.path.join(OUT, "hist_raw")
    n_raw = len(os.listdir(hd)) if os.path.isdir(hd) else 0
    if n_raw == 0:
        log("提醒：data/raw/ak/hist_raw/ 一格都没有（判据2 的地基还是空的）：")
        log("  要么放慢节奏重试东财：--only hist_raw hist_hfq --limit 5 --sleep 12 --retries 6")
        log("  要么打开第二路径（新浪日线，列名已实测）：--skip hist_qfq mv_daily index_cons 里别写 hist_sina")
    return 0


if __name__ == "__main__":
    sys.exit(main())
