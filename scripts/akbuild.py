#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""装配：data/raw/ak 的分片 -> data/processed/panel.pkl + BUILD_REPORT.md。

这一步只做"装配"，不做任何美化：列名解析不出来就停下来报错，缺退市表就拒绝装配，
厂商前复权一律先证明它是前复权再扔进隔离区。所有事实写进 BUILD_REPORT.md，评审可查。

    python scripts/akbuild.py --start 20150101 --end 20251201
    python scripts/akbuild.py --limit 50 --allow-snapshot        # 先用小宇宙打通链路
    python scripts/akbuild.py --alias book_value=TOTAL_PARENT_EQUITY --alias announce_date=UPDATE_DATE

--alias 是临时补列名的出口：先用它跑通，确认后必须把这条写回 w1/ak_io.ALIASES（脚本会提醒你）。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import pandas as pd  # noqa: E402

from w1 import ak_io as AK  # noqa: E402
from w1 import io_raw  # noqa: E402
from w1 import prices as PRICES  # noqa: E402

# 环境变量覆盖只服务于离线集成测试（tests/test_scripts_offline.py）；平时不用管
RAW = os.environ.get("W1_RAW_AK", os.path.join(ROOT, "data", "raw", "ak"))
PROC = os.environ.get("W1_PROC", os.path.join(ROOT, "data", "processed"))


def log(m):
    print(m, flush=True)


def load_glob(key):
    p = os.path.join(RAW, key + AK.SHARD_EXT)
    return AK.read_any(p) if os.path.exists(p) else None


def load_per(key, codes):
    out = {}
    d = os.path.join(RAW, key)
    if not os.path.isdir(d):
        return out
    for code in codes:
        p = os.path.join(d, str(code).zfill(6) + AK.SHARD_EXT)
        if os.path.exists(p):
            try:
                out[code] = AK.read_any(p)
            except Exception as exc:
                log("  读 %s/%s 失败：%s" % (key, code, str(exc)[:80]))
    return out


def build_membership(codes_hint=None):
    """在市清单 + 退市清单 -> 一张带 delist_date 的宇宙表。缺一块就明说缺一块。"""
    frames, have, miss, n_pad = [], [], [], 0
    n_b, b_eg = 0, []      # B 股：剔了多少、样例是谁（评审要能在 stdout 里看见剔除是显式规则）
    for key, is_delist in (("list_sh_main", False), ("list_sh_kcb", False), ("list_sz", False),
                           ("list_bj", False), ("delist_sh", True), ("delist_sz", True)):
        df = load_glob(key)
        if df is None:
            miss.append(key)
            continue
        if is_delist:
            m = AK.delist_frame(df, what=key)
            if m["delist_date"].isna().all() or m.empty:
                log("  %s 解析不出退市日期：这一块的退市信息等于没有" % key)
            else:
                log("  %s 取到 %d 条退市记录（缺上市日的填哨兵值 %s，已记入 KNOWN_BUGS）"
                    % (key, len(m), "1990-12-19"))
        else:
            m = AK.membership_frame(df, what=key)
            m["delist_date"] = pd.NaT
        n_pad += int(m.attrs.get("n_code_padded", 0) or 0)
        n_b += int(m.attrs.get("n_b_share_dropped", 0) or 0)
        b_eg += list(m.attrs.get("b_share_dropped_examples") or [])
        frames.append(m)
        have.append("%s(%d)" % (key, len(m)))
    if not frames:
        raise SystemExit("data/raw/ak 里一张清单表都没有：先跑 scripts/akfetch.py")
    memb = pd.concat(frames, ignore_index=True)
    memb = memb[memb["code"].notna()]
    # 同一 code 多行：优先保留信息更全的那行（有退市日期的优先），仍然重复就报错
    memb["_has_delist"] = memb["delist_date"].notna()
    memb = memb.sort_values(["code", "_has_delist"], ascending=[True, False]).drop_duplicates("code")
    memb = memb.drop(columns=["_has_delist"]).sort_values("code").reset_index(drop=True)
    if codes_hint:
        memb = memb[memb["code"].isin(codes_hint)].reset_index(drop=True)
    log("宇宙表：%s ；缺失清单 %s" % (", ".join(have), miss or "无"))
    if n_pad:
        log("  其中代码被补零/截断 %d 处（实测深市清单把 000001 给成 1）：补零是还原，但数量会进装配事实" % n_pad)
    if n_b:
        log("  剔出宇宙 B 股 %d 只（样例 %s）：900 沪B 美元计价 / 200 深B 港币计价，投资者范围与流动性都不同，"
            "涨跌停表 LIMIT_PCT 也没有它 —— 这是显式剔除规则（写进 DATA_SOURCES/KNOWN_BUGS），不是漏拉数据"
            % (n_b, ", ".join(b_eg[:5])))
    else:
        log("  剔出宇宙 B 股 0 只：本轮清单里没有 900/200/420 前缀代码")
    return memb, miss, n_pad, n_b


def build_fundamentals(bs: dict):
    """资产负债表分片 -> 长表（公告日必须有）。列名解析失败就把真实列名打出来并给出 --alias 用法。"""
    rows = []
    for code, df in bs.items():
        try:
            g = AK.pick(df, ["period_end", "announce_date", "book_value"], "balance_sheet[" + code + "]")
        except AK.SchemaError as exc:
            log("  资产负债表列名解析失败（第一只就停）：%s" % str(exc)[:400])
            log("  修法：python scripts/akbuild.py --alias book_value=<真实列名> --alias announce_date=<真实列名>")
            raise SystemExit(2)
        g["code"] = code
        rows.append(g)
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"announce_date": "公告日期", "period_end": "报告期", "book_value": "净资产"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 只代码先打通链路")
    ap.add_argument("--allow-snapshot", action="store_true",
                    help="允许无退市日期的宇宙（结果必须写明含幸存者偏差）")
    ap.add_argument("--industry-pit", action="store_true",
                    help="仅当行业表真的带生效日期时才加；加了就是在对评审承诺")
    ap.add_argument("--cash-scale", type=float, default=10.0, help="每10股口径→每股的除数")
    ap.add_argument("--bonus-scale", type=float, default=10.0,
                    help="送转总比例每10股口径→每股比例的除数（实测 ÷10，别手改）")
    ap.add_argument("--min-history", type=int, default=120)
    ap.add_argument("--alias", action="append", default=[], help="临时补列名 field=真实列名，可重复")
    ap.add_argument("--out", default=os.path.join(PROC, "panel.pkl"))
    ap.add_argument("--volume-source", default="hist_raw", choices=sorted(AK.VOLUME_UNIT),
                    help="声明面板成交量的单位口径（东财=手、新浪=股，差 100 倍）：新浪回退的票按源归一到这个口径，写进 BUILD_REPORT.md")
    ap.add_argument("--no-div-fallback", dest="div_fallback", action="store_false", default=True,
                        help="不用新浪分红表兜底东财缺分片：用来单独看跨源回退对 TR 与幸存者差额的影响")
    ap.add_argument("--no-price-fallback", dest="price_fallback", action="store_false", default=True,
                        help="不用新浪日线顶东财 hist_raw 缺分片的票：只装配东财单源（默认：回退 + 逐票登记 price_source）")
    argv = ap.parse_args()

    for a in argv.alias:
        if "=" not in a:
            raise SystemExit("--alias 要写成 field=真实列名，收到 " + a)
        f, c = a.split("=", 1)
        if f not in AK.ALIASES:
            raise SystemExit("没有逻辑字段 " + f + "，可选：" + "/".join(sorted(AK.ALIASES)))
        AK.ALIASES[f] = (c,) + tuple(AK.ALIASES[f])
        log("临时列名：%s <- %s（确认后请写回 w1/ak_io.ALIASES）" % (f, c))

    if not os.path.isdir(RAW) or not os.listdir(RAW):
        raise SystemExit("data/raw/ak 是空的：先跑 scripts/akfetch.py")
    reg = os.path.join(RAW, "_registry.json")
    if os.path.exists(reg):
        probs = io_raw.verify_registry(RAW, reg)
        log("raw 登记校验：%s" % ("一致" if not probs else "%d 条不一致，前 3 条：%s" % (len(probs), probs[:3])))
    else:
        log("提醒：还没有 raw 登记表，装配完成后跑 python run_all.py --register")

    cal = load_glob("trade_calendar")
    if cal is None:
        raise SystemExit("缺交易日历分片（trade_calendar）：先 akfetch --only trade_calendar")

    memb, miss, n_pad, n_b = build_membership()
    codes = list(memb["code"])
    hist_all = load_per("hist_raw", codes)
    hist_sina_all = load_per("hist_sina", codes) if argv.price_fallback else {}
    if not hist_all and not hist_sina_all:
        raise SystemExit("data/raw/ak 里 hist_raw 和 hist_sina 都没有分片：先 akfetch --only hist_raw"
                         "（故意关新浪回退的话，检查是不是传了 --no-price-fallback）")
    have_hist = set(hist_all) | set(hist_sina_all)
    # 交集必须无条件做：不带 --limit 时 codes 会停留在全宇宙，「候选」行打印宇宙数、
    # 分解（东财 + 新浪独有）对不上账 —— 路由结果碰巧一样，但日志不许说谎。
    codes = sorted(set(codes) & have_hist)
    if argv.limit:
        codes = codes[: argv.limit]
    memb = memb[memb["code"].isin(codes)].reset_index(drop=True)
    n_raw_have = sum(1 for c in codes if c in hist_all)
    n_fb_only = sum(1 for c in codes if c not in hist_all and c in hist_sina_all)
    log("候选 %d 只（东财 hist_raw %d + 新浪回退独有 %d）" % (len(codes), n_raw_have, n_fb_only))

    # 价格回退路由（一票一源）：东财有分片用东财，没有才拿新浪顶，不许中途换源。
    # 路由只在这里做；成交量归一与登记在 build_panel 里完成（见 ak_io.SHARE_PER_LOT / price_source）。
    hist, price_source = {}, {}
    for c in codes:
        if c in hist_all:
            hist[c], price_source[c] = hist_all[c], "hist_raw"
        elif c in hist_sina_all:
            hist[c], price_source[c] = hist_sina_all[c], "hist_sina"
    if n_fb_only:
        log("价格回退：%d 只走新浪 hist_sina（无东财分片），成交量已按股→声明单位归一，_meta.price_source 逐票登记" % n_fb_only)
    div = load_per("dividend", codes)
    div_fb = load_per("dividend_sina", codes) if argv.div_fallback else {}
    if div_fb:
        log("分红回退源：新浪 dividend_sina 分片 %d 个（只在东财 dividend 缺分片时启用，跨源混用已登记）" % len(div_fb))
    bs = load_per("balance_sheet", codes)
    qfq = load_per("hist_qfq", codes)
    mv_shards = load_per("mv_daily", codes)
    ind_map = {}
    im = load_glob("industry_map")
    if im is not None:
        try:
            ind_map = AK.industry_map(im)
        except AK.SchemaError as exc:
            log("行业表解析失败（不影响主链路，行业中性化会退化成单一类别）：\n  " + str(exc)[:300])
    mv = {}
    for c, df in mv_shards.items():
        try:
            g = AK.pick(df, ["date", "total_mv"], "mv[" + c + "]")
            mv[c] = pd.Series(pd.to_numeric(g["total_mv"], errors="coerce").to_numpy(),
                              index=pd.to_datetime(g["date"]))
        except AK.SchemaError:
            pass
    if mv_shards and not mv:
        log("市值分片在但列名解析失败：用 --alias total_mv=<真实列名> 重跑，或改走股本x收盘价")

    fund = build_fundamentals(bs)

    panel, facts, skipped = AK.build_panel(
        hist, membership=memb, div=div, qfq=qfq, industry=ind_map, fundamentals=fund,
        div_fallback=div_fb or None,
        mv=mv or None, calendar_dates=cal, start=argv.start, end=argv.end,
        industry_is_pit=argv.industry_pit, cash_scale=argv.cash_scale,
        bonus_scale=argv.bonus_scale,
        min_history_days=argv.min_history, require_delist=not argv.allow_snapshot,
        code_padding=n_pad, b_share_dropped=n_b, volume_source=argv.volume_source,
        price_source=price_source or None)

    # 装配完立刻做两条真数据自检：能不能跑、和厂商后复权对不对得上
    extra = []
    try:
        from w1 import pipeline as PL
        chars = PL.build_characters(panel)
        cov = float(chars["mom"].notna().mean().mean())
        extra.append({"装配事实": "诚实流水线可跑通", "值": "是",
                      "说明": "特征表 %s，mom 覆盖率 %.1f%%" % (str(tuple(chars.shape)), cov * 100)})
    except Exception as exc:
        extra.append({"装配事实": "诚实流水线可跑通", "值": "否", "说明": type(exc).__name__ + ": " + str(exc)[:200]})

    hfq_shards = load_per("hist_hfq", codes)
    if hfq_shards:
        try:
            hs = {}
            for c, df in hfq_shards.items():
                if c not in panel["close"].columns:
                    continue
                g = AK.pick(df, ["date", "close"], "hfq[" + c + "]")
                hs[c] = pd.Series(pd.to_numeric(g["close"], errors="coerce").to_numpy(),
                                  index=pd.to_datetime(g["date"]))
            vend = pd.DataFrame(hs).reindex(panel["close"].index).ffill()
            vend = vend / vend.iloc[0]
            rep = PRICES.cross_check_returns(panel["tr"], vend)
            n_unchecked = len(panel["close"].columns) - len(hs)
            extra.append({"装配事实": "自算TR vs 厂商后复权", "值": "见说明",
                          "说明": "clean=%s %s；未对账 %d 只（没有东财 hfq 分片，含新浪回退码："
                                  "判据 2 的两路对账新浪顶不上，做不成就是红着）"
                                  % (PRICES.is_clean(rep), rep.to_dict("records")[:2], n_unchecked)})
        except Exception as exc:
            extra.append({"装配事实": "自算TR vs 厂商后复权", "值": "否", "说明": str(exc)[:200]})
    facts = pd.concat([facts, pd.DataFrame(extra)], ignore_index=True)

    os.makedirs(PROC, exist_ok=True)
    with open(argv.out, "wb") as f:
        pickle.dump(panel, f)
    body = ("# 装配报告（scripts/akbuild.py 生成，禁止手改）\n\n"
            + "生成时间：" + time.strftime("%Y-%m-%d %H:%M:%S") + "\n"
            + "参数：" + json.dumps(vars(argv), ensure_ascii=False, default=str) + "\n\n"
            + "## 装配事实\n\n" + facts.to_markdown(index=False) + "\n\n"
            + "## 被跳过的标的（前 100 条）\n\n"
            + (pd.DataFrame(skipped[:100], columns=["代码", "原因"]).to_markdown(index=False) if skipped else "无")
            + "\n\n## 下一步\n\n1. `python run_all.py` 看判据状态；\n"
              "2. 把 BUILD_REPORT.md 的每一行抄进 DATA_SOURCES.md 与 KNOWN_BUGS.md；\n"
              "3. 真实数据的结果只写进 reports/ 根目录（ReportWriter 会强制分流）。\n")
    with open(os.path.join(PROC, "BUILD_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(body)
    print(facts.to_markdown(index=False))
    log("\n面板： %s（%d 只 x %d 天）" % (os.path.relpath(argv.out, ROOT), len(panel["close"].columns), len(panel["close"])))
    log("装配报告：data/processed/BUILD_REPORT.md")
    log("下一步：python run_all.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
