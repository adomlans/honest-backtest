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
import io
import json
import os
import random
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from w1 import ak_io as AK  # noqa: E402
from w1 import io_raw  # noqa: E402

OUT = os.path.join(ROOT, "data", "raw", "ak")
FAIL_PATH = os.path.join(OUT, "_failures.json")
META_PATH = os.path.join(OUT, "_fetch_meta.json")
EMPTY_PATH = os.path.join(OUT, "_empties.json")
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


class FetchExhausted(RuntimeError):
    """fetch() 用尽重试后抛的异常：把内层的失败分类一起带上。

    2026-12-08 实测：dividend 的 TypeError: NoneType not subscriptable 在逐行输出里写着
    [软拒答(响应无载荷)]，收尾统计却按外层异常类型再猜一次，记成「其它(可能接口改版)」，
    于是给出的处置建议（怀疑接口改版、停下来读 traceback）和真实原因（该换时段/该走回退源）
    完全相反。分类必须在异常里传出来，不许在收尾时靠猜。
    """

    def __init__(self, message, kind, attempts=0, seconds=0.0):
        super().__init__(message)
        self.kind = kind
        self.attempts = attempts
        self.seconds = seconds


SOFT_KIND = "软拒答(响应无载荷)"
UNKNOWN_KIND = "其它(可能接口改版)"
NET_KIND = "网络拒绝"

# 退市码对以下端点结构性返回空载荷（已知 miss，不是端点死），不许计入熔断连续失败计数
# （KNOWN_BUGS P / X 节；K 节实测新浪日线对摘牌码 4/4 空）：
#  - 东财 F10：dividend / balance_sheet（摘牌代码结构性无载荷）
#  - 新浪日线 hist_sina：摘牌代码按代码查不到，4/4 空响应
# 不在豁免内：dividend_sina（新浪分红对退市股有记录）；hist_raw/hist_hfq（push2his 网络拒绝，另算）。
DELIST_MISS_KEYS = ("dividend", "balance_sheet", "hist_sina")
# 向后兼容旧名
F10_DELIST_MISS_KEYS = DELIST_MISS_KEYS


def load_delisted_codes() -> set:
    """退市清单分片里的已摘牌代码集；清单缺失返回空集（不拦拉取，只是不做已知 miss 豁免）。"""
    out = set()
    for k in ("delist_sh", "delist_sz"):
        p = shard_path(k)
        if not os.path.exists(p):
            continue
        try:
            df = AK.read_any(p)
            out |= {AK.norm_code(x) for x in AK.pick(df, ["code"], k)["code"]}
        except Exception:
            continue
    return out


def is_delist_miss(key: str, code: str, delisted: set) -> bool:
    """退市码 + 已知结构性空载荷端点 = 已知 miss：记已知 miss，不触发熔断、不重试、不发请求。"""
    return code in delisted and key in DELIST_MISS_KEYS


def classify(exc):
    """把异常分成三类，因为「怎么办」不一样：网络拒绝=换时段/降并发；软拒答=同一条请求被空返回，
    重试到死也是空；其它=可能是接口改版，必须停下来看，不许当成瞬时错误一路重试。

    2026-12-07 实测：东财被风控时 dividend 报 `TypeError: NoneType object is not subscriptable`、
    balance_sheet 报 `KeyError: data` —— HTTP 200 但响应里没有 data 节点。这两个不是列名改版
    （同一函数前一天刚成功落盘 14 片），是软拒答；混在一起统计就会把「该等」判成「该改代码」。
    """
    if isinstance(exc, FetchExhausted):
        return exc.kind            # fetch() 已经分类过：外层不许再猜一次
    t = type(exc).__name__
    m = str(exc)
    if t in ("ConnectionError", "ConnectionResetError", "RemoteDisconnected", "timeout",
             "TimeoutError", "ReadTimeout", "ConnectTimeout", "ChunkedEncodingError") or \
       "Connection aborted" in m or "ConnectionResetError" in m or "被 --timeout 门掐掉" in m:
        return NET_KIND
    # JSONDecodeError 的两个消息都是「响应是空的/不是 JSON」：新浪对已摘牌代码就这么回（19:16 实测）。
    if t in ("KeyError", "TypeError", "IndexError", "AttributeError", "ValueError", "JSONDecodeError") and (
            "data" in m or "NoneType" in m or "not subscriptable" in m or "Expecting value" in m
            or "No value to decode" in m or "No JSON object" in m
            or "No objects to concatenate" in m or "0 for row" in m):
        return SOFT_KIND
    return UNKNOWN_KIND


def fetch(fn, kw, retries, base_sleep, timeout=30.0, budget=0.0, soft_retries=1):
    """一次调用最多卡 timeout 秒；软拒答最多再试 soft_retries 次就收手。

    不能没有 timeout：akshare 底层 requests 不带 timeout，2026-12-07 实测一次 hist_raw
    调用挂死 56 分钟（进程累计 CPU 2.5s、屏幕一句话不说）。挂死不抛异常，
    --retries 根本接不上；只有 socket 超时把它变成可重试失败，重试才有意义。

    软拒答（HTTP 200 但响应里没有载荷）不在这条退避链里等死：它是载荷级的答复，
    同一秒重试也是空。2026-12-08 实测 --retries 6 时一格光退避烧 780 秒（dividend 对已退市
    代码永远空载荷），233 只退市样本要纯烧 6.5 小时；换时段再跑本来就补得回来，
    akbuild 侧还有新浪分红兜底。网络拒绝不受本项影响，仍按 --retries 退避。
    """
    last = None
    kind = UNKNOWN_KIND
    t0 = time.time()
    attempts = 0
    for i in range(retries + 1):
        if budget and i and (time.time() - t0) > budget:
            # 一格的墙钟预算：实测 --retries 6 + 6s 退避时一格最坏 780 秒，
            # 30 只 x 4 类就是几个小时，而这一格大概率永远拉不到。超预算就放弃并如实记账。
            raise FetchExhausted("%s [%s] | 试了 %d 次、共 %.0fs：已达 --cell-budget %.0fs，放弃这一格"
                               % (last, kind, i, time.time() - t0, budget),
                               kind, i, time.time() - t0)
        try:
            return fn(**kw)
        except Exception as exc:                        # 接口失败是常态：退避重试，最后如实记录
            kind = classify(exc)
            attempts = i + 1
            last = type(exc).__name__ + ": " + str(exc)[:180]
            if isinstance(exc, (socket.timeout, TimeoutError)):
                last += "（>%.0fs 无响应，被 --timeout 门掐掉：可重试，不是永久挂死）" % timeout
            if kind == SOFT_KIND and attempts > max(soft_retries, 0):
                raise FetchExhausted("%s [%s] | 试了 %d 次、共 %.0fs：软拒答按 --soft-retries %d 收手"
                                   % (last, kind, attempts, time.time() - t0, soft_retries),
                                   kind, attempts, time.time() - t0) from exc
            time.sleep(base_sleep * (2 ** i) + random.uniform(0, base_sleep))
    raise FetchExhausted("%s [%s] | 试了 %d 次、共 %.0fs"
                     % (last or "unknown", kind, attempts, time.time() - t0),
                     kind, attempts, time.time() - t0)


def universe_warning(argv, keys):
    """宇宙是磁盘上那几张在市/退市清单拼出来的：--only 少带一张 = 整块市场缺席。"""
    if not argv.only or getattr(argv, "codes", None) or getattr(argv, "codes_file", None):
        return                      # --codes 自带宇宙时这张警告是假警报，只会淹掉真正的红点
    have = set(e["key"] for e in keys)
    miss = [k for k in LIST_KEYS if k not in have]
    if miss:
        log("宇宙警告：本次没拉清单 %s" % ", ".join(miss))
        log("  宇宙 = 在市清单 + 退市清单拼出来的，少一张就整块缺市场（2026-12-07 实测漏 list_sh_main/list_sh_kcb，")
        log("  剩下的宇宙只有 3632 只，少了沪市在市 2319 只）：这样的冒样只能验链路，不许进判据 3。")


def skip_clash_warning(argv):
    """--only 点名、同时又躺在 --skip 里的端点会被静默吞掉：必须响（2026-12-16 实测 --only hist_sina 0 类 0 片）。"""
    clash = [k for k in (argv.only or []) if k in (argv.skip or [])]
    if clash:
        log("警告：%s 同时在 --only 和 --skip 里，本次会被静默跳过（0 类 0 片）" % "/".join(clash))
        log("  2026-12-16 实测：--only hist_sina 单用被默认 --skip 拦掉。要打开就写全 --skip 并把它去掉："
            "--skip hist_qfq allotment_sina mv_daily index_cons")
    return clash


def resolve_codes(ak, argv, failures, fail_by_key):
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
            record_failure(failures, fail_by_key, k, "-", "清单解析失败 " + str(exc)[:120])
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


def note_attempt(streak, dead, key, ok, threshold):
    """记一只的成败；连续失败到阈值就把这个端点熔断。返回 True 仅当【本次】新触发熔断。

    为什么不许一路重试到底：接口被风控时 --retries 6 的退避（base*2**i）加起来
    每只吃掉 ~6.5 分钟，30 只跑完几个小时全无产出，而且屏幕看起来像在干活。
    连续 N 只全失败已经足够判定「这条路此刻不通」，把剩下的墙钟留给能通的端点。
    空表（接口通了但零行）算连通、不算失败：这里探的是通路，不是数据量。
    """
    if ok:
        streak[key] = 0
        return False
    streak[key] = streak.get(key, 0) + 1
    if threshold and streak[key] >= threshold and key not in dead:
        dead[key] = streak[key]
        return True
    return False


def heartbeat_line(done, total, elapsed, n_fail, n_empty, eta_after=5):
    """心跳行。前 eta_after 只不报 ETA：第 1 只含着全部超时退避，拿它外推会打出几万分钟。"""
    rate = done / max(elapsed, 1e-9)
    stamp = time.strftime("%H:%M:%S")
    if done < eta_after:
        return ("  [%s] %d/%d 只；失败 %d；空分片 %d"
                "（前 %d 只不报 ETA：第 1 只含重试退避，外推会算出几万分钟的假数字）"
                % (stamp, done, total, n_fail, n_empty, eta_after))
    return ("  [%s] %d/%d 只；%.1f 只/分钟；剩余约 %.0f 分钟；失败 %d；空分片 %d"
            # rate 是「每秒几只」：乘 60 才是每分钟，剩余还要再除 60 才是分钟。
            # 2026-12-09 实测：6/40、5.8 只/分钟时打印「剩余约 351 分钟」，真值 6 分钟 —— 旧写法把秒当分钟。
            % (stamp, done, total, rate * 60, (total - done) / max(rate, 1e-9) / 60.0,
               n_fail, n_empty))


def split_ledger(ledger, run_keys):
    """拆登记簿：本次参与端点的旧条目作废（这一轮重新判），其它端点的遗留原样留着。

    遗留不许抹：那些端点这一轮根本没被打过，删条目等于销毁它还没修的证据。
    """
    kept = [f for f in ledger if f.get("key") not in run_keys]
    carry = {}
    for f in kept:
        carry[str(f.get("key"))] = carry.get(str(f.get("key")), 0) + 1
    return kept, carry


def record_failure(failures, fail_by_key, key, code, error):
    """登记一条本次失败：不进重试循环的那几处（清单解析、行业板块）也必须计入本次。

    否则收尾的总数与失败按端点分对不上，又是一条会误导下一步动作的统计。
    """
    failures.append({"key": key, "code": str(code), "error": str(error)[:200]})
    fail_by_key[key] = fail_by_key.get(key, 0) + 1


def failure_headline(written, skipped, n_new, carry, carry_by_key):
    """收尾口径：本次新增失败与登记簿遗留是两个数，不许合成一个。

    2026-12-08 15:45 实测：dividend_sina 40 只零失败、failures_by_key 是空的，
    收尾却打印失败 8 条 —— 同一屏两行自相矛盾，因为总数取了 len(failures)，
    里面混着 hist_sina / dividend 上一轮留下的遗留条目。
    口径错在处置上就是错的：照 8 这个数会去补已经通了的分红，真正没修的反而没人管。
    """
    out = "写入 %d 个分片，跳过已存在 %d 个，本次失败 %d 条" % (written, skipped, n_new)
    if carry:
        out += "；登记簿另有遗留 %d 条（本次没重试它们：%s）" % (
            carry, ", ".join("%s=%d" % kv for kv in sorted(carry_by_key.items())))
    return out + "（明细 data/raw/ak/_failures.json）"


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
    ap.add_argument("--soft-retries", dest="soft_retries", type=int, default=1,
                    help="软拒答最多再试几次（0 = 一次就收手）。2026-12-08 实测：dividend 对已退市代码"
                         "永远空载荷，--retries 6 时一格光退避就 780 秒，233 只退市样本要烧 6.5 小时。"
                         "网络拒绝不受本项影响，仍按 --retries 退避")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="socket 全局超时门（秒）：akshare 自己不带 timeout，2026-12-07 实测一次调用能挂死 56 分钟")
    ap.add_argument("--cell-budget", dest="cell_budget", type=float, default=120.0,
                    help="一格（一个端点 x 一只票）最多烧这么多秒就放弃（0 = 不限）。"
                         "2026-12-07 实测：--retries 6 + --sleep 6 时一格最坏 780 秒，"
                         "30 只 x 4 类的冒样跑了 5 小时只出 10 个分片")
    ap.add_argument("--heartbeat", type=int, default=1,
                    help="每 N 只打一行心跳（1 = 每只都响）。原来是满 20 只才打一行，30 只冒样全程沉默 = 看起来像卡死")
    ap.add_argument("--max-consec-fail", type=int, default=3,
                    help="同一个端点连续 N 只全失败就当场熔断、本次不再打它（0 = 不熔断）。"
                         "2026-12-07 实测：被风控时 --retries 6 光退避就吃掉每只 ~6.5 分钟，"
                         "30 只 x 4 类能纯烧在死端点上几个小时而不产出")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="一个请求都不发：把本次到底要发多少次、跳过多少已存在分片、要多久打出来")
    argv = ap.parse_args()

    socket.setdefaulttimeout(argv.timeout)          # akshare 不带 timeout，只能给全局装一个门
    log("[超时门] 任何一次 socket 操作超过 %.0f 秒就抛可重试异常；心跳每 %d 只一行"
        % (argv.timeout, max(argv.heartbeat, 1)))

    try:
        import akshare as ak
    except ImportError:
        log("缺 akshare：pip install akshare --upgrade")
        return 2

    keys = [e for e in AK.ENDPOINTS
            if (not argv.only or e["key"] in argv.only) and e["key"] not in (argv.skip or [])]
    skip_clash_warning(argv)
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
    ledger = json.load(open(FAIL_PATH, encoding="utf-8")) if os.path.exists(FAIL_PATH) else []
    failures, carry_by_key = split_ledger(ledger, [e["key"] for e in keys])
    n_carryover = len(failures)   # 本次未参与端点的历史条目：不清、也不重试，只在收尾单独报

    if argv.dry_run:                              # 不联网、不写盘：只把计划摊开
        codes = apply_sample(resolve_codes(ak, argv, [], {}), argv, log)
        universe_warning(argv, keys)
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
    empties = []                                    # 接口通了但零行：续跑会被当已拉过
    known_miss = []                                 # 退市码 F10 已知空载荷：不进失败登记簿、不进熔断
    known_miss_by_key = {}
    fail_logged = {}
    fail_by_kind = {}         # 网络拒绝 / 软拒答 / 其它：处置完全不同，不许混成一个总数
    fail_by_key = {}          # 端点 -> 本次失败次数（收尾按端点摊开，别只报一个总数）
    streak = {}               # 端点 -> 连续失败只数（一次成功就归零）
    dead = {}                 # 端点 -> 已熔断（本次不再发请求）
    blocked = {}              # 端点 -> 熔断后跳过的格子数

    def note_failure(key, code, exc):
        kind = classify(exc)
        failures.append({"key": key, "code": str(code), "error": str(exc)[:200], "kind": kind})
        fail_by_key[key] = fail_by_key.get(key, 0) + 1
        fail_by_kind[kind] = fail_by_kind.get(kind, 0) + 1
        c = fail_logged.get(key, 0)
        if c < 8:
            log("  ! %-18s %-8s 失败 %s" % (key, code, str(exc)[:110]))
            fail_logged[key] = c + 1
        elif c == 8:
            log("  ! %-18s 同类失败已记 8 条，后续只计数不再打印" % key)
            fail_logged[key] = c + 1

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
        return fetch(fn, kw, argv.retries, argv.sleep, argv.timeout, argv.cell_budget,
                   argv.soft_retries)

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
            if df is None or len(df) == 0:
                empties.append({"key": e["key"], "code": "-",
                                "shape": str(getattr(df, "shape", None))})
                log("  %-18s %s 空表：算已拉过，但里面一行都没有（已记入 _empties.json）"
                    % (e["key"], str(getattr(df, "shape", None))))
            else:
                log("  %-18s %s" % (e["key"], str(df.shape)))
        except Exception as exc:
            note_failure(e["key"], "-", exc)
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
            record_failure(failures, fail_by_key, "industry_name_em", "-", exc)
        log("\n[2/3] 行业成分：%d 个板块（非 PIT，只作快照，见 KNOWN_BUGS）" % len(names))
        for i, nm in enumerate(names):
            try:
                df = call(e, extra=nm)
                df["所属行业"] = nm
                rows.append(df)
                if i % 20 == 0:
                    log("  %d/%d %s" % (i + 1, len(names), nm))
            except Exception as exc:
                record_failure(failures, fail_by_key, e["key"], nm, exc)
            time.sleep(argv.sleep)
        if rows:
            import pandas as pd
            AK.write_any(pd.concat(rows, ignore_index=True), shard_path("industry_map"), argv.overwrite)

    # 3) 逐只
    codes = apply_sample(resolve_codes(ak, argv, failures, fail_by_key), argv, log)
    delisted = load_delisted_codes()
    universe_warning(argv, keys)
    per_keys = [e for e in keys if e["scope"] == "per_code"]
    n = len(codes) * max(len(per_keys), 1)
    log("\n[3/3] 逐只拉取：%d 只 x %d 类 = %d 次调用，预计 ≥ %.0f 分钟"
        % (len(codes), len(per_keys), n, n * argv.sleep * 1.6 / 60))
    done = 0
    for code in codes:
        for e in per_keys:
            key = e["key"]
            if key in dead:                                 # 已熔断：不再烧墙钟
                blocked[key] = blocked.get(key, 0) + 1
                continue
            p = shard_path(key, code)
            if os.path.exists(p) and not argv.overwrite:
                skipped += 1
                continue
            if is_delist_miss(key, code, delisted):
                # 退市码已知结构性空载荷（东财 F10 / 新浪日线）：不发请求、不记失败、不动熔断计数
                known_miss.append({"key": key, "code": str(code),
                                   "reason": "退市码：东财 F10 / 新浪日线结构性空载荷（KNOWN_BUGS P/X、K 节）"})
                known_miss_by_key[key] = known_miss_by_key.get(key, 0) + 1
                continue
            try:
                df = call(e, code)
                if AK.write_any(df, p, argv.overwrite):
                    written += 1
                if df is None or len(df) == 0:
                    empties.append({"key": key, "code": str(code),
                                    "shape": str(getattr(df, "shape", None))})
                note_attempt(streak, dead, key, True, argv.max_consec_fail)
            except Exception as exc:
                note_failure(key, code, exc)
                if note_attempt(streak, dead, key, False, argv.max_consec_fail):
                    log("  × %s 连续 %d 只全失败（%s）-> 本次熔断，剩下的只不再打它"
                        % (key, streak[key], classify(exc)))
            time.sleep(argv.sleep * random.uniform(0.5, 1.5))
        done += 1
        if done % max(argv.heartbeat, 1) == 0 or done == len(codes):
            log(heartbeat_line(done, len(codes), time.time() - t_start,
                               len(failures) - n_carryover, len(empties)))

    with open(FAIL_PATH, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)
    with open(EMPTY_PATH, "w", encoding="utf-8") as f:
        json.dump(empties, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "_known_miss.json"), "w", encoding="utf-8") as f:
        json.dump(known_miss, f, ensure_ascii=False, indent=2)
    meta = {"start": argv.start, "end": argv.end, "keys": [e["key"] for e in keys],
            "n_codes": len(codes), "written": written, "already_there": skipped,
            "failures_this_run": len(failures) - n_carryover,
            "failures_carryover": n_carryover, "empty_shards": len(empties),
            "known_miss": len(known_miss),
            "failures_by_key": dict(sorted(fail_by_key.items())),
            "known_miss_by_key": dict(sorted(known_miss_by_key.items())),
            "failures_by_kind": dict(sorted(fail_by_kind.items())),
            "circuit_broken": sorted(dead), "soft_retries": argv.soft_retries,
            "akshare": getattr(ak, "__version__", "?"),
            "elapsed_sec": round(time.time() - t_start, 1),
            "at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "原样落盘，未改列名/未去重/未排序；加工只发生在 akbuild.py"}
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    io_raw.write_registry(OUT, os.path.join(OUT, "_registry.json"))
    log("\n" + failure_headline(written, skipped, len(failures) - n_carryover,
                                n_carryover, carry_by_key))
    log("空分片 %d 个（接口通了但零行）：data/raw/ak/_empties.json"
        % len(empties))
    log("  空分片也算已拉过、续跑会跳过：换窗口/换端点要 --overwrite 或先删对应分片")
    if known_miss:
        log("已知 miss %d 个（退市码东财 F10 结构性空载荷，不计失败/不熔断）：data/raw/ak/_known_miss.json；%s"
            % (len(known_miss), ", ".join("%s=%d" % kv for kv in sorted(known_miss_by_key.items()))))
    log("登记表已更新：data/raw/ak/_registry.json")
    log("下一步：python scripts/akbuild.py --start %s --end %s" % (argv.start, argv.end))
    if len(failures) > n_carryover:
        log("本次有失败项：先修端点/参数再补拉（这个脚本会自动跳过已存在的分片，重跑即续传）")
    elif n_carryover:
        log("本次零失败；遗留项是上一轮别的端点留下的，要补就显式把那些端点写进 --only")
    if fail_by_kind:
        log("失败按类型分：%s" % ", ".join("%s=%d" % (k, v) for k, v in sorted(fail_by_kind.items())))
        log("  网络拒绝=换时段/降并发再来；软拒答=HTTP 200 但响应里没 data 节点，同一秒重试也是空，"
            "别把它当列名改版去改代码；其它=可能接口改版，停下来读 traceback，别一路重试到底")
        log("  本次软拒答按 --soft-retries=%d 收手（不再退避到死）；要回到旧行为就写 --soft-retries %d"
            % (argv.soft_retries, argv.retries))
    if fail_by_key:
        log("失败按端点分：%s" % ", ".join("%s=%d" % (k, v) for k, v in sorted(fail_by_key.items())))
        if "dividend" in fail_by_key:
            log("  dividend 缺的格子不必死等东财：东财 F10 对已退市代码结构性返回空载荷（2026-12-08 验尸："
                "7/7 退市样本失败、同码新浪有记录、东财有表的 14 只一只都在市）")
            log("  装配层会用 dividend_sina 兜底并在装配事实里点名；但两条都拉才对称：")
            log("    python scripts/akfetch.py --only dividend dividend_sina --limit 5 --retries 2 --sleep 12")
    if blocked:
        log("熔断后跳过的格子：%s" % ", ".join("%s=%d" % (k, v) for k, v in sorted(blocked.items())))
    if dead:
        log("本次被熔断的端点：%s" % ", ".join(sorted(dead)))
        log("  熔断 != 永久不通：2026-12-06 19:24 那轮 hist_raw 一次就通、hist_hfq 7 次全拒；"
            "12-07 上午反过来。同一台机器同一批端点，换时段结果就变 —— 换时段 + --sleep 12 单点再试：")
        log("    python scripts/akfetch.py --only %s --limit 3 --retries 2 --sleep 12 --timeout 30"
            % " ".join(sorted(dead)))
    if "hist_raw" in dead or "hist_hfq" in dead:
        log("  hist_raw / hist_hfq 有一条不通 => 判据 2 的两路对账做不成，判据 2 只能红着："
            "不许拿合成数据、也不许拿新浪单源冒充「两路对账」")
    hd = os.path.join(OUT, "hist_raw")
    n_raw = len(os.listdir(hd)) if os.path.isdir(hd) else 0
    if n_raw == 0:
        log("提醒：data/raw/ak/hist_raw/ 一格都没有（判据2 的地基还是空的）：")
        log("  要么放慢节奏重试东财：--only hist_raw hist_hfq --limit 5 --sleep 12 --retries 6")
        log("  要么打开第二路径（新浪日线，列名已实测）：--skip hist_qfq mv_daily index_cons 里别写 hist_sina")
    return 0


if __name__ == "__main__":
    sys.exit(main())
