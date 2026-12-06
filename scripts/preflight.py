# -*- coding: utf-8 -*-
"""跑任何联网步骤之前的 go/no-go：一条命令告诉你现在这台机器能不能开工。

    python -X utf8 scripts/preflight.py            # 全查（含联网探测 + akshare 冒烟）
    python -X utf8 scripts/preflight.py --offline  # 只查离线面（依赖/路径/磁盘/时钟），不碰网络
    python -X utf8 scripts/preflight.py --skip-smoke  # 查网络但不调 akshare

退出码：0 = GO；1 = NO-GO（网络或冒烟不过，联网步骤必炸）；2 = 环境缺件（依赖缺失/目录不可写）。
理由：akfetch 全量要 3000+ 次调用、40 分钟以上；在第 7 分钟才发现代理没配 / akshare 版本不兼容
= 一晚上白扔。这个脚本把「会不会白扔」提前 40 分钟说出来。

它不改任何数据、不写 reports/（只在 data/raw/ak/_preflight.json 落一份机读结果）。
"""
import argparse
import datetime as _dt
import io
import json
import os
import shutil
import socket
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

OUT_DIR = os.path.join(ROOT, "data", "raw", "ak")
NEED_PKGS = [("pandas", (2, 1)), ("numpy", (1, 26)), ("pyarrow", (14, 0)), ("akshare", (1, 12)),
             ("pytest", (7,)), ("scipy", (1, 11)), ("statsmodels", (0, 14)),
             ("matplotlib", (3, 7))]   # 一个都不许当「可选」：pytest 是 run_all.py 最后一步要用同一个解释器起子进程；
# scipy 是 src/w1/{factors,metrics}.py 的硬依赖；statsmodels 是 tests/test_quant_layer.py 的 Newey-West 交叉验证；
# matplotlib 画自检三联图。少任何一个都是「体检报 GO、跑到阶段 3 或跑测试才 ImportError」—— 判据 6 最怕的那种。
# 本流水线全部实测是在 akshare 1.18.97 上做的；偏离这个版本不算错，但列名/端点改版的概率随距离上升，
# 所以偏离基准时先跑 scripts/akprobe.py（它会打印真实列名）再跑 akfetch。
AKSHARE_BASELINE = "1.18.97"
MIN_FREE_GB = 3.0
MIN_PY = (3, 10)

# (host, 谁在用它, 是否关键路径)  —— 关键路径红了就别开 akfetch
HOSTS = [
    ("push2his.eastmoney.com", "hist_raw / hist_hfq：日线与后复权（判据2 的地基）", True),
    ("datacenter-web.eastmoney.com", "ST 清单、退市清单（判据3 宇宙）", True),
    ("emweb.securities.eastmoney.com", "分红送配、资产负债表（TR 指数与 B/M 的 PIT）", True),
    ("finance.sina.com.cn", "交易日历、新浪分红明细（分红两条独立路径之一）", True),
    ("query.sse.com.cn", "沪市在市清单 + 终止上市清单（判据3）", True),
    ("www.szse.cn", "深市在市清单 + 终止上市清单（判据3）", True),
    ("push2.eastmoney.com", "行业板块（默认 --skip，非关键）", False),
    ("www.csindex.com.cn", "指数成分（默认 --skip，只作容量对照）", False),
]

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"


def log(m=""):
    print(m, flush=True)


def _ver(s):
    out = []
    for part in str(s).split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    while len(out) < 3:
        out.append(0)
    return tuple(out)


def probe_host(host, port=443, timeout=8.0):
    """三态：DNS / TCP / HTTP。任何一层红都如实记下来，不猜原因。"""
    # 判定只看 HTTP：TCP 能连不等于能上网（本机实测过 —— 代理/沙箱会让 TCP 全绿而 HTTP 全挂）。
    # HTTP 这一跳走 urllib，它和 akshare 用的 requests 一样读 *_PROXY 环境变量 => 探的就是数据真正走的那条路。
    r = {"host": host, "dns": False, "ip": None, "tcp": False, "http": None}
    ip = None
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        r["dns"] = bool(infos)
        ip = infos[0][4][0] if infos else None
        r["ip"] = ip
    except Exception as exc:
        r["error"] = "DNS " + type(exc).__name__
        return r
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            r["tcp"] = True
    except Exception as exc:
        r["error"] = "TCP " + type(exc).__name__
    try:
        url = "https://%s/" % host if port == 443 else "https://%s:%d/" % (host, port)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            r["http"] = resp.status
    except Exception as exc:
        r["http"] = getattr(exc, "code", None)
        r.setdefault("error", "")
        r["error"] += (" | HTTP " + type(exc).__name__ + " " + str(getattr(exc, "reason", ""))[:60]).strip()
    return r


def check_network(timeout=8.0):
    return [probe_host(h, timeout=timeout) for (h, _who, _crit) in HOSTS]


def decide_exit_code(res):
    """纯函数：由检查结果决定退出码（测试直接打这个，不靠环境变量造假）。"""
    if res.get("env_fail"):
        return 2
    if res.get("net_fail") or res.get("smoke_fail"):
        return 1
    return 0


TRANSIENT = ("ConnectionError", "RemoteDisconnected", "ProtocolError", "Timeout",
             "ChunkedEncoding", "SSLError", "ConnectionReset", "BrokenPipe")


def is_transient(exc) -> bool:
    """只有『明显是瞬时』的异常才值得重试。列名改名/解析失败重试一百次也是错的，
    重试只会把真问题洗成绿灯 —— 这条边界不许放宽。"""
    return isinstance(exc, OSError) or any(k.lower() in type(exc).__name__.lower() for k in TRANSIENT)


def _retry(fn, tries=3, waits=(1.0, 3.0)):
    """返回结果；失败时把每次尝试记在 exc.w1_attempts 上（诊断要用，不许吞）。"""
    logs = []
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:
            tag = "第%d次 %s: %s" % (i + 1, type(exc).__name__, str(exc)[:110])
            if not is_transient(exc):
                logs.append(tag + "（非瞬时：不重试）")
                exc.w1_attempts = logs
                raise
            logs.append(tag)
            exc.w1_attempts = logs
            if i == tries - 1:
                raise
            time.sleep(waits[min(i, len(waits) - 1)])


def _smoke_calendar(ak, AK, today=None) -> dict:
    """新鲜度按『<= 今天的最后一个交易日』算。
    以前拿 max(days) 跟今天比：这个接口本来就发一整年的日历（到 12-31），差值恒为负，
    那个「日历新鲜度」检查永远是 SKIP = 一句装饰（本机实测：今天 - 最后一天 = -25 天）。"""
    today = today or _dt.date.today()
    df = ak.tool_trade_date_hist_sina()
    df = AK.pick(df, ["date"], "trade_calendar")
    days = sorted(str(x)[:10] for x in df[df.columns[0]].tolist())
    t = today.isoformat()
    le = [d for d in days if d <= t]
    return {"n": len(days), "last": days[-1] if days else "",
            "last_le_today": le[-1] if le else "",
            "gap": (today - _dt.date.fromisoformat(le[-1])).days if le else 10 ** 6,
            "recent30": sum(1 for d in le if (today - _dt.date.fromisoformat(d)).days <= 30)}


def _smoke_hist_sina(ak, code="sh600000"):
    """第二条独立路径（新浪，不同厂商不同域名）：用来把「东财拒了这条请求」和
    「本机出网根本不行」分开。没有对照，一个 ConnectionError 是没法归因的。

    返回 (行数, 列名)：东财 hist 长期被拒时，这条路迟早要当主源用，列名得先有记录（不猜）。
    """
    end = _dt.date.today().strftime("%Y%m%d")
    start = (_dt.date.today() - _dt.timedelta(days=30)).strftime("%Y%m%d")
    df = ak.stock_zh_a_daily(symbol=code, start_date=start, end_date=end, adjust="")
    return len(df), [str(c) for c in df.columns]


def _smoke_hist(ak, AK, code="600000"):
    end = _dt.date.today().strftime("%Y%m%d")
    start = (_dt.date.today() - _dt.timedelta(days=30)).strftime("%Y%m%d")
    df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start, end_date=end, adjust="")
    df = AK.pick(df, list(AK.HIST_FIELDS), "hist_raw")
    return len(df), bool((df["volume"].astype(float) >= 0).all())


def other_pythons():
    """PATH 上除「正在跑我的这个」之外还有哪些 python.exe（去重、按 PATH 顺序）。

    不用 shutil.which(all=True)：本机 Anaconda 3.13.5 自带的 shutil.which 没有 all 参数
    （签名 (cmd, mode, path)），装了依赖的那个解释器反而是旧的 —— 见 KNOWN_BUGS §F。
    """
    exe = os.path.normcase(os.path.realpath(sys.executable))
    seen, out = {exe}, []
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d:
            continue
        for name in ("python.exe", "python3.exe"):
            p = os.path.join(d, name)
            if not os.path.isfile(p):
                continue
            try:
                k = os.path.normcase(os.path.realpath(p))
            except OSError:
                k = os.path.normcase(p)
            if k in seen:
                continue
            seen.add(k)
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="不碰网络：只查依赖/路径/磁盘/时钟")
    ap.add_argument("--skip-smoke", action="store_true", help="查网络但不调 akshare")
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--json", default=os.path.join(OUT_DIR, "_preflight.json"))
    a = ap.parse_args()

    log("=" * 78)
    log("preflight · 这台机器现在能不能开工（不改数据、不写 reports/）")
    log("=" * 78)
    res = {"env_fail": False, "net_fail": False, "smoke_fail": False}
    rows = []

    def emit(name, ok, detail, level="crit"):
        mark = {True: " OK ", False: "FAIL", None: "SKIP"}[ok]
        log("  [%s] %-22s %s" % (mark, name, detail))
        rows.append({"check": name, "ok": ok, "detail": detail, "level": level})
        if ok is False and level == "crit":
            if name.startswith(("依赖", "路径", "磁盘", "解释器")):
                res["env_fail"] = True
            elif name.startswith("网络"):
                res["net_fail"] = True
            else:
                res["smoke_fail"] = True
        return ok

    # ---- 1) 解释器与控制台 ----
    log("\n[1/5] 解释器与控制台")
    ok = sys.version_info[:2] >= MIN_PY
    emit("解释器", ok, "%s @ %s（需 >= %d.%d）" % (sys.version.split()[0], sys.executable, *MIN_PY))
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    emit("stdout 编码", None if enc.startswith("utf") else False,
         "%s%s" % (enc, "" if enc.startswith("utf") else " -> 用 python -X utf8 跑，否则中文列名会抛 UnicodeEncodeError"),
         level="warn")

    # ---- 2) 依赖 ----
    log("\n[2/5] 依赖（版本实测，别信文档）")
    for name, need in NEED_PKGS:
        try:
            mod = __import__(name)
            got = _ver(getattr(mod, "__version__", "0"))
            needfull = need + (0,) * (3 - len(need))
            note = ""
            if name == "akshare" and ".".join(map(str, got)) != AKSHARE_BASELINE:
                note = " 基准=%s：先跑 akprobe.py 看列名有没有改版" % AKSHARE_BASELINE
            emit("依赖 " + name, got >= needfull,
                 "%s（要求 >= %s）%s" % (".".join(map(str, got)), ".".join(map(str, need)), note))
        except Exception as exc:
            emit("依赖 " + name, False, "import 失败 %s -> pip install -U %s" % (type(exc).__name__, name))

    # ---- 2b) 解释器身份：一台机器上往往有多个 python，只有装了依赖的那个能干活（本机实测 4 个）。
    # 踩过的坑：体检用 A 解释器判 GO，手工跑 run_all 时 PATH 解析到 B（没装 pytest）
    # -> "依赖全绿但 No module named pytest" 的假红，且 run_all 退出码非 0 会被当成自检不通过。
    others = other_pythons()
    emit("解释器身份", True,
         "跑我的就是这个：%s；PATH 上另有 %d 个 python%s"
         % (sys.executable, len(others),
            "" if not others else " -> 本文档全部命令必须用同一个解释器，混用必假红：" + "; ".join(others)),
         level="warn")

    # ---- 3) 路径与磁盘 ----
    log("\n[3/5] 路径与磁盘")
    for sub in ("data/raw/ak", "data/raw/kf", "data/processed", "reports"):
        d = os.path.join(ROOT, sub)
        os.makedirs(d, exist_ok=True)
        probe = os.path.join(d, "_writable_probe")
        try:
            with io.open(probe, "w", encoding="utf-8") as f:
                f.write("x")
            os.remove(probe)
            emit("可写 " + sub, True, d)
        except Exception as exc:
            emit("可写 " + sub, False, "%s -> %s" % (d, type(exc).__name__))
    free_gb = 0.0
    try:
        free_gb = shutil.disk_usage(ROOT).free / 1024 ** 3
    except Exception as exc:
        pass
    emit("磁盘余量", free_gb >= MIN_FREE_GB,
         "余 %.1f GB（全量 ≈ 5400 只 x 5 类分片，留 %.1f GB 以上）" % (free_gb, MIN_FREE_GB))
    log("  [info] 仓库根 = %s（长度 %d 字符；Windows MAX_PATH=260，超过 150 就把项目挪到短路径）"
        % (ROOT, len(ROOT)))

    # ---- 4) 网络三态 ----
    log("\n[4/5] 网络（DNS / TCP / HTTPS，超时 %.0fs）" % a.timeout)
    proxies = {k: v for k, v in os.environ.items() if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
    log("  [info] 代理环境变量：%s" % (proxies if proxies else "无（直连）"))
    if a.offline:
        emit("网络", None, "--offline：不判网络，GO 只覆盖离线面")
        res["net"] = []
    else:
        res["net"] = check_network(a.timeout)
        n_http = 0
        for (h, who, crit), r in zip(HOSTS, res["net"]):
            http_ok = isinstance(r["http"], int)          # 任何 HTTP 状态码都算通到了一台服务器
            n_http += 1 if http_ok else 0
            dns = "DNS通%s" % (("(" + r["ip"] + ")") if r.get("ip") else "") if r["dns"] else "DNS挂"
            tcp = "TCP通" if r["tcp"] else "TCP挂"
            http = ("HTTP %s" % r["http"]) if http_ok else ("HTTP挂(%s)" % str(r.get("error", "")).strip("| "))
            emit("网络 " + h, True if http_ok else (None if not crit else False),
                 "%s/%s/%s <- %s" % (dns, tcp, http, who), level="crit" if crit else "warn")
        ips = set(r.get("ip") for _h, _w, _c in HOSTS for r in res["net"] if r.get("ip"))
        if len(ips) == 1 and len(HOSTS) > 2:
            log("  [warn] %d 个域名全部解析到同一个 IP %s -> DNS 被改写（沙箱/代理/hosts），这里的网络结论只对你这台机器成立"
                % (len(HOSTS), list(ips)[0]))
        n_crit = sum(1 for _h, _w, crit in HOSTS if crit)
        n_crit_http = sum(1 for (h, _w, crit), r in zip(HOSTS, res["net"]) if crit and isinstance(r["http"], int))
        if n_crit_http == n_crit:
            log("  关键主机 HTTP %d/%d 全通；akfetch 再失败就怀疑 UA/Referer 被拒，而不是网络" % (n_crit_http, n_crit))
        else:
            log("  关键主机 HTTP 只通 %d/%d —— 上面若有 TCP通/HTTP挂 混在一起，说明链路被中间设备接管，"
                "akshare 一定失败；先解决代理（清掉 HTTP_PROXY/HTTPS_PROXY 或换成能出网的代理）" % (n_crit_http, n_crit))

    # ---- 5) akshare 冒烟：真正决定能不能开工 ----
    log("\n[5/5] akshare 冒烟（一次交易日历 + 一次日线，列名走流水线同一套解析）")
    if a.offline or a.skip_smoke:
        emit("冒烟", None, "--offline/--skip-smoke：跳过")
    else:
        ak = AK = None
        try:
            import akshare as ak
            from w1 import ak_io as AK
        except Exception as exc:
            emit("冒烟", False, "import akshare / w1.ak_io 抛 %s: %s" % (type(exc).__name__, str(exc)[:140]))
        if ak is not None:
            try:
                cal = _retry(lambda: _smoke_calendar(ak, AK))
                emit("冒烟 trade_calendar", cal["n"] > 3000,
                     "%d 行；日历覆盖到 %s；<= 今天的最后一天 %s" % (cal["n"], cal["last"], cal["last_le_today"]))
                emit("冒烟 日历新鲜度",
                     True if cal["gap"] <= 10 else (None if cal["gap"] <= 21 else False),
                     "今天 - 最近交易日 = %d 天，近 30 天里有 %d 个交易日"
                     "（>21 天 = 接口改版或被限流，先别全量拉）" % (cal["gap"], cal["recent30"]),
                     level="crit" if cal["gap"] > 21 else "warn")
            except Exception as exc:
                emit("冒烟 trade_calendar", False, "%s: %s" % (type(exc).__name__, str(exc)[:150]))
            try:
                n_hist, vol_ok = _retry(lambda: _smoke_hist(ak, AK))
                emit("冒烟 hist_raw", n_hist >= 5 and vol_ok,
                     "600000 近 30 天返回 %d 行、列名解析通过、volume 可读（0 行 = 被拒或改名）" % n_hist)
            except Exception as exc:
                att = getattr(exc, "w1_attempts", []) or [str(exc)[:110]]
                emit("冒烟 hist_raw", False, "东财 stock_zh_a_hist：%s | 试了 %d 次"
                     % (" || ".join(att), len(att)))
                try:
                    n2, cols2 = _retry(lambda: _smoke_hist_sina(ak))
                    emit("冒烟 hist 备用路径(新浪)", True,
                         "stock_zh_a_daily sh600000 返回 %d 行 -> 本机出网没问题；是东财这条路被拒"
                         "（akshare 的 UA/参数或临时限流），不是你没网；列名=%s"
                         % (n2, ",".join(cols2)), level="warn")
                except Exception as exc2:
                    emit("冒烟 hist 备用路径(新浪)", False,
                         "新浪这条路也抛 %s: %s -> 两条独立数据路径同时挂，优先怀疑本机出网被限"
                         "（代理/防火墙/杀软/宿主网络），而不是 akshare"
                         % (type(exc2).__name__, str(exc2)[:110]), level="warn")
                log("  下一步：python -X utf8 scripts/akprobe.py 逐个接口定位；不要猜列名、不要改脚本硬试")

    rc = decide_exit_code(res)
    verdict = {0: "GO", 1: "NO-GO：先修网络/冒烟，别开 akfetch", 2: "环境缺件：先装依赖或换可写目录"}[rc]
    if a.offline and rc == 0:
        verdict = "GO（离线面）：网络未判，联网前再跑一次不带 --offline 的"
    log("\n" + "=" * 78)
    log("判定：%s" % verdict)
    log("=" * 78)
    try:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        with io.open(a.json, "w", encoding="utf-8") as f:
            json.dump({"at": _dt.datetime.now().isoformat(timespec="seconds"),
                       "argv": sys.argv[1:], "rc": rc, "verdict": verdict,
                       "checks": rows, "network": res.get("net", [])}, f, ensure_ascii=False, indent=1)
        log("机读结果：%s" % a.json)
    except Exception as exc:
        log("机读结果写盘失败（不影响判定）：%s" % type(exc).__name__)
    return rc


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
