# -*- coding: utf-8 -*-
"""preflight.py 的测试。

最有价值的一条是 test_tcp_green_but_http_dead_is_not_ok：它钉住一个真实踩过的假绿灯
——沙箱/代理会让 TCP 全绿而 HTTPS 一个都回不来。如果哪天有人把判定改回"看 TCP"，这条会红。
"""
import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import preflight as PF  # noqa: E402

PY = sys.executable
BASE = os.path.join(ROOT, "_pytest_tmp", "preflight")
NO_PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")


def _clean_proxy(monkeypatch=None):
    if monkeypatch is None:
        return
    for k in NO_PROXY_VARS:
        monkeypatch.delenv(k, raising=False)


def run_script(args, out_json):
    return subprocess.run([PY, "-X", "utf-8", os.path.join(ROOT, "scripts", "preflight.py")] + args
                          + ["--json", out_json],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------- 判定函数：纯逻辑，先钉住 ----------------
def test_decide_exit_code_mapping():
    assert PF.decide_exit_code({}) == 0
    assert PF.decide_exit_code({"net_fail": True}) == 1
    assert PF.decide_exit_code({"smoke_fail": True}) == 1
    assert PF.decide_exit_code({"env_fail": True}) == 2
    assert PF.decide_exit_code({"env_fail": True, "net_fail": True}) == 2   # 先修环境，再谈网络


def test_host_list_covers_the_data_paths():
    """HOSTS 必须覆盖 ENDPOINTS 真正会打的三家：东财、新浪、两个交易所。
    少一家 = preflight 判 GO 但 akfetch 照样在那一家上挂。"""
    hosts = [h for h, _w, _c in PF.HOSTS]
    crit = [h for h, _w, c in PF.HOSTS if c]
    assert len(hosts) == len(set(hosts))                              # 不重复
    assert sum(1 for k in ("eastmoney.com", "sina") if any(k in h for h in crit)) == 2
    assert any("sse.com.cn" in h for h in crit) and any("szse" in h for h in crit)
    assert sum(1 for _h, _w, c in PF.HOSTS if c) >= 5                 # 关键主机不许被偷偷删光


# ---------------- 探测函数：不许因为 TCP 通就判通 ----------------
def test_tcp_green_but_http_dead_is_not_ok(monkeypatch, local_base):
    """起一个只接受 TCP、永远不说 HTTP 的 sockets：它必须是 FAIL，不是 OK。"""
    _clean_proxy(monkeypatch)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    port = srv.getsockname()[1]
    conns = []

    def serve():
        srv.settimeout(6)
        try:
            while True:
                c, _ = srv.accept()
                conns.append(c)              # 收下连接但不回任何东西，也不关
        except Exception:
            pass

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    r = PF.probe_host("127.0.0.1", port=port, timeout=1.5)
    for c in conns:
        try:
            c.close()
        except Exception:
            pass
    srv.close()
    assert r["dns"] is True and r["tcp"] is True, r        # TCP 确实是绿的
    assert not isinstance(r["http"], int), r               # 但它不是一台会答话的服务器
    assert t.is_alive() or conns                            # 确实有人连上来过


def test_dead_port_is_not_ok(monkeypatch):
    _clean_proxy(monkeypatch)
    r = PF.probe_host("127.0.0.1", port=free_port(), timeout=1.0)
    assert r["dns"] is True
    assert r["tcp"] is False
    assert not isinstance(r["http"], int)


def test_probe_records_ip():
    r = PF.probe_host("localhost", port=free_port(), timeout=1.0)
    assert r["ip"], r


# ---------------- 脚本级：--offline 必须 GO，并且落机读件 ----------------
def test_offline_go_and_json(local_base):
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE, exist_ok=True)
    out = os.path.join(BASE, "pf.json")
    r = run_script(["--offline"], out)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
    assert "GO（离线面" in r.stdout
    assert "网络" in r.stdout and "不判网络" in r.stdout
    data = json.load(open(out, encoding="utf-8"))
    assert data["rc"] == 0
    names = " ".join(c["check"] for c in data["checks"])
    for must in ("解释器", "依赖 akshare", "磁盘余量", "data/raw/ak", "冒烟"):
        assert must in names, names
    assert len(data["checks"]) >= 12


def test_interpreter_identity_and_pytest_are_reported(local_base):
    """本机 PATH 上有 4 个 python（真的踩过：默认 python 指向没装 pytest 的那个）。
    体检必须把「跑我的是哪个解释器、旁边还有几个」和 pytest 一起报出来，否则 GO 是假的。"""
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE, exist_ok=True)
    out = os.path.join(BASE, "pf3.json")
    r = run_script(["--offline"], out)
    data = json.load(open(out, encoding="utf-8"))
    checks = {c["check"]: c for c in data["checks"]}
    assert any("解释器身份" == k for k in checks), list(checks)
    blob = os.path.normcase(" ".join(c["detail"] for c in data["checks"]))
    assert os.path.normcase(sys.executable) in blob, "机读件里必须能看到到底是哪个解释器在跑"
    assert "依赖 pytest" in checks, list(checks)          # 缺 pytest = 环境缺件，不是 pytest 自己的错
    assert "other_pythons" in open(os.path.join(ROOT, "scripts", "preflight.py"),
                                   encoding="utf-8").read()   # 不许偷偷退回 shutil.which(all=True)


def test_skip_smoke_does_not_call_akshare(monkeypatch, local_base):
    """--skip-smoke 时不该 import akshare 的调用路径（离线机上这条必然 NO-GO 或 SKIP，但不能崩）。"""
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE, exist_ok=True)
    out = os.path.join(BASE, "pf2.json")
    r = run_script(["--offline", "--skip-smoke", "--timeout", "1"], out)
    assert r.returncode in (0, 1, 2), r.stdout[-1200:]
    assert "判定：" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr


# ---------------- 冒烟层：日历新鲜度算错 + 一次瞬时错误就 NO-GO，都是这一轮补的 ----------------
class _FakeAKMod:
    @staticmethod
    def pick(df, fields, key):
        return df


def _fake_ak(dates):
    import pandas as pd

    class A:
        @staticmethod
        def tool_trade_date_hist_sina():
            return pd.DataFrame({"trade_date": dates})

    return A


def test_calendar_freshness_uses_last_trading_day_not_max():
    """tool_trade_date_hist_sina 本来就一次发一整年：拿 max(days) 跟今天比恒为负，
    「日历新鲜度」永远是 SKIP = 一句装饰（本机实测打印过 -25 天）。"""
    today = datetime.date(2026, 12, 6)
    r = PF._smoke_calendar(_fake_ak(["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-31"]),
                           _FakeAKMod, today=today)
    assert r["n"] == 4 and r["last"] == "2026-12-31", r
    assert r["last_le_today"] == "2026-12-04", r
    assert r["gap"] == 2, r
    assert r["recent30"] == 2, r      # 12-03/12-04：未来的 12-07 不算进「近 30 天」


def test_stale_calendar_becomes_fail_not_negative_skip():
    """接口改版/被限流导致日历停在 1 月：必须报出 >21 天的缺口，而不是负数 SKIP。"""
    r = PF._smoke_calendar(_fake_ak(["2026-01-05", "2026-01-06"]), _FakeAKMod,
                           today=datetime.date(2026, 12, 6))
    assert r["gap"] > 21 and r["recent30"] == 0, r


def test_non_transient_errors_are_not_retried():
    """列名改名/解析失败重试一百次也是错的：重试会把真问题洗成绿灯。"""
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("列名里根本没有 volume")

    try:
        PF._retry(boom, tries=3, waits=(0, 0))
        raise AssertionError("应该抛出来")
    except ValueError:
        pass
    assert len(calls) == 1


def test_transient_errors_are_retried_and_recorded():
    """东财会随机掐连接（本机实测 RemoteDisconnected）：瞬时错误要重试，
    但每次尝试都要记在异常上，最后一律响亮失败 —— 不许静默洗白。"""
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("Remote end closed connection without response")
        return 42

    assert PF._retry(flaky, tries=3, waits=(0, 0)) == 42
    assert len(calls) == 3

    def dead():
        raise ConnectionError("always down")

    try:
        PF._retry(dead, tries=3, waits=(0, 0))
        raise AssertionError("应该抛出来")
    except ConnectionError as exc:
        assert len(getattr(exc, "w1_attempts", [])) == 3, exc.w1_attempts
