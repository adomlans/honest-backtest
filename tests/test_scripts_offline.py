"""脚本级离线集成测试：造一个假的 data/raw/ak 现场，真跑 akbuild.py / akfetch.py 的纯逻辑。

为什么值得：akfetch/akbuild 是"你只在自己电脑上跑一次、跑挂了当天白干"的那类代码。
这里不联网（akshare 一概不调用），只验证分片读写、清单合并、装配、报告落地、闸门生效。
"""
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_ak_io_build as T  # noqa: E402
from w1 import ak_io as AK  # noqa: E402

PY = sys.executable
BASE = os.path.join(ROOT, "_pytest_tmp", "scripts_e2e")   # 系统 %TEMP% 不可写，一律落在工程内


def fresh(sub: str) -> str:
    d = os.path.join(BASE, sub)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    return d


def write_fake_raw(root: str, with_delist=True) -> str:
    os.makedirs(root, exist_ok=True)
    E = AK.SHARD_EXT

    def put(name, df, code=None):
        if code is None:
            AK.write_any(df, os.path.join(root, name + E), True)
        else:
            d = os.path.join(root, name)
            os.makedirs(d, exist_ok=True)
            AK.write_any(df, os.path.join(d, str(code).zfill(6) + E), True)

    put("trade_calendar", pd.DataFrame({"交易日期": T.IDX.strftime("%Y-%m-%d")}))
    main = T.fake_membership()
    put("list_sh_main", main[~main["退市日期"].notna()].drop(columns=["退市日期"]))
    if with_delist:
        put("delist_sh", main[main["退市日期"].notna()][["股票代码", "股票简称", "退市日期"]])
    for code, df in T.fake_raw().items():
        put("hist_raw", df, code)
        put("hist_hfq", pd.DataFrame({"日期": df["日期"],
                                      "收盘": (pd.to_numeric(df["收盘"]) * 3.7).round(4)}), code)
        put("hist_qfq", pd.DataFrame({"日期": df["日期"],
                                      "收盘": (pd.to_numeric(df["收盘"]) * 0.98).round(4)}), code)
        put("balance_sheet", pd.DataFrame({"报告期": ["2019-03-31", "2019-06-30"],
                                          "公告日期": ["2019-05-30", "2019-08-30"],
                                          "净资产": [3e9, 3.2e9]}), code)
        put("mv_daily", pd.DataFrame({"日期": df["日期"],
                                      "总市值": pd.to_numeric(df["收盘"]) * 1.5e9}), code)
    for code, df in T.fake_div().items():
        put("dividend", df, code)
    put("industry_map", T.fake_industry())
    return root


def run_build(raw: str, proc: str, extra=()):
    env = dict(os.environ, W1_RAW_AK=raw, W1_PROC=proc, PYTHONIOENCODING="utf-8")
    return subprocess.run([PY, "-X", "utf8", os.path.join(ROOT, "scripts", "akbuild.py"), *extra],
                          cwd=ROOT, capture_output=True, text=True, env=env, timeout=900)


@pytest.fixture(scope="module")
def built():
    raw = write_fake_raw(fresh("raw"))
    proc = os.path.join(BASE, "proc")
    shutil.rmtree(proc, ignore_errors=True)
    r = run_build(raw, proc)
    return r, raw, proc


def test_akbuild_runs_end_to_end_on_fake_shards(built):
    r, raw, proc = built
    tail = (r.stdout or "")[-1500:] + "\n" + (r.stderr or "")[-1500:]
    assert r.returncode == 0, "akbuild 退出码 %d\n%s" % (r.returncode, tail)
    pkl = os.path.join(proc, "panel.pkl")
    assert os.path.exists(pkl), tail
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "装配事实" in rep and "诚实流水线可跑通" in rep, rep[:400]
    assert "| 是 |" in rep or "否" in rep     # 事实表真的落地了
    import pickle
    panel = pickle.load(open(pkl, "rb"))
    assert panel["close"].shape[1] >= 30, "装配出的宇宙太小：后面 universe 会全空"
    assert panel["_meta"]["industry_is_pit"] is False


def test_akbuild_cross_check_catches_the_dropped_dividend(built):
    r, raw, proc = built
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    line = [l for l in rep.splitlines() if "自算TR vs 厂商后复权" in l]
    assert line, "装配报告里没有交叉核对这一行"
    assert "clean=False" in line[0], ("伪造的厂商后复权故意漏掉一笔分红，交叉核对必须报警：" + line[0])


def test_akbuild_refuses_snapshot_universe_but_allows_explicit_override():
    raw = write_fake_raw(fresh("raw_nodelist"), with_delist=False)
    proc = fresh("proc_nodelist")
    r = run_build(raw, proc)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode != 0, "没有退市表却装配成功了：闸门没生效\n" + out[-800:]
    assert "幸存者" in out, out[-800:]
    r2 = run_build(raw, proc, extra=["--allow-snapshot"])
    assert r2.returncode == 0, (r2.stdout or "")[-800:] + (r2.stderr or "")[-800:]
    rep = open(os.path.join(proc, "BUILD_REPORT.md"), encoding="utf-8").read()
    assert "披露" in rep


def test_optional_columns_may_be_missing():
    """列名解析失败时的出口：--alias 能把跑不通变成跑得通，同时提醒写回代码。"""
    raw = fresh("raw_odd")
    AK.write_any(pd.DataFrame({"日期": T.IDX.strftime("%Y-%m-%d")}),
                 os.path.join(raw, "trade_calendar" + AK.SHARD_EXT), True)
    AK.write_any(T.fake_membership()[["股票代码", "股票简称", "上市日期", "板块", "总股本(万股)"]],
                 os.path.join(raw, "list_sh_main" + AK.SHARD_EXT), True)
    for code, df in list(T.fake_raw().items())[:35]:
        d = os.path.join(raw, "hist_raw")
        os.makedirs(d, exist_ok=True)
        weird = df.rename(columns={"成交金额": "turnover_value"})
        AK.write_any(weird, os.path.join(d, code + AK.SHARD_EXT), True)
    r = run_build(raw, fresh("proc_odd"), extra=["--allow-snapshot"])   # 该现场故意不给退市表
    assert r.returncode == 0, (r.stdout or "")[-500:] + (r.stderr or "")[-500:]   # 可选列缺失不影响


def test_akfetch_helpers_offline(monkeypatch):
    """akfetch 里不联网的部分：分片路径与宇宙合并。拉数本身必须在你自己的联网机器上验。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("akfetch", os.path.join(ROOT, "scripts", "akfetch.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.shard_path("hist_raw", "1") .endswith("000001" + AK.SHARD_EXT)
    assert m.shard_path("trade_calendar").endswith("trade_calendar" + AK.SHARD_EXT)
    d = fresh("raw_for_fetch")
    write_fake_raw(d)
    monkeypatch.setattr(m, "OUT", d)          # 分片目录换到临时现场，其余逻辑一行不改
    argv = SimpleNamespace(codes_file=None, codes="600000,000001")
    fails = []
    codes = m.resolve_codes(None, argv, fails)
    assert codes == ["000001", "600000"], codes
    assert fails == []
    argv2 = SimpleNamespace(codes_file=None, codes=None)
    got = m.resolve_codes(None, argv2, fails)
    assert "600000" in got and len(got) > 30, "宇宙应当来自清单表（含退市表）"
