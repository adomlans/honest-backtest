"""scripts/kfalign_run.py 的离线端到端测试：造一个假 KF zip，把判据 1 的整条链跑通。

证明的是链路（zip → 解析 → 按 _layout.json 的显式声明重贴二维列名 → 自建价差 → 与"官方"序列对齐
→ 落报告 + 退出码即判定），不证明口径：官方序列在这里是我们自己写的，
口径对不对要靠真数据上的 alignment_report（判据 1 本身就是干这个的）。
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

PY = sys.executable
SCRIPT = os.path.join(ROOT, "scripts", "kfalign_run.py")
BASE = os.path.join(ROOT, "_pytest_tmp", "kf_chain")
N_MONTH, NV, NS = 36, 5, 5
DATES = pd.date_range("2018-01-31", periods=N_MONTH, freq="ME").strftime("%Y%m")
BUCKETS = ["0 - 20", "20 - 40", "40 - 60", "60 - 80", "80 - 100"]

rng = np.random.default_rng(7)
CELL = rng.normal(0.0, 3.0, size=(N_MONTH, NV, NS)) + 0.35 * np.arange(NV) - 0.25 * np.arange(NS)

# 官方序列用**独立手写**的公式算，不调用 kfalign 的 builder：
# 这样 builder 或列重贴里任何一处轴向/符号搞错，对齐就会 FAIL 而不是自洽地一起错。
SMB = CELL[:, :, 0].mean(axis=1) - CELL[:, :, NS - 1].mean(axis=1)
HML = CELL[:, NV - 2:, :].mean(axis=(1, 2)) - CELL[:, 0, :].mean(axis=1)


def fake_zip(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    zp = os.path.join(d, "FAKE.zip")
    port = ["Table: 25 fake portfolios", "Missing Data: -99.99",
            "Date," + ",".join("P%02d" % (i * NS + j + 1) for i in range(NV) for j in range(NS))]
    for t in range(N_MONTH):
        port.append(DATES[t] + "," + ",".join(
            "%.4f" % CELL[t, i, j] for i in range(NV) for j in range(NS)))
    fac = ["3 fake factors", "Missing Data: -99.99", "Date,Mkt-RF,SMB,HML"]
    for t in range(N_MONTH):
        fac.append("%s,%.4f,%.4f,%.4f" % (DATES[t], CELL[t].mean(), SMB[t], HML[t]))
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("FAKE/25_Portfolios_FAKE_5x5.CSV", "\n".join(port))
        z.writestr("FAKE/FAKE_FactorsMonthly.CSV", "\n".join(fac))
    return zp


def layout(major="dim1", with_align=True, port_name="FAKE/25_Portfolios_FAKE_5x5.CSV") -> str:
    lab = {"维度1": BUCKETS, "维度2": list(BUCKETS), "主序": major}
    specs = [
        {"因子": "SMB", "组合表": port_name, "构造": "SMB", "参数": {"size_axis": 1},
         "列标签": lab, "官方表": "FAKE/FAKE_FactorsMonthly.CSV", "官方列": "SMB",
         "口径备注": "测试：规模维两端各 1 组"},
        {"因子": "HML", "组合表": port_name, "构造": "HML",
         "参数": {"value_axis": 0, "n_value": 2, "n_growth": 1},
         "列标签": lab, "官方表": "FAKE/FAKE_FactorsMonthly.CSV", "官方列": "HML",
         "口径备注": "测试：价值侧 2 组减成长侧 1 组"},
    ]
    return json.dumps({"_说明": "fixture", "对齐": specs} if with_align else {"_说明": "fixture"},
                      ensure_ascii=False, indent=2)


def run(raw: str, layout_json: str, reports: str, extra=()):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([PY, "-X", "utf-8", SCRIPT, "--raw", raw, "--layout", layout_json,
                           "--reports", reports, *extra],
                          cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)


@pytest.fixture(scope="module")
def site():
    shutil.rmtree(BASE, ignore_errors=True)
    raw, rep = os.path.join(BASE, "raw"), os.path.join(BASE, "reports")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(rep, exist_ok=True)
    fake_zip(raw)
    lp = os.path.join(raw, "_layout.json")
    open(lp, "w", encoding="utf-8").write(layout())
    return raw, lp, rep


def test_alignment_passes_and_writes_report(site):
    raw, lp, rep = site
    r = run(raw, lp, rep)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, "退出码 %d\n%s" % (r.returncode, out[-2500:])
    body = open(os.path.join(rep, "kf_alignment.md"), encoding="utf-8").read()
    assert "PASS" in body and "Ken French" in body
    assert "SYNTHETIC-CLIP" not in body, "真实口径的报告里不许出现合成标记"
    # 用到列数：SMB 两端各 5 列 = 10；HML 价值 2 组 x5 规模 + 成长 1 组 x5 规模 = 15
    assert "| 10 |" in body and "| 15 |" in body, body[-2000:]


def test_wrong_column_order_is_caught_not_accommodated(site):
    """把 5x5 的排布（主序）填错 = 因子含义整体错位，必须 FAIL 而不是"相关性还行"。"""
    raw, _lp, rep = site
    lp2 = os.path.join(BASE, "_layout_dim2.json")
    open(lp2, "w", encoding="utf-8").write(layout(major="dim2"))
    r = run(raw, lp2, os.path.join(BASE, "reports_dim2"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 1, "排布填错却过了，说明对齐审计没有约束力\n" + out[-1500:]
    body = open(os.path.join(BASE, "reports_dim2", "kf_alignment.md"), encoding="utf-8").read()
    assert "FAIL" in body


def test_refuses_without_declared_alignments(site):
    raw, _lp, rep = site
    lp3 = os.path.join(BASE, "_layout_nospec.json")
    open(lp3, "w", encoding="utf-8").write(layout(with_align=False))
    r = run(raw, lp3, os.path.join(BASE, "reports_nospec"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 2, out[-800:]
    assert "拒绝运行" in out and "对齐" in out


def test_unknown_table_name_fails_loudly_not_by_guessing(site):
    raw, _lp, rep = site
    lp4 = os.path.join(BASE, "_layout_badtable.json")
    open(lp4, "w", encoding="utf-8").write(layout(port_name="FAKE/25_Portfolios_ME_BE_5x5.CSV"))
    r = run(raw, lp4, os.path.join(BASE, "reports_badtable"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 3, out[-1200:]
    assert "表名" in out and "25_Portfolios_FAKE_5x5" in out, "报错必须把真实表名打出来"


def test_list_mode_prints_verbatim_names_and_a_pasteable_block(site):
    raw, lp, rep = site
    r = run(raw, lp, rep, ("--list",))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, out[-800:]
    assert "FAKE/25_Portfolios_FAKE_5x5.CSV" in out
    assert '"对齐"' in out and '"官方列"' in out and '"主序"' not in out  # 建议段落不含主序，由人填


# ---------------------------------------------------------------------------
# 2026-12-16 方案1：多块堆叠文件 —— 按小节标签切块 + 显式列名价差
# 真实 25 表 8744 行 = 6x1204 + 2x760（10 块堆叠），10 表 4792 行 = 4x1198；
# 整表解析会把多张表的日期拼在一起。这组测试钉死：切块、显式列名价差、
# 不声明块时的失败路径、SUGGEST 声明与盘上证据一致。
# ---------------------------------------------------------------------------
BASE_SEC = os.path.join(ROOT, "_pytest_tmp", "kf_chain_sec")
rng_sec = np.random.default_rng(11)
CELLS = rng_sec.normal(0.0, 3.0, size=(N_MONTH, 5))
# 官方序列同样是独立手写公式（P1-P5 / P2-P4 单列版），不调用 builder
SEC_SMB = CELLS[:, 0] - CELLS[:, 4]
SEC_HML = CELLS[:, 1] - CELLS[:, 3]
SEC_MKT = CELLS.mean(axis=1)
PORT_SEC = "FAKE_SEC/25_Portfolios_SEC_5x5.CSV"
FAC_SEC = "FAKE_SEC/SEC_FactorsMonthly.CSV"
BLK_VW = "Average Value Weighted Returns -- Monthly"


def fake_zip_sections(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    zp = os.path.join(d, "FAKE_SEC.zip")
    port = ["This file stacks 3 fake tables",
            "  " + BLK_VW,
            ",P1,P2,P3,P4,P5"]
    for t in range(N_MONTH):
        port.append(DATES[t] + "," + ",".join("%.4f" % CELLS[t, j] for j in range(5)))
    port += ["", "  Average Equal Weighted Returns -- Monthly", ",P1,P2,P3,P4,P5"]
    for t in range(N_MONTH):
        port.append(DATES[t] + "," + ",".join("%.4f" % (-CELLS[t, j]) for j in range(5)))
    port += ["", "  Number of Firms", ",P1,P2,P3,P4,P5"]
    for t in range(N_MONTH):
        port.append(DATES[t] + "," + ",".join(str(100 * (j + 1)) for j in range(5)))
    fac = ["3 fake factors", "Missing Data: -99.99", "Date,Mkt-RF,SMB,HML"]
    for t in range(N_MONTH):
        fac.append("%s,%.4f,%.4f,%.4f" % (DATES[t], SEC_MKT[t], SEC_SMB[t], SEC_HML[t]))
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(PORT_SEC, "\n".join(port))
        z.writestr(FAC_SEC, "\n".join(fac))
    return zp


def layout_sections(with_block=True, hml_swap=False, block_override=None) -> str:
    specs = [
        {"因子": "SMB", "组合表": PORT_SEC, "构造": "COL_GROUPS",
         "参数": {"被减列": ["P1"], "减列": ["P5"], "name": "SMB"},
         "官方表": FAC_SEC, "官方列": "SMB",
         "口径备注": "测试：显式列名，按块切"},
        {"因子": "HML", "组合表": PORT_SEC, "构造": "COL_GROUPS",
         "参数": {"被减列": ["P2"], "减列": ["P4"], "name": "HML"},
         "官方表": FAC_SEC, "官方列": "HML",
         "口径备注": "测试：显式列名，按块切"},
    ]
    for r in specs:
        if with_block:
            r["块"] = block_override if block_override is not None else BLK_VW
        if hml_swap and r["因子"] == "HML":
            r["参数"]["被减列"], r["参数"]["减列"] = r["参数"]["减列"], r["参数"]["被减列"]
    return json.dumps({"_说明": "fixture", "对齐": specs}, ensure_ascii=False, indent=2)


@pytest.fixture(scope="module")
def site_sec():
    shutil.rmtree(BASE_SEC, ignore_errors=True)
    raw, rep = os.path.join(BASE_SEC, "raw"), os.path.join(BASE_SEC, "reports")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(rep, exist_ok=True)
    fake_zip_sections(raw)
    lp = os.path.join(raw, "_layout_sec.json")
    open(lp, "w", encoding="utf-8").write(layout_sections())
    return raw, lp, rep


def test_section_chain_passes_and_reports_block(site_sec):
    raw, lp, rep = site_sec
    r = run(raw, lp, rep)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, "退出码 %d\n%s" % (r.returncode, out[-2500:])
    body = open(os.path.join(rep, "kf_alignment.md"), encoding="utf-8").read()
    assert "PASS" in body and "SYNTHETIC-CLIP" not in body
    assert BLK_VW in body, "块 这一列必须进报告"
    assert body.count("| 2 |") >= 2, "SMB/HML 各用 2 列，用到列数应显示 2"


def test_missing_block_key_mixes_dates_and_fails(site_sec):
    """不声明块 = 整表解析：三块日期拼成一张表（每日期 3 行），与官方序列
    重复日期必须当场拒绝（退出码 3）并指向「块」机制，不许让垃圾混进对齐。"""
    raw, _lp, rep = site_sec
    lp2 = os.path.join(BASE_SEC, "_layout_noblock.json")
    open(lp2, "w", encoding="utf-8").write(layout_sections(with_block=False))
    r = run(raw, lp2, os.path.join(BASE_SEC, "reports_noblock"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 3, "不切块应当当场拒绝\n" + out[-1500:]
    assert "重复" in out and "块" in out, "报错必须指向「块」机制"


def test_hml_columns_swapped_fails(site_sec):
    """显式列名写反（被减/减互换）= 因子符号翻转，必须 FAIL。"""
    raw, _lp, rep = site_sec
    lp2 = os.path.join(BASE_SEC, "_layout_swap.json")
    open(lp2, "w", encoding="utf-8").write(layout_sections(hml_swap=True))
    r = run(raw, lp2, os.path.join(BASE_SEC, "reports_swap"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 1, "列名写反应当 FAIL\n" + out[-1500:]
    body = open(os.path.join(BASE_SEC, "reports_swap", "kf_alignment.md"), encoding="utf-8").read()
    assert "FAIL" in body


def test_ambiguous_block_label_fails_loudly(site_sec):
    """'Weighted Returns -- Monthly' 同时命中 VW/EW 两个标签：
    必须报错列出全部命中位置，不许随机挑一个。"""
    raw, _lp, rep = site_sec
    lp2 = os.path.join(BASE_SEC, "_layout_ambig.json")
    open(lp2, "w", encoding="utf-8").write(
        layout_sections(block_override="Weighted Returns -- Monthly"))
    r = run(raw, lp2, os.path.join(BASE_SEC, "reports_ambig"))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 3, out[-1200:]
    assert "命中 2 处" in out, "报错必须给出命中数与行号"


REAL_KF_DIR = os.path.join(ROOT, "data", "raw", "kf")
HAS_REAL_ZIPS = os.path.isdir(REAL_KF_DIR) and any(
    f.lower().endswith(".zip") for f in os.listdir(REAL_KF_DIR))


@pytest.mark.skipif(not HAS_REAL_ZIPS,
                    reason="盘上没有真实 KF zip；按 DATA_SOURCES 第 1 组下载后再跑")
def test_suggest_mapping_matches_on_disk_evidence():
    """把 SUGGEST 声明钉在盘上证据里：建议段落写的每个表名/块标签/列名，
    都必须在真实 zip 里找得到对应物。声明与数据脱节 = 测试红。"""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import kfalign_run as KR
    from w1 import kf as KF
    tables = KR.collect_tables(KR.zips_in(KR.RAW_KF))
    assert len(KR.SUGGEST) == 7, "建议段落应为 7 行（3 条重建 + 4 条官方互校）"
    for row in KR.SUGGEST:
        factor, port, construct, params, block, _note, off_table, off_col = row
        tb = KR.find_table(tables, port, "SUGGEST 组合表")
        if block:
            tb = KF.parse_kf_section(tb.raw, block, tb.name)
        cols = [str(c) for c in tb.frame.columns]
        if construct == "COL_GROUPS":
            for col in list(params.get("被减列", [])) + list(params.get("减列", [])):
                assert str(col) in cols, \
                    "SUGGEST 列名 %r 不在 %s 的块切片里：%s" % (col, port, cols)
        elif construct == "OFFICIAL_COL":
            assert str(params["列"]) in cols, "SUGGEST 列名 %r 不在表 %s" % (params["列"], port)
        tb2 = KR.find_table(tables, off_table, "SUGGEST 官方表")
        KR.pick_col(tb2.frame, off_col, "SUGGEST 官方列 " + factor)