# -*- coding: utf-8 -*-
"""run_all.stage_real()：判据 3/4/5/6/7 的真实数据侧。

这组测试存在的原因很具体：在加它之前，st_status() 里的真实数据侧是一行写死的
{"3": FAIL, "4": FAIL, ...}，stage_real() 只打印一句 TODO。也就是说，哪怕真实面板
已经拉好装配好，STATUS.md 也永远停在 FAIL，reports/real/ 永远不存在 —— 验收标准
是一句装饰。所以这里同时钉两件事：
  1) 有真实面板时它真的把表算出来、写进 reports/real/、并把状态推成 PASS；
  2) 来历不对（_meta.source 里没有 akshare）或 --skip-real 时它必须一个文件都不产、全 FAIL。
"""
import os
import pickle
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_all as RA  # noqa: E402
from w1 import report as RP  # noqa: E402
from w1 import synth as SY  # noqa: E402

AKSHARE_SOURCE = "akshare(原样落盘) + w1.ak_io.build_panel"


def _fake_real_panel(n_dates: int = 420, n_codes: int = 90) -> dict:
    """把合成面板伪装成「akbuild 装配出来的真实面板」：只改来历标记，不改数字。

    这样同一批 st_* 函数在真实口径下也能被跑起来 —— 检验的是分流与状态推导，
    不是市场结论（数字仍然是合成的，所以断言只看文件、措辞和口径，不看数值本身）。
    """
    # synth 自己的抽样参数也要跟着缩（n_delist=8 在 12 只面板上会「抽样比总体还大」直接抛错）
    n_delist = 8 if n_codes >= 90 else 2
    p = dict(SY.make_full_panel(n_dates=n_dates, n_codes=n_codes, seed=3, n_delist=n_delist,
                                n_late_list=min(10, max(1, n_codes // 4)),
                                n_div=min(140, n_codes * 2)))
    p.pop("_rng", None)
    p["_meta"] = dict(p.get("_meta", {}), source=AKSHARE_SOURCE, n_delist=n_delist,
                      n_skipped=0,
                      industry_is_pit=False, built_at_utc="2026-12-06T00:00:00+00:00",
                      cash_div_scale=10.0, qfq_disposition="未提供", market_cap_source="test")
    return p


def _mk_env(local_base, monkeypatch, request, panel):
    """把 PANEL_PKL / REPORTS 指到工程内临时目录（本机 %TEMP% 不可写）。"""
    base = os.path.join(local_base, "real_stage_" + request.node.name)
    reports = os.path.join(base, "reports")
    os.makedirs(reports, exist_ok=True)
    pkl = os.path.join(base, "panel.pkl")
    with open(pkl, "wb") as f:
        pickle.dump(panel, f)
    monkeypatch.setattr(RA, "PANEL_PKL", pkl)
    monkeypatch.setattr(RA, "REPORTS", reports)
    return {"base": base, "reports": reports, "pkl": pkl}


@pytest.fixture()
def real_env(local_base, monkeypatch, request):
    return _mk_env(local_base, monkeypatch, request, _fake_real_panel())


@pytest.fixture()
def thin_real_env(local_base, monkeypatch, request):
    """12 只：低于因子门（winsor/zscore min_n=20、neutralize min_n=30、quantile min_names=30）。
    流水线照样跑完不抛异常，但权重表全零 —— 这就是 2026-12-09 骗过判据 4 的那个现场。"""
    return _mk_env(local_base, monkeypatch, request, _fake_real_panel(n_codes=12))


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def test_real_panel_produces_real_reports(real_env):
    res = RA.stage_real()
    rep = real_env["reports"]
    assert res["3"] and res["4"] and res["6"], res
    made = sorted(os.listdir(os.path.join(rep, "real")))
    assert {"03_survivorship.md", "04_costs.md", "05_execution_lag.md", "06_perf_ic.md"} <= set(made)
    assert "fig" in made and os.path.exists(os.path.join(rep, "real", "fig", "fig1_real.png"))
    for name in made:
        if not name.endswith(".md"):
            continue
        body = _read(os.path.join(rep, "real", name))
        assert RP.SYNTH_MARK not in body, "真实口径正文里出现合成标记：" + name
    # 真实口径的措辞不能把合成面板的口径带过来
    perf = _read(os.path.join(rep, "real", "06_perf_ic.md"))
    assert "合成" not in perf, "真实报告里还在说合成面板"
    assert "真实面板" in perf and "植入强度" not in perf
    surv = _read(os.path.join(rep, "real", "03_survivorship.md"))
    assert "BUILD_REPORT.md" in surv and "随机撒" not in surv
    # 真实口径不许往 selftest/ 里写东西（反向分流同样要成立）
    assert not os.path.exists(os.path.join(rep, "selftest"))


def test_thin_cross_section_is_not_green(thin_real_env):
    """跑通 != 达成：横截面不够时组合是空的，判据 4/6 必须判红（KNOWN_BUGS S 节）。

    2026-12-09 的真实面板 14 只：real_backtest PASS、平均单边换手 0.00%、04_costs.md
    六行全 0、判据 4 判绿。门只看「有没有抛异常」，于是空结论被当成通过 —— 读者会
    把它读成「真实数据上这个策略不赚钱」，或者更糟：「判据 4 已过」。
    """
    res = RA.stage_real()
    assert "空组合" in res["degenerate"], res
    assert res["4"] is False, "空组合不许把判据 4 算成达成"
    assert res["6"] is False, "判据 6 要四页表与图，其中一页是空表也不算"
    txt = _read(os.path.join(thin_real_env["reports"], "real", "04_costs.md"))
    assert "本页为什么不算达成" in txt and "空组合" in txt, "判据页第一段必须自报家门"
    log = [t for t in RA._STATUS if t[0] == "real_backtest"]
    assert log[-1][1] == RA.FAIL and "不算判据 4/6 的证据" in log[-1][2], log[-1]
    log4 = [t for t in RA._STATUS if t[0] == "real_criterion4_costs"]
    assert log4[-1][1] == RA.FAIL, log4[-1]
    txt5 = _read(os.path.join(thin_real_env["reports"], "real", "05_execution_lag.md"))
    assert "本页为什么不算达成" in txt5, "05 页三行全 0 也一样不算达成，得先说破"
    log5 = [t for t in RA._STATUS if t[0] == "real_robustness_lag"]
    assert log5[-1][1] == RA.FAIL and "闸门照常" in log5[-1][2], log5[-1]
    RA.st_status(True, True, True, True, True, True, RA.PASS, res)
    st = _read(os.path.join(thin_real_env["reports"], "STATUS.md"))
    assert "空组合" in st, "STATUS 的「还差什么」要点名为什么红，不能只留一个 RUNBOOK 链接"


def test_st_costs_caveat_forces_red(real_env):
    """caveat 只许出现在真实侧调用点：合成侧不传，行为一字不变。"""
    bt = RA.PL.run_backtest(_fake_real_panel())
    w = RA.MODE_REAL.writer()
    assert RA.st_costs(w, bt, RA.MODE_REAL, caveat="横截面不够（人造）") is False
    txt = _read(os.path.join(real_env["reports"], "real", "04_costs.md"))
    assert "本页为什么不算达成" in txt and "人造" in txt
    log = [t for t in RA._STATUS if t[0] == "real_criterion4_costs"]
    # 合成口径必须另起一个 writer：拿真实 writer 去写 selftest/ 会被分流门当场拒掉
    assert RA.st_costs(RA.MODE_SYNTH.writer(), bt, RA.MODE_SYNTH) is True
    txt2 = _read(os.path.join(real_env["reports"], "selftest", "04_costs.md"))
    assert "本页为什么不算达成" not in txt2


def test_provenance_is_required(real_env, monkeypatch):
    """来历不明的 panel.pkl 一个真实文件都不许产出。"""
    # 隔离文档门：判据 5 只看 DATA_SOURCES.md，与面板来历无关。2026-12-16 KF 拉取
    # 日期填实后文档门转绿是正当状态——不隔离 ROOT，本测试的「全 FAIL」会被仓库
    # 文档状态污染（测的是面板来历，不是文档）。隔离后断言原样保持强度。
    monkeypatch.setattr(RA, "ROOT", real_env["base"])
    with open(real_env["pkl"], "rb") as f:
        panel = pickle.load(f)
    panel["_meta"] = {"source": "some/other/script.py"}
    with open(real_env["pkl"], "wb") as f:
        pickle.dump(panel, f)
    res = RA.stage_real()
    assert not any(res.values()), res
    assert not os.path.isdir(os.path.join(real_env["reports"], "real"))


def test_missing_panel_does_not_fabricate(real_env, monkeypatch):
    monkeypatch.setattr(RA, "ROOT", real_env["base"])  # 隔离文档门，见上一个测试的注释
    monkeypatch.setattr(RA, "PANEL_PKL", os.path.join(real_env["base"], "nope.pkl"))
    res = RA.stage_real()
    assert not any(res.values()), res
    assert not os.path.isdir(os.path.join(real_env["reports"], "real"))


def test_skip_real_flag_keeps_status_red(real_env):
    res = RA.stage_real(run=False)
    assert not res["3"] and not res["4"] and not res["6"] and not res["7"]
    assert not os.path.isdir(os.path.join(real_env["reports"], "real"))


def test_status_real_side_is_derived_not_hardcoded(real_env, capsys):
    good = {"3": True, "4": True, "5": True, "6": True, "7": True}
    n = RA.st_status(True, True, True, True, True, True, RA.PASS, good)
    out = capsys.readouterr().out
    assert n == 0, out
    txt = _read(os.path.join(real_env["reports"], "STATUS.md"))
    assert "FAIL" not in txt
    n2 = RA.st_status(True, True, True, True, True, True, RA.SKIP, {})
    out2 = capsys.readouterr().out
    assert n2 == 6 and "v1.0" in out2
    txt2 = _read(os.path.join(real_env["reports"], "STATUS.md"))
    assert "FAIL" in txt2


def test_docs_real_state_rejects_placeholders(local_base, monkeypatch):
    d = os.path.join(local_base, "docs_gate")
    os.makedirs(d, exist_ok=True)
    monkeypatch.setattr(RA, "ROOT", d)
    head = ("| 数据 | 来源与接口参数 | 拉取时间 | 已知偏差 | 对应判据 | 列名实测 | 状态 |\n"
            "|---|---|---|---|---|---|---|\n")
    rows = "\n".join("| x | y | 2026-12-06 | z | c | 实测 | 已拉 |" for _ in range(23))
    with open(os.path.join(d, "DATA_SOURCES.md"), "w", encoding="utf-8") as f:
        f.write("# 数据源登记\n\n" + head + rows + "\n")
    ok, msg = RA.docs_real_state()
    assert ok, msg
    with open(os.path.join(d, "DATA_SOURCES.md"), "a", encoding="utf-8") as f:
        f.write("\n| 交易日历 | foo | | bar | c | 待 akprobe | 待拉 |\n")
    ok2, msg2 = RA.docs_real_state()
    assert not ok2 and "待拉" in msg2
    with open(os.path.join(d, "DATA_SOURCES.md"), "w", encoding="utf-8") as f:
        f.write("# 数据源登记\n\n没有表格\n")
    ok3, _ = RA.docs_real_state()
    assert not ok3


def test_memo_gate_needs_content_and_citations(real_env):
    memo = os.path.join(real_env["reports"], "MEMO.md")
    with open(memo, "w", encoding="utf-8") as f:
        f.write(RP.memo_skeleton())
    ok, why = RA.memo_real_state(True)
    assert not ok and "空段" in why
    filled = ["# memo"]
    for i, t in enumerate(["结论", "数据与偏差", "结果", "稳健性", "与文献不符的三条解释", "已知缺陷"]):
        filled.append("## " + str(i + 1) + " " + t)
        filled.append("这一段是为了让判据 7 有实质内容而写的说明文字，" + "内容占位" * 20 + "。")
    filled.append("详见 reports/real/06_perf_ic.md 与 RUNLOG.md、BUILD_REPORT.md、STATUS.md。")
    with open(memo, "w", encoding="utf-8") as f:
        f.write("\n\n".join(filled) + "\n")
    ok2, why2 = RA.memo_real_state(True)
    assert ok2, why2
    ok3, _ = RA.memo_real_state(False)
    assert not ok3


def test_runlog_is_written_by_run_all_itself(local_tmp, monkeypatch):
    """RUNLOG.md 以前由一个不在仓库里的临时脚本生成 = 手写产物（正是这个项目反对的东西）。
    现在由 run_all 自己写，连崩掉那次也写：README/MEMO 引用它的数字才有出处。"""
    import inspect
    src = inspect.getsource(RA)
    assert "sys.exit(cli())" in src, "__main__ 不许退回 sys.exit(main())，否则 RUNLOG 又没人写了"
    # 不能用 pytest 的 tmp_path：本机 %TEMP% 不可写（见 conftest.local_base / KNOWN_BUGS §D）
    monkeypatch.setattr(RA, "REPORTS", local_tmp)
    RA.write_runlog(["用时 42.7 秒\n", "结论：代码/测试侧达成 6/7\n"], 42.7, 0)
    txt = open(os.path.join(local_tmp, "RUNLOG.md"), encoding="utf-8").read()
    assert "用时 42.7 秒" in txt and "退出码 0" in txt and "禁止手改" in txt
    assert "结论：代码/测试侧达成 6/7" in txt


def test_stage_kf_writes_layout_template_and_returns_todo(local_tmp, monkeypatch):
    """回归：stage_kf 曾把 KF.write_layout_template 当存在 —— 该函数其实在 kfalign（KA）。

    zip 落地前 KF 阶段一直 SKIP，误引用没机会炸；run_all 一跑到这行就 AttributeError。
    钉死行为：zip 在、无 _layout.json => 生成骨架并返回 TODO、拒绝猜对齐；
    骨架键 = zip 内 member 全名（与 read_kf_zip 查表键同源），dim1_is 留空等人确认。
    """
    import json
    import zipfile

    raw = os.path.join(local_tmp, "raw_kf")
    os.makedirs(raw, exist_ok=True)
    rows = ["Table: fake factors", "Missing Data: -99.99", "Date,Mkt-RF,SMB,HML"]
    for i in range(6):
        rows.append("2018%02d,0.01,0.02,0.03" % (i + 1))
    with zipfile.ZipFile(os.path.join(raw, "FAKE.zip"), "w") as z:
        z.writestr("FAKE/FAKE_FactorsMonthly.CSV", "\n".join(rows))
    monkeypatch.setattr(RA, "RAW_KF", raw)
    layout = os.path.join(local_tmp, "layout", "_layout.json")
    monkeypatch.setattr(RA, "LAYOUT", layout)

    assert RA.stage_kf() == RA.TODO
    payload = json.load(open(layout, encoding="utf-8"))
    assert list(payload) == ["FAKE/FAKE_FactorsMonthly.CSV"]
    assert payload["FAKE/FAKE_FactorsMonthly.CSV"]["dim1_is"] == ""


def test_st_perf_fm_failure_writes_page_and_returns_false(real_env, monkeypatch):
    """FM 算不出来时：06 页照常写出（含披露列），但 st_perf 返回 False ⇒ 判据 6 真实侧保持红。

    2026-12-16 现场：真实面板 33 只、bm 只覆盖 14 只有 balance_sheet 的票 => chars["bm"]
    被 min_n=20 门整行置零，FM 每期都低于 min_n=50。以前直接抛含糊 ValueError、整页消失，
    real_repro 的红因变成「缺页」而不是「FM 做不成」。现在：页在、列里说清原因、红因正确。
    """
    panel, why = RA._real_panel()
    assert panel is not None, why
    bt = RA.PL.run_backtest(panel)

    def boom(*a, **k):
        raise ValueError("Fama-MacBeth 一期都没做成：共 132 期，最宽的一期横截面只有 14 个标的"
                         "（门槛 min_n=50）。门槛不放宽——扩宇宙或补特征覆盖是唯一出路。")

    monkeypatch.setattr(RA.MT, "fama_macbeth", boom)
    w = RA.MODE_REAL.writer()
    ok = RA.st_perf(w, panel, bt, RA.MODE_REAL)
    assert not ok, "FM 算不出来时 st_perf 必须返回 False"
    assert [x for x in RA._STATUS if x[0] == "real_selftest_perf"][-1][1] == "FAIL"
    page = os.path.join(real_env["reports"], "real", "06_perf_ic.md")
    assert os.path.exists(page), "FM 失败不能让整页消失"
    txt = _read(page)
    assert "本期算不出来" in txt and "min_n=50" in txt
    assert "门槛不放宽" in txt
    assert "真实面板" in txt and RP.SYNTH_MARK not in txt


def test_layout_lives_outside_raw_evidence_dir():
    """2026-12-16：旧版把骨架生成在 data/raw/kf/_layout.json —— io_raw 的门只豁免登记表自己，
    派生配置落证据目录必报 UNREGISTERED，阶段 1 假报警会杀死门。
    钉死新位置与单一事实源：KA.LAYOUT_REL => config/kf_layout.json，且不得落在 RAW_KF 下。"""
    import os
    assert RA.KA.LAYOUT_REL == os.path.join("config", "kf_layout.json")
    assert RA.LAYOUT == os.path.join(RA.ROOT, "config", "kf_layout.json")
    assert not RA.LAYOUT.startswith(RA.RAW_KF)


def test_fm_disclosure_two_layers_quantified():
    """旧披露只报加工后 bm 的重叠（=0）又说「N 只拉过 balance_sheet」，读者会当数据 bug。
    钉死两层量化：bm_raw 层的数字、min_names 门槛、「整列被清零」字样一个都不许少。"""
    import numpy as np
    import pandas as pd
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    cols = ["a", "b", "c"]
    sig = pd.DataFrame([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], index=idx, columns=cols)
    bm_raw = pd.DataFrame([[1.0, 2.0, np.nan], [1.1, 2.1, np.nan]], index=idx, columns=cols)
    bm = pd.DataFrame(np.nan, index=idx, columns=cols)
    panel = {"close": pd.DataFrame(np.ones((2, 3)), index=idx, columns=cols),
             "fundamentals": pd.DataFrame({"code": ["a"]})}
    txt = RA._fm_disclosure(panel, sig, bm, bm_raw, 20,
                            "Fama-MacBeth 一期都没做成（门槛 min_n=50）")
    assert "本期算不出来" in txt and "bm_raw" in txt and "整列被清零" in txt
    assert "min_names=20" in txt and "最多 2 只" in txt and "门槛不放宽" in txt
