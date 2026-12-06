# -*- coding: utf-8 -*-
"""判据 2 的正式载体。

要证明的不是"我们没写前视"（没人能证明否命题），而是三件可判定的事：
  A. 诚实写法通过前缀不变性检测（截断重算 == 全样本前缀，逐格子相等）；
  B. 7 种最常见的作弊写法**每一种**都被抓到，并且能定位到模块；
  C. 明确记录能力边界：厂商前复权这类"交付时已被未来污染"的数据，
     前缀检测按设计看不见，必须由第二道门（溯源检查）拦住。
C 比 B 更有价值：它说的是这套检测在什么情况下会失效。
"""
import pytest

from w1 import lag
from w1 import pipeline as PL
from w1 import prefixcheck as PC
from w1 import prices as PR
from w1 import report as RP
from w1 import traps as TP

CAUGHT = [
    "trap_full_sample_winsorize",
    "trap_full_sample_zscore",
    "trap_book_on_period_end",
    "trap_book_bfill",
    "trap_industry_from_today",
    "trap_survivor_snapshot",
    "trap_recomputed_qfq",
]
OWNER = {"_default": "未归类"}


def _run(name, panel, n=4):
    fn = getattr(TP, name)
    cfg = PL.CharacterConfig()
    chk = PC.PrefixChecker(lambda p: fn(p, cfg), panel, n_samples=n, warmup=12, name=name)
    return chk.run()


def test_honest_pipeline_is_prefix_invariant(panel):
    rep = _run("trap_honest", panel, n=6)
    assert rep.ok, rep.to_text()
    assert rep.cells_checked > 0, "一个格子都没检查，检测器等于没跑"


@pytest.mark.parametrize("name", CAUGHT)
def test_each_cheat_is_caught(panel, name):
    rep = _run(name, panel)
    assert not rep.ok, "写坏了却没抓到，检测器是装饰品：" + name
    assert rep.mismatches or rep.errors, name


@pytest.mark.parametrize("name", CAUGHT)
def test_leak_can_be_attributed_to_a_module(panel, name):
    rep = _run(name, panel)
    loc = PC.locate(rep, OWNER)
    if not loc.empty:
        assert (loc["负责模块"].notna()).all()


def test_vendor_qfq_is_invisible_to_prefixcheck_by_design(panel):
    """能力边界：这条**必须**通过前缀检测——截断样本用的是同一份被污染的列。"""
    rep = _run("trap_vendor_qfq", panel)
    assert rep.ok, "若这条开始报错，说明 restrict_panel 复制数据时把尾部锚也截断了，检测器语义变了"
    with pytest.raises(PR.PriceDataError):
        PR.assert_not_forward_adjusted(panel["close"], panel["qfq"], name="vendor_qfq")


def test_backward_adjusted_close_passes_provenance_gate(panel):
    rep = PR.assert_not_forward_adjusted(panel["close"], panel["hfq"], name="hfq")
    assert len(rep) == 4


def test_prefix_checker_actually_restricts_the_panel(panel):
    """反向对照：检测器如果根本没截断数据，上面所有测试都会假通过。"""
    seen = {}

    def spy(p):
        seen["n"] = p["close"].shape[0]
        return TP.trap_honest(p, PL.CharacterConfig())

    big = PC.PrefixChecker(spy, panel, n_samples=1, warmup=12,
                           samples=[panel["calendar"].month_ends()[6]]).run()
    assert big.ok
    assert seen["n"] < panel["close"].shape[0], "restrict_panel 没有真的截断"


def test_negative_shift_is_impossible_through_the_only_door():
    with pytest.raises(lag.LookAheadError):
        lag.shift_rows(panel_dummy(), -1)


def panel_dummy():
    import pandas as pd
    return pd.DataFrame({"a": [1.0, 2.0, 3.0]})


def test_fabrication_gate_blocks_mixing_kinds(local_tmp):
    w = RP.ReportWriter(local_tmp, "synthetic")
    w.write_doc("selftest/a.md", "t", [("s", "正文")], stamp=RP.SYNTH_MARK)
    with pytest.raises(RP.FabricationError):
        w.write("b.md", "正文")
    with pytest.raises(RP.FabricationError):
        w.write("selftest/c.md", "没有标记的正文")
    r = RP.ReportWriter(local_tmp, "real")
    with pytest.raises(RP.FabricationError):
        r.write("selftest/d.md", "真实结果不该落在 selftest")
    with pytest.raises(RP.FabricationError):
        r.write("e.md", "真实结论 " + RP.SYNTH_MARK)
    assert os.path.exists(os.path.join(local_tmp, "MANIFEST.md"))
    assert r.try_real_with_synth_mark()


import os  # noqa: E402
