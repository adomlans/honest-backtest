"""KF 数据层测试：判据 1 的地基。

这一层以前一条测试都没有，于是藏着两个致命 bug（现在都在下面复现了）：
  1) 两行表头分支 parts = None 之后 .append → 一遇到两行表头就 AttributeError；
  2) 只按"2 个以上空格"切列，而 KF 的 zip 里同一张表往往只有/还有 CSV 版（逗号分隔）
     → 整表被判成"不是 KF 时序文件"，判据 1 第一天就跑不动。
所以这里的断言全部围绕"读不出时必须大声、读出来时必须逐值对得上"。
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from w1 import kf as KF  # noqa: E402
from w1 import kfalign as KA  # noqa: E402

# 同一张表、两种写法：KF 的 zip 里 CSV 版与 TXT 版常常并存，数值必须逐值一致
CSV_FACTOR = """3 Fama/French Factors
Missing Data: -99.99
Date,Mkt-RF,SMB,HML,RF
201501,1.00,-2.00,3.00,0.10
201502,2.00,4.00,-5.00,0.11
201503,-3.00,-99.99,6.00,0.12
"""

TXT_FACTOR = """3 Fama/French Factors
Copyright 2018 Kenneth R. French
Missing Data: -99.99

Mkt-RF   SMB    HML    RF
201501    1.00   -2.00   3.00    0.10
201502    2.00    4.00  -5.00    0.11
201503   -3.00   -99.99   6.00    0.12
"""

TXT_TWO_HEADER = """Table: X
Mkt-RF   SMB
RF       RF
201501  1.00     2.00
201502  3.00     4.00
"""

CSV_TWO_HEADER = """Table X
ME/BEP,,ME,,
,0 - 20,20 - 40,40 - 60,60 - 80,80 - 100
201501,1,2,3,4,5
201502,6,7,8,9,10
"""


def test_parse_txt_single_header_values_and_scaling():
    tb = KF.parse_kf_text(TXT_FACTOR, "f.txt")
    assert tb.freq == "M" and tb.delim == "ws"
    assert list(tb.frame.columns) == ["Mkt-RF", "SMB", "HML", "RF"], tb.frame.columns
    assert tb.frame.index[0] == pd.Timestamp("2015-01-01")
    # 百分数 -> 小数，逐值核
    assert tb.frame.loc["2015-01-01", "Mkt-RF"] == pytest.approx(0.01)
    assert tb.frame.loc["2015-02-01", "HML"] == pytest.approx(-0.05)
    # -99.99 是缺失标记，不是 -0.9999
    assert tb.missing == 1 and np.isnan(tb.frame.loc["2015-03-01", "SMB"])


def test_two_row_header_does_not_crash_and_joins_both_dims():
    """两行表头分支以前必崩（parts = None 之后 append）。现在必须给出 维度1 | 维度2。"""
    tb = KF.parse_kf_text(TXT_TWO_HEADER, "h.txt")
    assert tb.frame.shape == (2, 2)
    assert list(tb.frame.columns) == ["Mkt-RF | RF", "SMB | RF"], tb.frame.columns
    assert tb.frame.loc["2015-01-01", "Mkt-RF | RF"] == pytest.approx(0.01)
    assert tb.frame.loc["2015-02-01", "SMB | RF"] == pytest.approx(0.04)


def test_csv_single_header_with_date_field():
    tb = KF.parse_kf_text(CSV_FACTOR, "f.csv")
    assert tb.delim == "csv" and tb.freq == "M"
    assert list(tb.frame.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    # -99.99 是缺失标记，不是 -0.9999
    assert tb.missing == 1
    assert np.isnan(tb.frame.loc["2015-03-01", "SMB"])
    assert tb.frame.loc["2015-02-01", "HML"] == pytest.approx(-0.05)
    assert tb.frame.loc["2015-01-01", "RF"] == pytest.approx(0.001)


def test_csv_two_header_forward_fill():
    tb = KF.parse_kf_text(CSV_TWO_HEADER, "p.csv")
    assert list(tb.frame.columns) == [
        "ME/BEP | 0 - 20", "ME/BEP | 20 - 40", "ME | 40 - 60", "ME | 60 - 80", "ME | 80 - 100"], \
        tb.frame.columns
    assert tb.frame.iloc[-1, -1] == pytest.approx(0.10)


def test_ragged_row_raises_instead_of_silently_truncating():
    bad = CSV_FACTOR.replace("201503,-3.00,-99.99,6.00,0.12", "201503,-3.00,-99.99,6.00")
    with pytest.raises(KF.KFDataError, match="列数"):
        KF.parse_kf_text(bad, "f.csv")


def test_non_kf_text_raises():
    with pytest.raises(KF.KFDataError, match="找不到"):
        KF.parse_kf_text("just a readme\nno dates here\n", "readme.txt")


def test_annualized_percent_is_flagged_in_notes():
    txt = ("Percent Annualized\nMissing Data: -99.99\n"
           "Date,SMB\n201501,1.0\n201502,2.0\n")
    tb = KF.parse_kf_text(txt, "a.csv")
    assert any("年化" in n for n in tb.notes), tb.notes


def test_relabel_two_dims_both_orders_are_different():
    n = 25
    frame = pd.DataFrame(np.arange(n * 2, dtype=float).reshape(2, n),
                         columns=["c%d" % i for i in range(n)])
    tb = KF.KFTable("t", frame, "M", "x", 0, [])
    d1 = ["V%d" % i for i in range(5)]
    d2 = ["S%d" % i for i in range(5)]
    out = KF.relabel_two_dims(tb, d1, d2, "dim1")
    assert list(out.frame.columns)[:6] == ["V0 | S0", "V0 | S1", "V0 | S2", "V0 | S3", "V0 | S4", "V1 | S0"]
    out2 = KF.relabel_two_dims(tb, d1, d2, "dim2")
    assert list(out2.frame.columns)[:6] == ["V0 | S0", "V1 | S0", "V2 | S0", "V3 | S0", "V4 | S0", "V0 | S1"]
    # 重贴只改名，不许动数
    assert (out.frame.to_numpy() == frame.to_numpy()).all()
    assert out is not tb and tb.frame.shape[1] == n
    with pytest.raises(KF.KFDataError, match="列"):
        KF.relabel_two_dims(tb, d1, ["S0", "S1"], "dim1")
    with pytest.raises(KF.KFDataError, match="major"):
        KF.relabel_two_dims(tb, d1, d2, "sideways")


def test_read_kf_zip_keeps_both_versions_and_skips_junk(tmp_path_factory=None):
    here = os.path.join(ROOT, "_pytest_tmp", "kf_zip")
    os.makedirs(here, exist_ok=True)
    zp = os.path.join(here, "3FF.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("3FF/3FF_FactorsMonthly.CSV", CSV_FACTOR)
        z.writestr("3FF/3FF_FactorsMonthly.TXT", TXT_FACTOR)
        z.writestr("3FF/3FF_Readme.TXT", "This is a readme with no dates.\n")
        z.writestr("__MACOSX/._junk.txt", "junk")
        z.writestr("3FF/notes.pdf", "not text")
    tables = KF.read_kf_zip(zp)
    keys = sorted(tables)
    assert keys == ["3FF/3FF_FactorsMonthly.CSV", "3FF/3FF_FactorsMonthly.TXT"], keys
    assert tables["3FF/3FF_FactorsMonthly.CSV"].delim == "csv"
    # 同一张表的两个版本必须给出同样的数（这就是 zip 内部自带的交叉验证）
    a = tables["3FF/3FF_FactorsMonthly.CSV"].frame[["Mkt-RF", "SMB", "HML", "RF"]].iloc[:3]
    b = tables["3FF/3FF_FactorsMonthly.TXT"].frame[["Mkt-RF", "SMB", "HML", "RF"]].iloc[:3]
    assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True), "\n%s\n%s" % (a, b)
    with pytest.raises(KF.KFDataError, match="没有可解析"):
        KF.read_kf_zip(zp, keyword="notes")


def test_layout_roundtrip_lists_columns_verbatim():
    here = os.path.join(ROOT, "_pytest_tmp", "kf_zip")
    os.makedirs(here, exist_ok=True)
    tb = KF.parse_kf_text(CSV_FACTOR, "f.csv")
    p = os.path.join(here, "_layout_probe.json")
    KF.write_layout(p, {"f.csv": tb}, alignments=[{"因子": "SMB"}])
    import json
    d = json.load(open(p, encoding="utf-8"))
    assert d["f.csv"]["columns"] == ["Mkt-RF", "SMB", "HML", "RF"]
    assert d["f.csv"]["delim"] == "csv" and d["对齐"] == [{"因子": "SMB"}]


# ---- 切块机制（多块堆叠文件：25 表 8744 行 = 6x1204 + 2x760；10 表 4792 行 = 4x1198）----
# 夹具模仿 KF 合并文件的真实排布：标签行 2 空格缩进、表头行以 ',' 开头无前导空格、数据行以日期开头。
MULTI_SECTION = """This file stacks 3 fake tables
  Average Value Weighted Returns -- Monthly
,P1,P2,P3
201501,1.00,2.00,3.00
201502,4.00,5.00,6.00

  Average Equal Weighted Returns -- Monthly
,P1,P2,P3
201501,-1.00,-2.00,-3.00
201502,-4.00,-5.00,-6.00

  Number of Firms
,P1,P2,P3
201501,100,200,300
201502,400,500,600
"""

ANNUAL_SECTION = """  Value Weight Returns -- Annual
,1927,1928
  1927,  46.81,  12.34
  1928,  -5.00,   7.89
"""

AMBIG_SECTION = """  X Value Weighted Returns -- Monthly A
,P1
201501,1.00
  X Value Weighted Returns -- Monthly B
,P1
201501,2.00
"""


def test_parse_kf_text_keeps_raw_text():
    tb = KF.parse_kf_text(CSV_FACTOR, "f.csv")
    assert tb.raw == CSV_FACTOR


def test_section_labels_exclude_dates_and_year_rows():
    labels = [lb for _, lb in KF.section_labels(MULTI_SECTION)]
    assert labels == ["Average Value Weighted Returns -- Monthly",
                      "Average Equal Weighted Returns -- Monthly",
                      "Number of Firms"], labels
    # 年度数据行 '  1927, ...' 不许当标签（实盘不排除会出 222 个伪标签 vs 正确的 24 个）
    assert [lb for _, lb in KF.section_labels(ANNUAL_SECTION)] == ["Value Weight Returns -- Annual"], "年度行不许当标签，真标签要能找到"


def test_parse_kf_section_slices_single_block():
    tb = KF.parse_kf_section(MULTI_SECTION, "Average Value Weighted Returns -- Monthly", "m.csv")
    assert tb.frame.shape == (2, 3)
    assert list(tb.frame.columns) == ["P1", "P2", "P3"]
    assert tb.frame.iloc[0, 0] == pytest.approx(0.01)  # 百分数 -> 小数，逐值核
    assert tb.frame.iloc[1, 2] == pytest.approx(0.06)
    assert not (tb.frame < 0).any().any(), "不许混进别的块的数据"
    assert "Number of Firms" not in tb.raw
    assert "切块" in tb.notes[0]


def test_parse_kf_section_ambiguous_label_raises():
    with pytest.raises(KF.KFDataError, match="命中 2 处"):
        KF.parse_kf_section(AMBIG_SECTION, "Value Weighted Returns -- Monthly", "m.csv")


def test_parse_kf_section_missing_label_lists_all_labels():
    with pytest.raises(KF.KFDataError) as ei:
        KF.parse_kf_section(MULTI_SECTION, "不存在的标签", "m.csv")
    msg = str(ei.value)
    assert "找不到" in msg and "Number of Firms" in msg, msg


def test_parse_kf_section_annual_block_honestly_fails():
    # 年度块：年份行被标签规则排除，切片里没有 6/8 位日期行 -> 诚实报"找不到"，不编数
    with pytest.raises(KF.KFDataError, match="找不到"):
        KF.parse_kf_section(ANNUAL_SECTION, "Value Weight Returns -- Annual", "a.csv")


def test_col_groups_manual_example_and_errors():
    idx = pd.date_range("2015-01-31", periods=2, freq="ME")
    frame = pd.DataFrame([[1.0, 2.0, 10.0], [3.0, 5.0, 20.0]], columns=["a", "b", "c"], index=idx)
    sb = KA.build_col_groups(frame, 被减列=["a", "b"], 减列=["c"], name="X")
    # 手算：(1+2)/2 - 10 = -8.5 ; (3+5)/2 - 20 = 4 - 20 = -16.0
    assert sb.series.iloc[0] == pytest.approx(-8.5)
    assert sb.series.iloc[1] == pytest.approx(-16.0)
    assert sb.n_cols_used == 3 and sb.name == "X"
    with pytest.raises(KF.KFDataError, match="为空"):
        KA.build_col_groups(frame, 被减列=[], 减列=["c"])
    with pytest.raises(KF.KFDataError, match="出现两次"):
        KA.build_col_groups(frame, 被减列=["a", "a"], 减列=["c"])
    with pytest.raises(KF.KFDataError, match="不存在"):
        KA.build_col_groups(frame, 被减列=["zzz"], 减列=["c"])


def test_official_col_direct_fetch_and_errors():
    idx = pd.date_range("2015-01-31", periods=2, freq="ME")
    frame = pd.DataFrame([[0.01, 0.02], [0.03, 0.04]], columns=["SMB", "HML"], index=idx)
    sb = KA.build_official_col(frame, 列="SMB", name="3FF SMB")
    assert sb.n_cols_used == 1
    assert sb.series.iloc[0] == pytest.approx(0.01)
    assert sb.series.iloc[1] == pytest.approx(0.03)
    with pytest.raises(KF.KFDataError, match="列为空"):
        KA.build_official_col(frame, 列=None)
    with pytest.raises(KF.KFDataError, match="定位失败"):
        KA.build_official_col(frame, 列="ZZZ")


def test_builders_registration_covers_new_constructions():
    assert set(KA.BUILDERS) == {"SMB", "HML", "MOM", "COL_GROUPS", "OFFICIAL_COL"}
