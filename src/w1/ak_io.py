"""L0.5 · 外部接口层：端点清单 + 列名解析 + 面板装配（纯函数，可离线测试）。

分工是刻意的：
  scripts/akprobe.py、scripts/akfetch.py 是工程里唯一允许 import akshare 的地方（联网、不可复现）；
  本模块只负责把"接口原样返回的表"装配成面板 —— 不联网、不 import akshare，因此可离线单元测试。

四条硬规则：
1) 原始表按接口返回的原样落盘（不改列名、不排序、不去重）；改名只发生在装配阶段；
2) 列名靠候选表匹配，匹配不上就抛 SchemaError 并把真实列名打出来。禁止"猜一个差不多的列"；
3) 厂商前复权(qfq)永远进不了流水线：装配时强制过 assert_not_forward_adjusted，只存档不装配；
4) 宇宙必须带 delist_date。缺退市列直接拒绝装配 —— 幸存者偏差没法事后补救。
"""
from __future__ import annotations

from datetime import datetime, timezone

import os

import numpy as np
import pandas as pd

from . import lag
from . import prices as PRICES
from . import universe as UN
from .calendar import Calendar


class SchemaError(RuntimeError):
    """接口列名与候选表对不上。宁可停下报错，也不许猜列。"""


class AllDatesUnparseable(SchemaError):
    """分红表有行，但没有一行能解析出除权除息日：多半是这家公司从没实施过分红
    （新浪 进度=不分配 那些行根本没有除权日），而不是列挑错了 —— 列真的不存在时 pick 已经先报错。
    分开是因为两件事的处置相反：前者是「查过确实是零」，后者才要停下来查列名。"""

# ---------------- 列名候选表：接口改版时只有这里可以改 ----------------
# 候选列名全部来自本机 akshare 1.18.97 的实测返回（探测时间 2026-12-06，样例落盘在
# data/raw/ak/probe/<key>.csv，回归测试 tests/test_probe_fixtures.py 直接吃这些样例）。
# 顺序 = 优先级：同一张表里同时出现多个候选时，排在前面的才是本项目要的口径 —— 两个实例：
#   dividend 的 announce_date 认 预案公告日（首次披露）而不是 最新公告日期（方案改过几版之后的日期）；
#   balance_sheet 的 book_value 认 TOTAL_PARENT_EQUITY（归母）而不是 TOTAL_EQUITY（含少数股东权益）。
# 口径不等价却不得不共用的，记进 ALIAS_CAVEATS：解析照样通过，但偏差必须出现在报告里。
ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("日期", "交易日期", "trade_date", "date", "datetime"),
    "open": ("开盘", "开盘价", "open"),
    "high": ("最高", "最高价", "high"),
    "low": ("最低", "最低价", "low"),
    "close": ("收盘", "收盘价", "close"),
    "volume": ("成交量", "vol", "volume"),
    "amount": ("成交金额", "成交额", "amount"),
    # 同一件事在 5 个接口里叫 5 个名字。注意 index_cons 同表还有「指数代码」、balance_sheet 同表还有
    # 「SECUCODE」（形如 600000.SH），都不许当 code 用 —— 所以候选表只列实测确认过的那一列。
    "code": ("代码", "股票代码", "证券代码", "A股代码", "公司代码", "成分券代码",
             "SECURITY_CODE", "symbol", "code"),
    # delist_sh 只有 公司简称、list_sz 只有 A股简称、balance_sheet 只有 SECURITY_NAME_ABBR。
    "name": ("名称", "股票简称", "股票名称", "证券简称", "A股简称", "简称", "公司简称",
             "成分券名称", "SECURITY_NAME_ABBR", "name"),
    "list_date": ("上市日期", "A股上市日期", "上市时间"),
    # 最后一个候选是妥协项（上交所退市表没有终止上市日期），口径偏差见 ALIAS_CAVEATS。
    "delist_date": ("退市日期", "终止上市日期", "摘牌日期", "暂停上市日期"),
    "board": ("板块", "所属板块", "市场", "市场类型"),
    # 交易所清单的股本单位常见"万股"，换算判据在 membership_frame（中位数 < 1e7 视为万股）。
    "shares_total": ("总股本", "A股总股本", "A股股本", "总股本(万股)"),
    "industry": ("行业", "所属行业", "行业名称", "板块名称"),
    "ex_date": ("除权除息日", "除息日", "除权日"),
    "cash_per_share": ("现金分红-现金分红比例", "每10股派息", "每10股派息(税前)", "现金分红", "派息", "红利"),
    # 东财给合成好的"送转总比例"；新浪只有 送股 / 转增 两列，pick 只能取到前者（见 ALIAS_CAVEATS）。
    "bonus_per_share": ("送转股份-送转总比例", "送转股比例", "每10股送转", "送转", "送股", "转增"),
    "announce_date": ("公告日期", "预案公告日", "披露日期", "公告日", "NOTICE_DATE"),
    "period_end": ("报告期", "REPORT_DATE", "报告日", "报告期日期", "截止日期"),
    "book_value": ("TOTAL_PARENT_EQUITY", "归属于母公司所有者权益合计", "所有者权益(或股东权益)合计",
                   "股东权益合计", "净资产"),
    # 百度总市值接口只给 date/value 两列，裸列名 value 排最后：别的表若真有"总市值"列，优先认那个。
    "total_mv": ("总市值", "总市值(元)", "当日总市值", "value"),
}

# 送转比例两家的给法不一样，不能靠候选表的第一命中列处理（候选表只认一列）：
#   东财直接给合并好的 送转股份-送转总比例；新浪拆成 送股 / 转增 两列。
# 2026-12-08 验尸（盘上 23 张新浪分红分片共 584 行）：送股>0 且 转增=0 有 88 行、
#   转增>0 且 送股=0 有 34 行、两者都>0 有 21 行 —— 只取 送股 会把 34 条送转整个丢掉。
#   最狠的一条是 000018 2016-06-07：送股=0 / 转增=28（1 股变 3.8 股），前收 46.98、
#   当日实际收盘 11.86 —— 按候选表首命中（送股=0）算，这次拆股在 TR 指数里彻底消失。
BONUS_COMBINED = ("送转股份-送转总比例", "送转股比例", "每10股送转", "送转")
BONUS_PARTS = ("送股", "转增")

# 命中这些列时口径并不等价：不拦装配（拦了就等于放弃这条数据源），但偏差必须进报告。
ALIAS_CAVEATS: dict[str, str] = {
    "暂停上市日期": "上交所退市表只给暂停上市日期：它早于真实摘牌日（暂停到终止通常隔数月以上），"
                    "退市股会提前离开宇宙 => 幸存者偏差纠正不足，方向偏乐观",
    "value": "百度总市值只有 date/value 两列、列名不带单位：单位与口径（含不含限售/B 股）必须抽查核对后才能进 size 因子",
    "送股": "新浪分红没有 送转总比例 一列，bonus 取 送股+转增 两列之和（只取 送股 会丢掉 000018 "
            "2016-06-07 那次 送股0/转增28 的拆股）；新浪只在东财 dividend 缺分片时作回退源进 TR，"
            "跨源拼同一条序列必须逐条点名（见 KNOWN_BUGS 与装配事实「分红表来源与回退」）",
    "TOTAL_PARENT_EQUITY": "东财财务报表是大写英文字段：口径=归属母公司所有者权益合计；含少数股东的 TOTAL_EQUITY 不要用",
}
# 故意不进候选表的列（写在这而不是塞回 ALIAS_CAVEATS，因为候选表里根本没有它）：
#   东财分红的「最新公告日期」= 方案被改过几版之后的最新公告日，拿它当 announce_date 会把 PIT 生效点推后；
#   东财财报的「TOTAL_EQUITY」= 含少数股东权益，B/M 的分母口径不对。
#   新浪日线的「outstanding_share」= 流通股本（换手率的分母），不是总股本：拿它当 shares_total 会让
#     size 与 B/M 的分母串味（实测样本 600000 只有 2015 年 1 月那一段：14,922,777,132 股）；
#   新浪日线的「turnover」= 换手率，恒等于 volume / outstanding_share（样例最大绝对差 1e-16）=> 自算即可，
#     不必依赖厂商给的那一列。
# tests/test_probe_fixtures.py 盯住 ALIAS_CAVEATS 与候选表不许有一边过期。


def caveat_for(col) -> str:
    """命中列名 -> 口径警告（无警告返回空串）。体检脚本和装配事实共用这一份措辞。"""
    return ALIAS_CAVEATS.get(str(col), "")


def field_mapping(df: pd.DataFrame, fields, what: str = "") -> list:
    """逐字段输出 (逻辑字段, 真实列名, 口径警告)；解析不到的列名写"缺"并把原因带出来。

    为什么要有这个函数：DATA_SOURCES.md 的「列名实测」列以前是我手抄的，手抄就会抄错抄旧。
    从这里生成的话，「用了哪一列、那一列有什么坑」永远是脚本说的。
    """
    rows = []
    for f in fields:
        try:
            col = resolve(df, f, what)
            rows.append({"字段": f, "列名": col, "口径警告": caveat_for(col)})
        except SchemaError as exc:
            rows.append({"字段": f, "列名": "缺", "口径警告": str(exc).split(chr(10))[0][:170]})
    return rows

# 成交量单位：同一个 600000、同一批交易日，两条日线路径**差整整 100 倍**（2026-12-06 第 4 轮实测）。
# 硬凭证是 probe/hist_raw.csv 与 probe/hist_sina.csv 两份接口原样返回的样例，
# tests/test_probe_fixtures.py::test_the_two_daily_paths_differ_by_exactly_a_hundred_times 逐行复算：
#   东财 成交额/成交量 ÷ ((最高+最低)/2) ~= 100  => 东财 volume 单位 = 手（100 股），成交额 = 元
#   新浪 volume / 东财 volume ~= 100（相对差 <1e-4），两边成交额逐行相等 => 新浪 volume 单位 = 股
#   东财 换手率/100 ~= 新浪 turnover（分母都是流通股本）
# 下游目前只用 volume 判停牌（volume<=0，与单位无关）；但一旦拿它算换手率/容量/参与率，
# 100 倍的口径差会一路活到报告里。所以单位必须由调用方**声明**并写进 BUILD_REPORT，不给默认值。
VOLUME_UNIT = {
    "hist_raw": "手（1 手 = 100 股；东财 stock_zh_a_hist，2026-12-06 实测）",
    "hist_sina": "股（新浪 stock_zh_a_daily，2026-12-06 实测）",
}
# 成交量单位换算因子（每单位=多少股）：price_source 混两源时做成交量归一用（2026-12-16，KNOWN_BUGS U 节）。
# 东财 hist_raw volume=手（1 手=100 股），新浪 hist_sina volume=股；
# amount 两边都是元（逐行相等，见上面注释），不走这张表。
SHARE_PER_LOT = {"hist_raw": 100.0, "hist_sina": 1.0}

HIST_FIELDS = ("date", "close", "volume")
HIST_OPTIONAL = ("open", "high", "low", "amount")
FUND_COLS = ["code", "period_end", "avail_date", "book_value"]

# ---------------- 端点清单：akprobe 逐个体检，akfetch 按 scope 拉取 ----------------
# 函数名与参数已在本机对 akshare 1.18.97 用 hasattr/inspect.signature 实测过（不联网也能验存在性）。
# 升级 akshare 后先重跑 akprobe，别信这份清单，也别信任何文档。
#
# 一个端点的"缺"分三种，处置完全不同，所以三个不同的键（tests/test_probe_fixtures.py 逐条对着真实样例验）：
#   missing_ok  = 这张表**结构上就没有**这一列（例：上交所两份在市清单没有股本）。登记后，非空样例里
#                 这一列必须仍然解析不出；哪天解析得出了，说明接口改名了 -> 测试红，登记必须删。
#   empty_ok    = 列**存在**，但该样本没有记录时接口返回 0 行 0 列（例：600000 从来没配股）。登记后，
#                 非空样例里这一列必须解析得出；解析不出就是改版了 -> 测试红。
#   pending_probe = 列名**还没实测**（新登记的备用路径）。akprobe 只把样例落 probe_pending/，
#                 不进回归夹具也不判红；akfetch 遇到带这个键的端点直接拒绝运行。实测完必须删掉这个键。
# 2026-12-06：hist_sina 实测完毕后，当前挂着 pending_probe 的端点 = 0 个；只有新登记备用路径时才用它。
E = dict
ENDPOINTS: list[dict] = [
    E(key="trade_calendar", func="tool_trade_date_hist_sina", kwargs={}, scope="once",
      fields=["date"], gives="全历史交易日历", pit="是", criterion="日历对齐、样本尾部丢弃"),
    E(key="list_sh_main", func="stock_info_sh_name_code", kwargs={"symbol": "主板A股"}, scope="once",
      fields=["code", "name", "list_date", "shares_total"], gives="沪市主板在市清单",
      pit="否（今日在市快照，不含退市股）", criterion="判据3 宇宙口径",
      # 2026-12-06 实测：沪市主板清单 1700 只、6 列（证券代码/证券简称/证券全称/公司简称/公司全称/上市日期），
      # 与科创板同构，同样没有股本 -> 沪市整体拿不到股本，size 的退化路径只剩深市+北交所。
      missing_ok={"shares_total": "1.18.97 实测沪市主板清单 6 列里没有股本（与科创板同构）："
                                  "沪市 size 只能走 mv_daily，不许拿别的表的股本凑"},
      missing_ok_confirmed={"shares_total": "2026-12-06 实测返回全部 6 列 = 证券代码/证券简称/证券全称/公司简称/公司全称/上市日期：没有任何股本、股份、市值类列 -> 是真没有，不是改名"}),
    E(key="list_sh_kcb", func="stock_info_sh_name_code", kwargs={"symbol": "科创板"}, scope="once",
      fields=["code", "name", "list_date", "shares_total"], gives="科创板在市清单",
      pit="否", criterion="判据3",
      # 2026-12-06 实测：科创板清单只有 6 列（证券代码/证券简称/证券全称/公司简称/公司全称/上市日期），
      # 没有股本列。缺失原因写在这里而不是"顺手标成可选"：市值退化路径要靠 mv_daily。
      missing_ok={"shares_total": "1.18.97 实测科创板清单 6 列里没有股本：size 走 mv_daily，别用别的表凑"},
      missing_ok_confirmed={"shares_total": "2026-12-06 实测返回全部 6 列 = 证券代码/证券简称/证券全称/公司简称/公司全称/上市日期：没有任何股本、股份、市值类列 -> 是真没有，不是改名"}),
    E(key="list_sz", func="stock_info_sz_name_code", kwargs={"symbol": "A股列表"}, scope="once",
      fields=["code", "name", "list_date", "shares_total"], gives="深市在市清单",
      pit="否", criterion="判据3"),
    E(key="list_bj", func="stock_info_bj_name_code", kwargs={}, scope="once",
      fields=["code", "name", "list_date"], gives="北交所在市清单", pit="否", criterion="判据3"),
    E(key="delist_sh", func="stock_info_sh_delist", kwargs={"symbol": "全部"}, scope="once",
      fields=["code", "name", "delist_date"], gives="上交所终止上市公司（退市宇宙的关键一块）",
      pit="是", criterion="判据3 没有这张表就没有诚实宇宙"),
    E(key="delist_sz", func="stock_info_sz_delist", kwargs={"symbol": "终止上市公司"}, scope="once",
      fields=["code", "name", "delist_date"], gives="深交所终止上市公司", pit="是", criterion="判据3"),
    E(key="delisted_em", func="stock_zh_a_stop_em", kwargs={}, scope="once",
      fields=["code", "name"], gives="东财两网及退市板块（第三只眼，用来交叉核对退市清单完整性）",
      pit="是", criterion="判据3 交叉核对"),
    E(key="st_list", func="stock_zh_a_st_em", kwargs={}, scope="once",
      fields=["code", "name"], gives="风险警示板(ST)清单：涨跌停 5% 的判定输入",
      pit="否（快照：历史 ST 状态拿不到）", criterion="判据2 可成交性"),
    E(key="hist_raw", func="stock_zh_a_hist",
      kwargs={"symbol": "<code>", "period": "daily", "start_date": "<start>", "end_date": "<end>",
              "adjust": ""}, scope="per_code", fields=["date", "close", "volume", "open", "high", "low", "amount"],
      gives="不复权日线（涨跌停/停牌/换手率的唯一依据）", pit="是", criterion="判据2 价格口径、判据4 容量"),
    E(key="hist_hfq", func="stock_zh_a_hist",
      kwargs={"symbol": "<code>", "period": "daily", "start_date": "<start>", "end_date": "<end>",
              "adjust": "hfq"}, scope="per_code", fields=["date", "close"],
      gives="厂商后复权：与自算 TR 指数逐日交叉核对", pit="是", criterion="判据2 复权交叉核对"),
    E(key="hist_qfq", func="stock_zh_a_hist",
      kwargs={"symbol": "<code>", "period": "daily", "start_date": "<start>", "end_date": "<end>",
              "adjust": "qfq"}, scope="per_code", fields=["date", "close"],
      gives="厂商前复权：只存档做反例，禁止进流水线", pit="否（交付即被未来改写）", criterion="判据2 溯源门反例"),
    # 第 1/2 轮（2026-12-06，--sleep 2 与 --sleep 4）：东财 hist_raw/hfq/qfq 每端点试 5 次全被拒，
    # 而新浪这条路 preflight 每次都通 => 日线唯一在这台机器上反复可达的来源是新浪。
    # 第 3 轮（--sleep 12 --retries 6）列名实测完成：样本 600000 返回 2865 行 x 9 列
    #   date open high low close volume amount outstanding_share turnover
    # 单位与口径自洽核对（拿样例算出来的，不是照文档抄的）：
    #   amount / volume 100% 落在 [low, high] => volume 单位=股、amount 单位=元;
    #   volume / outstanding_share 与 turnover 逐行相等（最大绝对差 1e-16）=> outstanding_share
    #   是换手率的分母 = 流通股本（单位同 volume），它不能顶替 shares_total（总股本）。
    # 仍未实证：adjust="" 究竟给不给不复权价。没实证前这条只当备用路径，不许当主源（见 DATA_SOURCES.md）。
    E(key="hist_sina", func="stock_zh_a_daily",
      kwargs={"symbol": "<mkt+code>", "start_date": "<start>", "end_date": "<end>", "adjust": ""},
      scope="per_code", fields=["date", "close", "volume", "open", "high", "low", "amount"],
      gives="新浪日线（东财 hist 被拒时的第二路径；2026-12-06 列名已实测，复权口径未本机实证）",
      pit="是", criterion="判据2 价格口径的备用路径"),
    E(key="dividend", func="stock_fhps_detail_em", kwargs={"symbol": "<code>"}, scope="per_code",
      fields=["ex_date", "cash_per_share", "bonus_per_share", "announce_date"],
      gives="东财分红送配：除权除息日 + 每10股派息/送转", pit="是", criterion="判据2 TR 指数、除权参考价"),
    E(key="dividend_sina", func="stock_history_dividend_detail",
      kwargs={"symbol": "<code>", "indicator": "分红"}, scope="per_code",
      fields=["ex_date", "cash_per_share", "announce_date"],
      gives="新浪分红明细：与东财是两条独立路径，用来做分红对账", pit="是", criterion="判据2 交叉核对"),
    E(key="allotment_sina", func="stock_history_dividend_detail",
      kwargs={"symbol": "<code>", "indicator": "配股"}, scope="per_code",
      fields=["ex_date"], gives="配股（配股价+配股比例进除权参考价）", pit="是", criterion="判据2 除权参考价",
      # 2026-12-06 实测（样本换到 000001 才拿到列名，600000 从来没有配股）：
      #   公告日期/配股方案/配股价格/基准股本/除权日/股权登记日/缴款起始日/缴款终止日/配股上市日/募集资金合计
      # ex_date 认「除权日」。没有记录的股票仍返回 0 行 0 列 —— 那是"没有记录"，不是"没有这一列"，
      # 所以记 empty_ok 而不是 missing_ok（两种缺失的处置完全不同，见本段开头）。
      # 配股方案/配股价格 的口径还没核实（是不是"每 10 股配 X 股"、价格是不是发行价），
      # 没核实之前只拉不装配：除权参考价要用 (前收盘 + 配股价 x 配股比例) / (1 + 配股比例) 逐条手工对一次。
      empty_ok={"ex_date": "无配股记录的股票接口返回 0 行 0 列（实测 600000）；列名已在 000001 上实测，"
                           "所以这里登记的是「这次样本没记录」，不是「没有这一列」"}),
    E(key="balance_sheet", func="stock_balance_sheet_by_report_em", kwargs={"symbol": "<MKT+code>"},
      scope="per_code", fields=["code", "period_end", "announce_date", "book_value"],
      gives="资产负债表按报告期：账面权益 + 公告日(B/M 的 PIT 来源)", pit="是（以公告日为准）",
      criterion="判据2 坑3 的正面解法"),
    E(key="mv_daily", func="stock_zh_valuation_baidu",
      kwargs={"symbol": "<code>", "indicator": "总市值", "period": "全部"}, scope="per_code",
      fields=["date", "total_mv"], gives="百度股市通日频总市值（1.18.97 里没有 stock_a_indicator_lg）",
      pit="是", criterion="size 因子、市值宇宙、容量"),
    E(key="industry_name_em", func="stock_board_industry_name_em", kwargs={}, scope="industry",
      fields=["industry"], gives="东财行业板块名称列表（成分接口的前置）", pit="否", criterion="行业中性化"),
    E(key="industry_cons_em", func="stock_board_industry_cons_em", kwargs={"symbol": "<行业名>"},
      scope="industry", fields=["code", "name", "industry"], gives="东财行业成分（今日快照）",
      pit="否", criterion="行业中性化 —— 非 PIT，必须写进 KNOWN_BUGS"),
    E(key="index_cons", func="index_stock_cons_csindex", kwargs={"symbol": "000300"}, scope="once",
      fields=["code", "name"], gives="中证指数成分（快照，只作容量对照，不许当宇宙）",
      pit="否", criterion="反例：用指数成分做历史宇宙 = 判据3 违规"),
]

# 存在性未知：akshare 版本间增删频繁，akprobe 负责实测并记录，不许照抄文档
CANDIDATE_FUNCS = [
    "stock_zh_a_stop_em", "stock_zh_a_st_em", "stock_zh_a_spot_em", "stock_zh_a_hist",
    "stock_zh_a_daily", "stock_zh_a_hist_tx", "stock_individual_info_em",
    "stock_info_sh_name_code", "stock_info_sz_name_code", "stock_info_bj_name_code",
    "stock_info_sh_delist", "stock_info_sz_delist", "stock_a_indicator_lg",
    "stock_fhps_detail_em", "stock_history_dividend_detail", "stock_zh_a_disclosure_report_cninfo",
    "stock_financial_analysis_indicator", "stock_board_industry_name_em",
    "stock_board_industry_cons_em", "index_stock_cons_csindex", "index_stock_cons",
    "tool_trade_date_hist_sina",
]


# B 股前缀：沪B 以美元计价、深B 以港币计价、420 是历史遗留的老 B 股（法人股）。
# 2026-12-07 实测：上交所「终止上市」清单 162 行里 7 行是 900xxx，深交所退市表 213 行里 23 行是 200xxx；
# 420 这两张表里没有。在市清单（沪主板/科创板/深市/北交所）里没有 B 股 —— 深市清单只给「A股代码」。
B_SHARE_PREFIXES = ("900", "200", "420")
B_SHARE_NOTE = ("B 股不进 A 股回测宇宙：计价币种（沪B 美元、深B 港币）、合格投资者范围、流动性都和 A 股不同，"
                "涨跌停幅度表 LIMIT_PCT 也没有它的位置。正确做法是在宇宙层显式剔除并打印数量，"
                "而不是给它编一个板块名塞进涨跌停表（那会让可成交性掩码判错）")


def is_b_share(code) -> bool:
    """按代码前缀判 B 股。板块判定碰到 B 股必须响亮拒绝，不能悄悄归到主板。"""
    return str(code).strip().zfill(6).startswith(B_SHARE_PREFIXES)


def drop_b_shares(codes):
    """-> (留下的代码, 被剔的 B 股代码, 留下行的位置)。

    返回位置是因为调用方还得同步删掉整张表里的对应行。剔除必须可数、可复查，不许静默。
    """
    keep, dropped, pos = [], [], []
    for i, c in enumerate(codes):
        if is_b_share(c):
            dropped.append(c)
        else:
            keep.append(c)
            pos.append(i)
    return keep, dropped, pos


_BOARD_KEYS = (("创业板", "创业板"), ("科创板", "科创板"), ("北交", "北交所"), ("北证", "北交所"),
               ("主板", "主板"), ("沪市", "主板"), ("深市", "主板"))


def canon_board(x, code=None) -> str:
    """把接口里的"沪市主板A股"这类串归一到 LIMIT_PCT 认的四个名字。判错=涨跌停判错。"""
    s = str(x)
    for key, val in _BOARD_KEYS:
        if key in s:
            return val
    if code is not None:
        return board_of(code)
    raise SchemaError("板块 " + repr(x) + " 归一失败，只能认 " + "/".join(sorted({v for _, v in _BOARD_KEYS})))


def board_of(code: str) -> str:
    """按代码前缀判板块。板块决定涨跌停幅度，判错=可成交性掩码判错。"""
    c = str(code).zfill(6)
    if c.startswith(("300", "301", "302")):
        return "创业板"
    if c.startswith(("688", "689")):
        return "科创板"
    if c.startswith(("43", "83", "87", "88", "92")):
        return "北交所"
    if c.startswith(("60", "00", "001", "002", "003")):
        return "主板"
    if c.startswith(B_SHARE_PREFIXES):
        raise SchemaError("代码 " + c + " 是 B 股（900 沪B / 200 深B / 420 老B）。" + B_SHARE_NOTE)
    raise SchemaError("代码 " + str(code) + " 判不出板块：请显式给 board 列")


def _ext_ok() -> str:
    """分片落盘格式：能 pyarrow 就用 parquet，否则退 csv。只在这里判一次，避免混格式。"""
    try:
        import pyarrow  # noqa: F401
        return ".parquet"
    except Exception:
        return ".csv"


SHARD_EXT = _ext_ok()


def read_any(path: str) -> pd.DataFrame:
    """读分片：parquet/csv 都认，csv 先 utf-8-sig 再退 gbk（Windows 手工另存过的那种）。"""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    last = None
    for enc in ("utf-8-sig", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:
            last = exc
    raise SchemaError("读不出 " + path + "：" + str(last)[:120])


def write_any(df: pd.DataFrame, path: str, overwrite: bool = False) -> bool:
    """写分片：先写 .tmp 再改名，中途断网不会留下半截文件。已存在的文件默认拒绝覆盖。"""
    if os.path.exists(path) and not overwrite:
        return False
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)
    return True


def resolve(df: pd.DataFrame, field: str, what: str = "") -> str:
    """把一个逻辑字段名解析成表里真实存在的列名；解析不到就把真实列名打出来报错。"""
    cands = ALIASES.get(field)
    if not cands:
        raise SchemaError("没有为字段 " + field + " 定义候选列名")
    cols = list(df.columns)
    for c in cands:
        if c in cols:
            return c
    # 放宽一步：忽略空格与全角括号差异
    norm = {str(x).replace(" ", "").replace("（", "(").replace("）", ")"): str(x) for x in cols}
    for c in cands:
        k = str(c).replace(" ", "").replace("（", "(").replace("）", ")")
        if k in norm:
            return norm[k]
    raise SchemaError(
        "字段 [" + field + "] 在 " + (what or "表") + " 里找不到候选列 " + "/".join(cands)
        + "\n  实际列名 = " + str(cols) + "\n  处理办法：确认哪一列真的是这个含义，把它加进 w1/ak_io.ALIASES，"
        "再重跑装配。不许改用位置索引。")


def resolve_many(df: pd.DataFrame, fields, what: str = "") -> dict:
    return {f: resolve(df, f, what) for f in fields}


def pick(df: pd.DataFrame, fields, what: str = "") -> pd.DataFrame:
    """按候选列名取子集并改成逻辑名；任一字段缺失即报错（宁可停，不要错）。"""
    m = resolve_many(df, fields, what)
    out = df[[m[f] for f in fields]].copy()
    out.columns = list(fields)
    return out


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def norm_code(x) -> str:
    """任意写法 -> 6 位数字代码。只要单个值、不关心补零数量时用这个。"""
    return norm_codes([x], "norm_code")[0][0]


def norm_codes(values, what: str = "") -> tuple:
    """批量归一代码，返回 (代码列表, 被补零/截断过的原始值)。

    为什么要补零：2026-12-06 实测 `stock_info_sz_name_code` 的「A股代码」列给的是
    `1 / 2 / 6` 而不是 `000001 / 000002 / 000006` —— 前导零被接口当整数吃掉了。
    旧版这里要求"至少 6 位数字"，结果深市清单在第一行就抛 SchemaError（装配直接死）。
    补零是**还原**不是猜：深市代码本来就是 6 位，`1` 只可能是 `000001`。
    但补零顺手也会把真脏数据洗白，所以第二个返回值把每一处补零/截断都带出来，
    由 membership_frame / build_panel 打进装配事实 —— 数量必须看得见，不许静默。
    """
    out, odd = [], []
    for x in values:
        s = str(x).strip()
        m = "".join(ch for ch in s if ch.isdigit())
        if not m:
            raise SchemaError("代码 " + repr(x) + " 里一个数字都没有（" + (what or "清单") + "）")
        c = m.zfill(6)[-6:]
        if len(m) != 6:
            odd.append(s + "->" + c)
        out.append(c)
    return out, odd


def _date_index(df: pd.DataFrame, field: str = "date") -> pd.DatetimeIndex:
    d = pd.to_datetime(df[field], errors="coerce")
    if d.isna().any():
        raise SchemaError("有 " + str(int(d.isna().sum())) + " 行日期解析失败（" + field + "）")
    if d.duplicated().any():
        raise SchemaError("有 " + str(int(d.duplicated().sum())) + " 个重复日期：接口返回了重复行，先查清来源再装配")
    return pd.DatetimeIndex(d)


def hist_frames(raw: pd.DataFrame, code: str, start=None, end=None) -> pd.DataFrame:
    """原样日线 -> 逻辑列名 + 日期索引。必需列缺失即报错。"""
    got = pick(raw, HIST_FIELDS, what="hist[" + str(code) + "]")
    for f in HIST_OPTIONAL:                      # 有就用，没有就算了（不是所有源都给 open/amount）
        if any(c in list(raw.columns) for c in ALIASES[f]):
            got[f] = pick(raw, [f], what="hist[" + str(code) + "]")[f]
    idx = _date_index(got)
    got = got.set_index(idx)
    got = got[[c for c in ("open", "high", "low", "close", "volume", "amount") if c in got.columns]]
    for c in got.columns:
        got[c] = _to_num(got[c])
    if start is not None:
        got = got[got.index >= pd.Timestamp(start)]
    if end is not None:
        got = got[got.index <= pd.Timestamp(end)]
    got = got.sort_index()
    got.attrs["code"] = str(code)
    return got


def dividend_frame(raw: pd.DataFrame, code: str, cash_scale: float = 10.0,
                 bonus_scale: float = 10.0) -> pd.DataFrame:
    """分红表 -> (ex_date, cash_per_share, bonus_ratio)。

    cash_scale：akshare 多数接口把现金分红写成"每10股派 X 元"，故 ÷10。
    bonus_scale：东财"送转总比例"同样是每 10 股口径，也必须 ÷10。漏除会在每个送转
    除权日凭空多算 (1+br)/(1+br/10) 倍收益，方向偏乐观（见 KNOWN_BUGS）。
    这个换算必须抽查 3 只手工核对，核对结论写进 KNOWN_BUGS（不许默认它一定对）。

    bonus_ratio 的每 10 股口径不是猜的，是拿真实除权日反证出来的：000008 2015-09-24
    送转总比例 20.0、前收 26.57、当日实际收盘 8.94 —— ÷10 得参考价 26.57/(1+2)=8.857，
    当日真实涨跌 +0.9%（合理）；不除 10 得参考价 1.265，等于凭空多算 +606%（当天要
    跌穿两个跌停，不可能）。同法核对 000009(2016-07-21/2019-07-22)、000012(2017-07-19
    /2018-06-27/2019-06-26)、000014(2022-05-27)，结论一致。
    """
    f = ["ex_date"]
    have = [c for c in list(raw.columns)]
    cash_col = next((c for c in ALIASES["cash_per_share"] if c in have), None)
    if cash_col:
        f.append("cash_per_share")
    bonus_col = next((c for c in BONUS_COMBINED if c in have), None)
    bonus_parts = [] if bonus_col else [c for c in BONUS_PARTS if c in have]
    got = pick(raw, f, what="dividend[" + str(code) + "]")
    # 除权除息日解析不出来的行只能丢：没有除权日的记录落不到某一天的参考价上。
    # 新浪分红表里 进度=不分配 那些行根本没有除权日（2026-12-08 实测 000004 有 22/29 行是 None），
    # 旧实现把「有行解析失败」当成列名改版整张表报错，等于把新浪这条回退路径堵死。
    # 丢掉的行数进 attrs，由装配事实披露；整列都解析不出来才升级成 AllDatesUnparseable。
    ex = pd.to_datetime(got["ex_date"], errors="coerce")
    keep = ex.notna().to_numpy()
    n_no_exdate = int((~keep).sum())
    if not keep.any():
        raise AllDatesUnparseable(
            "dividend[" + str(code) + "] 共 %d 行，除权除息日整列解析失败（列挑错了？口径变了？"
            " 还是从来没实施过分红？）" % len(got))
    out = pd.DataFrame(index=pd.DatetimeIndex(ex.to_numpy()[keep]))
    # 必须用 to_numpy 赋值：out 的索引已经是除息日，直接赋 Series 会按整数索引对齐成 NaN。
    # 这个坑会让整张分红表静默变成 0（分红被吃掉），所以配套测试盯着具体金额而不是「有没有数」。
    if cash_col:
        out["cash_per_share"] = (_to_num(got["cash_per_share"]) / cash_scale).to_numpy()[keep]
    if bonus_col:
        out["bonus_per_share"] = (_to_num(raw[bonus_col]) / bonus_scale).to_numpy()[keep]
    elif bonus_parts:
        # 分项列：一项是 NaN、另一项是数 -> 按 0 处理（新浪的 送股/转增 经常一边空一边有）。
        acc = None
        for c in bonus_parts:
            v = _to_num(raw[c])
            acc = v if acc is None else acc.fillna(0.0) + v.fillna(0.0)
        out["bonus_per_share"] = (acc / bonus_scale).to_numpy()[keep]
    out.attrs["cash_col"] = cash_col or ""
    out.attrs["bonus_cols"] = bonus_col or "+".join(bonus_parts) + "（分项求和）"
    out.attrs["n_rows_without_exdate"] = n_no_exdate
    out.attrs["n_rows_kept"] = int(keep.sum())
    return out.sort_index()


def membership_frame(raw: pd.DataFrame, what: str = "membership") -> pd.DataFrame:
    """清单表 -> code/list_date/delist_date/board/shares_total。

    delist_date 通常拿不到（今日在市快照）。这里不伪造：没有就整列留 NaN，
    由 build_panel 决定是否拒绝装配 —— 宁可不做，不许默默做幸存者宇宙。
    """
    f = ["code", "list_date"]
    have = list(raw.columns)
    for opt in ("delist_date", "board", "shares_total", "name"):
        if any(c in have for c in ALIASES[opt]):
            f.append(opt)
    got = pick(raw, f, what=what)
    out = pd.DataFrame()
    codes, odd = norm_codes(got["code"].tolist(), what)
    codes, b_dropped, keep = drop_b_shares(codes)
    if b_dropped:
        got = got.iloc[keep].reset_index(drop=True)
    out["code"] = codes
    out.attrs["n_b_share_dropped"] = len(b_dropped)
    out.attrs["b_share_dropped_examples"] = b_dropped[:5]
    out.attrs["n_code_padded"] = len(odd)
    out.attrs["code_padded_examples"] = odd[:5]
    out["list_date"] = pd.to_datetime(got["list_date"], errors="coerce")
    out["delist_date"] = pd.to_datetime(got["delist_date"], errors="coerce") if "delist_date" in got else pd.NaT
    out["board"] = ([canon_board(b, c) for b, c in zip(got["board"].astype(str), out["code"])]
                    if "board" in got else [board_of(c) for c in out["code"]])
    bad = sorted(set(out["board"]) - set(PRICES.LIMIT_PCT))
    if bad:
        raise SchemaError("归一后仍有未知板块 " + str(bad) + "：涨跌停幅度会判错，拒绝装配")
    if "shares_total" in got:
        sh = _to_num(got["shares_total"])
        # 交易所清单常以"万股"计；判据：中位数 < 1e7 视为万股
        med = float(sh.dropna().median()) if sh.notna().any() else float("nan")
        out["shares_total"] = sh * 1e4 if np.isfinite(med) and med < 1e7 else sh
    return out.drop_duplicates(subset=["code"]).reset_index(drop=True)


def delist_frame(raw: pd.DataFrame, what: str = "delist", default_list_date: str = "1990-12-19") -> pd.DataFrame:
    """退市清单 -> code/list_date/delist_date/board。

    交易所的退市表通常没有上市日期。这里填交易所首日当哨兵值，意思是"样本开始前就已在市"：
    宇宙还得过 min_history_days（看真实价格历史）这道关，所以哨兵不会凭空造出可交易日，
    但这条必须写进 BUILD_REPORT/KNOWN_BUGS，不许当成真数据用。
    """
    got = pick(raw, ["code", "delist_date"], what)
    codes, odd = norm_codes(got["code"].tolist(), what)
    codes, b_dropped, keep = drop_b_shares(codes)
    if b_dropped:
        got = got.iloc[keep].reset_index(drop=True)
    out = pd.DataFrame({
        "code": codes,
        "list_date": pd.Timestamp(default_list_date),
        "delist_date": pd.to_datetime(got["delist_date"], errors="coerce"),
        "board": [canon_board(None, c) for c in codes],
    })
    out.attrs["n_code_padded"] = len(odd)
    out.attrs["n_b_share_dropped"] = len(b_dropped)
    out.attrs["b_share_dropped_examples"] = b_dropped[:5]
    n_bad = int(out["delist_date"].isna().sum())
    out = out.dropna(subset=["delist_date"]).reset_index(drop=True)
    out.attrs["n_missing_delist_date"] = n_bad
    return out


def industry_map(raw: pd.DataFrame) -> dict:
    f = ["code", "industry"]
    got = pick(raw, f, what="industry")
    out = {}
    for c, v in zip(norm_codes(got["code"].tolist(), "industry")[0], got["industry"].astype(str)):
        out.setdefault(c, v)
    return out


def fundamentals_frame(raw: pd.DataFrame, what: str = "fundamentals") -> pd.DataFrame:
    """长表：code/period_end/avail_date/book_value。avail_date 缺失直接拒绝 ——
    没有公告日的财务数据必然制造前视（判据 2 的坑 3）。"""
    got = pick(raw, ["code", "period_end", "announce_date", "book_value"], what=what)
    codes, odd = norm_codes(got["code"].tolist(), what)
    out = pd.DataFrame({
        "code": codes,
        "period_end": pd.to_datetime(got["period_end"], errors="coerce"),
        "avail_date": pd.to_datetime(got["announce_date"], errors="coerce"),
        "book_value": _to_num(got["book_value"]),
    })
    # 缺公告日的记录一律不许用（拿报告期代替公告日 = 前视，判据 2 的坑 3）。但"不许用"分两种情形：
    # 全部缺 = 列挑错了或这个源根本不能用，当场停；只有几行缺 = 2026-12-07 实测东财早年报告期
    # （1990~1993 年报）没有 NOTICE_DATE，剔掉是安全的，但剔了几行、剔的是哪些报告期必须可见。
    bad = out["avail_date"].isna()
    n_no_ann = int(bad.sum())
    if n_no_ann == len(out) and len(out) > 0:
        raise SchemaError("全部 " + str(n_no_ann) + " 行都没有公告日：列挑错了或者这个源不能用于 B/M，"
                          "拒绝装配（不许拿报告期当日代替公告日 = 前视）")
    note = ""
    if n_no_ann:
        pe = out.loc[bad, "period_end"]
        note = "被剔行的报告期范围 %s ~ %s（实测：东财早年年报没有 NOTICE_DATE）" % (
            pe.min().date(), pe.max().date())
        out = out[~bad]
    out = out.dropna(subset=["book_value"]).sort_values(["code", "avail_date"])
    out = out.reset_index(drop=True)
    out.attrs["n_code_padded"] = len(odd)
    out.attrs["n_no_announce_date"] = n_no_ann
    out.attrs["no_announce_period_note"] = note
    return out


def _wide(series_map: dict, dates, codes, fill=0.0) -> pd.DataFrame:
    w = pd.DataFrame(index=dates, columns=codes, dtype=float)
    for c, s in series_map.items():
        if c in w.columns:
            w[c] = s.reindex(dates).astype(float)
    return w.fillna(fill) if fill != 0.0 else w


def build_panel(hist: dict, *, membership: pd.DataFrame, div: dict | None = None,
                qfq: dict | None = None, industry: dict | None = None,
                div_fallback: dict | None = None,
                fundamentals: pd.DataFrame | None = None, mv: dict | None = None,
                calendar_dates=None, start=None, end=None, name: str = "akshare",
                industry_is_pit: bool = False, cash_scale: float = 10.0,
                bonus_scale: float = 10.0,
                min_history_days: int = 120, require_delist: bool = True,
                code_padding: int | None = None, b_share_dropped: int | None = None,
                 volume_source: str | None = None,
                 price_source: dict | None = None) -> tuple:
    """接口原样表 -> 面板。返回 (panel, facts)，facts 是要粘进 BUILD_REPORT.md 的装配事实。

    面板键与 w1.synth 完全一致，所以 pipeline/prefixcheck/tests 一行都不用改就能跑真实数据。
    """
    facts = []
    def fact(什么, 值, 说明=""):
        facts.append({"装配事实": 什么, "值": 值, "说明": 说明})

    # --- 1. 交易日历 ---
    if calendar_dates is None:
        raise SchemaError("必须给 calendar_dates：日历不能由各股日期的并集代替（停牌日会被当成不存在）")
    if isinstance(calendar_dates, pd.DataFrame):
        cal = _date_index(pick(calendar_dates, ["date"], what="calendar"))
    else:
        cal = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(calendar_dates))))
    cal = cal.sort_values().unique()
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start)]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    if len(cal) < 2:
        raise SchemaError("日历只有 " + str(len(cal)) + " 天，没法做")

    # --- 2. 逐只装配宽表 ---
    frames, skipped = {}, []
    for code, raw in hist.items():
        try:
            f = hist_frames(raw, code, start, end)
        except SchemaError as exc:
            skipped.append((str(code), str(exc).split("\n")[0][:120]))
            continue
        if len(f) < min_history_days:
            skipped.append((str(code), "有效 K 线 %d 根 < %d" % (len(f), min_history_days)))
            continue
        frames[str(code)] = f
    if not frames:
        raise SchemaError("没有一只票装配成功。第一条原因：" + (skipped[0][1] if skipped else "hist 为空"))
    codes = pd.Index(sorted(frames))
    close = _wide({c: f["close"] for c, f in frames.items()}, cal, codes)
    vol = _wide({c: f["volume"] for c, f in frames.items()}, cal, codes) if "volume" in next(iter(frames.values())) else None
    amount = (_wide({c: f["amount"] for c, f in frames.items()}, cal, codes)
              if "amount" in next(iter(frames.values())) else None)
    fact("日线可装配标的数", len(codes), "跳过 %d 只（明细见 skipped 清单）" % len(skipped))
    fact("样本区间", "%s .. %s" % (cal[0].date(), cal[-1].date()), "%d 个交易日" % len(cal))
    if volume_source is not None and str(volume_source) not in VOLUME_UNIT:
        raise SchemaError("volume_source 只认 " + "/".join(sorted(VOLUME_UNIT)) + "，收到 " + str(volume_source)
                          + "：单位不许猜，也别指望默认值")
    unit = VOLUME_UNIT.get(str(volume_source)) if volume_source is not None else None
    fact("volume 单位", unit or "未声明：调用方没传 volume_source",
         "两条日线路径差 100 倍（东财=手、新浪=股），已用样例逐行复算；现在下游只用 volume 判停牌"
         if unit else
         "akbuild 必须带 --volume-source hist_raw|hist_sina；没声明之前不许拿 volume 算换手率/容量/参与率")

    # --- 2b. 价格来源登记 + 成交量归一（2026-12-16 价格回退补丁，见 KNOWN_BUGS U 节） ---
    # 东财 hist_raw volume=手、新浪 hist_sina volume=股，差整整 100 倍（见上面 VOLUME_UNIT 注释）。
    # 回退之后面板会混两源：不归一，adv（20 日均成交额）和任何拿 volume 算的口径
    # 会在两组代码之间差 100 倍，而且没人报错。四条规矩：
    #   1) 一票一源：路由在 akbuild —— 东财有分片用东财，没有才拿新浪顶，不许中途换源；
    #   2) 单位归一：按 SHARE_PER_LOT 逐票换算到 volume_source 声明的口径（amount 两边都是元，不换）；
    #   3) price_source 登记：写进 BUILD_REPORT 与面板 _meta，评审可逐票查；没登记的票当场拒；
    #   4) 新浪顶不上判据 2 的两路对账：那要东财 raw+hfq 两条独立路径，对账做不成就是红着。
    codes_sina, n_norm = [], 0
    if price_source is not None:
        price_source = {str(k): str(v) for k, v in price_source.items()}
        bad = sorted(set(price_source.values()) - set(VOLUME_UNIT))
        if bad:
            raise SchemaError("price_source 只认 " + "/".join(sorted(VOLUME_UNIT))
                              + "，收到 " + "/".join(bad) + "：来源不许猜")
        src_set = sorted(set(price_source.values()))
        if volume_source is None and len(src_set) > 1:
            raise SchemaError("日线混了 %d 个来源（%s）却没声明 volume_source："
                              "成交量单位不一致，先声明 --volume-source 再装配"
                              % (len(src_set), "/".join(src_set)))
        missing_ps = sorted(c for c in codes if c not in price_source)
        if missing_ps:
            raise SchemaError("装配出的代码有 %d 只没登记 price_source（样例 %s）："
                              "未登记的来源 = 静默混源，成交量 100 倍口径差会直接进面板"
                              % (len(missing_ps), "/".join(missing_ps[:5])))
        declared = str(volume_source) if volume_source is not None else None
        codes_sina = sorted(c for c in codes if price_source[c] == "hist_sina")
        if vol is not None and declared is not None:
            for c in codes:
                fac = SHARE_PER_LOT[price_source[c]] / SHARE_PER_LOT[declared]
                if fac != 1.0:
                    vol[c] = vol[c] * fac
                    n_norm += 1
        src_count = {}
        for c in codes:
            src_count[price_source[c]] = src_count.get(price_source[c], 0) + 1
        if codes_sina:
            if declared is not None:
                note = ("新浪只在东财没有分片的代码上顶上（一票一源，不许中途换源）。"
                        "成交量已按源归一到声明单位（新浪=股 ÷100 → 手）：%d 只换算；"
                        "amount 两边都是元、逐行相等，不换算。"
                        "新浪顶不上判据 2 的两路对账（要东财 raw+hfq 两条独立路径）。" % n_norm)
            else:
                note = ("新浪只在东财没有分片的代码上顶上（一票一源，不许中途换源）。"
                        "volume_source 未声明：没做归一，volume 列跨源差 100 倍，只许用来判停牌"
                        "（volume<=0 与单位无关）；amount 两边都是元，不换算。")
        else:
            note = ("没用到新浪回退：全部来自 %s；判据 2 对账仍需东财 hist_raw+hist_hfq 两路"
                    % "/".join(src_count))
        fact("日线价格来源与回退",
             " / ".join("%s %d" % (s, src_count[s]) for s in sorted(src_count)), note)
    else:
        fact("日线价格来源与回退", "未登记（调用方没传 price_source）",
             "单源假设由调用方担保：混两源却不登记，成交量 100 倍口径差会静默进 adv/容量口径，"
             "所以 akbuild 现在逐票传 price_source")

    # --- 3. 公司行为 -> TR 指数 ---
    cash = {c: pd.Series(0.0, index=cal) for c in codes}
    bonus = {c: pd.Series(0.0, index=cal) for c in codes}
    n_div, n_div_orphan = 0, 0
    n_no_exdate = 0     # 分红表里因为没有除权日而被丢的行数（要披露，不许静默）
    for code, raw in (div or {}).items():
        c = str(code)
        if c not in frames:
            n_div_orphan += 1        # 分红表里有、日线里没有：记一笔，别无声消失
            continue
        try:
            d = dividend_frame(raw, c, cash_scale=cash_scale, bonus_scale=bonus_scale)
        except AllDatesUnparseable:
            skipped.append((c, "分红表没有一行解析得出除权日：按「查过确实是零」处理，不当成有分红"))
            continue
        except SchemaError as exc:
            skipped.append((c, "分红表不可用：" + str(exc).split("\n")[0][:90]))
            continue
        n_no_exdate += int(d.attrs.get("n_rows_without_exdate", 0))
        for col, store in (("cash_per_share", cash), ("bonus_per_share", bonus)):
            if col in d.columns:
                s = d[col].dropna()
                s = s[~s.index.duplicated()]
                base = store[c]
                for dt, v in s.items():
                    if dt in base.index:
                        base.loc[dt] = float(v)
                        n_div += 1
    # 缺分红表 != 从不分红。分片存在但为空 = 查过之后确实是零；分片根本没落盘 = 我们没拿到，
    # 两者对 TR 指数的含义相反，必须分开说（000004 2023-06 那条破口就是前一种被当成后一种）。
    have_div = {str(k) for k in (div or {})}
    # --- 3b. 分红回退源 ---------------------------------------------------------------
    # 东财 F10 分红接口对已退市代码结构性返回空载荷（2026-12-08 验尸：7 只退市样本 7/7 失败，
    # 同一批代码新浪分红有记录；东财有表的 14 只一只都在市）。判据 3 要的恰恰是退市股的分红，
    # 所以缺东财分片时接 dividend_sina。跨源拼一条 TR 序列必须逐条点名，见新增装配事实。
    src_div = {c: "东财" for c in codes if c in have_div}
    fb_used, fb_zero, fb_failed = [], [], []
    n_fb_rows = 0
    for code, raw in sorted((div_fallback or {}).items(), key=lambda kv: str(kv[0])):
        c = str(code)
        if c not in frames or c in have_div:
            continue          # 东财有表就用东财；日线都没装配成功的票不配谈分红
        if raw is None or len(getattr(raw, "columns", ())) == 0:
            fb_zero.append(c)  # 空分片 = 查过确实是零，不算跨源
            continue
        try:
            d = dividend_frame(raw, c, cash_scale=cash_scale, bonus_scale=bonus_scale)
        except AllDatesUnparseable:
            fb_zero.append(c)   # 两源都查过、一行除权日都没有 = 确实是零，不是解析失败
            continue
        except SchemaError as exc:
            fb_failed.append(c)
            skipped.append((c, "新浪回退分红表不可用：" + str(exc).split(chr(10))[0][:90]))
            continue
        n_no_exdate += int(d.attrs.get("n_rows_without_exdate", 0))
        wrote = 0
        for col, store in (("cash_per_share", cash), ("bonus_per_share", bonus)):
            if col in d.columns:
                s2 = d[col].dropna()
                s2 = s2[~s2.index.duplicated()]
                base = store[c]
                for dt, v in s2.items():
                    if dt in base.index:
                        base.loc[dt] = float(v)
                        wrote += 1
        n_fb_rows += wrote
        if wrote:
            fb_used.append(c)
            src_div[c] = "新浪回退"
        else:
            fb_zero.append(c)  # 有分片但没有任何带除权日的记录：同样是查过确实是零
    fb_done = set(fb_used) | set(fb_zero)
    no_div_table = [c for c in codes if c not in have_div and c not in fb_done]
    cash_w = _wide(cash, cal, codes)
    bonus_w = _wide(bonus, cal, codes)
    events = {"cash_div": cash_w, "bonus_ratio": bonus_w}
    tr = PRICES.total_return_index(close, events)
    fact("分红表里被丢弃的标的数", int(n_div_orphan), "该表有分红记录但日线缺失/被跳过：不无声丢弃")
    fact("分红表来源与回退",
         "东财 %d / 新浪回退 %d / 空表 %d / 回退解析失败 %d"
         % (len([c for c in codes if src_div.get(c) == "东财"]), len(fb_used),
            len(fb_zero), len(fb_failed)),
         ("回退只在东财 dividend 没有分片时顶上。东财 F10 对已退市代码返回空载荷："
          "2026-12-08 验尸 7 只退市样本 7/7 失败、同码新浪有记录、东财有表的 14 只一只"
          "都在市）。本次回退写入 %d 条公司行为，bonus 走 送股+转增 之和；跨源拼同一条"
          " TR 序列 = 已知偏差，见 KNOWN_BUGS。回退解析失败的代码 %s"
          % (n_fb_rows, ("/".join(fb_failed[:8]) + " 等" if fb_failed else "无")))
         if (fb_used or fb_failed) else
         "没用到回退源：东财覆盖到的用东财，没覆盖到的在下一行点名")
    fact("公司行为记录写入数", int(n_div),
         "现金红利 ÷%.1g、送转比例 ÷%.1g（都是每10股口径，各有除权日实测凭证），须抽查3只核对；"
         "本条只数东财主路径，新浪回退写入 %d 条另计；两源合计有 %d 行因为没有除权日被丢弃"
         "（新浪 进度=不分配 那些行没有除权日，落不到某一天的参考价上）"
         % (cash_scale, bonus_scale, n_fb_rows, n_no_exdate))
    fact("有日线但没有分红表的标的数", len(no_div_table),
         ("缺分红表不等于从不分红：这些标的的 TR 指数会漏掉现金红利（方向偏保守），"
          "对账时表现为「我方收益比厂商低」。前 8 只 " + "/".join(no_div_table[:8])
          + "。补拉 scripts/akfetch.py --only dividend dividend_sina --codes <上面这些>，"          + " 然后重跑 akbuild（新浪有记录的会自动回退，不用等东财）")
         if no_div_table else
         "有日线的标的都有分红表（接口返回空表也算：查过之后确实是零，那才是事实）")
    fact("TR 指数：增长因子被填补的格子", int(tr.attrs.get("n_growth_filled", 0)),
         "除权参考价算不出（停牌/缺价）时按 1 处理，必须披露")
    hfq = PRICES.backward_adjusted_close(close, tr)

    # --- 4. 宇宙：必须有退市列 ---
    # 允许直接传接口原样的清单表：出现中文列名就先归一化，脚本里少一个踩坑点
    if "code" not in list(membership.columns):
        membership = membership_frame(membership)
    # 补零数量优先由调用方显式传（akbuild 把多张清单 concat 起来，attrs 在 concat 时会丢），
    # 没传才退回清单自带的 attrs；两条路都没数据时不许把"不知道"写成"0 次"。
    n_pad = int(membership.attrs.get("n_code_padded", 0) or 0) if hasattr(membership, "attrs") else 0
    if code_padding is not None:
        n_pad = int(code_padding)
    memb = UN.normalize_membership(membership)
    leaked = [c for c in memb["code"] if is_b_share(c)]
    if leaked:
        msg = "宇宙表里还有 %d 只 B 股（样例 %s）：剔除必须发生在清单解析层，不许混进面板。%s"
        raise SchemaError(msg % (len(leaked), ", ".join(leaked[:5]), B_SHARE_NOTE))
    memb = memb[memb["code"].isin(codes)].reset_index(drop=True)
    if memb.empty:
        raise SchemaError("membership 与 hist 的代码交集为空：代码规范（6 位补零）没对齐")
    missing_memb = [c for c in codes if c not in set(memb["code"])]
    for c in missing_memb:
        memb.loc[len(memb)] = {"code": c, "list_date": close[c].first_valid_index(),
                               "delist_date": pd.NaT, "board": board_of(c)}
    memb = memb.sort_values("code").reset_index(drop=True)
    n_delist = int(memb["delist_date"].notna().sum())
    fact("宇宙成员数", len(memb), "其中带退市日期 %d 条" % n_delist)
    fact("剔出宇宙的 B 股", b_share_dropped if b_share_dropped is not None else "不知道",
         B_SHARE_NOTE if b_share_dropped else
         ("调用方没报剔除数：这条是「不知道」，不是「没有」" if b_share_dropped is None
          else "本轮清单里没有 B 股（有的话会被 drop_b_shares 剔掉并计数）"))
    fact("代码补零/截断次数", n_pad,
         "接口把 000001 给成 1 这类前导零丢失（2026-12-06 实测 stock_info_sz_name_code）：补零是还原，"
         "但数量异常（比如超过清单的一半）说明代码列挑错了，必须查" if n_pad else
         ("调用方报了 0：清单代码列本来就是规整 6 位" if code_padding is not None else
          "清单表没带补零计数（多张清单 concat 之后 attrs 会丢）：这条是「不知道」，不是「没问题」"))
    if n_delist == 0 and require_delist:
        raise SchemaError(
            "宇宙里 0 条退市日期：这是今日在市快照，任何回测结论都被幸存者偏差污染。"
            "两条路：①补退市表（见 DATA_SOURCES.md 判据 3 行）；"
            "②确认真要跑，就显式传 require_delist=False，我会把这条写进装配事实并要求在报告首页披露")
    if n_delist == 0:
        fact("退市日期覆盖", 0, "全是今日在市快照 => 结果含幸存者偏差，必须在报告首页披露（require_delist=False）")

    # --- 5. 行业 / 财务 / 市值 ---
    ind = pd.DataFrame({c: industry.get(c, "未分类") if industry else "未分类" for c in codes},
                       index=[cal[0]]).reindex(cal)   # 快照广播到每一天：非 PIT，见下面的披露
    fact("行业分类是否 PIT", "是" if industry_is_pit else "否",
         "否 = 用今日行业回贴历史，等于判据 2 的坑 5；必须写进 KNOWN_BUGS" if not industry_is_pit else "")

    if fundamentals is None or len(fundamentals) == 0:
        fund = pd.DataFrame(columns=["code", "period_end", "avail_date", "book_value"])
        fact("财务数据", 0, "无：B/M 因子不可用，只跑价格类因子（不许偷偷用市值代替账面值）")
    else:
        fund = fundamentals if list(fundamentals.columns) == FUND_COLS else fundamentals_frame(fundamentals)
        has_attr = "n_no_announce_date" in getattr(fund, "attrs", {})
        n_no_ann = int(fund.attrs.get("n_no_announce_date", 0) or 0)
        ann_note = str(fund.attrs.get("no_announce_period_note", "") or "")
        fund = fund.copy()
        for c in ("period_end", "avail_date"):
            fund[c] = pd.to_datetime(fund[c], errors="coerce")
        fund["book_value"] = pd.to_numeric(fund["book_value"], errors="coerce")
        fact("财务记录数", len(fund), "按 avail_date(公告日) 生效，装配阶段已过 vintage_audit")
        if not has_attr:
            fact("剔掉的缺公告日财务行", "不知道",
                 "调用方直接给了规范长表：有没有剔行、剔了几行，装配层看不见（要计数就传接口原样表）")
        elif n_no_ann:
            fact("剔掉的缺公告日财务行", n_no_ann,
                 "缺公告日的记录一律不用（报告期代替公告日 = 前视）；" + ann_note)
        else:
            fact("剔掉的缺公告日财务行", 0, "每行都有公告日")

    if mv:
        cap = _wide({str(k): pd.Series(v).dropna() for k, v in mv.items()}, cal, codes, fill=np.nan)
        cap_src = "接口日频总市值"
    elif "shares_total" in memb.columns and memb["shares_total"].notna().any():
        sh = memb.set_index("code")["shares_total"].astype(float)
        cap = close * sh.reindex(codes)
        cap_src = "清单股本(快照) x 收盘价：股本非 PIT，已知偏差"
    else:
        raise SchemaError("没有市值来源：要么拉 stock_a_indicator_lg（日频总市值），"
                          "要么清单表里给出总股本。size 因子不能凭空造。")
    fact("市值口径", cap_src, "size 因子、市值宇宙、容量测算全依赖它")

    adv = (close * vol if vol is not None else close * 0.0).rolling(20, min_periods=5).mean()

    # --- 6. 可成交性统计（装配期就报出数量级，别等回测） ---
    ref = PRICES.ex_reference_close(close.shift(1), cash_div=cash_w)
    masks = PRICES.tradability(close, ref, volume=vol, board=memb.set_index("code")["board"])
    fact("一字涨停日(收盘贴住涨停)占比", round(float(masks["limit_up"].mean().mean()), 5),
         "日线口径偏乐观：盘中开板又封住的判不出来")
    fact("停牌日占比", round(float(masks["halted"].mean().mean()), 5), "volume<=0 或价格缺失")

    # --- 7. 厂商前复权：只存档，装进面板前必须先被证明是前复权 ---
    q_note, qw = "未提供", None
    if qfq:
        qs = {}
        for k, v in qfq.items():
            if str(k) in codes:
                g = pick(v, ["date", "close"], what="qfq[" + str(k) + "]")
                qs[str(k)] = pd.Series(_to_num(g["close"]).to_numpy(), index=_date_index(g))
        qw = _wide(qs, cal, codes)
        try:
            PRICES.assert_not_forward_adjusted(close, qw, name="vendor_qfq")
            q_note = "未判定为前复权（末日 raw==adj 比例<0.5）：仍按可疑处理，不进流水线"
        except Exception as exc:
            q_note = "已判定为前复权并被拒绝：" + str(exc)[:120]
    fact("厂商前复权列处置", q_note, "面板里的 qfq 只供反面教材(traps.trap_vendor_qfq)使用")

    panel = {
        "close": close, "volume": vol if vol is not None else close * 0.0,
        "amount": amount if amount is not None else close * (vol if vol is not None else close * 0.0),
        "tr": tr, "hfq": hfq, "qfq": (qw if qfq else close), "cash_div": cash_w,
        "market_cap": cap, "adv": adv, "industry": ind, "membership": memb,
        "fundamentals": fund, "calendar": Calendar(cal, name=name),
        "_dates": cal, "_codes": codes,
        "_meta": {
            "source": "akshare(原样落盘) + w1.ak_io.build_panel",
            "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "industry_is_pit": bool(industry_is_pit), "n_delist": n_delist,
            "n_skipped": len(skipped), "market_cap_source": cap_src,
            "cash_div_scale": float(cash_scale), "bonus_ratio_scale": float(bonus_scale),
            "n_missing_dividend": len(no_div_table), "codes_missing_dividend": no_div_table[:50],
            "dividend_source": src_div, "n_div_sina_fallback": len(fb_used),
            "codes_div_sina_fallback": fb_used[:50], "n_div_fallback_rows": int(n_fb_rows),
            "codes_div_fallback_zero": fb_zero[:50], "codes_div_fallback_failed": fb_failed[:50],
            "n_div_rows_without_exdate": int(n_no_exdate),
            "price_source": ({c: price_source[c] for c in codes} if price_source is not None else None),
            "n_price_sina_fallback": len(codes_sina),
            "codes_price_sina_fallback": codes_sina[:50],
            "qfq_disposition": q_note,
        },
    }
    fact("装配后面板键数", len(panel), "与 w1.synth 契约一致：close/volume/tr/hfq/qfq/cash_div/"
         "market_cap/adv/industry/membership/fundamentals/calendar")
    return panel, pd.DataFrame(facts), skipped
