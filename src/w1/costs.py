"""L7 · 成本模型：A 股口径，写死在配置里，不许在回测循环里顺手加个 0.001。

口径（必须和 metrics 的换手定义配套）：
  单边换手 t = 0.5 x sum|dw|  =>  成交金额 = 2t x 组合规模，即 sum|dw| = 2t
  总成本率 = 2t x (佣金 + 冲击 + 经手/证管) + 卖出金额 x 印花税
  卖出金额 ~= sum|dw| / 2 = t（多空或调仓均衡时买卖各半；不均衡时要按真实买卖拆分）
印花税只征卖出，2023-08 起 0.05%（5bp）。用双边口径重复征收印花税 = 高估成本，
把印花税并进单边 bp 一把梭 = 低估且不可审计。两种错都不许。
"""
from __future__ import annotations

import dataclasses

import pandas as pd


@dataclasses.dataclass(frozen=True)
class CostModel:
    name: str
    commission_bps: float = 2.0
    exchange_fees_bps: float = 0.1
    impact_bps: float = 0.0
    stamp_sell_bps: float = 5.0
    note: str = ""

    @property
    def one_sided_bps(self) -> float:
        return float(self.commission_bps + self.exchange_fees_bps + self.impact_bps)

    def cost_series(self, turnover_one_way: pd.Series) -> pd.Series:
        """每期成本率（对组合净值的比例）。turnover 用 portfolio.turnover(one_way=True)。"""
        t = turnover_one_way.astype(float).fillna(0.0)
        traded = 2.0 * t                      # sum|dw|
        rate = self.one_sided_bps / 1e4
        stamp = float(self.stamp_sell_bps) / 1e4
        return (traded * rate + t * stamp).rename("cost_rate")

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"方案": self.name, "单边bp(佣金+经流+冲击)": self.one_sided_bps,
                 "印花税bp(仅卖出)": self.stamp_sell_bps, "说明": self.note},
            ]
        )


ZERO = CostModel("零成本（仅作上界参考）", 0.0, 0.0, 0.0, 0.0, "用来分离'策略收益'与'可实现收益'")
RETAIL_10 = CostModel("散户实盘档 10bp", 3.0, 0.1, 6.9, 5.0, "小散实际成交：佣金万3 + 冲击约7bp")
INSTITUTION_20 = CostModel("机构中盘档 20bp", 2.0, 0.1, 17.9, 5.0, "中盘股、参与率<5% 的机构成交")
SCENARIO_BASELINE = (ZERO, RETAIL_10, INSTITUTION_20)


def cost_sensitivity(
    gross_ret: pd.Series,
    turnover_one_way: pd.Series,
    models=(ZERO, RETAIL_10, INSTITUTION_20),
    periods_per_year: int = 252,
    turnover_multipliers=(1.0, 2.0),
    ann=None,
    sharpe=None,
    max_dd=None,
) -> pd.DataFrame:
    """成本敏感性表：收益必须与换手、成本并列报告（README 硬判据 4）。

    turnover_multipliers 用来做"换手加倍"压力测试：真实成交冲击随参与率非线性放大，
    换手估计偏低是回测与实盘差距的第一大来源。
    """
    from . import metrics as M

    ann = ann or (lambda r: M.annualized_return(r, periods_per_year))
    sharpe = sharpe or (lambda r: M.sharpe(r, periods_per_year))
    max_dd = max_dd or (lambda r: M.max_drawdown(r))
    g = gross_ret.astype(float)
    rows = []
    n_variants = 0
    for mult in turnover_multipliers:
        to = turnover_one_way.astype(float).fillna(0.0) * float(mult)
        for m in models:
            n_variants += 1
            net = g - m.cost_series(to)
            rows.append(
                {
                    "换手倍数": mult,
                    "成本方案": m.name,
                    "单边bp": m.one_sided_bps,
                    "年化换手": round(float(to.mean() * periods_per_year), 2),
                    "毛年化": round(float(ann(g)), 4),
                    "净年化": round(float(ann(net)), 4),
                    "成本拖累": round(float(ann(g) - ann(net)), 4),
                    "毛Sharpe": round(float(sharpe(g)), 3),
                    "净Sharpe": round(float(sharpe(net)), 3),
                    "净回撤": round(float(max_dd(net)), 4),
                    "净t(NW)": round(float(M.t_stat(net, periods_per_year)), 2),
                }
            )
    out = pd.DataFrame(rows)
    out.attrs["n_variants"] = n_variants
    return out
