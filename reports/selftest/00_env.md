# 作品① · 合成自检：环境与口径

> 口径标记：SYNTHETIC-CLIP

## 运行环境（复现判据 6：任何数字都要能追到这里打印的口径）

| 项 | 值 |
|---|---|
| python | 3.13.5 |
| platform | Windows-11-10.0.26300-SP0 |
| numpy | 2.1.3 |
| pandas | 2.2.3 |
| run_all.py mtime | 2026-12-09 19:55:10 |
| n_trap_samples | 8 |

## 合成面板 inventory

| 对象 | 类型 | 形状 |
|---|---|---|
| adv | DataFrame | (520, 90) |
| calendar | Calendar | () |
| cash_div | DataFrame | (520, 90) |
| close | DataFrame | (520, 90) |
| fundamentals | DataFrame | (355, 4) |
| hfq | DataFrame | (520, 90) |
| industry | DataFrame | (520, 90) |
| market_cap | DataFrame | (520, 90) |
| membership | DataFrame | (90, 4) |
| qfq | DataFrame | (520, 90) |
| tr | DataFrame | (520, 90) |
| volume | DataFrame | (520, 90) |

## 合成面板的真实目的

这份面板里**植入了**已知强度的动量（见下表参数），所以它能检验两件事：
1. 流水线能否把已知的东西按已知强度取出来（取不出来=代码有 bug）；
2. 各类前视/幸存者/成本写法会让数字漂多少（漂多少=写作弊的代价）。
它**不能**证明任何市场结论——所以本文件所有产物都落在 reports/selftest/，且正文带 SYNTHETIC-CLIP 标记，由 ReportWriter 在写盘时强制检查。


## 植入参数（_meta）

| 参数 | 值 |
|---|---|
| SYNTHETIC-CLIP | True |
| delist_recovery | 0.3 |
| mom_k | 0.0009 |
| n_delist | 8 |
| n_div_events | 140 |
| n_halt_days | 45 |
| n_late_list | 10 |
| n_limit_up_days | 186 |
| vol_daily | 0.018 |
