# pytest 原始输出（由 run_all.py 自动写入，不要手改）

```
$ pytest -q -x
.......................................................................F [ 45%]

================================== FAILURES ===================================
C:\Users\lenovo\Desktop\讲义\_作品1-honest-backtest\tests\test_probe_fixtures.py:95: AssertionError: 体检档案只覆盖到 4 个端点：--only 只测几个端点时档案会被覆盖成那几个（akprobe 现已并档）。修法：重跑全量 python scripts/akprobe.py
=========================== short test summary info ===========================
FAILED tests/test_probe_fixtures.py::test_probe_json_is_machine_readable - As...
!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!
```
