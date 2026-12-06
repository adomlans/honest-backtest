# -*- coding: utf-8 -*-
"""pytest 夹具。

注意两个环境约束（都写进了 KNOWN_BUGS.md）：
1. 系统临时目录不可写 → 需要落盘的测试一律用 local_tmp（工程内 _pytest_tmp/）；
2. 面板生成有成本 → 会话级缓存，且流水线类测试必须用 n_codes=90
   （CharacterConfig.min_names=20，宇宙太小时分位组点不出名字，测的是配置不是逻辑）。
"""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from w1 import synth as SY  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def panel():
    return SY.make_full_panel(n_dates=420, n_codes=90, seed=3)


@pytest.fixture(scope="session")
def tiny_panel():
    return SY.make_full_panel(n_dates=260, n_codes=45, seed=11)


@pytest.fixture
def local_tmp(request):
    d = os.path.join(ROOT, "_pytest_tmp", request.node.name.replace("/", "_"))
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    yield d
    shutil.rmtree(d, ignore_errors=True)

@pytest.fixture(scope="session")
def local_base():
    """工程内的临时根目录：系统 %TEMP% 在这台机器上不可写（见 KNOWN_BUGS）。"""
    d = os.path.join(ROOT, "_pytest_tmp")
    os.makedirs(d, exist_ok=True)
    return d
