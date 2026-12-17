# -*- coding: utf-8 -*-
"""登记簿自身（w1.io_raw）的不变量。

单独一个文件是因为它管的是「原始数据被改过 = 结论不可复现」这条门本身。登记簿坏掉时
不会报红，只会让以后所有的红都不再可信，所以两件事都要测：它抓得住篡改，
它也不会自己造出假报警。落盘一律走 local_tmp（本机 %TEMP% 不可写）。
"""
import json
import os

import pytest

from w1 import io_raw


def _mkroot(local_tmp):
    root = os.path.join(local_tmp, "raw")
    os.makedirs(os.path.join(root, "hist_raw"))
    with open(os.path.join(root, "_probe.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ok": 1}))
    for name, body in (("000001.parquet", "A"), ("000002.parquet", "BB")):
        with open(os.path.join(root, "hist_raw", name), "w", encoding="utf-8") as f:
            f.write(body)
    return root


def _write(path, body):
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)


def test_registry_stays_clean_across_consecutive_registrations(local_tmp):
    # 曾经的 bug：登记表自己躺在被登记的目录里，自哈希永远对不上 => 每次登记后必然
    # 多出一条 CHANGED 假报警（KNOWN_BUGS.md N 节）。门不许带已知的假红上线。
    root = _mkroot(local_tmp)
    reg = os.path.join(root, "_registry.json")
    io_raw.write_registry(root, reg)
    assert io_raw.verify_registry(root, reg) == []
    io_raw.write_registry(root, reg)
    assert io_raw.verify_registry(root, reg) == [], "连续登记两次仍须一致：门不能自己造红"


def test_index_exempts_only_itself_by_absolute_path(local_tmp):
    # 豁免只认绝对路径，不认文件名：子目录里同名同姓的载荷照样登记、照样报警。
    root = _mkroot(local_tmp)
    decoy = os.path.join(root, "hist_raw", "_registry.json")
    _write(decoy, "decoy-payload")
    reg = os.path.join(root, "_registry.json")
    io_raw.write_registry(root, reg)
    assert io_raw.verify_registry(root, reg) == []
    with open(reg, encoding="utf-8") as f:
        index = json.load(f)
    assert index["_self_excluded"] == "_registry.json"
    assert "hist_raw/_registry.json" in index["files"], "子目录那份是载荷，必须登记"
    _write(decoy, "tampered")
    probs = io_raw.verify_registry(root, reg)
    assert len(probs) == 1 and probs[0].startswith("CHANGED"), probs
    assert "hist_raw/_registry.json" in probs[0], probs


def test_registry_reports_tampering_deletion_and_addition(local_tmp):
    root = _mkroot(local_tmp)
    reg = os.path.join(root, "_registry.json")
    io_raw.write_registry(root, reg)
    _write(os.path.join(root, "hist_raw", "000001.parquet"), "A-tampered")
    os.remove(os.path.join(root, "hist_raw", "000002.parquet"))
    # 元数据证据同样在门里：探测结论、失败清单被静默改写也是不可复现
    _write(os.path.join(root, "_probe.json"), json.dumps({"ok": 2}))
    _write(os.path.join(root, "hist_raw", "000003.parquet"), "NEW")
    kinds = sorted(x.split()[0] for x in io_raw.verify_registry(root, reg))
    assert kinds == ["CHANGED", "CHANGED", "MISSING", "UNREGISTERED"], kinds


def test_legacy_self_index_is_reported_not_ignored(local_tmp):
    # 旧格式索引里存着一条自指条目。新代码要响亮地报出来（代价只是重跑一次 --register）；
    # 静默放过等于给「索引和现场脱节」开后门。
    root = _mkroot(local_tmp)
    reg = os.path.join(root, "_registry.json")
    io_raw.write_registry(root, reg)
    with open(reg, encoding="utf-8") as f:
        stale = json.load(f)
    stale["files"]["_registry.json"] = {"sha256": "0" * 64, "bytes": 1,
                                        "mtime_utc": "2020-01-01T00:00:00+00:00"}
    with open(reg, "w", encoding="utf-8") as f:
        json.dump(stale, f, ensure_ascii=False)
    probs = io_raw.verify_registry(root, reg)
    assert len(probs) == 1 and probs[0].startswith("STALE_INDEX"), probs


def test_require_registered_raises_only_on_drift(local_tmp):
    root = _mkroot(local_tmp)
    reg = os.path.join(root, "_registry.json")
    io_raw.write_registry(root, reg)
    io_raw.require_registered(root, reg)
    _write(os.path.join(root, "hist_raw", "000001.parquet"), "x")
    with pytest.raises(io_raw.RawDataError) as excinfo:
        io_raw.require_registered(root, reg)
    assert "CHANGED" in str(excinfo.value)


def test_rolling_run_log_is_not_registered(local_tmp):
    # 会话控制台捕获（_run_ / _runall_ / _build_ 前缀 + .log，与 .gitignore 对齐）是过程记录，
    # 不是原始证据：登记后仍会被追加，记哈希必然造出 CHANGED 假报警。登记表应整体跳过它们，verify 也不报警。
    # 2026-12-17 教训：_build_b800.log / _runall_b800.log 落在旧 `_run_` 单前缀边界外，stage1 报出 2 条 UNREGISTERED。
    # 边界写死在代码 + 测试里；载荷扩展名永不豁免（反例：无会话前缀的 .log 必须登记）。
    root = _mkroot(local_tmp)
    reg = os.path.join(root, "_registry.json")
    for name in ("_run_b800.log", "_runall_b800.log", "_build_b800.log"):
        _write(os.path.join(root, name), "x")
    io_raw.write_registry(root, reg)
    with open(reg, encoding="utf-8") as f:
        index = json.load(f)
    for name in ("_run_b800.log", "_runall_b800.log", "_build_b800.log"):
        assert name not in index["files"], name
    assert io_raw.verify_registry(root, reg) == []
    # 反例：没有会话前缀的 .log 是证据/载荷，必须登记
    _write(os.path.join(root, "evidence_notes.log"), "keep")
    io_raw.write_registry(root, reg)
    with open(reg, encoding="utf-8") as f:
        index = json.load(f)
    assert "evidence_notes.log" in index["files"], "无前缀的 .log 是证据，必须登记"
    # 日志后续追加不构成漂移
    _write(os.path.join(root, "_run_b800.log"), "x2")
    assert io_raw.verify_registry(root, reg) == []
