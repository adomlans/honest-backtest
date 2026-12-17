"""L0 · 原始数据层：哈希登记、只读校验。

raw 层是证据现场。任何未经登记的文件不许进入流水线；任何登记后发生变化的文件必须报警。

唯一豁免：登记表自身。它躺在被登记的目录里，自哈希在数学上不可能成立（见
build_registry 与 KNOWN_BUGS.md N 节）；除此之外一个文件都不许漏，包括 _probe.json、
_failures.json 这类元数据证据。
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone


class RawDataError(RuntimeError):
    pass


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def iter_files(root: str, exts=None):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__"}]
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            if _is_run_log(fn):
                # 会话控制台捕获（_run_ / _runall_ / _build_ 前缀 + .log，与 .gitignore 对齐）是过程记录，不是原始证据：
                # 它在登记之后仍会被追加，记哈希必然造出 CHANGED 假报警。不进登记表。
                continue
            if exts and not fn.lower().endswith(tuple(exts)):
                continue
            yield os.path.join(dirpath, fn)


def _is_run_log(fn: str) -> bool:
    """会话过程记录（akfetch/akbuild/run_all 的控制台捕获），与 .gitignore 对齐：
    登记后仍会被追加，记哈希必然造出 CHANGED 假报警；不进登记表。
    边界写死：三个前缀（_run_ / _runall_ / _build_）+ .log 后缀。
    2026-12-17 实测：_build_b800.log / _runall_b800.log 落在旧的 `_run_` 单前缀边界外，
    stage1 报出 2 条 UNREGISTERED（见 KNOWN_BUGS.md X 节）——载荷扩展名永远不豁免。"""
    return fn.endswith(".log") and fn.startswith(("_run_", "_runall_", "_build_"))


def build_registry(root: str, exts=None, exclude_paths=()) -> dict:
    """返回 {相对路径: {sha256, bytes, mtime_utc}}，路径用 / 分隔以跨平台稳定。

    exclude_paths 默认为空，且只按绝对路径等值排除。为什么要有这个参数：登记表自己
    就躺在被登记的目录里，它记下的哈希永远不可能等于自己写盘之后的内容 —— 不精确
    排除就每次登记后必然多出一条 CHANGED 假报警（KNOWN_BUGS.md N 节）。假报警的真实
    代价不是难看一行字，而是以后 raw 层真被人改过时这条门已经没人信了。
    只许精确路径排除、不许按文件名通配：否则往子目录塞一个同名文件就能躲过登记。
    """
    skip = {os.path.abspath(p) for p in exclude_paths}
    reg = {}
    for path in iter_files(root, exts):
        if os.path.abspath(path) in skip:
            continue
        st = os.stat(path)
        reg[os.path.relpath(path, root).replace(os.sep, "/")] = {
            "sha256": sha256_file(path),
            "bytes": st.st_size,
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
        }
    return reg


def write_registry(root: str, out_path: str, exts=None) -> dict:
    """写登记表。唯一豁免是登记表自己（自哈希不可能成立，理由见 build_registry）；
    其余一个不漏：_failures.json / _probe.json 这类失败与探测证据同样要记哈希。
    _self_excluded 把豁免项写在索引脸上，免得日后被当成漏登记或者被悄悄扩大。"""
    own = os.path.abspath(out_path)
    reg = {"_root": os.path.abspath(root),
           "_self_excluded": os.path.relpath(own, os.path.abspath(root)).replace(os.sep, "/"),
           "_built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "files": build_registry(root, exts, exclude_paths=(own,))}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False, sort_keys=True)
    return reg


def verify_registry(root: str, reg_path: str) -> list[str]:
    """比对现场与登记。返回问题列表（空=一致）。缺失/新增/内容变更都要报。

    唯一豁免是作为索引的登记表自己（绝对路径相等才豁免），别处同名同姓的文件照样
    登记、照样报警。旧格式索引里存着一条自指条目：报 STALE_INDEX 而不是静默放过，
    要跑的只是 python run_all.py --register 重建一次索引。
    """
    with open(reg_path, encoding="utf-8") as f:
        old = json.load(f)["files"]
    now = build_registry(root, None, exclude_paths=(reg_path,))
    own = os.path.relpath(os.path.abspath(reg_path), os.path.abspath(root)).replace(os.sep, "/")
    problems = []
    for k, v in sorted(old.items()):
        if k not in now:
            if k == own:
                problems.append("STALE_INDEX  " + k + "  (旧格式索引把自己也登记了：跑 run_all.py --register 重建)")
            else:
                problems.append(f"MISSING  {k}")
        elif now[k]["sha256"] != v["sha256"]:
            problems.append(f"CHANGED  {k}  (raw 层禁止修改：请新增版本文件，不要覆盖)")
    for k in sorted(now):
        if k not in old:
            problems.append(f"UNREGISTERED {k}")
    return problems


def require_registered(root: str, reg_path: str) -> None:
    problems = verify_registry(root, reg_path)
    if problems:
        raise RawDataError("raw 层登记校验失败：\n  " + "\n  ".join(problems[:20]) + ("\n  ..." if len(problems) > 20 else ""))
