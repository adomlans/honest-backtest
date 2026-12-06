"""L0 · 原始数据层：哈希登记、只读校验。

raw 层是证据现场。任何未经登记的文件不许进入流水线；任何登记后发生变化的文件必须报警。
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
            if exts and not fn.lower().endswith(tuple(exts)):
                continue
            yield os.path.join(dirpath, fn)


def build_registry(root: str, exts=None) -> dict:
    """返回 {相对路径: {sha256, bytes, mtime_utc}}，路径用 / 分隔以跨平台稳定。"""
    reg = {}
    for path in iter_files(root, exts):
        st = os.stat(path)
        reg[os.path.relpath(path, root).replace(os.sep, "/")] = {
            "sha256": sha256_file(path),
            "bytes": st.st_size,
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
        }
    return reg


def write_registry(root: str, out_path: str, exts=None) -> dict:
    reg = {"_root": os.path.abspath(root), "_built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": build_registry(root, exts)}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False, sort_keys=True)
    return reg


def verify_registry(root: str, reg_path: str) -> list[str]:
    """比对现场与登记。返回问题列表（空=一致）。缺失/新增/内容变更都要报。"""
    with open(reg_path, encoding="utf-8") as f:
        old = json.load(f)["files"]
    now = build_registry(root, None)
    problems = []
    for k, v in sorted(old.items()):
        if k not in now:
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
