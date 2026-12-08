#!/usr/bin/env python3
"""Interpreter check shared by ``./MServerSim`` and ``setup.sh``.

This file lives under ``src/bootstrap/`` but is NOT a package module: it is
always executed by absolute path with whichever interpreter is being evaluated,
often before the venv exists and before PYTHONPATH is set. Keep it standalone,
standard-library-only, and never import it from the simulation code in ``src/``.

MServerSim depends on compiled scientific wheels (numpy / scipy / pyarrow).
On Apple Silicon an x86_64 interpreter runs through Rosetta 2, and a venv that
was later rebuilt with a different interpreter can end up with mixed
architectures.  Those failures only surface much later as opaque dlopen errors,
so reject such interpreters at the entry point instead.

Note that x86_64 and arm64 are both 64-bit: the pointer-width check and the
architecture-match check are deliberately separate.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys

SUPPORTED_VERSIONS = ((3, 11), (3, 12))
SKIP_ENV = "MSERVERSIM_SKIP_PYTHON_CHECK"


def _sysctl(name: str) -> str:
    # macOS ships sysctl at a fixed absolute path.  Resolving it through PATH
    # would silently disable the architecture check whenever PATH is trimmed
    # (CI jobs, cron, conda-activated shells), letting an x86_64 interpreter
    # through on Apple Silicon.
    exe = "/usr/sbin/sysctl" if os.path.exists("/usr/sbin/sysctl") else "sysctl"
    try:
        result = subprocess.run(
            [exe, "-n", name],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _problems() -> list[str]:
    problems: list[str] = []
    major, minor = sys.version_info[:2]
    if (major, minor) not in SUPPORTED_VERSIONS:
        problems.append(
            f"Python {major}.{minor} 不受支持（需要 3.11 / 3.12）"
        )
    if sys.maxsize <= 2**32:
        problems.append("仅支持 64 位 Python（当前解释器为 32 位）")
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine != "arm64":
        host_arm64 = _sysctl("hw.optional.arm64") == "1"
        translated = _sysctl("sysctl.proc_translated") == "1"
        if host_arm64 or translated:
            problems.append(
                f"本机是 Apple Silicon，但解释器为 {machine}（经 Rosetta 2 转译）；"
                "numpy / scipy 等编译扩展容易出现架构不匹配"
            )
    return problems


def main() -> int:
    problems = _problems()
    if not problems:
        return 0

    if os.environ.get(SKIP_ENV) == "1":
        print(f"[PythonGuard] 已按 {SKIP_ENV} 跳过检查，但问题仍存在：", file=sys.stderr)
        for item in problems:
            print(f"  - {item}", file=sys.stderr)
        return 0

    print("MServerSim：当前 Python 解释器不合要求：", file=sys.stderr)
    for item in problems:
        print(f"  - {item}", file=sys.stderr)
    print(f"  解释器：{sys.executable}", file=sys.stderr)
    print("使用安装入口重建环境，旧环境将自动备份：", file=sys.stderr)
    print("  ./MServerSim setup", file=sys.stderr)
    print(f"确需沿用旧环境时可临时设置 {SKIP_ENV}=1（不推荐）。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
