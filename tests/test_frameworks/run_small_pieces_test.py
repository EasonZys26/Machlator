#!/usr/bin/env python3
"""Tests of small native pieces that need no phone, each a program of its own, built with zig c++ and run on this PC:
jni_text_test.cpp (android-app/src/main/cpp/jni_text.hpp), callback_gate_test.cpp (runtime/frameworks/callback_gate.hpp).

    python tests/test_frameworks/run_small_pieces_test.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "small_pieces_test"
TESTS = ["jni_text_test.cpp", "callback_gate_test.cpp", "image_decode_test.cpp"]


def main() -> int:
    zig = shutil.which("zig")
    if not zig:
        raise SystemExit("zig not found")
    WORK.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name in TESTS:
        exe = WORK / (Path(name).stem + (".exe" if sys.platform == "win32" else ""))
        subprocess.run([zig, "c++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-I", str(ROOT / "runtime"),
                        "-I", str(ROOT / "android-app" / "src" / "main" / "cpp"),
                        str(ROOT / "tests" / "test_frameworks" / name), "-o", str(exe)], check=True)
        failed += subprocess.run([str(exe)]).returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
