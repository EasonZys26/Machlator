#!/usr/bin/env python3
"""The number of the AIR -> SPIR-V translator that is compiled into metal_shaders.cpp (MLR_TRANSLATOR_ID): the shader
cache keeps it and empties itself when it changes. One rule for tools/build_apk.py, linux/build_linux.py and
android-app/CMakeLists.txt, which runs this file:

    python3 tools/translator_id.py        prints 16 hex digits
"""

from __future__ import annotations

import hashlib
from pathlib import Path

METAL = Path(__file__).resolve().parents[1] / "runtime" / "graphics" / "metal"


def translator_id() -> str:
    """16 hex digits: SHA-256 of the AIR -> SPIR-V translator sources (runtime/graphics/metal, everything but the
    metal_runtime* files), line endings normalised."""
    h = hashlib.sha256()
    for p in sorted(METAL.iterdir()):
        if p.is_file() and p.suffix in (".cpp", ".hpp", ".inl", ".h") and not p.name.startswith("metal_runtime"):
            h.update(p.name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print(translator_id())
