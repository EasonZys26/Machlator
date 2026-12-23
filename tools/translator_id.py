#!/usr/bin/env python3
"""The number of the AIR -> SPIR-V translator that is compiled into metal_shaders.cpp (MLR_TRANSLATOR_ID): the shader
cache keeps it and empties itself when it changes. One rule for tools/build_apk.py, linux/build_linux.py and
android-app/CMakeLists.txt, which runs this file:

    python3 tools/translator_id.py        prints 16 hex digits
    python3 tools/translator_id.py mesh   the number of the parts for mesh and object functions alone

Those parts (files with "mesh" in their name, lines between "// MLR_MESH_BEGIN" and "// MLR_MESH_END" in the others) do not
count in the first number: they must not change what the other stages get, so a change there need not empty the shader cache
of games without mesh shaders. Their own number (MLR_MESH_TRANSLATOR_ID) is in the cache keys of mesh and object functions.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

METAL = Path(__file__).resolve().parents[1] / "runtime" / "graphics" / "metal"


def split_mesh(text: bytes, name: str) -> tuple[bytes, bytes]:
    """The lines outside and inside the MLR_MESH marks (the marks belong to the inside)."""
    out, mesh, inside = [], [], False
    for line in text.splitlines(keepends=True):
        mark = line.strip()
        if mark in (b"// MLR_MESH_BEGIN", b"// MLR_MESH_END") and inside == (mark == b"// MLR_MESH_BEGIN"):
            raise ValueError(f"{name}: MLR_MESH marks do not pair")
        inside = inside or mark == b"// MLR_MESH_BEGIN"
        (mesh if inside else out).append(line)
        inside = inside and mark != b"// MLR_MESH_END"
    if inside:
        raise ValueError(f"{name}: MLR_MESH_BEGIN without an end")
    return b"".join(out), b"".join(mesh)


def translator_ids() -> tuple[str, str]:
    """(translator_id, mesh_translator_id), 16 hex digits each: SHA-256 of the AIR -> SPIR-V translator sources
    (runtime/graphics/metal, everything but the metal_runtime* files), line endings normalised."""
    h, m = hashlib.sha256(), hashlib.sha256()
    for p in sorted(METAL.iterdir()):
        if p.is_file() and p.suffix in (".cpp", ".hpp", ".inl", ".h") and not p.name.startswith("metal_runtime"):
            text = p.read_bytes().replace(b"\r\n", b"\n")
            general, mesh = (b"", text) if "mesh" in p.name else split_mesh(text, p.name)
            if "mesh" not in p.name:
                h.update(p.name.encode())
                h.update(general)
            if mesh:
                m.update(p.name.encode())
                m.update(mesh)
    return h.hexdigest()[:16], m.hexdigest()[:16]


def translator_id() -> str:
    return translator_ids()[0]


def mesh_translator_id() -> str:
    return translator_ids()[1]


if __name__ == "__main__":
    print(mesh_translator_id() if sys.argv[1:] == ["mesh"] else translator_id())
