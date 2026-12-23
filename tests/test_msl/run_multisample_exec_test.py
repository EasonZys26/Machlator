#!/usr/bin/env python3
"""Draws into a target with four samples a pixel and compares every sample with the value computed here.

exec_ms/multisample.metal, compiled from source by the MSL compiler: a fragment function that runs once a sample
([[sample_id]], get_sample_position), a kernel that reads single samples of a colour and a depth texture and asks for their
number. test_shaders/ms_exec.c draws and resolves the way the Metal runtime does: the colour inside the pass and by
vkCmdResolveImage, the depth by an empty pass that keeps sample 0.

The modules come from msl_bench (run_msl_bench.py builds it). They are executed on Mesa's software driver inside WSL (gcc,
libvulkan-dev, mesa-vulkan-drivers); says so and passes when there is no WSL.

    python tests/test_msl/run_multisample_exec_test.py
"""

import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent / "exec_ms"
WORK = ROOT / "work" / "msl_bench"
SIZE = 16
SAMPLES = [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)]  # the standard places, Metal's too


def wsl(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(["wsl", "-e", "bash", "-c", command], capture_output=True, text=True, errors="replace", timeout=80)


def posix(path: Path) -> str:
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


def main() -> int:
    if not shutil.which("wsl"):
        print("no WSL here: not run")
        return 0
    r = subprocess.run([sys.executable, "-I", str(SRC.parent / "run_msl_bench.py"), str(SRC)], capture_output=True, text=True, errors="replace")
    spv = [WORK / "spv" / f"multisample.{n}@none.spv" for n in ("ms_vertex", "ms_fragment", "ms_read")]
    if r.returncode or not all(p.exists() for p in spv):
        print(r.stdout + r.stderr)
        return 1
    exe = f"/tmp/machlator_ms_exec_{zlib.crc32(str(ROOT).encode()):08x}"  # one per tree: they run side by side
    r = wsl(f"cc -O1 -o {exe} '{posix(ROOT)}/tests/test_shaders/ms_exec.c' -lvulkan")
    if r.returncode:
        print(r.stderr)
        return 1
    out = WORK / "multisample.bin"
    out.unlink(missing_ok=True)
    icd = "VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1)"
    r = wsl(f"{icd} {exe} " + " ".join(f"'{posix(p)}'" for p in spv + [out]))
    if r.returncode or not out.exists():
        print(f"failed ({r.returncode})\n{r.stderr}")
        return 1

    pixels = SIZE * SIZE
    data = struct.unpack(f"<{pixels * 25}f", out.read_bytes())
    read, in_pass, by_command, depth = data[:pixels * 16], data[pixels * 16:pixels * 20], data[pixels * 20:pixels * 24], data[pixels * 24:]
    bad, edge = 0, 0

    def check(what: str, got, want, slack: float) -> None:
        nonlocal bad
        if any(abs(g - w) > slack for g, w in zip(got, want, strict=True)):
            bad += 1
            if bad <= 12:
                print(f"{what}: {[round(v, 5) for v in got]}, not {[round(v, 5) for v in want]}")

    for y in range(SIZE):
        for x in range(SIZE):
            colors, depths = [], []
            for s, (sx, sy) in enumerate(SAMPLES):
                inside = x + sx < y + sy  # the triangle: from the upper left corner to the lower right one, below the line
                colors.append((s + 1.0, sx, sy, 1.0) if inside else (0.0, 0.0, 0.0, 0.0))
                depths.append(0.25 + 0.25 * (x + sx) / SIZE + 0.5 * (SIZE - y - sy) / SIZE if inside else 1.0)
            edge += 0 < sum(c[3] for c in colors) < 4
            at, o = y * SIZE + x, (y * SIZE + x) * 16
            check(f"({x}, {y}) the samples", read[o:o + 4], [c[0] for c in colors], 0)
            check(f"({x}, {y}) their places", read[o + 4:o + 8], [c[1] + c[2] * 16 for c in colors], 1e-5)
            check(f"({x}, {y}) their depths", read[o + 8:o + 12], depths, 1e-3)
            check(f"({x}, {y}) covered, samples, size", read[o + 12:o + 16], [sum(c[3] for c in colors), 4, SIZE * 1000 + SIZE, 4], 0)
            mean = [sum(c[k] for c in colors) / 4 for k in range(4)]
            check(f"({x}, {y}) resolved by the pass", in_pass[at * 4:at * 4 + 4], mean, 1e-5)
            check(f"({x}, {y}) resolved by the command", by_command[at * 4:at * 4 + 4], mean, 1e-5)
            check(f"({x}, {y}) resolved depth", depth[at:at + 1], depths[:1], 1e-3)
    if edge != SIZE:
        bad += 1
        print(f"{edge} pixels covered in part, not {SIZE}")
    print(f"{pixels} pixels of 4 samples, {edge} covered in part: " + ("FAILED" if bad else "PASSED"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
