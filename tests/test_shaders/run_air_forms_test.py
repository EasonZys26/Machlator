#!/usr/bin/env python3
"""Forms of AIR no game at hand contains, on small modules written here as LLVM IR.

- RUN: built-in functions by their results. One kernel per kind of case, run on this PC's graphics card (gpu_exec.c) and
  compared with the values worked out here. Without a graphics card they are only translated and checked by spirv-val.
- VALID: modules that must translate and pass spirv-val.
- REFUSED: modules the translator must turn down with a reason, instead of handing the driver SPIR-V that is not valid.

    python tests/test_shaders/run_air_forms_test.py
"""
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import run_air_corpus as corpus  # noqa: E402
import toolchain  # noqa: E402
from local_ptr_phi_contract_test import PRELUDE, wrap_bitcode  # noqa: E402

SLOT = 16  # bytes of one argument or result
NAN = math.nan


# --- built-ins by their results ------------------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def rotl(x: int, n: int) -> int:
    n &= 31
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF if n else x


def signed(x: int) -> int:
    return x - (1 << 32) if x >> 31 else x


median = lambda a, b, c: sorted((a, b, c))[1]
fdim = lambda x, y: 0.0 if x <= y else x - y
# (built-in without its type suffix, function, argument sets); every lane of a vector takes the next set.
FLOAT_CASES = [
    ("sinh", math.sinh, [(0.5,), (-1.25,), (2.0,)]), ("fast_sinh", math.sinh, [(0.5,), (-1.25,), (2.0,)]),
    ("cosh", math.cosh, [(0.5,), (-1.25,), (2.0,)]), ("fast_cosh", math.cosh, [(0.5,), (-1.25,), (2.0,)]),
    ("fast_sin", math.sin, [(0.5,), (-1.25,), (2.0,)]), ("fast_cos", math.cos, [(0.5,), (-1.25,), (2.0,)]),
    ("sinpi", lambda x: math.sin(math.pi * math.fmod(x, 2)), [(0.25,), (-0.5,), (101.25,)]),
    ("fast_sinpi", lambda x: math.sin(math.pi * math.fmod(x, 2)), [(0.25,), (1.0,), (-1001.5,)]),
    ("cospi", lambda x: math.cos(math.pi * math.fmod(x, 2)), [(0.25,), (1.0,), (100.75,)]),
    ("fast_cospi", lambda x: math.cos(math.pi * math.fmod(x, 2)), [(0.5,), (-3.0,), (0.125,)]),
    ("tanpi", lambda x: math.tan(math.pi * math.fmod(x, 1)), [(0.25,), (-0.125,), (7.25,)]),
    ("fast_tanpi", lambda x: math.tan(math.pi * math.fmod(x, 1)), [(0.25,), (-0.125,), (7.25,)]),
    ("fmedian3", median, [(1.0, 2.0, 3.0), (3.0, 1.0, 2.0), (2.0, 3.0, -1.0)]),
    ("fast_fmedian3", median, [(1.0, 2.0, 3.0), (3.0, 1.0, 2.0), (5.0, 5.0, -1.0)]),
    ("fdim", fdim, [(3.0, 1.25), (1.0, 2.0), (2.0, 2.0)]),
    ("copysign", math.copysign, [(3.0, -1.0), (-2.5, 4.0), (0.0, -0.0)]),
]
INT_CASES = [  # with signedness in the name; the arguments are the words
    ("min3.s", lambda *a: min(map(signed, a)), [(5, 0xFFFFFFFE, 7), (1, 2, 3), (9, 8, 7)]),
    ("min3.u", min, [(5, 0xFFFFFFFE, 7), (1, 2, 3), (9, 8, 7)]),
    ("max3.s", lambda *a: max(map(signed, a)), [(5, 0xFFFFFFFE, 7), (1, 2, 3), (9, 8, 7)]),
    ("max3.u", max, [(5, 0xFFFFFFFE, 7), (1, 2, 3), (9, 8, 7)]),
    ("median3.s", lambda *a: median(*map(signed, a)), [(5, 0xFFFFFFFE, 7), (3, 1, 2), (0x80000000, 0, 1)]),
    ("median3.u", median, [(5, 0xFFFFFFFE, 7), (3, 1, 2), (0x80000000, 0, 1)]),
    ("mul_hi.s", lambda a, b: signed(a) * signed(b) >> 32, [(0x40000000, 12), (0xFFFFFFFF, 5), (0x80000000, 0x80000000)]),
    ("mul_hi.u", lambda a, b: a * b >> 32, [(0x40000000, 12), (0xFFFFFFFF, 5), (0x80000000, 0x80000000)]),
    ("rotate", rotl, [(0x80000001, 1), (0x12345678, 0), (0x12345678, 40)]),
]


class Kernel:
    """Loads arguments from buffer 0, stores results in buffer 1, a slot each."""

    group_words = ""  # lengths of the threadgroup memory parameters, in words

    def __init__(self):
        self.decls, self.body, self.n = {}, [], 0
        self.globals, self.in_space = "", 1
        self.input, self.want = bytearray(), []  # want: (what, packed kind, values, tolerance)

    def name(self) -> str:
        self.n += 1
        return f"%v{self.n}"

    def load(self, ty: str, raw: bytes) -> str:
        p, v = self.name(), self.name()
        self.body.append(f"  {p} = getelementptr inbounds i8, ptr addrspace({self.in_space}) %in, i64 {len(self.input)}")
        self.body.append(f"  {v} = load {ty}, ptr addrspace({self.in_space}) {p}, align 16")
        self.input += raw.ljust(SLOT, b"\0")
        return v

    def store(self, ty: str, v: str, what: str, fmt: str, values, tol=0.0):
        p = self.name()
        self.body.append(f"  {p} = getelementptr inbounds i8, ptr addrspace(1) %out, i64 {len(self.want) * SLOT}")
        self.body.append(f"  store {ty} {v}, ptr addrspace(1) {p}, align 16")
        self.want.append((what, fmt, list(values), tol))

    def call(self, fn: str, ret: str, args: list, types: list) -> str:
        self.decls[fn] = f"declare {ret} @{fn}({', '.join(types)})"
        r = self.name() if ret != "void" else None
        self.body.append(f"  {r + ' = ' if r else ''}call {ret} @{fn}({', '.join(f'{t} {a}' for t, a in zip(types, args))})")
        return r

    def ir(self) -> str:
        return PRELUDE + self.globals + "\n".join(self.decls.values()) + f'''
define void @k(ptr addrspace({self.in_space}) %in, ptr addrspace(1) %out) {{
entry:
''' + "\n".join(self.body) + r'''
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 IN_SPACE, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
'''.replace("IN_SPACE", str(self.in_space))


def math_kernel(half: bool) -> Kernel:
    k = Kernel()
    ty, sfx, fmt, tol = ("half", "f16", "e", 6e-3) if half else ("float", "f32", "f", 2e-5)
    for name, fn, sets in FLOAT_CASES:
        for lanes in (1, 3):
            t = ty if lanes == 1 else f"<{lanes} x {ty}>"
            args = []
            for a in range(len(sets[0])):
                args.append(k.load(t, struct.pack(f"<{lanes}{fmt}", *(s[a] for s in sets[:lanes]))))
            full = f"air.{name}.{sfx if lanes == 1 else f'v{lanes}{sfx}'}"
            r = k.call(full, t, args, [t] * len(args))
            k.store(t, r, full, fmt, [fn(*s) for s in sets[:lanes]], tol)
    if not half:
        x = k.load("float", struct.pack("<f", 0.75))
        for fn in ("air.sincos.f32", "air.fast_sincos.f32"):
            cell = k.name()
            k.body.insert(0, f"  {cell} = alloca float, align 4")
            s = k.call(fn, "float", [x, cell], ["float", "ptr"])
            c = k.name()
            k.body.append(f"  {c} = load float, ptr {cell}, align 4")
            k.store("float", s, fn + " sine", "f", [math.sin(0.75)], tol)
            k.store("float", c, fn + " cosine", "f", [math.cos(0.75)], tol)
    return k


def int_kernel() -> Kernel:
    k = Kernel()
    for name, fn, sets in INT_CASES:
        for lanes in (1, 3):
            t = "i32" if lanes == 1 else f"<{lanes} x i32>"
            args = [k.load(t, struct.pack(f"<{lanes}I", *(s[a] for s in sets[:lanes]))) for a in range(len(sets[0]))]
            full = f"air.{name}.{'i32' if lanes == 1 else f'v{lanes}i32'}"
            r = k.call(full, t, args, [t] * len(args))
            k.store(t, r, full, "I", [fn(*s) & 0xFFFFFFFF for s in sets[:lanes]])
    # A half array filled with a byte that is not zero.
    k.body.insert(0, "  %cells = alloca [4 x half], align 2")
    k.call("llvm.memset.p0.i64", "void", ["%cells", "60", "8", "false"], ["ptr", "i8", "i64", "i1"])
    k.body.append("  %cell3 = getelementptr inbounds [4 x half], ptr %cells, i64 0, i64 3")
    k.body.append("  %h3 = load half, ptr %cell3, align 2")
    k.store("half", "%h3", "memset of a half array", "H", [0x3C3C])
    # Reductions over a SIMD-group of lanes that all hold the same.
    v = k.load("<4 x float>", struct.pack("<4f", -3.0, 5.0, -0.5, 2.0))
    for op in ("min", "max"):
        fn = f"air.simd_{op}.v4f32"
        k.store("<4 x float>", k.call(fn, "<4 x float>", [v], ["<4 x float>"]), fn, "f", [-3.0, 5.0, -0.5, 2.0])
    return k


def memory_kernel() -> Kernel:
    """Constants of the module, blocks laid out in another order than they run, and a copy of a constant buffer."""
    k = Kernel()
    k.in_space = 2
    k.globals = '''
%P = type { float, float }
%T = type { %P, [4 x float] }
@one_number = internal addrspace(2) constant i32 77, align 4
@one_half = internal addrspace(2) constant half 0xH3C3C, align 2
@table = internal addrspace(2) constant [4 x i32] [i32 11, i32 22, i32 33, i32 44], align 4
'''
    k.input += struct.pack("<8f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0)
    k.body += '''
  %copy = alloca %T, align 4
  %n = load i32, ptr addrspace(2) @one_number, align 4
  %h = load half, ptr addrspace(2) @one_half, align 2
  %t2 = load i32, ptr addrspace(2) getelementptr inbounds ([4 x i32], ptr addrspace(2) @table, i64 0, inrange i64 2), align 4
  ; the copy's first float is the buffer's second: not the same as the buffer
  %from = getelementptr inbounds %T, ptr addrspace(2) %in, i64 0, i32 0
  %pair = load %P, ptr addrspace(2) %from, align 4
  %second = extractvalue %P %pair, 1
  %to = getelementptr inbounds %T, ptr %copy, i64 0, i32 0
  store float %second, ptr %to, align 4
  %back = load float, ptr %to, align 4
  %x = load float, ptr addrspace(2) %in, align 4
  ; a whole struct with an array in it, from the buffer to the end of the results: floats 5 and 6 are its array's last two
  %all = load %T, ptr addrspace(2) %in, align 4
  %room = getelementptr inbounds i8, ptr addrspace(1) %out, i64 SPARE
  store %T %all, ptr addrspace(1) %room, align 4
  %there = getelementptr inbounds i8, ptr addrspace(1) %room, i64 16
  %fifth = load float, ptr addrspace(1) %there, align 4
  %go = fcmp oeq float %x, 1.0
  br i1 %go, label %late, label %early
early:
  %e = phi i32 [ 100, %entry ], [ %l, %late ]
  br label %end
late:
  %l = add i32 %n, 3
  br label %early
end:'''.splitlines()
    k.store("i32", "%n", "a global of one number", "I", [77])
    k.store("half", "%h", "a global of one half", "H", [0x3C3C])
    k.store("i32", "%t2", "a constant address with inrange", "I", [33])
    k.store("float", "%back", "a member of a loaded struct, stored elsewhere", "f", [2.0])
    k.store("float", "%fifth", "a struct with an array, loaded and stored whole", "f", [5.0])
    k.store("i32", "%e", "blocks in another order", "I", [80])
    k.body = [line.replace("SPARE", str(len(k.want) * SLOT)) for line in k.body]  # behind the results
    return k


def static_init_kernel() -> Kernel:
    """Globals filled before the kernel runs, which the translator works out itself: the ends of integers, NaN."""
    k = Kernel()
    cases = [("sdiv i32 %m, %n", 0x80000000), ("srem i32 %m, %n", 0), ("sdiv i32 %s, %n", 0xFFFFFFF9),
             ("fptosi float %big to i32", 0x7FFFFFFF), ("fptosi float %low to i32", 0x80000000),
             ("fptosi float %nan to i32", 0), ("fptosi float %f to i32", 0xFFFFFFFE), ("fptoui float %big to i32", 0xFFFFFFFF),
             ("fptoui float %low to i32", 0), ("fptoui float %nan to i32", 0), ("fptoui float %g to i32", 3000000000)]
    given = [("m", "i32", "-2147483648"), ("n", "i32", "-1"), ("s", "i32", "7"), ("big", "float", "0x4415AF1D80000000"),
             ("low", "float", "0xC415AF1D80000000"), ("nan", "float", "0x7FF8000000000000"), ("f", "float", "-2.5"),
             ("g", "float", "3.0e9")]
    k.globals = "".join(f"@c_{n} = internal addrspace(2) constant {t} {v}, align 4\n" for n, t, v in given)
    k.globals += "".join(f"@g{i} = internal addrspace(2) global i32 5, align 4\n" for i in range(len(cases)))
    k.globals += '@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @init, ptr null }]\n'
    k.globals += 'define internal void @init() section "air.static_init" {\n'
    k.globals += "".join(f"  %{n} = load {t}, ptr addrspace(2) @c_{n}, align 4\n" for n, t, _ in given)
    k.globals += "".join(f"  %r{i} = {op}\n  store i32 %r{i}, ptr addrspace(2) @g{i}, align 4\n" for i, (op, _) in enumerate(cases))
    k.globals += "  ret void\n}\n"
    for i, (op, want) in enumerate(cases):
        v = k.name()
        k.body.append(f"  {v} = load i32, ptr addrspace(2) @g{i}, align 4")
        k.store("i32", v, "before the start: " + op, "I", [want])
    return k


def atomic64_kernel() -> Kernel:
    """atomic_max / atomic_min of a device atomic_ulong: they return nothing, the cell shows what they did."""
    k = Kernel()
    big, small = 0x9000000000000001, 0x00000001FFFFFFFF  # the halves of each compare the other way round
    k.input += struct.pack("<4Q", big, small, big, small)
    for i, (op, start, want) in enumerate([("max.u", small, big), ("max.u", big, big), ("min.u", big, small), ("min.u", small, small)]):
        given = big if op == "max.u" else small
        cell, p, v = k.name(), k.name(), k.name()
        k.body += [f"  {cell} = getelementptr inbounds i8, ptr addrspace(1) %out, i64 {i * SLOT}",
                   f"  store i64 {start - (1 << 64) if start >> 63 else start}, ptr addrspace(1) {cell}, align 8",
                   f"  {p} = getelementptr inbounds i8, ptr addrspace(1) %in, i64 {0 if given == big else 8}",
                   f"  {v} = load i64, ptr addrspace(1) {p}, align 8"]
        k.call(f"air.atomic.global.{op}.i64", "void", [cell, v, "0", "2", "true"], ["ptr addrspace(1)", "i64", "i32", "i32", "i1"])
        k.want.append((f"atomic {op} of 64 bits", "Q", [want], 0.0))
    return k


class GroupArgument(Kernel):
    """`threadgroup Rec* tg [[threadgroup(0)]]` beside a device buffer 0, as SPIRV-Cross writes a hull kernel's gl_in: each
    thread leaves a record there, and after the barrier reads its neighbour's, the first one, and buffer 0, which nobody wrote."""

    group_words = "256"  # setThreadgroupMemoryLength: 32 records of 32 bytes

    def __init__(self):
        super().__init__()
        self.input += struct.pack("<4I", 0xCAFE, 1, 2, 3)
        for i in range(32):
            self.want.append((f"thread {i}: its neighbour's record, the first one, buffer 0", "I", [(i + 1) % 32 * 3 + 7, 7, 0xCAFE, i], 0.0))

    def ir(self) -> str:
        return PRELUDE + r"""
%Rec = type { <4 x float>, i32, [12 x i8] }
declare void @air.wg.barrier(i32, i32)
define void @k(ptr addrspace(1) %in, ptr addrspace(1) %out, ptr addrspace(3) %tg, i32 %id) {
entry:
  %i = zext i32 %id to i64
  %f = uitofp i32 %id to float
  %v = insertelement <4 x float> zeroinitializer, float %f, i64 0
  %pv = getelementptr inbounds %Rec, ptr addrspace(3) %tg, i64 %i, i32 0
  store <4 x float> %v, ptr addrspace(3) %pv, align 16
  %n3 = mul i32 %id, 3
  %n = add i32 %n3, 7
  %pn = getelementptr inbounds %Rec, ptr addrspace(3) %tg, i64 %i, i32 1
  store i32 %n, ptr addrspace(3) %pn, align 16
  call void @air.wg.barrier(i32 2, i32 1)
  %j1 = add i32 %id, 1
  %j = and i32 %j1, 31
  %jw = zext i32 %j to i64
  %pj = getelementptr inbounds %Rec, ptr addrspace(3) %tg, i64 %jw, i32 1
  %a = load i32, ptr addrspace(3) %pj, align 16
  %p0 = getelementptr inbounds %Rec, ptr addrspace(3) %tg, i64 0, i32 1
  %b = load i32, ptr addrspace(3) %p0, align 16
  %c = load i32, ptr addrspace(1) %in, align 4
  %whole = load <4 x float>, ptr addrspace(3) %tg, align 16
  %w0 = extractelement <4 x float> %whole, i64 0
  %z = fptoui float %w0 to i32
  %d = add i32 %z, %id
  %r0 = insertelement <4 x i32> undef, i32 %a, i64 0
  %r1 = insertelement <4 x i32> %r0, i32 %b, i64 1
  %r2 = insertelement <4 x i32> %r1, i32 %c, i64 2
  %r3 = insertelement <4 x i32> %r2, i32 %d, i64 3
  %po = getelementptr inbounds <4 x i32>, ptr addrspace(1) %out, i64 %i
  store <4 x i32> %r3, ptr addrspace(1) %po, align 16
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"Rec", !"air.arg_name", !"tg"}
!6 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
"""

RUN = {"math_float": math_kernel(False), "math_half": math_kernel(True), "integers": int_kernel(), "memory": memory_kernel(),
       "static_init": static_init_kernel(), "atomics_64": atomic64_kernel(), "group_argument": GroupArgument()}

# --- modules that must be valid / refused --------------------------------------------------------------------------
BUF = r'''
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
'''


def kernel(body: str, decls: str = "") -> str:
    return PRELUDE + decls + "\ndefine void @k(ptr addrspace(1) %b) {\n" + body + "\n}\n" + BUF


HALF_DERIVATIVES = PRELUDE + r'''
declare half @air.dfdx.f16(half)
declare <2 x half> @air.dfdy.v2f16(<2 x half>)
declare <4 x half> @air.fwidth.v4f16(<4 x half>)
define <4 x half> @f(<4 x float> %p) {
entry:
  %h = fptrunc <4 x float> %p to <4 x half>
  %x = extractelement <4 x half> %h, i64 0
  %xy = shufflevector <4 x half> %h, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %dx = call half @air.dfdx.f16(half %x)
  %dy = call <2 x half> @air.dfdy.v2f16(<2 x half> %xy)
  %w = call <4 x half> @air.fwidth.v4f16(<4 x half> %h)
  %y = extractelement <2 x half> %dy, i64 1
  %a = insertelement <4 x half> %w, half %dx, i64 0
  %c = insertelement <4 x half> %a, half %y, i64 1
  ret <4 x half> %c
}
!air.fragment = !{!0}
!0 = !{ptr @f, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!3 = !{!4}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
'''

def tex(i: int, slot: int, access: str, name: str) -> str:
    return (f'!{{i32 {i}, !"air.texture", !"air.location_index", i32 {slot}, i32 1, !"air.{access}", !"air.arg_type_name", '
            f'!"{name}", !"air.arg_name", !"t{i}"}}')


def tex_kernel(args: str, body: str, decls: str, metas: list) -> str:
    refs = ", ".join(f"!{4 + i}" for i in range(len(metas)))
    return (PRELUDE + "%tex = type opaque\n" + decls + f"\ndefine void @k({args}) {{\nentry:\n" + body + "\n  ret void\n}\n"
            + f"!air.kernel = !{{!0}}\n!0 = !{{ptr @k, !1, !2}}\n!1 = !{{}}\n!2 = !{{{refs}}}\n"
            + "\n".join(f"!{4 + i} = {m}" for i, m in enumerate(metas)) + "\n")


# Places given as ushort3, and texels of 16-bit integers.
SHORT_TEXELS = tex_kernel(
    "ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, <3 x i16> %at", '''
  %r = call { <4 x i16>, i8 } @air.read_texture_3d.i16.u.v4i16(ptr addrspace(1) %a, <3 x i16> %at, i32 0, i32 1)
  %v = extractvalue { <4 x i16>, i8 } %r, 0
  %at2 = shufflevector <3 x i16> %at, <3 x i16> undef, <2 x i32> <i32 0, i32 1>
  %s = call { <4 x i16>, i8 } @air.read_texture_2d.i16.u.v4i16(ptr addrspace(1) %c, <2 x i16> %at2, i32 0, i32 1)
  %w = extractvalue { <4 x i16>, i8 } %s, 0
  %sum = add <4 x i16> %v, %w
  call void @air.write_texture_3d.i16.u.v4i16(ptr addrspace(1) %b, <3 x i16> %at, <4 x i16> %sum, i32 0, i32 2)''', '''
declare { <4 x i16>, i8 } @air.read_texture_3d.i16.u.v4i16(ptr addrspace(1), <3 x i16>, i32, i32)
declare { <4 x i16>, i8 } @air.read_texture_2d.i16.u.v4i16(ptr addrspace(1), <2 x i16>, i32, i32)
declare void @air.write_texture_3d.i16.u.v4i16(ptr addrspace(1), <3 x i16>, <4 x i16>, i32, i32)''',
    [tex(0, 0, "read", "texture3d<ushort, read>"), tex(1, 1, "write", "texture3d<ushort, write>"),
     tex(2, 2, "read", "texture2d<ushort, read>"),
     '!{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"ushort3", !"air.arg_name", !"at"}'])

COMPARE_GRAD = PRELUDE + r'''
declare { float, i8 } @air.sample_compare_depth_2d_grad.f32(ptr addrspace(1), ptr addrspace(2), i32, <2 x float>, float, <2 x float>, <2 x float>, float, i1, <2 x i32>, i32)
define <4 x float> @f(<4 x float> %p, ptr addrspace(1) %t, ptr addrspace(2) %s) {
entry:
  %xy = shufflevector <4 x float> %p, <4 x float> undef, <2 x i32> <i32 0, i32 1>
  %r = call { float, i8 } @air.sample_compare_depth_2d_grad.f32(ptr addrspace(1) %t, ptr addrspace(2) %s, i32 1, <2 x float> %xy, float 5.0e-1, <2 x float> %xy, <2 x float> %xy, float 0.0, i1 true, <2 x i32> <i32 1, i32 0>, i32 0)
  %v = extractvalue { float, i8 } %r, 0
  %o = insertelement <4 x float> zeroinitializer, float %v, i64 0
  ret <4 x float> %o
}
!air.fragment = !{!0}
!0 = !{ptr @f, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
!5 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>", !"air.arg_name", !"t"}
!6 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}
'''

LOCAL_NULL = '''entry:
  %v = alloca [4 x i32], align 4
  %i = load i32, ptr addrspace(1) %b, align 4
  %j = and i32 %i, 3
  %p = getelementptr inbounds [4 x i32], ptr %v, i64 0, i32 %j
  store i32 %i, ptr %p, align 4
  %c = icmp ne ptr %p, null
  %z = zext i1 %c to i32
  store i32 %z, ptr addrspace(1) %b, align 4
  ret void'''

# What a library built with -g has: calls whose arguments are metadata.
DEBUG_CALLS = kernel('''entry:
  %i = load i32, ptr addrspace(1) %b, align 4
  call void @llvm.dbg.value(metadata i32 %i, metadata !13, metadata !DIExpression()), !dbg !14
  call void @llvm.experimental.noalias.scope.decl(metadata !20)
  %j = add i32 %i, 1
  store i32 %j, ptr addrspace(1) %b, align 4
  ret void''', '''
declare void @llvm.dbg.value(metadata, metadata, metadata)
declare void @llvm.experimental.noalias.scope.decl(metadata)''').replace("%b) {", "%b) !dbg !12 {") + '''
!llvm.dbg.cu = !{!10}
!llvm.module.flags = !{!15}
!10 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !11, emissionKind: FullDebug)
!11 = !DIFile(filename: "k.metal", directory: "/")
!12 = distinct !DISubprogram(name: "k", scope: !11, file: !11, line: 1, type: !16, unit: !10, spFlags: DISPFlagDefinition)
!13 = !DILocalVariable(name: "i", scope: !12, file: !11, line: 2, type: !18)
!14 = !DILocation(line: 2, scope: !12)
!15 = !{i32 2, !"Debug Info Version", i32 3}
!16 = !DISubroutineType(types: !17)
!17 = !{null}
!18 = !DIBasicType(name: "uint", size: 32, encoding: DW_ATE_unsigned)
!20 = !{!21}
!21 = distinct !{!21, !22}
!22 = distinct !{!22}
'''

VALID = {
    "half_derivatives": ("fs", HALF_DERIVATIVES),
    "short_texels": ("cs", SHORT_TEXELS),
    "compare_grad": ("fs", COMPARE_GRAD),
    "local_against_null": ("cs", kernel(LOCAL_NULL)),
    "debug_calls": ("cs", DEBUG_CALLS),
}
REFUSED = {
    "two_ways_into_a_loop": ("cs", kernel('''entry:
  %a = load i32, ptr addrspace(1) %b, align 4
  %c = icmp eq i32 %a, 0
  br i1 %c, label %one, label %two
one:
  store i32 1, ptr addrspace(1) %b, align 4
  br label %two
two:
  %d = load i32, ptr addrspace(1) %b, align 4
  %e = icmp eq i32 %d, 5
  br i1 %e, label %out, label %one
out:
  ret void''')),
    "address_of_a_local": ("cs", kernel('''entry:
  %v = alloca [4 x i32], align 4
  %i = ptrtoint ptr %v to i64
  %j = trunc i64 %i to i32
  store i32 %j, ptr addrspace(1) %b, align 4
  ret void''')),
    "atomicrmw_i64_threadgroup": ("cs", kernel(
        "  %r = atomicrmw umax ptr addrspace(3) @cell, i64 1 monotonic\n  ret void",
        "@cell = internal addrspace(3) global i64 undef, align 8\n")),
    "atomicrmw_i16": ("cs", kernel("  %r = atomicrmw add ptr addrspace(1) %b, i16 1 monotonic\n  ret void")),
}


def translate(work: Path, modules: dict) -> tuple[dict, Path]:
    """Every module through the translator: {case: (translated, reason)} and the folder of the SPIR-V."""
    llvm_as = toolchain.find().ndk_tool("llvm-as")
    in_dir, out_dir = work / "in", work / "out"
    for d in (in_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            old.unlink()
    for case, (stage, ir) in modules.items():
        ll, bc = work / f"{case}.ll", work / f"{case}.bc"
        ll.write_text(ir, encoding="utf-8")
        subprocess.run([str(llvm_as), str(ll), "-o", str(bc)], check=True)
        (in_dir / f"0000_{stage}_{case}_{stage}_abcdef0123456789.air.bc").write_bytes(wrap_bitcode(bc.read_bytes()))
    res = subprocess.run([str(corpus.build()), str(in_dir), str(out_dir)], capture_output=True, text=True)
    lines = {x.split("\t")[0]: x.split("\t") for x in res.stdout.splitlines() if "\t" in x}
    got = {}
    for case, (stage, _) in modules.items():
        parts = lines.get(f"0000_{stage}_{case}_{stage}_abcdef0123456789.air.bc", [])
        got[case] = (len(parts) > 2 and parts[2] == "ok", parts[3] if len(parts) > 3 else res.stderr[-300:])
    return got, out_dir


def gpu_exec(work: Path):
    """gpu_exec.c built for this PC, None where that cannot be."""
    src = HERE / "gpu_exec.c"
    if sys.platform != "win32" or not src.exists():
        return None
    sysroot = Path(toolchain.find().ndk_tool("llvm-as")).parents[1] / "sysroot" / "usr" / "include"
    inc = work / "include"
    for name in ("vulkan", "vk_video"):  # by themselves: the rest of that folder is Android's C library
        (inc / name).mkdir(parents=True, exist_ok=True)
        for h in (sysroot / name).glob("*.h"):
            (inc / name / h.name).write_bytes(h.read_bytes())
    exe = work / "gpu_exec.exe"
    subprocess.run(["zig", "cc", "-target", "x86_64-windows-gnu", "-O1", "-w", "-I", str(inc), str(src), "-o", str(exe)], check=True)
    return exe


def run_kernel(exe: Path, work: Path, spv: Path, k: Kernel) -> list:
    out_at = 4096 + (len(k.input) + 4095 & ~4095)
    image = (bytes(4096) + bytes(k.input)).ljust(out_at, b"\0") + bytes(len(k.want) * SLOT)
    (work / "mem.bin").write_bytes(image)
    r = subprocess.run([str(exe), str(spv), "32", "1", str(work / "mem.bin"), str(work / "out.bin"), "4096", str(out_at)],
                       capture_output=True, text=True, timeout=60, env={**os.environ, "WAVE": "32", "GROUP_WORDS": k.group_words})
    if r.returncode == 3:
        return None
    if r.returncode:
        return [f"the run failed ({r.returncode}) {r.stderr.strip()}"]
    out, bad = (work / "out.bin").read_bytes()[out_at:], []
    for i, (what, fmt, want, tol) in enumerate(k.want):
        have = struct.unpack_from(f"<{len(want)}{fmt}", out, i * SLOT)
        ok = all(h == w if fmt in "IH" else abs(h - w) <= tol * max(1.0, abs(w)) and math.copysign(1, h) == math.copysign(1, w)
                 or abs(w) < 1e-6 and abs(h) < 1e-2 and "copysign" not in what for h, w in zip(have, want))
        if not ok:
            bad.append(f"{what}: {have}, expected {want}")
    return bad


def main() -> int:
    val = corpus.find_spirv_val()
    work = corpus.WORK / "air_forms"
    modules = {**{c: ("cs", k.ir()) for c, k in RUN.items()}, **VALID, **REFUSED}
    got, out_dir = translate(work, modules)
    exe, bad, ran = gpu_exec(work), [], 0
    for case, (stage, _) in modules.items():
        ok, reason = got[case]
        if case in REFUSED:
            if ok:
                bad.append(f"{case}: translated, but it has no valid SPIR-V")
            continue
        if not ok:
            bad.append(f"{case}: translation failed: {reason}")
            continue
        spv = out_dir / f"0000_{stage}_{case}_{stage}_abcdef0123456789.spv"
        chk = subprocess.run([str(val), "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
        if chk.returncode:
            bad.append(f"{case}: invalid SPIR-V: {(chk.stderr or chk.stdout).strip()}")
        elif case in RUN and exe:
            wrong = run_kernel(exe, work, spv, RUN[case])
            if wrong is None:
                exe = None
            else:
                ran += len(RUN[case].want)
                bad += [f"{case}: {w}" for w in wrong]
    for b in bad:
        print("FAILED", b)
    print(f"AIR forms: {len(modules)} modules, {ran} results compared{'' if exe else ' (no graphics card or gpu_exec.c: not run)'}: "
          + ("FAILED" if bad else "PASSED"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
