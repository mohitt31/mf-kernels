#!/usr/bin/env python3
"""model_v1n.py - model v1 plus NEON within-element terms (track I). model_v1.py is NOT modified.

What v1 lacks for the Apple M4: the within-element x pass on NEON has four lane-broadcast forms
(heldout/within_neon.hpp), and v1's passx_within knows only two (broadcast-from-memory, permute).
v1n charges each form its uops per (line, node) from machines/apple_m4_v1n.yaml (`within_forms`,
sourced there):
    bcast  ld1r                -> one load
    scalar ldr d + fmla v.d[0] -> one load (the by-element FMLA is the FMA itself)
    perm   dup v.d[i]          -> one vector op on the FP/SIMD units, which are also the FMA pipes
    lane   fmla v.2d,...,v.d[i]-> nothing extra (requires fma_by_element at full rate; if the machine
                                   file says fma_by_element: false, lane is charged a dup like perm)
perm and lane load each line once per block. Everything else (port bound, latency bound, ECM L2 term,
the BP1 pass structure, the cross-element contractions) is v1's own code, called unchanged.

The W = 2 mode is mapped onto v1's "avx2" key in memory (v1 maps every W != 8 to "avx2"), exactly as
heldout/predict_heldout.py does for the frozen v1 M4 prediction.

    python3 mfgen/model/model_v1n.py m4 [machine]   # prints the prediction (heldout/predict_m4_v1n.py freezes it)
"""
import copy, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_v1 as v1  # noqa: E402
from model_v0 import load_machine, core_cycles  # noqa: E402

FORMS = ("bcast", "scalar", "perm", "lane")


def load_neon_machine(name="apple_m4_v1n"):
    mach = copy.deepcopy(load_machine(name))
    mach["isa_modes"]["avx2"] = mach["isa_modes"]["neon"]   # in memory only (v1: W != 8 -> "avx2")
    if "within_forms" not in mach:
        raise SystemExit(f"{name}: no within_forms section (model v1n needs apple_m4_v1n.yaml or a copy)")
    return mach


def form_uops(form, mach):
    f = dict(mach["within_forms"][form])
    if form == "lane" and not mach["isa_modes"]["neon"].get("fma_by_element", False):
        f["shuf"] = 1   # no full-rate FMLA by element: the broadcast needs its own dup
    return f


def passx_within_form(W, NQ, ND, KB, form, n_lines, mach):
    """v1.passx_within with the per-(line, node) broadcast cost of `form`; same structure otherwise."""
    mode = v1.mode_of(W)
    f = form_uops(form, mach)
    a = v1.Acc()
    NQB, NDB = v1.padw(NQ, W) // W, v1.padw(ND, W) // W
    nblk = n_lines // KB
    A = KB * NQB
    if f.get("line_loads"):
        a.block(v1.body(load=KB * NDB), 1e9, nblk, mach, mode)
    it = v1.body(fma=KB * NQB, load=NQB + KB * f["load"], shuf=KB * f["shuf"])
    T_i, _, _, _ = core_cycles(it, A, mach, mode)
    lat = mach["latency"]["fma"]
    T_blk = max(ND * T_i, ND * lat if A < 2 * lat else 0.0)
    a.cyc += nblk * T_blk
    a.fma += nblk * ND * KB * NQB
    a.ld += nblk * ND * it["load"]
    a.block(v1.body(store=KB * NQB, other=KB * NQB), 1e9, nblk, mach, mode)
    tl = n_lines - nblk * KB
    if tl:   # line tail: broadcast form in every variant (within_neon.hpp)
        a.block(v1.body(fma=NQB, load=1 + NQB), NQB, tl * ND, mach, mode)
        a.block(v1.body(store=NQB), 1e9, tl, mach, mode)
    return a


def bp1_within_form(W, NQ, ND, KBX, form, QB, KB, mach):
    """v1.bp1_within with the x passes in `form` (y and z passes: v1's contract_fx, unchanged)."""
    mode = v1.mode_of(W)
    NQP, NDP = v1.padw(NQ, W), v1.padw(ND, W)
    NQB = NQP // W
    tot, tl2 = 0.0, 0.0
    steps = [
        (passx_within_form(W, NQ, ND, KBX, form, ND * ND, mach), ND * ND * NDP, ND * ND * NQP),
        (v1.contract_fx(W, NQ, ND, QB, KB, ND, NQB, mach), ND * ND * NQP, ND * NQ * NQP),
        (v1.contract_fx(W, NQ, ND, QB, KB, 1, NQ * NQB, mach), ND * NQ * NQP, NQ * NQ * NQP),
        (v1.contract_fx(W, ND, NQ, QB, KB, 1, NQ * NQB, mach), NQ * NQ * NQP, ND * NQ * NQP),
        (v1.contract_fx(W, ND, NQ, QB, KB, ND, NQB, mach), ND * NQ * NQP, ND * ND * NQP),
        (passx_within_form(W, ND, NQ, KBX, form, ND * ND, mach), ND * ND * NQP, ND * ND * NDP),
    ]
    for a, din, dout in steps:
        t, l2 = v1.ecm_pass(a, (din + dout) * 8, (din + 2 * dout) * 8, mach, mode)
        tot += t; tl2 += l2
    nv = NQ * NQ * NQB
    sc = v1.Acc(); sc.block(v1.body(fma=1, load=2, store=1), 1e9, nv, mach, mode)
    tot += sc.cyc
    return tot, tl2


# configurations measured by heldout/layout_bench_neon.cpp and within_bench_neon.cpp
CROSS_NEON = {"neon_q2k4": (2, 4), "neon_q4k2": (4, 2)}        # contract_fx<2, ..., QB, KB>
WITHIN_KBX = (2, 4)                                             # layout bench: x-pass line blocks
WITHIN_YZ = (4, 2)                                              # layout bench: y/z passes QB, KB
WITHIN_BENCH_KB = (2, 4, 8)                                     # within_bench_neon.cpp
WITHIN_BENCH_LINES = 2048


def within_bench(p, KB, form, mach, W=2):
    nq, nd = p + 2, p + 1
    cyc = passx_within_form(W, nq, nd, KB, form, WITHIN_BENCH_LINES, mach).cyc
    return 2.0 * nq * nd * WITHIN_BENCH_LINES / cyc          # useful FLOP per cycle (bench's "useful")


def layout_bench(p, mach, W=2):
    """useful FLOP per cycle per element (bp1_flops / cycles), per variant name of layout_bench_neon.csv"""
    nq, nd = p + 2, p + 1
    f = v1.bp1_flops(nq, nd)
    out = {}
    for name, (QB, KB) in CROSS_NEON.items():
        out[("cross", name)] = f / v1.bp1_cross(W, nq, nd, QB, KB, mach)[0]
    for form in FORMS:
        for kbx in WITHIN_KBX:
            out[("within", f"neon_{form}_k{kbx}")] = f / bp1_within_form(W, nq, nd, kbx, form, *WITHIN_YZ, mach)[0]
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "m4":
        sys.exit(__doc__)
    sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
    import predict_m4_v1n
    print(predict_m4_v1n.render(sys.argv[2] if len(sys.argv) > 2 else "apple_m4_v1n")[0])
