#!/usr/bin/env python3
"""mfgen2.py - mf-gen selection over template AND emitted kernels, scored by model v2.

For every shape (p = 1..8, both orientations) and value/derivative:
  candidates = template tiles that fit the register file (mfgen.candidates)
             + the kernels emit.py wrote for W = 4
  cost       = model v2 on the operator's real pass geometries; where a candidate's
               compiled main body has been audited (model_v2.py calibrate --with-gen),
               its audited counts replace the source-derived ones
  pick       = cheapest, ties (within 1%) broken by fewer live registers, then
               template before emitted (the emitted kernel must earn its place)
Emits mfgen/kernels/gen/mfgen_auto2_W4.hpp (MidFn dispatch, like mfgen_auto_W4.hpp).
No timing runs.

    python3 mfgen/gen/mfgen2.py --machine dev_goldencove --compiler clang++
"""
import argparse, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import emit  # noqa: E402
import mfgen  # noqa: E402
import model_v2 as v2  # noqa: E402
from model_v0 import load_machine  # noqa: E402

W = 4


def passes_for(R_out, C):
    if R_out > C:
        nq, nd = R_out, C
        return mfgen.op_passes(nq, nd)
    nq, nd = C, R_out
    return [(nd, nq, 1, nq * nq), (nd, nq, nd, nq), (nd, nq, nd * nd, 1)]


def cost_split(W, NQ, ND, QB, KB, n_out, n_in, mach, rows):
    """Even-odd with X and Y in two passes: v1's kernel time with its main body replaced by the
    two audited pass bodies (X: (HD+od)*QB*KB FMAs, Y: HD*QB*KB). Uncalibrated -> v1 cost."""
    mode = v2.v1.mode_of(W)
    base = v2.v1.contract_eo_fx(W, NQ, ND, QB, KB, n_out, n_in, False, mach).cyc
    if not rows:
        return base, False
    HD, od, HQ = ND // 2, ND % 2, NQ // 2
    tx = v2.audited_body_cycles(rows, (HD + od) * QB * KB, mach, mode)
    ty = v2.audited_body_cycles(rows, HD * QB * KB, mach, mode) if HD else 0.0
    if tx is None or ty is None:
        return base, False
    n_spec = n_out * n_in
    n_rep = -(-n_spec // KB) * (HQ // QB)
    NI = HD + od
    R = mach["isa_modes"][mode]["R"]
    eo_live = 2 * NI * KB
    sp = v2.v1.spill_extra(eo_live + 2 * QB * KB + 3, R)
    frac = min(1.0, sp / eo_live) if eo_live else 0.0
    n_terms = (2 * HD + od) * QB * KB
    blk = v2.v1.body(fma=n_terms, load=(2 * HD + od) * QB + frac * n_terms, other=3 * NI)
    T_v1, _, _, _ = v2.core_cycles(blk, 2 * QB * KB, mach, mode)
    return base - n_rep * T_v1 + n_rep * (tx + ty), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--compiler", default="clang++")
    ap.add_argument("--march", default="native")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "kernels", "gen", "mfgen_auto2_W4.hpp"))
    args = ap.parse_args()
    mach = load_machine(args.machine)
    cal = v2.load_calibration(args.march, args.compiler)
    tmpl = [("tmpl", a, q, k) for (a, q, k) in mfgen.candidates(W, mach)]
    gen = [("gen", "direct" if alg == "d" else "eo", QB, KB) for alg, w, QB, KB, bm in emit.CONFIGS if w == W and not bm]
    # track D: spill-aware even-odd schedules, "r" (budgeted residency) and "x" (X/Y in two passes)
    gen += [(f"gen-{sc}", "eo", QB, KB) for w, QB, KB in getattr(emit, "EO2_CONFIGS", []) if w == W for sc in ("r", "x")]
    table, picks, calib_used = {}, Counter(), 0
    for (R_out, C) in mfgen.SHAPES:
        for deriv in (False, True):
            costs = {}
            for src, alg, QB, KB in tmpl + gen:
                tot = 0.0
                for r, c, no, ni in passes_for(R_out, C):
                    if src.startswith("gen-"):
                        nm = emit.ename(W, r, c, QB, KB, False, src[4:])
                    elif src == "gen":
                        nm = emit.dname(W, r, c, QB, KB, False) if alg == "direct" else emit.ename(W, r, c, QB, KB, False)
                    else:
                        nm = None
                        for fair, (a2, q2, k2) in v2.FAIR[W].items():
                            if (a2, q2, k2) == (alg, QB, KB) and r == c + 1:
                                nm = f"{fair}_p{c - 1}"
                    rows = cal.get(nm) if nm else None
                    if src == "gen-x":
                        cyc, ok = cost_split(W, r, c, QB, KB, no, ni, mach, rows)
                    else:
                        cyc, ok = v2.cost_v2(alg, W, r, c, QB, KB, no, ni, mach, rows)
                    if alg == "eo" and deriv:   # derivative variant: v1 structure (no audited deriv kernels)
                        cyc = v2.v1.contract_eo_fx(W, r, c, QB, KB, no, ni, True, mach).cyc if not ok else cyc
                    calib_used += ok
                    tot += cyc
                costs[(src, alg, QB, KB)] = tot
            best = min(costs.values())
            near = [k for k in costs if costs[k] <= best * 1.01]
            choice = min(near, key=lambda k: (v2.live_regs(k[1], C, k[2], k[3]), k[0] != "tmpl", k[0]))
            table[(R_out, C, deriv)] = (choice, costs[choice])
            picks[choice] += 1
    L = ["// GENERATED by mfgen/gen/mfgen2.py - do not edit by hand.",
         f"// machine: {mach['name']}   W = {W}   model v2, calibration {args.compiler} -march={args.march}; no timing runs",
         "#pragma once",
         "#define MFG_GEN_W4_ONLY",
         '#include "gen_kernels.hpp"',
         "namespace mfg { namespace autogen2 {"]
    for deriv in (False, True):
        fn = f"pick4_{'d' if deriv else 'v'}"
        L.append(f"inline MidFn {fn}(int nq, int nd) {{")
        for (r, c, d), ((src, alg, QB, KB), cyc) in sorted(table.items()):
            if d != deriv:
                continue
            if src.startswith("gen-"):
                nm = emit.ename(W, r, c, QB, KB, deriv, src[4:])
                ent = f"&gen::as_mid<&gen::{nm}>"
            elif src == "gen":
                nm = emit.dname(W, r, c, QB, KB, False) if alg == "direct" else emit.ename(W, r, c, QB, KB, deriv)
                ent = f"&gen::as_mid<&gen::{nm}>"
            elif alg == "direct":
                ent = f"&fx_entry<{W}, {QB}, {KB}, {r}, {c}>"
            else:
                ent = f"&eo_entry<{W}, {QB}, {KB}, {'true' if deriv else 'false'}, {r}, {c}>"
            L.append(f"  if (nq == {r} && nd == {c}) return {ent};   // {src} {alg} q{QB}k{KB}, model v2: {cyc:.0f} cycles")
        L.append("  return nullptr;")
        L.append("}")
        L.append(f"inline void auto4_{'d' if deriv else 'v'}(const double* S, const double* u, double* v, int nq, int nd, int no, int ni) {{")
        L.append(f"  MidFn f = {fn}(nq, nd);")
        L.append("  if (f) f(S, u, v, nq, nd, no, ni); else contract_mid<4, 2, 4>(S, u, v, nq, nd, no, ni);")
        L.append("}")
    L.append("}} // namespace mfg::autogen2")
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {args.out}")
    print("picks:", ", ".join(f"{s} {a} q{q}k{k} x{n}" for (s, a, q, k), n in picks.most_common()))
    print(f"calibrated pass evaluations used: {calib_used}")


if __name__ == "__main__":
    sys.exit(main())
