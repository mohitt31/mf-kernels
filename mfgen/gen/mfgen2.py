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
Emits mfgen/kernels/gen/mfgen_auto2_W4.hpp (MidFn dispatch, like mfgen_auto_W4.hpp), or with
--W 8 mfgen_auto2_W8.hpp (AVX-512 only). No timing runs.

Track F: templates are looked up in the calibration under model_v2.tmpl_name (both orientations,
values and derivatives); derivative even-odd kernels use their own audited bodies; the matcher
accepts unrolled multiples and per-q-block / X-Y bodies (model_v2.sweep_cycles); the "x" schedule
pays its second pass's read-modify-write explicitly. --tmpl fair restricts template candidates to
the audited FAIR tiles, so every candidate is costed the same way.

    python3 mfgen/gen/mfgen2.py --machine dev_goldencove --compiler clang++ [--W 8] [--tmpl fair]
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


# rectangular shapes of the nodal <-> quadrature passes, plus the square (n_q, n_q) passes of the BP3
# collocation gradient (kernels/colloc.hpp; derivative parity, template kernels only: the emitter
# does not generate square shapes)
SHAPES = list(mfgen.SHAPES) + list(v2.SQUARE_SHAPES)


def passes_for(R_out, C):
    if R_out == C:   # collocation derivative along x, y, z of an n_q^3 tensor
        return [(R_out, C, R_out * R_out, 1), (R_out, C, R_out, R_out), (R_out, C, 1, R_out * R_out)]
    if R_out > C:
        nq, nd = R_out, C
        return mfgen.op_passes(nq, nd)
    nq, nd = C, R_out
    return [(nd, nq, 1, nq * nq), (nd, nq, nd, nq), (nd, nq, nd * nd, 1)]


def kname(W, src, alg, QB, KB, r, c, deriv):
    """calibration / C++ name of a candidate at pass shape (r, c); None for un-audited templates."""
    if src.startswith("gen-") and src != "gen-m":
        return emit.ename(W, r, c, QB, KB, deriv, src[4:])
    if src in ("gen", "gen-m"):
        if alg == "direct":
            return emit.dname(W, r, c, QB, KB, src == "gen-m")
        return emit.ename(W, r, c, QB, KB, deriv)
    for fair, (a2, q2, k2) in v2.FAIR[W].items():
        if (a2, q2, k2) == (alg, QB, KB):
            return v2.tmpl_name(fair, r, c, deriv and alg == "eo")
    return None


def candidates(W, mach, tmpl_mode):
    if tmpl_mode == "fair":
        tmpl = [("tmpl", a, q, k) for (a, q, k) in v2.FAIR[W].values()]
    else:
        tmpl = [("tmpl", a, q, k) for (a, q, k) in mfgen.candidates(W, mach)]
    gen = [("gen-m" if bm else "gen", "direct" if alg == "d" else "eo", QB, KB)
           for alg, w, QB, KB, bm in emit.CONFIGS if w == W]
    # track D: spill-aware even-odd schedules, "r" (budgeted residency) and "x" (X/Y in two passes)
    gen += [(f"gen-{sc}", "eo", QB, KB) for w, QB, KB in getattr(emit, "EO2_CONFIGS", []) if w == W for sc in ("r", "x")]
    return tmpl + gen


def body_scales(W, mach, cal, tmpl_mode):
    """median audited/v1 sweep-body ratio per algorithm over every calibrated pass evaluation"""
    import statistics
    rat = {"direct": [], "eo": []}
    for (R_out, C) in mfgen.SHAPES:
        for deriv in (False, True):
            for src, alg, QB, KB in candidates(W, mach, tmpl_mode):
                for r, c, no, ni in passes_for(R_out, C):
                    nm = kname(W, src, alg, QB, KB, r, c, deriv)
                    rows = cal.get(nm) if nm else None
                    _, ok = v2.cost_v2(alg, W, r, c, QB, KB, no, ni, mach, rows, deriv=deriv and alg == "eo",
                                       sched="x" if src == "gen-x" else "")
                    if ok:
                        ta, tv = v2.LAST_BODY["t"]
                        rat[alg].append(ta / tv)
    return {a: (statistics.median(v) if v else 1.0) for a, v in rat.items()}


def select(W, mach, cal, tmpl_mode="fair", exact_only=False, scale=False, audited_only=True):
    """{(R_out, C, deriv): ((src, alg, QB, KB), cycles, n_calibrated_passes)}, plus the count of
    calibrated pass evaluations. scale: un-audited candidates get v1's body time times the median
    audited/v1 ratio (body_scales), otherwise v1's optimism makes them win by default."""
    table, calib_used = {}, 0
    sc = body_scales(W, mach, cal, tmpl_mode) if scale else {"direct": 1.0, "eo": 1.0}
    select.scales = sc
    for (R_out, C) in SHAPES:
        for deriv in ((True,) if R_out == C else (False, True)):   # D and D^T only (derivative parity)
            costs, ncal = {}, {}
            for cand in candidates(W, mach, tmpl_mode):
                src, alg, QB, KB = cand
                if R_out == C and src != "tmpl":
                    continue
                tot, nc = 0.0, 0
                for r, c, no, ni in passes_for(R_out, C):
                    nm = kname(W, src, alg, QB, KB, r, c, deriv)
                    rows = cal.get(nm) if nm else None
                    sched = "x" if src == "gen-x" else ""
                    cyc, ok = v2.cost_v2(alg, W, r, c, QB, KB, no, ni, mach, rows, deriv=deriv and alg == "eo",
                                         exact_only=exact_only, sched=sched, uncal_scale=sc[alg])
                    nc += ok
                    tot += cyc
                costs[cand], ncal[cand] = tot, nc
                calib_used += nc
            pool = costs
            if audited_only and any(n == 3 for n in ncal.values()):
                pool = {k: v for k, v in costs.items() if ncal[k] == 3}   # v1 is optimistic: compare audited only
            best = min(pool.values())
            near = [k for k in pool if pool[k] <= best * 1.01]
            choice = min(near, key=lambda k: (v2.live_regs(k[1], C, k[2], k[3]), k[0] != "tmpl", k[0]))
            table[(R_out, C, deriv)] = (choice, costs[choice], ncal[choice])
    return table, calib_used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--compiler", default="clang++")
    ap.add_argument("--march", default="native")
    ap.add_argument("--W", type=int, default=4, choices=(4, 8))
    ap.add_argument("--tmpl", default="fair", choices=("all", "fair"),
                    help="template candidates: every tile that fits (v1's set) or only the audited FAIR tiles")
    ap.add_argument("--scale", action="store_true",
                    help="charge un-audited candidates v1 x the median audited/v1 body ratio (hurts W8 regret; off)")
    ap.add_argument("--any-audit", action="store_true",
                    help="let un-audited candidates (raw v1 cost) compete with audited ones (biased toward them)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    W = args.W
    out = args.out or os.path.join(HERE, "..", "kernels", "gen", f"mfgen_auto2_W{W}.hpp")
    mach = load_machine(args.machine)
    cal = v2.load_calibration(args.march, args.compiler)
    table, calib_used = select(W, mach, cal, args.tmpl, scale=args.scale, audited_only=not args.any_audit)
    picks = Counter(ch for ch, _, _ in table.values())
    L = ["// GENERATED by mfgen/gen/mfgen2.py - do not edit by hand.",
         f"// machine: {mach['name']}   W = {W}   model v2 (track F matcher), calibration {args.compiler} -march={args.march},"
         f" template candidates: {args.tmpl}; {'any' if args.any_audit else 'fully audited'} candidates; no timing runs",
         "#pragma once"]
    if W == 4:
        L += ["#define MFG_GEN_W4_ONLY", '#include "gen_kernels.hpp"']
    else:
        L += ['#include "gen_kernels.hpp"', "#if defined(__AVX512F__) && !defined(MFG_GEN_W4_ONLY)"]
    L.append("namespace mfg { namespace autogen2 {")
    for deriv in (False, True):
        fn = f"pick{W}_{'d' if deriv else 'v'}"
        L.append(f"inline MidFn {fn}(int nq, int nd) {{")
        for (r, c, d), ((src, alg, QB, KB), cyc, nc) in sorted(table.items()):
            if d != deriv:
                continue
            if src.startswith("gen"):
                ent = f"&gen::as_mid<&gen::{kname(W, src, alg, QB, KB, r, c, deriv)}>"
            elif alg == "direct":
                ent = f"&fx_entry<{W}, {QB}, {KB}, {r}, {c}>"
            else:
                ent = f"&eo_entry<{W}, {QB}, {KB}, {'true' if deriv else 'false'}, {r}, {c}>"
            L.append(f"  if (nq == {r} && nd == {c}) return {ent};   // {src} {alg} q{QB}k{KB}, model v2: {cyc:.0f} cycles,"
                     f" {nc}/3 passes audited")
        L.append("  return nullptr;")
        L.append("}")
        L.append(f"inline void auto{W}_{'d' if deriv else 'v'}(const double* S, const double* u, double* v, int nq, int nd, int no, int ni) {{")
        L.append(f"  MidFn f = {fn}(nq, nd);")
        fb = "contract_mid<4, 2, 4>" if W == 4 else "contract_mid<8, 4, 4>"
        L.append(f"  if (f) f(S, u, v, nq, nd, no, ni); else {fb}(S, u, v, nq, nd, no, ni);")
        L.append("}")
    L.append("}} // namespace mfg::autogen2")
    if W == 8:
        L.append("#endif")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"wrote {out}")
    print("picks:", ", ".join(f"{s} {a} q{q}k{k} x{n}" for (s, a, q, k), n in picks.most_common()))
    em = sorted(f"{r}x{c}{'d' if d else 'v'}:{ch[0]}-{ch[1][0]}q{ch[2]}k{ch[3]}"
                for (r, c, d), (ch, _, _) in table.items() if ch[0] != "tmpl")
    print(f"emitted picks ({len(em)}/{len(table)}):", " ".join(em))
    print(f"calibrated pass evaluations used: {calib_used}; un-audited body scale: "
          + ", ".join(f"{a} {v:.2f}" for a, v in select.scales.items()))


if __name__ == "__main__":
    sys.exit(main())
