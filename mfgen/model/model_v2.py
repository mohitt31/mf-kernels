#!/usr/bin/env python3
"""model_v2.py - model v1 plus the compiled code's own counts (blueprint 2.11).

v1 (model_v1.py, frozen and hashed, NOT modified) derives every uop count from the
kernel's source structure. Finding 27 showed the FMA counts are right but load,
store and spill counts are not (folded broadcasts, re-loaded coefficients,
compiler spills). v2 keeps v1's structure and changes two things:

1. Calibration from the compiled code: for each kernel configuration that has been
   audited for the target, the main loop body's cycles come from the AUDITED uop
   counts (loads incl. spill reloads, stores incl. spill stores, shuffles, adds,
   true FMA chains) instead of the source-derived ones -- but only where the audited
   hot loop is the main body (its FMA count equals the main body's). Elsewhere v1.
2. A deterministic tie-break: among candidates within 1% of the cheapest, fewer live
   vector registers, then fewer instructions per FMA.

Commands
  python3 model_v2.py calibrate [--march native]   # audit the fair-comparison configs, p = 1..8
  python3 model_v2.py regret    [--machine dev_goldencove]
"""
import argparse, csv, glob, os, statistics, subprocess, sys, tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from model_v0 import load_machine, core_cycles, ROOT  # noqa: E402
import model_v1 as v1  # noqa: E402

RES = os.path.join(ROOT, "mfgen", "results")
FAIR = {4: {"fx4_q2k4": ("direct", 2, 4), "fx4_q4k2": ("direct", 4, 2),
            "eofx4_q1k4": ("eo", 1, 4), "eofx4_q2k2": ("eo", 2, 2)},
        8: {"fx8_q4k4": ("direct", 4, 4), "eofx8_q2k4": ("eo", 2, 4), "eofx8_q4k2": ("eo", 4, 2)}}


# ------------------------------------------------------------- calibration
def calib_path(march):
    return os.path.join(RES, f"audit_v2_{march}.csv")


def cmd_calibrate(args):
    import audit as au
    lines = ['#include "fixed.hpp"', "using namespace mfg;", '#define A extern "C" __attribute__((noinline))']
    for W, cfgs in FAIR.items():
        guard = "__AVX512F__" if W == 8 else "__AVX2__"
        lines.append(f"#if defined({guard})")
        for p in range(1, 9):
            nq, nd = p + 2, p + 1
            for name, (alg, QB, KB) in cfgs.items():
                fn = f"audit_v2_{name}_p{p}"
                body = (f"contract_fx<{W}, {nq}, {nd}, {QB}, {KB}>(S, u, v, no, ni);" if alg == "direct" else
                        f"contract_eo_fx<{W}, {nq}, {nd}, {QB}, {KB}, false>(S, u, v, no, ni);")
                lines.append(f"A void {fn}(const double* S, const double* u, double* v, int no, int ni) {{ {body} }}")
        lines.append("#endif")
    if args.with_gen:   # mf-gen emitted AVX2 kernels, all 16 shapes
        sys.path.insert(0, os.path.join(HERE, "..", "gen"))
        import emit
        lines.insert(1, '#include "gen/gen_kernels.hpp"')
        lines.append("#if defined(__AVX2__)")
        for alg, W, QB, KB, bmem in emit.CONFIGS:
            if W != 4:
                continue
            for NQ, ND in emit.SHAPES:
                nm = emit.dname(W, NQ, ND, QB, KB, bmem) if alg == "d" else emit.ename(W, NQ, ND, QB, KB, False)
                lines.append(f"A void audit_v2_{nm}(const double* S, const double* u, double* v, int no, int ni) {{ gen::{nm}(S, u, v, no, ni); }}")
        # track D: spill-aware even-odd schedules ("r": budgeted residency, "x": X/Y in two passes)
        for W2, QB, KB in getattr(emit, "EO2_CONFIGS", []):
            if W2 != 4:
                continue
            for NQ, ND in emit.SHAPES:
                for sched in ("r", "x"):
                    nm = emit.ename(W2, NQ, ND, QB, KB, False, sched)
                    lines.append(f"A void audit_v2_{nm}(const double* S, const double* u, double* v, int no, int ni) {{ gen::{nm}(S, u, v, no, ni); }}")
        lines.append("#endif")
    tmp = tempfile.mkdtemp(prefix="v2cal-", dir=next((os.path.join(ROOT, d) for d in ("build_D", "build_A") if os.path.isdir(os.path.join(ROOT, d))), None))
    tu = os.path.join(tmp, "v2_tu.cpp")
    open(tu, "w").write("\n".join(lines) + "\n")
    rows = []
    for cxx in au.COMPILERS:
        s_path = os.path.join(tmp, f"{os.path.basename(cxx)}.s")
        au.compile_asm(cxx, args.march, s_path, tu)
        for fname, body in sorted(au.split_functions(open(s_path).read().splitlines()).items()):
            if not fname.startswith("audit_v2_"):
                continue
            loops = au.find_loops(body)
            fma_loops = [(a, b) for a, b in loops if any(au.FMA_RE.match(au.mnemonic(l)) for l in body[a:b + 1] if au.is_insn(l))]
            sp_st, sp_ld = au.count_spills(body)
            row = dict(compiler=os.path.basename(cxx), march=args.march, kernel=fname[len("audit_v2_"):],
                       spill_st=sp_st, spill_ld=sp_ld)
            inner = [(a, b) for a, b in fma_loops if not any((a2, b2) != (a, b) and a <= a2 and b2 <= b for a2, b2 in loops)]
            # keep EVERY innermost FMA loop: v2 matches the main body by FMA count itself
            for k, (a, b) in enumerate(inner or fma_loops):
                c = au.classify([l for l in body[a + 1:b + 1] if au.is_insn(l)])
                r = dict(row, loop=k, **{key: c.get(key, 0) for key in ("N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "A_chains")})
                rows.append(r)
    out = calib_path(args.march)
    keys = ["compiler", "march", "kernel", "loop", "N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "A_chains", "spill_st", "spill_ld"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"wrote {len(rows)} loop rows for {len({(r['compiler'], r['kernel']) for r in rows})} compiled kernels -> {out}")


def load_calibration(march, compiler):
    path = calib_path(march)
    cal = defaultdict(list)
    if not os.path.exists(path):
        return cal
    for r in csv.DictReader(open(path)):
        if r["compiler"] == compiler:
            cal[r["kernel"]].append(r)
    return cal


# ------------------------------------------------------------------ costs
def main_body(alg, W, NQ, ND, QB, KB):
    """FMA count of the main loop body (one q-block) and its repetitions per call."""
    if alg == "direct":
        return ND * QB * KB
    HD, od = ND // 2, ND % 2
    return (2 * HD + od) * QB * KB


def audited_body_cycles(rows, n_fma, mach, mode):
    for r in rows:
        if int(r["N_FMA"]) == n_fma:
            counts = {"fma": n_fma, "load": int(r["N_LD"]), "add": int(r["N_ADD"]), "shuf": int(r["N_SH"]),
                      "store_data": int(r["N_ST"]), "store_addr_simple": int(r["N_ST"]), "inst": int(r["N_INST"])}
            A = max(1, int(r["A_chains"]))
            T, _, _, _ = core_cycles(counts, A, mach, mode)
            return T
    return None


def cost_v2(alg, W, NQ, ND, QB, KB, n_out, n_in, mach, cal_rows):
    """returns (cycles, calibrated?)"""
    mode = v1.mode_of(W)
    if alg == "direct":
        base = v1.contract_fx(W, NQ, ND, QB, KB, n_out, n_in, mach)
    else:
        base = v1.contract_eo_fx(W, NQ, ND, QB, KB, n_out, n_in, False, mach)
    nf = main_body(alg, W, NQ, ND, QB, KB)
    T_aud = audited_body_cycles(cal_rows, nf, mach, mode) if cal_rows else None
    if T_aud is None:
        return base.cyc, False
    # replace v1's main-body time by the audited one, block for block
    n_spec = n_out * n_in
    if alg == "direct":
        n_rep = (n_spec // KB) * (NQ // QB)
        R = mach["isa_modes"][mode]["R"]
        sp = v1.spill_extra(QB * KB + KB + 1, R)
        it = v1.body(fma=QB * KB, load=KB + QB + sp, other=3)
        T_v1, _, _, _ = core_cycles(it, QB * KB, mach, mode)
        T_v1 *= ND
    else:
        HQ = NQ // 2
        n_rep = -(-n_spec // KB) * (HQ // QB)
        HD, od = ND // 2, ND % 2
        NI = HD + od
        R = mach["isa_modes"][mode]["R"]
        eo_live = 2 * NI * KB
        sp = v1.spill_extra(eo_live + 2 * QB * KB + 3, R)
        frac = min(1.0, sp / eo_live) if eo_live else 0.0
        n_terms = (2 * HD + od) * QB * KB
        blk = v1.body(fma=n_terms, load=(2 * HD + od) * QB + frac * n_terms, other=3 * NI)
        T_v1, _, _, _ = core_cycles(blk, 2 * QB * KB, mach, mode)
    return base.cyc - n_rep * T_v1 + n_rep * T_aud, True


def live_regs(alg, ND, QB, KB):
    if alg == "direct":
        return QB * KB + KB + 1
    NI = ND // 2 + ND % 2
    return 2 * NI * KB + 2 * QB * KB + 3


def pick(cands, costs, ND, eps=0.01):
    best = min(costs[c] for c in cands)
    near = [c for c in cands if costs[c] <= best * (1 + eps)]
    return min(near, key=lambda c: (live_regs(c[0], ND, c[1], c[2]), c[1] * c[2]))


# ------------------------------------------------------------------ regret
def cmd_regret(args):
    mach = load_machine(args.machine)
    meas = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RES, "fair_*_r*.csv")):
        comp = "clang++" if "clang" in os.path.basename(path) else "g++"
        for r in csv.DictReader(open(path)):
            meas[(int(r["W"]), int(r["p"]))][r["kernel"]].append(float(r["gflops"]))
    rows, summary, coverage = [], defaultdict(list), [0, 0]
    for W in (4, 8):
        names = FAIR[W]
        for p in range(1, 9):
            m = {k: statistics.median(v) for k, v in meas[(W, p)].items() if k in names}
            if len(m) < len(names):
                continue
            nq, nd = p + 2, p + 1
            best = max(m.values())
            c1 = {nm: (v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                       v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
                  for nm, (a, q, k) in names.items()}
            pick_v1 = min(c1, key=c1.get)
            res = {"v1": best / m[pick_v1]}
            for comp in ("g++", "clang++"):
                cal = load_calibration(args.march, comp)
                c2 = {}
                for nm, (a, q, k) in names.items():
                    c2[nm], ok = cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, cal.get(f"{nm}_p{p}"))
                    coverage[0] += ok; coverage[1] += 1
                inv = {names[nm]: nm for nm in names}
                pk = pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)
                res[f"v2_{comp}"] = best / m[inv[pk]]
            rows.append([W, p, pick_v1, max(m, key=m.get), *(round(res[k], 3) for k in ("v1", "v2_g++", "v2_clang++"))])
            for k, v in res.items():
                summary[(k, W)].append(v)
    print(f"selection regret (measured best / measured chosen), machine={mach['name']}, calibration march={args.march}")
    print(f"main-body calibration coverage: {coverage[0]}/{coverage[1]} candidate evaluations")
    print(f"{'W':>2} {'p':>2} {'v1 pick':12} {'best':12} {'v1':>6} {'v2 g++':>7} {'v2 clang':>8}")
    for r in rows:
        print(f"{r[0]:>2} {r[1]:>2} {r[2]:12} {r[3]:12} {r[4]:6.2f} {r[5]:7.2f} {r[6]:8.2f}")
    for W in (4, 8):
        for k in ("v1", "v2_g++", "v2_clang++"):
            v = summary[(k, W)]
            if v:
                print(f"W={W} {k:10}: geo-mean {statistics.geometric_mean(v):.3f}, worst {max(v):.2f}, perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    out = os.path.join(RES, "model_v2_regret_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["W", "p", "v1_pick", "measured_best", "regret_v1", "regret_v2_gcc_cal", "regret_v2_clang_cal"]); w.writerows(rows)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--march", default="native"); c.add_argument("--with-gen", action="store_true")
    r = sub.add_parser("regret"); r.add_argument("--machine", default="dev_goldencove"); r.add_argument("--march", default="native")
    args = ap.parse_args()
    {"calibrate": cmd_calibrate, "regret": cmd_regret}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
