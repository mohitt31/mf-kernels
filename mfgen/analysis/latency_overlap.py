#!/usr/bin/env python3
"""latency_overlap.py - does model v1's per-tile latency term hold when consecutive tiles can overlap?

Model v1 charges each register tile N_FMA * L / A cycles when it has too few accumulator chains A to
fill the FMA pipes, as if the next tile (other spectators, independent) could not start earlier.
Checks, no timing:
  1. llvm-mca: straight-line code of T consecutive independent direct tiles (A chains, ND steps,
     broadcast + vector loads, stores at the end of each tile), compiled with clang++ and analysed with
     llvm-mca for Skylake-SP; cycles per tile vs model v1's per-tile cost, for T = 1, 2, 4 tiles per block
     (llvm-mca repeats the block, so the T = 1 rows already let one block overlap the next iteration).
  2. model_v1_1.py with SCHED = 0 reproduces model v1 exactly on every FAIR candidate.
  3. Pairwise check (no regret): for each compiler, every pair of FAIR candidates at each (W, p):
     predicted speed ratio (cost ratio) vs measured speed ratio (median over that compiler's runs):
     median |pred/meas - 1| and the share of pairs ordered right; v1 vs v1.1.
  4. Per-compiler selection regret of v1 and v1.1 (reported as a consequence, not used to tune).
Writes results/latency_overlap_mca.csv and results/latency_overlap_pairs_dev.csv.

  python3 mfgen/analysis/latency_overlap.py [--machine skylake_gold6148] [--mcpu skylake-avx512]
"""
import argparse, csv, glob, math, os, re, statistics as st, subprocess, sys, tempfile
from collections import defaultdict
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import model_v0  # noqa: E402
import model_v1 as v1  # noqa: E402
import model_v1_1 as v11  # noqa: E402
import model_v2 as v2  # noqa: E402

RES = os.path.join(HERE, "..", "results")
P = list(range(1, 9))
geo = lambda v: math.exp(sum(math.log(x) for x in v) / len(v))


# ------------------------------------------------------------------ 1. llvm-mca on multi-tile code
def tile_code(W, nqb, KB, ND, T):
    vt, ld, bc, fm, zr, stv = (("__m512d", "_mm512_loadu_pd", "_mm512_set1_pd", "_mm512_fmadd_pd", "_mm512_setzero_pd", "_mm512_storeu_pd")
                               if W == 8 else
                               ("__m256d", "_mm256_loadu_pd", "_mm256_set1_pd", "_mm256_fmadd_pd", "_mm256_setzero_pd", "_mm256_storeu_pd"))
    L = ["#include <immintrin.h>", 'extern "C" void tiles(const double* __restrict u, const double* __restrict S, double* __restrict out) {',
         '  __asm__ volatile("# LLVM-MCA-BEGIN tiles");']
    for t in range(T):
        L.append("  {")
        for q in range(nqb):
            for j in range(KB):
                L.append(f"    {vt} a{q}_{j} = {zr}();")
        for i in range(ND):
            for j in range(KB):
                L.append(f"    {vt} u{j}_{i} = {ld}(u + {((t * ND + i) * KB + j) * W});")
            for q in range(nqb):
                L.append(f"    {vt} b{q}_{i} = {bc}(S[{q * ND + i}]);")
                for j in range(KB):
                    L.append(f"    a{q}_{j} = {fm}(b{q}_{i}, u{j}_{i}, a{q}_{j});")
        for q in range(nqb):
            for j in range(KB):
                L.append(f"    {stv}(out + {((t * nqb + q) * KB + j) * W}, a{q}_{j});")
        L.append("  }")
    L += ['  __asm__ volatile("# LLVM-MCA-END");', "}"]
    return "\n".join(L)


def mca_cycles(code, W, mcpu):
    with tempfile.TemporaryDirectory() as d:
        src, asm = os.path.join(d, "t.cpp"), os.path.join(d, "t.s")
        open(src, "w").write(code)
        march = ["-march=skylake-avx512"] if W == 8 else ["-march=skylake-avx512", "-mprefer-vector-width=256"]
        subprocess.run(["clang++", "-O2", "-S", *march, "-o", asm, src], check=True, capture_output=True)
        out = subprocess.run(["llvm-mca", f"-mcpu={mcpu}", "-iterations=200", asm], check=True, capture_output=True, text=True).stdout
        it = int(re.search(r"Iterations:\s+(\d+)", out).group(1))
        tot = int(re.search(r"Total Cycles:\s+(\d+)", out).group(1))
        return tot / it


def v1_tile(W, nqb, KB, ND, mach, cc):
    mode = v1.mode_of(W)
    it = v1.body(fma=nqb * KB, load=KB + nqb, store=0, other=3)
    step = cc(it, nqb * KB, mach, mode)[0]
    st_ = model_v0.core_cycles(v1.body(store=nqb * KB, other=nqb * KB), 1e9, mach, mode)[0]
    return ND * step + st_


def part1(mach, mcpu, rows):
    for W in (4, 8):
        for nqb, KB in ((1, 4), (2, 4), (4, 4), (1, 2)):
            for ND in (3, 5, 9):
                v1c = v1_tile(W, nqb, KB, ND, mach, model_v0.core_cycles)
                v1nl = v1_tile(W, nqb, KB, ND, mach, lambda c, A, m, mo: model_v0.core_cycles(c, 1e18, m, mo))
                v11._CUR["nd"] = ND
                v11c = v1_tile(W, nqb, KB, ND, mach, lambda c, A, m, mo: v11.core_cycles_overlap(c, A, m, mo))
                v11._CUR["nd"] = None
                for T in (1, 2, 4):
                    m = mca_cycles(tile_code(W, nqb, KB, ND, T), W, mcpu) / T
                    rows.append([W, nqb, KB, nqb * KB, ND, T, f"{m:.2f}", f"{v1c:.2f}", f"{v1nl:.2f}", f"{v11c:.2f}",
                                 f"{v1c / m:.2f}", f"{v11c / m:.2f}"])
                    print(f"W={W} tile {nqb}x{KB} (A={nqb * KB:2}) ND={ND} T={T}: mca {m:6.2f}  v1 {v1c:6.2f} "
                          f"(no latency {v1nl:6.2f})  v1.1 {v11c:6.2f}   v1/mca {v1c / m:.2f}  v1.1/mca {v11c / m:.2f}")


# ------------------------------------------------------------------ 3/4. pairwise and regret on the fair runs
def costs_v1(mach, W, p):
    nq, nd = p + 2, p + 1
    return {nm: (v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                 v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
            for nm, (a, q, k) in v2.FAIR[W].items()}


def part34(mach, out_rows):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RES, "fair_*_r*.csv"))):
        comp = "clang++" if "clang" in os.path.basename(path) else "g++"
        d = {(r["kernel"], int(r["W"]), int(r["p"])): float(r["gflops"]) for r in csv.DictReader(open(path))}
        runs[comp].append(d)
    base = {(W, p): costs_v1(mach, W, p) for W in (4, 8) for p in P}
    with v11.overlap_aware(mach, sched=0):
        same = all(abs(costs_v1(mach, W, p)[k] - base[(W, p)][k]) < 1e-9 for W in (4, 8) for p in P for k in base[(W, p)])
    print(f"\nmodel_v1_1 with SCHED = 0 reproduces model v1 on every FAIR candidate: {same}")
    with v11.overlap_aware(mach):
        ov = {(W, p): costs_v1(mach, W, p) for W in (4, 8) for p in P}
    for comp, rs in sorted(runs.items()):
        m = {k: st.median([d[k] for d in rs]) for k in rs[0]}
        for W in (4, 8):
            for lab, cst in (("v1", base), ("v1.1", ov)):
                errs, right, n = [], 0, 0
                regs = []
                for p in P:
                    names = list(v2.FAIR[W])
                    for a_, b_ in combinations(names, 2):
                        pred = cst[(W, p)][b_] / cst[(W, p)][a_]
                        meas = m[(a_, W, p)] / m[(b_, W, p)]
                        errs.append(abs(pred / meas - 1))
                        right += (pred - 1) * (meas - 1) > 0
                        n += 1
                    pick = min(names, key=lambda k: cst[(W, p)][k])
                    regs.append(max(m[(k, W, p)] for k in names) / m[(pick, W, p)])
                out_rows.append([comp, W, lab, n, f"{100 * st.median(errs):.1f}", right, f"{100 * (geo(regs) - 1):.1f}",
                                 " ".join(min(v2.FAIR[W], key=lambda k: cst[(W, p)][k]).split("_")[0] + "_" +
                                          min(v2.FAIR[W], key=lambda k: cst[(W, p)][k]).split("_")[1] for p in P)])
                print(f"{comp:8} W={W} {lab:5}: pairwise median error {out_rows[-1][4]}%, ordered right {right}/{n}, "
                      f"regret {out_rows[-1][6]}%  picks {out_rows[-1][7]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="skylake_gold6148", help="machine file for the llvm-mca comparison")
    ap.add_argument("--mcpu", default="skylake-avx512")
    ap.add_argument("--dev-machine", default="dev_goldencove", help="machine file for the dev-data pairwise check")
    ap.add_argument("--skip-mca", action="store_true")
    a = ap.parse_args()
    if not a.skip_mca:
        rows = []
        part1(model_v0.load_machine(a.machine), a.mcpu, rows)
        with open(os.path.join(RES, "latency_overlap_mca.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["W", "QB", "KB", "A_chains", "ND", "tiles_per_block", "mca_cyc_per_tile", "v1_cyc_per_tile",
                        "v1_no_latency_term", "v1_1_cyc_per_tile", "v1_over_mca", "v1_1_over_mca"])
            w.writerows(rows)
    out = []
    part34(model_v0.load_machine(a.dev_machine), out)
    with open(os.path.join(RES, "latency_overlap_pairs_dev.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["compiler", "W", "model", "pairs", "pairwise_median_err_pct", "pairs_ordered_right", "regret_pct", "picks_p1..p8"])
        w.writerows(out)


if __name__ == "__main__":
    main()
