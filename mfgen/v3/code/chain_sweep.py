#!/usr/bin/env python3
"""chain_sweep.py - does the even-odd switch move with the number of sums in flight?

Reads fullspace_nosplit.csv files (bench/fullspace/fullspace.cpp built with -DMFG_MIN_CHAINS=1, --geom x) and,
for each compiler, SIMD width W and degree p, takes the fastest direct tile and the fastest even-odd tile that
keep at most C independent sums in flight. Full-block sums: direct QB*KB; even-odd 2*QB*KB (E and O parts).
A) equal budget: best even-odd tile / best direct tile, both at <= C sums, C = 2, 4, 8, 16, all
B) library case: slowest-schedule even-odd (1 row pair x 1 vector) against the best direct tile
Value kernels, shape n_q x n_d = (p+2) x (p+1). Several files of one compiler = runs: medians of per-run ratios.
Switch = smallest p with ratio >= 1 (first), and smallest p from which every higher p has ratio > 1 (always; 9 = never).

  python3 mfgen/analysis/chain_sweep.py [--csv OUT] FILE...
"""
import argparse, collections, csv, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument("--csv"); ap.add_argument("files", nargs="+"); a = ap.parse_args()
P, BUD = range(1, 9), (2, 4, 8, 16, 99)
R = collections.defaultdict(list)
for f in a.files:
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        if r["geom"] != "x" or r["kind"] != "value" or int(r["nq"]) != int(r["nd"]) + 1: continue
        assert "MIN_CHAINS=1" in r["flags"], f"{f}: not a no-split build"
        eo = r["alg"] != "direct"; c = int(r["QB"]) * int(r["KB"]) * (2 if eo else 1)
        g[int(r["W"]), int(r["p"]), eo].append((c, float(r["gflops"]))); comp = r["compiler"].split()[0]
    for W in sorted({k[0] for k in g}):
        for p in P:
            d, e = g[W, p, False], g[W, p, True]
            if not d or not e: continue
            for C in BUD:
                x, y = [s for c, s in d if c <= C], [s for c, s in e if c <= C]
                if x and y: R[comp, W, f"<= {C}" if C < 99 else "any", p].append(max(y) / max(x))
            R[comp, W, "generic EO", p].append(max(s for c, s in e if c == 2) / max(s for c, s in d))
out = []
for comp, W in sorted({k[:2] for k in R}):
    print(f"{comp} W={W}  (even-odd / direct, {len(R[comp, W, 'any', 4])} runs)\n  sums in flight " + "".join(f"  p={p} " for p in P) + "  first always")
    for lab in [f"<= {C}" for C in BUD[:-1]] + ["any", "generic EO"]:
        v = [st.median(R[comp, W, lab, p]) for p in P]
        first = next((p for p in P if v[p - 1] >= 1), 9); alw = next((p for p in P if all(x > 1 for x in v[p - 1:])), 9)
        print(f"  {lab:14s} " + "".join(f"{x:6.2f}" for x in v) + f"   {first}     {alw}")
        out += [dict(compiler=comp, W=W, sums=lab, p=p, ratio=round(v[p - 1], 4), first=first, always=alw, runs=len(R[comp, W, lab, p])) for p in P]
if a.csv:
    w = csv.DictWriter(open(a.csv, "w"), out[0].keys()); w.writeheader(); w.writerows(out)
