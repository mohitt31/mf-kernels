#!/usr/bin/env python3
"""v3_select.py pick STATIC.csv... --out PICKS.csv        rank tiles from static scores (no timing input)
   v3_select.py score PICKS.csv FULLSPACE.csv...          loss of each rule against measured speeds
Rule v3: smallest (llvm-mca cycles x uops) per spectator. Also ranked: cycles alone, uops alone, instructions alone.
FULLSPACE.csv = bench/fullspace/fullspace.cpp output, --geom x, normal build, one compiler. Several files = allocations:
each is scored alone, then the median over allocations of the measured speed is scored."""
import argparse, collections, csv, math, statistics as st
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v))
RULES = {"v3": lambda d: d["cycles"] * d["uops"], "cycles": lambda d: d["cycles"], "uops": lambda d: d["uops"], "insts": lambda d: d["insts"]}
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pick", "score"]); ap.add_argument("files", nargs="+"); ap.add_argument("--out"); a = ap.parse_args()
if a.cmd == "pick":
    S = collections.defaultdict(dict)
    for f in a.files:
        for r in csv.DictReader(open(f)):
            S[r["W"], r["nq"], r["nd"], r["deriv"]][r["alg"], r["QB"], r["KB"]] = {k: float(r[k]) / float(r["n_out"]) for k in ("cycles", "uops", "insts")}
    w = csv.writer(open(a.out, "w")); w.writerow("rule W nq nd deriv rank alg QB KB".split())
    for n, k in RULES.items():
        for s, v in S.items():
            for i, t in enumerate(sorted(v, key=lambda t: (k(v[t]), t))[:8], 1): w.writerow([n, *s, i, *t])
    print("wrote", a.out, len(S), "points")
else:
    PK = collections.defaultdict(list)
    for r in csv.DictReader(open(a.files[0])): PK[r["rule"], r["W"], r["nq"], r["nd"], r["deriv"]].append((r["alg"], r["QB"], r["KB"]))
    runs = []
    for f in a.files[1:]:
        M = collections.defaultdict(dict)
        for r in csv.DictReader(open(f)):
            if r["geom"] == "x": M[r["W"], r["nq"], r["nd"], "1" if r["kind"] == "deriv" else "0"]["direct" if r["alg"] == "direct" else "eo", r["QB"], r["KB"]] = float(r["gflops"])
        runs.append(M)
    med = {s: {t: st.median(m[s][t] for m in runs) for t in runs[0][s]} for s in runs[0]}
    def loss(M, n, W, k): 
        L = [max(M[s].values()) / max(M[s][t] for t in PK[(n,) + s][:k]) for s in M if s[0] == W]; return 100 * (geo(L) - 1), 100 * (max(L) - 1)
    for W in sorted({s[0] for s in med}):
        for n in RULES:
            each = [loss(m, n, W, 1)[0] for m in runs]
            print(f"W={W} {n:7s} " + "  ".join("top%d mean %5.1f%% worst %5.1f%%" % (k, *loss(med, n, W, k)) for k in (1, 3)) + f"   top1 per allocation {min(each):.1f} to {max(each):.1f}")
