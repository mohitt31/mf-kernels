#!/usr/bin/env python3
"""score_paired.py --picks PICKS.csv RUN.csv...     one compiler; each RUN.csv = one process or allocation of paired.cpp
Speed of a tile = 1 / rel_time. Truth = median over runs. Reports, per SIMD width:
 run spread, oracle noise floor (best tile chosen on the other runs, scored on the run left out), top-1 loss of each rule on the truth and on
 every single run, top-3 loss with selection on one run and scoring on the others, the best fixed tile pair fitted here, and direct against even-odd.
--pair direct:Q:K,eo:Q:K   also scores a pair fitted on another compiler."""
import argparse, collections, csv, math, statistics as st
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v)); pc = lambda v: 100 * (geo(v) - 1)
ap = argparse.ArgumentParser(); ap.add_argument("--picks", required=True); ap.add_argument("--pair", action="append", default=[]); ap.add_argument("runs", nargs="+"); a = ap.parse_args()
def rd(f):
    m = collections.defaultdict(dict)
    for r in csv.DictReader(open(f)): m[r["W"], r["nq"], r["nd"], r["deriv"]][r["alg"], int(r["QB"]), int(r["KB"])] = 1 / float(r["rel_time"])
    return m
R = [rd(f) for f in a.runs]; N = len(R); PK = collections.defaultdict(list)
for r in csv.DictReader(open(a.picks)): PK[r["rule"], (r["W"], r["nq"], r["nd"], r["deriv"])].append((r["alg"], int(r["QB"]), int(r["KB"])))
rules = list(dict.fromkeys(k[0] for k in PK)); deg = lambda s: min(int(s[1]), int(s[2])) - 1
def fall(v, t):
    if t in v: return t
    c = [x for x in v if x[0] == t[0] and x[1] <= t[1] and x[2] <= t[2]]; return max(c, key=lambda x: (x[1] * x[2], x[1])) if c else max(x for x in v if x[0] == t[0])
for W in sorted({s[0] for s in R[0]}):
    pts = [s for s in R[0] if s[0] == W]; T = {s: {t: st.median(m[s][t] for m in R) for t in R[0][s]} for s in pts}
    dv = sorted(100 * abs(m[s][t] / T[s][t] - 1) for m in R for s in pts for t in T[s])
    print(f"W={W}: {len(pts)} points, {N} runs, run/median-1 median {dv[len(dv)//2]:.2f}% p95 {dv[int(.95*len(dv))]:.1f}%")
    if N > 1:
        fl = [pc([max(R[i][s].values()) / R[i][s][max(T[s], key=lambda t: st.median(R[j][s][t] for j in range(N) if j != i))] for s in pts]) for i in range(N)]; print(f"  oracle noise floor {st.mean(fl):.2f}%")
    for n in rules:
        L = {s: max(T[s].values()) / T[s][PK[n, s][0]] for s in pts}; q = sorted(L.values()); w = max(L, key=L.get); one = [pc([max(m[s].values()) / m[s][PK[n, s][0]] for s in pts]) for m in R]; t3 = ""
        if N > 1:
            x = []
            for i in range(N):
                for s in pts:
                    k = max(PK[n, s][:3], key=lambda t: R[i][s][t]); mo = {t: st.median(R[j][s][t] for j in range(N) if j != i) for t in T[s]}; x.append(max(mo.values()) / mo[k])
            t3 = f" | top3, held-out runs {pc(x):.2f}"
        print(f"  {n:7s} mean {pc(q):6.2f} median {100*(q[len(q)//2]-1):5.1f} p95 {100*(q[int(.95*len(q))]-1):5.1f} worst {100*(q[-1]-1):5.1f} at {w[1:]} | single runs {min(one):.1f} to {max(one):.1f}{t3}")
    fp = lambda d, e: [max(T[s].values()) / T[s][fall(T[s], e if deg(s) >= 3 else d)] for s in pts]
    D = sorted({t for s in pts for t in T[s] if t[0] == "direct"}); E = sorted({t for s in pts for t in T[s] if t[0] == "eo"}); b = min(((pc(fp(d, e)), d, e) for d in D for e in E)); print(f"  best fixed pair fitted here: {b[1]} {b[2]} mean {b[0]:.2f}")
    for p in a.pair:
        d, e = [(lambda z: (z[0], int(z[1]), int(z[2])))(x.split(":")) for x in p.split(",")]; L = fp(d, e); print(f"  given pair {p}: mean {pc(L):.2f} worst {100*(max(L)-1):.1f}")
    r = {s: max(x for t, x in T[s].items() if t[0] == "eo") / max(x for t, x in T[s].items() if t[0] == "direct") for s in pts}
    print("  even-odd faster: p>=3 in", sum(r[s] > 1 for s in pts if deg(s) >= 3), "of", sum(deg(s) >= 3 for s in pts), "| exceptions", [(s[1:], round(r[s], 3)) for s in pts if deg(s) >= 3 and r[s] <= 1])
