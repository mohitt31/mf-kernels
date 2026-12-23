#!/usr/bin/env python3
"""compare_m4_v1n.py - Apple M4 measurements vs the frozen model-v1n predictions (results/frozen_pred_m4_v1n.*).

1. Verifies the freeze: every file in results/frozen_pred_m4_v1n.sha256 hashes as committed, and
   predict_m4_v1n.render() still reproduces the frozen .txt and .csv byte for byte.
2. Reads within_bench_neon.csv and layout_bench_neon.csv from the M4 run directory (heldout/run_m4.sh
   output) and applies rules W1-W3 and L1-L2 exactly as written in the frozen file (TIE, EQ_TOL are
   imported from the hashed predictor, so they cannot drift).
3. Prints one verdict line per case and a summary per rule; --csv writes the per-case table.

    python3 mfgen/heldout/compare_m4_v1n.py <m4 results dir> [--csv out.csv]
"""
import csv, hashlib, os, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import predict_m4_v1n as pr  # noqa: E402


def verify():
    ok = True
    for line in open(os.path.join(MF, "results", "frozen_pred_m4_v1n.sha256")):
        h, path = line.split()
        good = hashlib.sha256(open(os.path.join(MF, path), "rb").read()).hexdigest() == h
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {path}")
    txt, csv_text = pr.render()
    for ext, s in (("txt", txt), ("csv", csv_text)):
        same = open(os.path.join(MF, "results", f"frozen_pred_m4_v1n.{ext}")).read() == s
        ok &= same
        print(f"  {'OK  ' if same else 'FAIL'} render() reproduces frozen_pred_m4_v1n.{ext}")
    return ok


def measured(path, keycols, val):
    g = defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[tuple(r[c] for c in keycols)].append(float(r[val]))
    return {k: st.median(v) for k, v in g.items()}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = sys.argv[1]
    print("0) frozen inputs")
    if not verify():
        sys.exit("frozen files do not verify: stop (see results/FROZEN_README.md)")
    out = []
    summ = defaultdict(lambda: [0, 0])

    def verdict(rule, case, hit, detail):
        summ[rule][0] += hit; summ[rule][1] += 1
        out.append(dict(rule=rule, case=case, verdict="HIT" if hit else "MISS", detail=detail))

    pred = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(MF, "results", "frozen_pred_m4_v1n.csv"))):
        pred[(r["bench"], int(r["p"]))][r["variant"]] = float(r["pred_flop_per_cycle"])
    wb = os.path.join(d, "within_bench_neon.csv")
    if os.path.exists(wb):
        m = measured(wb, ("kernel", "p"), "useful_gflops")
        for KB in (2, 4, 8):
            for p in pr.PS:
                names = {f: f"neon_{f}_k{KB}" for f in ("bcast", "scalar", "perm", "lane")}
                if not all((names[f], str(p)) in m for f in names):
                    continue
                ms = {f: m[(names[f], str(p))] for f in names}
                ps = {f: pred[("within", p)][names[f]] for f in names}
                pw, mw = max(ps, key=ps.get), max(ms, key=ms.get)
                verdict("W1", f"k{KB} p{p}", ms[pw] >= (1 - pr.TIE) * ms[mw], f"predicted {pw}, measured best {mw} ({ms[pw] / ms[mw]:.2f})")
                verdict("W2", f"k{KB} p{p}", ms["lane"] / ms["perm"] >= 1 - pr.TIE, f"lane/perm measured {ms['lane'] / ms['perm']:.2f}")
                verdict("W3", f"k{KB} p{p}", abs(ms["bcast"] / ms["scalar"] - 1) <= pr.EQ_TOL, f"bcast/scalar measured {ms['bcast'] / ms['scalar']:.2f}")
    else:
        print(f"  no {wb}")
    lb = os.path.join(d, "layout_bench_neon.csv")
    if os.path.exists(lb):
        m = measured(lb, ("layout", "variant", "p"), "useful_gflops")
        for p in pr.PS:
            mc = {v: x for (l, v, pp), x in m.items() if l == "cross" and pp == str(p)}
            mwt = {v: x for (l, v, pp), x in m.items() if l == "within" and pp == str(p)}
            if not mc or not mwt:
                continue
            pp_ = pred[("layout", p)]
            pcross = max(pp_[v] for v in mc if v in pp_)
            pwithin = max(pp_[v] for v in mwt if v in pp_)
            plw = "cross" if pcross >= pwithin else "within"
            meas = {"cross": max(mc.values()), "within": max(mwt.values())}
            mlw = max(meas, key=meas.get)
            verdict("L1", f"p{p}", meas[plw] >= (1 - pr.TIE) * meas[mlw], f"predicted {plw}, measured {mlw} ({meas[plw] / meas[mlw]:.2f})")
            pform = max((v for v in mwt if v in pp_), key=lambda v: pp_[v])
            mform = max(mwt, key=mwt.get)
            verdict("L2", f"p{p}", mwt[pform] >= (1 - pr.TIE) * mwt[mform], f"predicted {pform}, measured best {mform} ({mwt[pform] / mwt[mform]:.2f})")
    else:
        print(f"  no {lb}")
    print("1) per case")
    for r in out:
        print(f"  {r['rule']} {r['case']:8} {r['verdict']:4}  {r['detail']}")
    print("2) summary (rules as frozen in results/frozen_pred_m4_v1n.txt)")
    for rule in sorted(summ):
        h, n = summ[rule]
        print(f"  {rule}: {h}/{n} hits")
    if "--csv" in sys.argv:
        path = sys.argv[sys.argv.index("--csv") + 1]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["rule", "case", "verdict", "detail"], lineterminator="\n")
            w.writeheader(); w.writerows(out)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
