#!/usr/bin/env python3
"""compare_selection.py - selection rules side by side on the fair-comparison CSVs (track F).

For every (W, p) with all FAIR tiles measured, each rule picks one tile and its regret is
measured best / measured speed of the pick (1.00 = the autotuning oracle). Rules:
    v1        model v1 (mfgen.py's analytic model)
    v2 g++    model v2, track F matcher, g++ audit calibration
    v2 clang  model v2, track F matcher, clang++ audit calibration
    Kempf     Kempf et al.'s hardware-agnostic fallback, flops x ilp x loads (baseline_kempf.py)
    FLOP      fewest FLOPs per call; ties -> larger tile (more reuse)
Only measured template tiles appear here: the emitted kernels were never timed, so no rule's
pick of an emitted kernel can be scored (see mfgen2.py for those picks). No new timing runs.

  python3 mfgen/gen/compare_selection.py [--machine dev_goldencove] [--march native]
"""
import argparse, csv, glob, os, statistics, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import baseline_kempf as kempf  # noqa: E402
import model_v2 as v2  # noqa: E402
from model_v0 import load_machine  # noqa: E402

RES = os.path.join(HERE, "..", "results")
RULES = ["v1", "v2 g++", "v2 clang", "Kempf", "FLOP"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--march", default="native")
    args = ap.parse_args()
    mach = load_machine(args.machine)
    cal = {"g++": v2.load_calibration(args.march, "g++"), "clang++": v2.load_calibration(args.march, "clang++")}
    meas = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RES, "fair_*_r*.csv")):
        for r in csv.DictReader(open(path)):
            meas[(int(r["W"]), int(r["p"]))][r["kernel"]].append(float(r["gflops"]))
    rows, summ = [], defaultdict(list)
    print("regret = measured best / measured speed of the pick; [pick] in brackets")
    print(f"{'W':>2} {'p':>2} {'best':12} " + " ".join(f"{r:>18}" for r in RULES))
    for W in (4, 8):
        names = v2.FAIR[W]
        for p in range(1, 9):
            m = {k: statistics.median(v) for k, v in meas[(W, p)].items() if k in names}
            if len(m) < len(names):
                continue
            nq, nd = p + 2, p + 1
            best = max(m.values())
            picks = {}
            c1 = {nm: (v2.v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                       v2.v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
                  for nm, (a, q, k) in names.items()}
            picks["v1"] = min(c1, key=c1.get)
            for comp, lab in (("g++", "v2 g++"), ("clang++", "v2 clang")):
                c2 = {nm: v2.cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach,
                                     cal[comp].get(v2.tmpl_name(nm, nq, nd, False)))[0]
                      for nm, (a, q, k) in names.items()}
                inv = {cfg: nm for nm, cfg in names.items()}
                picks[lab] = inv[v2.pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)]
            picks["Kempf"] = min(names, key=lambda k: (kempf.kempf_cost(names[k], nq, nd), k))
            picks["FLOP"] = min(names, key=lambda k: (kempf.flops(names[k][0], nq, nd), -names[k][1] * names[k][2], k))
            reg = {r: best / m[picks[r]] for r in RULES}
            for r in RULES:
                summ[(r, W)].append(reg[r])
            rows.append([W, p, max(m, key=m.get)] + [x for r in RULES for x in (picks[r], round(reg[r], 3))])
            print(f"{W:>2} {p:>2} {max(m, key=m.get):12} "
                  + " ".join(f"{reg[r]:5.2f} [{picks[r]:>10}]" for r in RULES))
    print()
    for W in (4, 8):
        for r in RULES:
            v = summ[(r, W)]
            if v:
                print(f"W={W} {r:9}: geo-mean {statistics.geometric_mean(v):.3f}, worst {max(v):.2f}, "
                      f"perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    out = os.path.join(RES, "compare_selection_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["W", "p", "measured_best"] + [f"{s}_{r.replace(' ', '_')}" for r in RULES for s in ("pick", "regret")])
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
