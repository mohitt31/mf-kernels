#!/usr/bin/env python3
"""quad_regret.py - selection regret over the three quadrature rules (Track J), stdlib only.

    python3 mfgen/bench/quad/quad_regret.py results_quad/*.csv \
        --frozen mfgen/results/frozen_pred_quad_skylake_gold6148_v1.csv [--compiler clang++] [--out regret.csv]

Regret of a rule at one point = measured best / measured speed of the rule's pick
(1.00 = perfect; medians over all repetitions and allocations). A point is
(W, quadrature rule, p, orientation, value/derivative). Rules compared:
  model     the frozen pick (the .sha256 next to the frozen CSV is checked first)
  flops     fewest-FLOPs rule, same count as gen/compare_selection.py (baseline_kempf.flops on the
            kernel's own shape, rows x contracted): picks the algorithm with fewer FLOPs per call
            (direct on a tie); the tile is not decided by FLOPs, so it is reported as the geometric
            mean over that algorithm's tiles (no lucky tie-break)
  flopfit   FLOP + register-fit tile (baseline_kempf.flopfit_pick, same rule as gen/compare_selection.py):
            FLOP picks the algorithm, then the tile with the most accumulator chains whose live
            registers fit the register file; none fits -> fewest live registers
  fixed     the fixed default tile (direct q2k4 for W=4, q4k4 for W=8)
plus algorithm-level regret (best overall / best kernel of the chosen algorithm), which is
the even-odd-or-direct decision the paper is about.
Rows flagged wrong (max_err > 1e-12) are dropped and counted.
"""
import argparse
import csv
import glob
import hashlib
import os
import statistics
import sys
from collections import defaultdict

DEFAULT = {4: "fx4_q2k4", 8: "fx8_q4k4"}
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gen"))
from baseline_kempf import flops as flop_count, flopfit_pick, R_OF_W  # noqa: E402  (one FLOP count for the whole paper)


def read_frozen(path):
    sha = os.path.splitext(path)[0] + ".sha256"
    if os.path.exists(sha):
        want = open(sha).read().split()[0]
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if want != got:
            sys.exit(f"frozen file {path} does not match its sha256: refusing to score")
        print(f"frozen predictions verified: {os.path.basename(path)} sha256 {got[:16]}...")
    else:
        print(f"WARNING: no {os.path.basename(sha)}; predictions are not verifiably frozen")
    lines = [ln for ln in open(path) if not ln.startswith("#")]
    picks = {}
    for r in csv.DictReader(lines):
        picks[(int(r["W"]), int(r["rule"]), int(r["p"]), r["orient"], int(r["deriv"]))] = r["model_pick"]
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--frozen", default=None)
    ap.add_argument("--compiler", default=None, help="only rows with this MFG_COMPILER value")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = sorted({p for x in a.inputs for p in (glob.glob(x) or [x]) if os.path.isfile(p)})
    meas = defaultdict(lambda: defaultdict(list))
    alg_of, tile_of, dropped = {}, {}, 0
    for p in paths:
        for r in csv.DictReader(open(p)):
            if a.compiler and r["compiler"] != a.compiler:
                continue
            if float(r["max_err"]) > 1e-12:
                dropped += 1
                continue
            W, rule, pp, orient = int(r["W"]), int(r["rule"]), int(r["p"]), r["orient"]
            derivs = (0, 1) if r["alg"] == "direct" else (int(r["deriv"]),)   # direct: one timing serves both
            for d in derivs:
                meas[(W, rule, pp, orient, d)][r["kernel"]].append(float(r["gflops"]))
            alg_of[r["kernel"]] = r["alg"]
            tile_of[r["kernel"]] = (r["alg"], int(r["qb"]), int(r["kb"]))
    picks = read_frozen(a.frozen) if a.frozen else {}
    rows, summ = [], defaultdict(list)
    for key in sorted(meas):
        m = {k: statistics.median(v) for k, v in meas[key].items()}
        W = key[0]
        best = max(m.values())
        eo = [k for k in m if alg_of[k] == "eo"]
        dr = [k for k in m if alg_of[k] == "direct"]
        if not eo or not dr:
            continue
        W_, rule_, p_, orient_ = key[0], key[1], key[2], key[3]
        nq_, nd_ = p_ + rule_, p_ + 1
        R_, C_ = (nq_, nd_) if orient_ == "interp" else (nd_, nq_)
        fa = "eo" if flop_count("eo", R_, C_) < flop_count("direct", R_, C_) else "direct"
        r_flops = statistics.geometric_mean([best / m[k] for k in (eo if fa == "eo" else dr)])
        r_fixed = best / m[DEFAULT[W]] if DEFAULT[W] in m else float("nan")
        alg_best = {"eo": max(m[k] for k in eo), "direct": max(m[k] for k in dr)}
        pick = picks.get(key)
        r_model = best / m[pick] if pick in m else float("nan")
        r_model_alg = best / alg_best[alg_of[pick]] if pick in m else float("nan")
        r_flops_alg = best / alg_best[fa]
        ff = flopfit_pick({k: tile_of[k] for k in m}, R_, C_, R_OF_W[W])
        r_flopfit = best / m[ff]
        rows.append([*key, max(m, key=m.get), pick or "", round(r_model, 4), round(r_model_alg, 4),
                     round(r_flops, 4), round(r_flops_alg, 4), round(r_fixed, 4), ff, round(r_flopfit, 4)])
        for name, v in (("model", r_model), ("model_alg", r_model_alg), ("flops", r_flops),
                        ("flops_alg", r_flops_alg), ("fixed", r_fixed), ("flopfit", r_flopfit)):
            if v == v:   # not NaN
                summ[(W, key[1], name)].append(v)
                summ[(W, "all", name)].append(v)
    print(f"{len(rows)} points, {dropped} wrong rows dropped")
    for (W, rule, name) in sorted(summ, key=lambda t: (t[0], str(t[1]), t[2])):
        v = summ[(W, rule, name)]
        print(f"W={W} rule={'q' + str(rule) if rule != 'all' else 'all':4} {name:10} geo-mean regret "
              f"{(statistics.geometric_mean(v) - 1) * 100:6.2f}%  median {statistics.median(v):.3f}  worst {max(v):.3f}  perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["W", "rule", "p", "orient", "deriv", "measured_best", "model_pick", "regret_model",
                        "regret_model_alg", "regret_flops_mean_tile", "regret_flops_alg", "regret_fixed",
                        "flopfit_pick", "regret_flopfit"])
            w.writerows(rows)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
