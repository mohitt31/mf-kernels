#!/usr/bin/env python3
"""compare_selection.py - selection rules side by side on the fair-comparison CSVs (track F).

For every (W, p) with all FAIR tiles measured, each rule picks one tile and its regret is
measured best / measured speed of the pick (1.00 = the autotuning oracle). Rules:
    v1        model v1 (mfgen.py's analytic model)
    v2 g++    model v2, track F matcher, g++ audit calibration
    v2 clang  model v2, track F matcher, clang++ audit calibration
    Kempf     Kempf et al.'s hardware-agnostic fallback, flops x ilp x loads (baseline_kempf.py)
    FLOP      fewest FLOPs per call; ties -> larger tile (more reuse), then kernel name
              FLOPs do not depend on the tile, so FLOP's tile choice is a tie-break, not information.
              Also reported: FLOP (any tile) = expected regret with the tile drawn uniformly among
              the candidates of the FLOP-chosen algorithm (geo-mean over those tiles).
    FLOPfit   FLOP + register-fit tile (baseline_kempf.flopfit_pick): FLOP picks the algorithm, then the
              tile with the most accumulator chains whose live registers fit the register file
              (AVX2 16, AVX-512 32), ties -> larger KB; none fits -> fewest live registers.
Each regret is split into algorithm regret (best overall / best tile of the picked algorithm) and
tile regret (best tile of the picked algorithm / the pick); total = algorithm x tile. Summaries
give geo-mean, median, IQR and worst case; results/compare_selection_summary_dev.csv holds them.
Only measured template tiles appear here: the emitted kernels were never timed, so no rule's
pick of an emitted kernel can be scored (see mfgen2.py for those picks). No new timing runs.

This is the POOLED view (all runs of both compilers): kept as a labelled extra. A claim about
compilers is scored per compiler: --compiler g++|clang++ restricts the runs to that compiler and writes
compare_selection_<compiler>_dev.csv; analysis/score_percomp.py gives the full per-compiler tables
(own-compiler model v2, threshold baselines, run ranges, paired differences).

  python3 mfgen/gen/compare_selection.py [--machine dev_goldencove] [--march native] [--compiler g++]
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
RULES = ["v1", "v2 g++", "v2 clang", "Kempf", "FLOP", "FLOPfit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--march", default="native")
    ap.add_argument("--compiler", default=None, choices=["g++", "clang++"])
    args = ap.parse_args()
    mach = load_machine(args.machine)
    cal = {"g++": v2.load_calibration(args.march, "g++"), "clang++": v2.load_calibration(args.march, "clang++")}
    meas = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RES, f"fair_{args.compiler}_r*.csv" if args.compiler else "fair_*_r*.csv")):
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
                v2.load_tile_counts(comp)   # track M (no-op when results/tile_trace_native.csv is absent or MFG_V2_TILE=0)
                c2 = {nm: v2.cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach,
                                     cal[comp].get(v2.tmpl_name(nm, nq, nd, False)))[0]
                      for nm, (a, q, k) in names.items()}
                inv = {cfg: nm for nm, cfg in names.items()}
                picks[lab] = inv[v2.pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)]
            picks["Kempf"] = min(names, key=lambda k: (kempf.kempf_cost(names[k], nq, nd), k))
            picks["FLOP"] = min(names, key=lambda k: (kempf.flops(names[k][0], nq, nd), -names[k][1] * names[k][2], k))
            picks["FLOPfit"] = kempf.flopfit_pick(names, nq, nd, mach["isa_modes"][v2.v1.mode_of(W)]["R"])
            assert all(kempf.live_regs(a, nd, q, k) == v2.live_regs(a, nd, q, k) for a, q, k in names.values())
            reg = {r: best / m[picks[r]] for r in RULES}
            alg_of = lambda nm: names[nm][0]
            best_of = lambda a: max(m[k] for k in names if alg_of(k) == a)
            parts = {r: (best / best_of(alg_of(picks[r])), best_of(alg_of(picks[r])) / m[picks[r]]) for r in RULES}
            fa = alg_of(picks["FLOP"])
            flop_any = statistics.geometric_mean([best / m[k] for k in names if alg_of(k) == fa])
            for r in RULES:
                summ[(r, W)].append(reg[r]); summ[(r + "|alg", W)].append(parts[r][0]); summ[(r + "|tile", W)].append(parts[r][1])
            summ[("FLOP (any tile)", W)].append(flop_any)
            rows.append([W, p, max(m, key=m.get)] + [x for r in RULES for x in (picks[r], round(reg[r], 3))]
                        + [x for r in RULES for x in (round(parts[r][0], 3), round(parts[r][1], 3))] + [round(flop_any, 3)])
            print(f"{W:>2} {p:>2} {max(m, key=m.get):12} "
                  + " ".join(f"{reg[r]:5.2f} [{picks[r]:>10}]" for r in RULES))
    print()
    for W in (4, 8):
        for r in RULES:
            v = summ[(r, W)]
            if v:
                print(f"W={W} {r:9}: geo-mean {statistics.geometric_mean(v):.3f}, worst {max(v):.2f}, "
                      f"perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    sfx = f"_{args.compiler}" if args.compiler else ""
    out = os.path.join(RES, f"compare_selection{sfx}_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["W", "p", "measured_best"] + [f"{s}_{r.replace(' ', '_')}" for r in RULES for s in ("pick", "regret")]
                   + [f"{s}_{r.replace(' ', '_')}" for r in RULES for s in ("algregret", "tileregret")] + ["regret_FLOP_anytile"])
        w.writerows(rows)
    sm = os.path.join(RES, f"compare_selection_summary{sfx}_dev.csv")
    with open(sm, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["W", "rule", "part", "n", "geomean", "median", "q1", "q3", "worst", "perfect"])
        for W in (4, 8):
            for r in RULES + ["FLOP (any tile)"]:
                for part in (("total", "alg", "tile") if r in RULES else ("total",)):
                    v = summ[(r if part == "total" else f"{r}|{part}", W)]
                    if not v:
                        continue
                    q = statistics.quantiles(v, n=4, method="inclusive")
                    w.writerow([W, r, part, len(v), round(statistics.geometric_mean(v), 4), round(statistics.median(v), 4),
                                round(q[0], 4), round(q[2], 4), round(max(v), 4), sum(x < 1.0001 for x in v)])
    print(f"wrote {sm}")
    for W in (4, 8):
        print(f"W={W} " + "; ".join(f"{r}: alg {statistics.geometric_mean(summ[(r + '|alg', W)]):.3f} x tile "
                                     f"{statistics.geometric_mean(summ[(r + '|tile', W)]):.3f}" for r in RULES)
              + f"; FLOP (any tile) {statistics.geometric_mean(summ[('FLOP (any tile)', W)]):.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
