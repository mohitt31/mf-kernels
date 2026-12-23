#!/usr/bin/env python3
"""boot_select.py - review rows 12, 5 and 13 on the fair-comparison runs, with run-level bootstrap CIs.

Inputs (all already in results/): the 6 fair runs fair_{g++,clang++}_r{1,2,3}.csv (kernel-level,
one 1D contraction pass in cache), the 6 layout runs layout_dev_{g++,clang++}_r{1,2,3}.csv, model v1
(model_v1.py, unchanged) and model v2 (model_v2.py with its audit calibration). Nothing is timed here.

Bootstrap: resampling unit = one run (a whole CSV), B replicates with replacement, seed 1.
Per replicate the per-kernel throughput is the median over the resampled runs (the aggregation
gen/compare_selection.py uses), except where "paired" is said: then each run's own
even-odd/direct ratio is formed first and the median of those ratios is taken. Pairing cancels the
dev VM's run-to-run clock swings (both kernels of a ratio were timed minutes apart in the same run),
so it is the primary estimator for the crossover; the unpaired one reproduces the earlier review
(handoff boot_fair.py, byte-identical numbers for its definitions).

1. Row 13, crossover: two definitions, both reported
     first-win   = smallest p whose even-odd/direct ratio is >= 1
     always-wins = smallest p from which the ratio is > 1 at every higher p (9 = never)
   plus P(even-odd faster) per degree.
2. Row 12, ablation: selection regret (total = algorithm x tile, as in compare_selection.py) of
   model v1 and model v2 (clang and g++ calibrations) with one term dropped at a time:
     latency   accumulator-latency bound N_FMA * L / A   (A -> infinity in core_cycles)
     spill     v1's register-pressure spill term          (spill_extra -> 0; v2's audited loops keep the
               spills the compiler really emitted, so for v2 this only touches un-audited/fused parts)
     tiebreak  v2's register-pressure tie-break in pick() (plain min cost)
     ecm       L1<->L2 ECM term. It does not enter kernel-level selection (the fair kernels run in L1),
               so it is ablated where it acts: the BP1 layout choice (cross- vs within-element),
               scored against the measured layout runs.
   Patching is done in this process only (module attributes); model_v1.py is not edited and the
   default ("none") rows equal compare_selection.py.
3. Row 5, autotuning proxy: leave-one-run-out. The tuner times candidates in one run (the tuning run)
   and its pick is scored on the median of the other five runs, next to the model's pick scored on the
   same five. Tuners: all candidates (oracle autotuner), the model's top 2 and top 3 by predicted cost.
   Cost = kernel timings per shape. The real harness for Shakti is bench/autotune.cpp.

Per compiler (track R): --compiler g++|clang++ keeps only that compiler's runs and scores only that
compiler's own model v2; without --compiler all runs are pooled (a labelled extra). Shakti:
  --machine skylake_gold6148 --march skylake-avx512 --cal RUN/audit_v2_skylake-avx512.csv
  --tile-trace RUN/tile_trace_shakti.csv --compiler g++ --tag shakti_g++
The development machine file is refused for a non-dev tag. Full per-compiler tables with threshold
baselines and paired differences: analysis/score_percomp.py.

Usage: python3 mfgen/analysis/boot_select.py [--B 10000] [--machine dev_goldencove]
Writes results/boot_{crossover,eo_ratio,ablation,ablation_layout,autotune}_dev.csv
"""
import argparse, csv, glob, math, os, random, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
import model_v0  # noqa: E402
import model_v1 as v1  # noqa: E402
import model_v2 as v2  # noqa: E402
import baseline_kempf as kempf  # noqa: E402

RES = os.path.join(HERE, "..", "results")
P = range(1, 9)
DIRECT = {4: ["fx4_q2k4", "fx4_q4k2"], 8: ["fx8_q4k4"]}
EO = {4: ["eofx4_q1k4", "eofx4_q2k2"], 8: ["eofx8_q2k4", "eofx8_q4k2"]}
geo = lambda v: math.exp(sum(math.log(x) for x in v) / len(v))


V2LAB = {"clang++": "v2 clang", "g++": "v2 g++"}
V2RULES = ["v2 clang", "v2 g++"]
TILE_PATH = [None]


def compiler_of(path):
    b = os.path.basename(path)
    for c in ("clang++", "g++", "icpx"):
        if b.startswith(f"fair_{c}_") or b.startswith(f"layout_dev_{c}_"):
            return c
    pre = os.path.basename(os.path.dirname(path)).split("_")[0]
    return {"gcc": "g++", "clang": "clang++", "icx": "icpx"}.get(pre)


def load_runs(pattern, key, val):
    runs = []
    for path in sorted(glob.glob(os.path.join(RES, pattern), recursive=True)):
        d = {}
        for r in csv.DictReader(open(path)):
            d[key(r)] = val(r)
        runs.append((os.path.basename(path), d))
    return runs


def medians(sample):
    keys = set().union(*[d.keys() for d in sample])
    return {k: st.median([d[k] for d in sample if k in d]) for k in keys}


def ci(v, B):
    v = sorted(v)
    return v[int(0.025 * B)], v[int(0.975 * B) - 1]


# ----------------------------------------------------------------- crossover
def ratio_unpaired(m, W, p):
    return max(m[(k, W, p)] for k in EO[W]) / max(m[(k, W, p)] for k in DIRECT[W])


def ratio_paired(sample, W, p):
    return st.median(max(d[(k, W, p)] for k in EO[W]) / max(d[(k, W, p)] for k in DIRECT[W]) for d in sample)


def crossovers(rat):
    first = next((p for p in P if rat[p] >= 1.0), 9)
    always = next((p for p in P if all(rat[q] > 1.0 for q in range(p, 9))), 9)
    return first, always


# ----------------------------------------------------------------- selection
def default_picks(mach, cal, rules=None):
    """picks[(rule, W, p)] = kernel name; also the cost ranking for the autotuning hybrids."""
    if rules is None:
        rules = ["v1"] + V2RULES + ["FLOPfit"]
    picks, rank = {}, {}
    for W in (4, 8):
        names = v2.FAIR[W]
        for p in P:
            nq, nd = p + 2, p + 1
            if "v1" in rules:
                c1 = {nm: (v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                           v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
                      for nm, (a, q, k) in names.items()}
                picks[("v1", W, p)] = min(c1, key=c1.get)
                rank[("v1", W, p)] = sorted(c1, key=lambda k: (c1[k], k))
            for comp, lab in (("clang++", "v2 clang"), ("g++", "v2 g++")):
                if lab not in rules:
                    continue
                if TILE_PATH[0]:
                    v2.load_tile_counts(comp, TILE_PATH[0]) if os.path.exists(TILE_PATH[0]) else v2.TILE_ROWS.clear()
                else:
                    v2.load_tile_counts(comp)   # track M (no-op when results/tile_trace_native.csv is absent or MFG_V2_TILE=0)
                c2 = {nm: v2.cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, cal[comp].get(v2.tmpl_name(nm, nq, nd, False)))[0]
                      for nm, (a, q, k) in names.items()}
                inv = {cfg: nm for nm, cfg in names.items()}
                picks[(lab, W, p)] = inv[v2.pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)]
                rank[(lab, W, p)] = sorted(c2, key=lambda k: (c2[k], k))
    if "FLOPfit" in rules:
        for W in (4, 8):
            names = v2.FAIR[W]
            R = mach["isa_modes"][v1.mode_of(W)]["R"]
            for p in P:
                picks[("FLOPfit", W, p)] = kempf.flopfit_pick(names, p + 2, p + 1, R)
    return picks, rank


def regret_parts(m, W, p, pick):
    names = v2.FAIR[W]
    alg = lambda k: names[k][0]
    best = max(m[(k, W, p)] for k in names)
    best_alg = max(m[(k, W, p)] for k in names if alg(k) == alg(pick))
    return best / best_alg, best_alg / m[(pick, W, p)]


class Patch:
    """Drop one model term in this process only."""
    def __init__(self, drop):
        self.drop = drop

    def __enter__(self):
        self.saved = (v1.core_cycles, v2.core_cycles, v1.spill_extra, v2.pick, v1.ecm_pass)
        if self.drop == "latency":
            cc = model_v0.core_cycles
            f = lambda counts, A, mach, mode: cc(counts, 1e18, mach, mode)
            v1.core_cycles = v2.core_cycles = f
        elif self.drop == "spill":
            v1.spill_extra = lambda live, R, reserve=1: 0
        elif self.drop == "tiebreak":
            v2.pick = lambda cands, costs, ND, eps=0.01: min(cands, key=lambda c: (costs[c], c))
        elif self.drop == "ecm":
            v1.ecm_pass = lambda acc, ws, tr, mach, mode: (acc.cyc, 0.0)
        return self

    def __exit__(self, *a):
        v1.core_cycles, v2.core_cycles, v1.spill_extra, v2.pick, v1.ecm_pass = self.saved


# ----------------------------------------------------------------- layout
def layout_runs(pattern):
    runs = []
    for path in sorted(glob.glob(os.path.join(RES, pattern), recursive=True)):
        d = defaultdict(lambda: math.inf)
        for r in csv.DictReader(open(path)):
            key = (r["layout"] if r["layout"] == "cross" else "within", int(r["W"]), int(r["p"]))
            d[key] = min(d[key], float(r["sec_per_elem"]))
        runs.append((os.path.basename(path), dict(d)))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--march", default="native")
    ap.add_argument("--results", default=None, help="folder with the runs (default mfgen/results); outputs go there too")
    ap.add_argument("--fair-glob", default="fair_*_r*.csv", help="kernel-level runs, one CSV per run (Shakti: '**/tiled.csv')")
    ap.add_argument("--layout-glob", default="layout_dev_*_r*.csv")
    ap.add_argument("--tag", default="dev", help="output suffix: boot_*_<tag>.csv")
    ap.add_argument("--compiler", default=None, choices=["g++", "clang++", "icpx"],
                    help="score one compiler's runs only, with that compiler's own model v2 ('v2 own'); "
                         "the default (no filter) pools all runs and is a labelled extra, not the headline")
    ap.add_argument("--cal", default=None, help="model v2 calibration CSV (Shakti: RUN/audit_v2_skylake-avx512.csv)")
    ap.add_argument("--tile-trace", default=None, help="model v2 tile-trace CSV (Shakti: RUN/tile_trace_shakti.csv)")
    ap.add_argument("--allow-dev-machine", action="store_true")
    a = ap.parse_args()
    if a.machine.startswith("dev") and not a.tag.startswith("dev") and not a.allow_dev_machine:
        sys.exit(f"refusing: machine file '{a.machine}' is the development machine but --tag is '{a.tag}'; "
                 f"pass the run's own machine file (e.g. skylake_gold6148) or --allow-dev-machine")
    global RES
    if a.results:
        RES = os.path.abspath(a.results)
    B = a.B
    mach = model_v0.load_machine(a.machine)
    cal = {}
    for comp in ("g++", "clang++"):
        try:
            cal[comp] = v2.load_calibration(a.march, comp, a.cal) if a.cal else v2.load_calibration(a.march, comp)
        except Exception as e:   # noqa: BLE001
            print(f"no v2 calibration for {comp}: {e}")
    if a.tile_trace:
        TILE_PATH[0] = a.tile_trace
    runs = load_runs(a.fair_glob, lambda r: (r["kernel"], int(r["W"]), int(r["p"])), lambda r: float(r["gflops"]))
    if a.compiler:
        runs = [(n, d) for n, d in runs if compiler_of(os.path.join(RES, n)) == a.compiler]
        if not runs:
            sys.exit(f"no runs of {a.compiler}")
    V2RULES[:] = ([V2LAB[a.compiler]] if a.compiler in V2LAB else []) if a.compiler else ["v2 clang", "v2 g++"]
    V2RULES[:] = [r for r in V2RULES if {"v2 clang": "clang++", "v2 g++": "g++"}[r] in cal]
    print("fair runs:", [n for n, _ in runs])
    random.seed(1)
    samples = [[random.choice(runs)[1] for _ in runs] for _ in range(B)]
    rep_m = [medians(s) for s in samples]
    allm = medians([d for _, d in runs])

    # ---- 1. crossover
    out = []
    ratio_rows = []
    for W in (4, 8):
        for est in ("paired", "unpaired"):
            f = (lambda s, m, p: ratio_paired(s, W, p)) if est == "paired" else (lambda s, m, p: ratio_unpaired(m, W, p))
            pt = {p: f([d for _, d in runs], allm, p) for p in P}
            reps = [{p: f(s, m, p) for p in P} for s, m in zip(samples, rep_m)]
            for p in P:
                v = [r[p] for r in reps]
                lo, hi = ci(v, B)
                ratio_rows.append([W, p, est, f"{pt[p]:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{sum(x > 1 for x in v) / B:.3f}"])
            xp = crossovers(pt)
            xr = [crossovers(r) for r in reps]
            for i, nm in enumerate(("first-win", "always-wins")):
                v = [x[i] for x in xr]
                lo, hi = ci(v, B)
                dist = defaultdict(int)
                for x in v:
                    dist[x] += 1
                out.append([W, est, nm, xp[i], lo, hi, f"{dist.get(3, 0) / B:.3f}",
                            " ".join(f"{k}:{c / B:.2f}" for k, c in sorted(dist.items()))])
    with open(os.path.join(RES, f"boot_eo_ratio_{a.tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["W", "p", "estimator", "eo_over_direct", "ci95_lo", "ci95_hi", "P_eo_faster"])
        w.writerows(ratio_rows)
    with open(os.path.join(RES, f"boot_crossover_{a.tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["W", "estimator", "definition", "crossover", "ci95_lo", "ci95_hi", "share_at_p3", "distribution (p:share; 9 = never)"])
        w.writerows(out)
    for r in out:
        print("crossover", r[:6])

    # ---- 2. ablation (kernel-level selection)
    abl = []
    pick_sets = {}
    for drop in ("none", "latency", "spill", "tiebreak"):
        with Patch(drop):
            pk, rk = default_picks(mach, cal)
        pick_sets[drop] = (pk, rk)
        for rule in ["v1"] + V2RULES + ["FLOPfit"]:
            if drop == "tiebreak" and rule == "v1":
                continue
            if rule == "FLOPfit" and drop != "none":   # a model-free baseline: no model term to drop
                continue
            for W in (4, 8):
                def stat(m):
                    parts = [regret_parts(m, W, p, pk[(rule, W, p)]) for p in P]
                    return geo([x * y for x, y in parts]), geo([x for x, _ in parts]), geo([y for _, y in parts])
                pt = stat(allm)
                reps = [stat(m) for m in rep_m]
                row = [drop, rule, W, " ".join(pk[(rule, W, p)].split("_")[0] + "_" + pk[(rule, W, p)].split("_")[1] for p in P)]
                for i in range(3):
                    lo, hi = ci([r[i] for r in reps], B)
                    row += [f"{pt[i]:.4f}", f"{lo:.4f}", f"{hi:.4f}"]
                row.append(sum(regret_parts(allm, W, p, pk[(rule, W, p)])[0] * regret_parts(allm, W, p, pk[(rule, W, p)])[1] < 1.0001 for p in P))
                abl.append(row)
                print(f"ablation drop={drop:8} {rule:8} W={W}: total {pt[0]:.3f} alg {pt[1]:.3f} tile {pt[2]:.3f}")
    with open(os.path.join(RES, f"boot_ablation_{a.tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["drop", "rule", "W", "picks_p1..p8", "total", "total_lo", "total_hi", "alg", "alg_lo", "alg_hi",
                    "tile", "tile_lo", "tile_hi", "perfect_of_8"])
        w.writerows(abl)

    # ---- 2b. ablation of the ECM term on the BP1 layout choice
    lruns = layout_runs(a.layout_glob)
    if a.compiler:
        lruns = [(n, d) for n, d in lruns if compiler_of(os.path.join(RES, n)) == a.compiler]
    if not lruns:
        print('no layout runs for this selection: layout ablation skipped')
    else:
        random.seed(2)
        lsamples = [[random.choice(lruns)[1] for _ in lruns] for _ in range(B)]
        lrep = [medians(s) for s in lsamples]
        lall = medians([d for _, d in lruns])
        lab = []
        for drop in ("none", "ecm", "spill", "latency"):
            with Patch(drop):
                pred = {}
                for W in (4, 8):
                    for p in P:
                        c, wb, wp = v1.bp1_best(W, p, mach)
                        pred[(W, p)] = "cross" if c <= min(wb, wp) else "within"
            for W in (4, 8):
                ps = [p for p in P if ("cross", W, p) in lall and ("within", W, p) in lall]
                def stat(m):
                    hits = sum(pred[(W, p)] == ("cross" if m[("cross", W, p)] <= m[("within", W, p)] else "within") for p in ps)
                    reg = geo([m[(pred[(W, p)], W, p)] / min(m[("cross", W, p)], m[("within", W, p)]) for p in ps])
                    return hits, reg
                pt = stat(lall)
                reps = [stat(m) for m in lrep]
                hlo, hhi = ci([r[0] for r in reps], B)
                rlo, rhi = ci([r[1] for r in reps], B)
                lab.append([drop, W, len(ps), "".join("C" if pred[(W, p)] == "cross" else "w" for p in ps), pt[0], hlo, hhi,
                            f"{pt[1]:.4f}", f"{rlo:.4f}", f"{rhi:.4f}"])
                print(f"layout drop={drop:8} W={W}: predicted {lab[-1][3]} hits {pt[0]}/{len(ps)} [{hlo},{hhi}] regret {pt[1]:.3f}")
        with open(os.path.join(RES, f"boot_ablation_layout_{a.tag}.csv"), "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["drop", "W", "n_degrees", "predicted_layout_p1..(C=cross,w=within)", "hits", "hits_lo", "hits_hi",
                        "time_regret", "regret_lo", "regret_hi"])
            w.writerows(lab)

    # ---- 3. autotuning proxy (leave one run out)
    pk, rk = pick_sets["none"]
    at = []
    for W in (4, 8):
        names = list(v2.FAIR[W])
        tuners = [("model v1 (no timing)", 0, "v1")]
        tuners += [(f"model {r} (no timing)", 0, r) for r in V2RULES]
        tuners += [("FLOP + register-fit (no timing)", 0, "FLOPfit"), ("v1 top-2 timed", 2, "v1"), ("v1 top-3 timed", 3, "v1")]
        tuners += [(f"{r} top-{k} timed", k, r) for r in V2RULES for k in (2, 3)]
        tuners += [("time all (autotuner)", len(names), None)]
        for lab_, k, rule in tuners:
            per_run = []
            for i, (_, tune) in enumerate(runs):
                held = medians([d for j, (_, d) in enumerate(runs) if j != i])
                regs = []
                for p in P:
                    if k == 0:
                        pick = pk[(rule, W, p)]
                    else:
                        cand = names if rule is None else rk[(rule, W, p)][:k]
                        pick = max(cand, key=lambda c: tune[(c, W, p)])
                    best = max(held[(c, W, p)] for c in names)
                    regs.append(best / held[(pick, W, p)])
                per_run.append(geo(regs))
            ntimed = (k if k else 0) * len(P)
            at.append([W, lab_, ntimed, f"{geo(per_run):.4f}", f"{min(per_run):.4f}", f"{max(per_run):.4f}"])
            print(f"autotune W={W} {lab_:28} timings {ntimed:3}: regret {geo(per_run):.3f} (runs {min(per_run):.3f}-{max(per_run):.3f})")
    with open(os.path.join(RES, f"boot_autotune_{a.tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["W", "tuner", "kernel_timings_for_8_degrees", "regret_geomean_over_tuning_runs", "min_over_runs", "max_over_runs"])
        w.writerows(at)
    print(f"wrote {RES}/boot_{{eo_ratio,crossover,ablation,ablation_layout,autotune}}_{a.tag}.csv")


if __name__ == "__main__":
    main()
