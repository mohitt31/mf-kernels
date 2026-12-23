#!/usr/bin/env python3
"""score_percomp.py - kernel-level selection scored per compiler, with threshold baselines and paired CIs.

A claim about compilers is scored compiler by compiler: each compiler's runs form their own data set,
model v2 is the one calibrated from THAT compiler's code ("v2 own"), and every rule is scored on the
median over that compiler's runs only. The pooled score (all runs of all compilers together) is
reported as a labelled extra and is never the headline.

Rules (pick per (W, p); W = 4 (AVX2) and 8 (AVX-512), p = 1..8, FAIR tiles of model_v2.FAIR):
  v1            model v1, machine description only
  v2 own        model v2, calibrated from the scored compiler's own compiled code
  v2 other      model v2 calibrated from the other compiler (cross-compiler transfer)
  Kempf         Kempf et al.'s fallback cost (baseline_kempf.kempf_cost)
  FLOP          fewest FLOPs; the tile is a name tie-break (kept for continuity, not a real tile rule)
  FLOPfit       FLOP + register-fit tile (baseline_kempf.flopfit_pick)
  threshold rules: even-odd from p >= t, direct below; each with two tile rules:
      [model tile]  the tile the scored compiler's model ranks best within that algorithm (v2 own;
                    v1 where the compiler has no calibration)
      [any tile]    expected regret over the algorithm's tiles (geo-mean), i.e. a tile drawn at random
    t = 2   "deal.II rule"  (deal.II 9.7.1 uses even-odd when p + n_q > 4, i.e. p >= 2 for n_q = p+2)
    t = 9   "libCEED rule"  (CEED_EVEN_ODD_MIN_DIM = 10, i.e. p >= 9: never at p <= 8)
    t = 1   always even-odd;  t = 99  always direct
    t = 3   threshold p = 3 (the reviewer's comparison point)
    best    t fitted on the scored data (oracle-chosen best case; ties -> smallest t)
    best LODO  t fitted on the other 7 degrees, applied to the held-out degree
    best LORO  t fitted on the other runs of the compiler, scored on the held-out run
Regret = measured best / measured speed of the pick; algorithm part = best / best tile of the picked
algorithm; tile part = best tile of that algorithm / pick; total = algorithm x tile. Geo-means are
over p = 1..8 only.

Uncertainty (unit = one run of one compiler):
  run range   each run scored alone: min..max over the compiler's runs (always reported)
  bootstrap   B resamples of the compiler's runs, percentile interval; reported as a 95% CI only when
              the compiler has >= 10 runs (with n < 10 the percentile interval collapses towards the
              run range and covers less than 95%, so it is flagged ci_valid=0)
  LODO        geo-mean with one degree left out: min..max over the 8 choices (sensitivity to degrees)
  paired difference  rule minus "v2 own", in percentage points of total (and algorithm) regret,
              computed on the same resample / run each time
Crossover per compiler (paired: each run's own best-even-odd / best-direct ratio, median over runs):
  first-win = smallest p with ratio >= 1; always-wins = smallest p from which ratio > 1 at every higher p.
Winner hits (three-way, tie margin from results/PREREG_v2.md): measured winner per degree is even-odd if
ratio > 1 + m, direct if ratio < 1 - m, else tie; a predictor scores a hit when its call equals the
measured one (a model predicts a tie when its predicted ratio is within the margin; trivial predictors
never predict a tie).

  python3 mfgen/analysis/score_percomp.py [--machine dev_goldencove] [--march native] [--results DIR]
        [--fair-glob 'fair_*_r*.csv'] [--tag dev] [--B 10000] [--margin 0.03]
Shakti: --results RUN --fair-glob '**/tiled.csv' --machine skylake_gold6148 --march skylake-avx512
        --cal RUN/audit_v2_skylake-avx512.csv --tile-trace RUN/tile_trace_shakti.csv --tag shakti
Writes results/percomp_{regret,paired,threshold,crossover,hits}_<tag>.csv
"""
import argparse, csv, glob, math, os, random, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
import model_v0  # noqa: E402
import model_v1 as v1  # noqa: E402
import model_v2 as v2  # noqa: E402
import baseline_kempf as kempf  # noqa: E402

RES = os.path.join(HERE, "..", "results")
P = list(range(1, 9))
FOLDER_COMP = {"gcc": "g++", "clang": "clang++", "icx": "icpx"}
geo = lambda v: math.exp(sum(math.log(x) for x in v) / len(v))
pp = lambda r: 100.0 * (r - 1.0)


def compiler_of(path):
    b = os.path.basename(path)
    m = re.match(r"fair_(g\+\+|clang\+\+|icpx)_r\d+\.csv$", b)
    if m:
        return m.group(1)
    folder = os.path.basename(os.path.dirname(path))
    pre = folder.split("_")[0]
    return FOLDER_COMP.get(pre)


def load_runs(results, pattern):
    runs = defaultdict(list)   # compiler -> [(name, {(kernel, W, p): gflops})]
    for path in sorted(glob.glob(os.path.join(results, pattern), recursive=True)):
        comp = compiler_of(path)
        if comp is None:
            print(f"skip {path}: compiler not recognised")
            continue
        d = {}
        for r in csv.DictReader(open(path)):
            try:
                d[(r["kernel"], int(r["W"]), int(r["p"]))] = float(r["gflops"])
            except (KeyError, ValueError):
                continue
        runs[comp].append((os.path.relpath(path, results), d))
    return runs


def medians(sample):
    keys = set().union(*[d.keys() for d in sample])
    return {k: st.median([d[k] for d in sample if k in d]) for k in keys}


# ------------------------------------------------------------------ model picks (data-independent)
def model_picks(mach, cals, tile_paths):
    """picks[(rule, W, p)] -> kernel; rank[(rule, W, p)] -> kernels sorted by predicted cost;
    pred_ratio[(rule, W, p)] -> predicted best-even-odd / best-direct speed ratio."""
    picks, rank, pred = {}, {}, {}
    for W in (4, 8):
        names = v2.FAIR[W]
        for p in P:
            nq, nd = p + 2, p + 1
            c1 = {nm: (v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                       v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
                  for nm, (a, q, k) in names.items()}
            picks[("v1", W, p)] = min(c1, key=c1.get)
            rank[("v1", W, p)] = sorted(c1, key=lambda k: (c1[k], k))
            pred[("v1", W, p)] = min(c1[k] for k in names if names[k][0] == "direct") / min(c1[k] for k in names if names[k][0] == "eo")
            for comp, cal in cals.items():
                tp = tile_paths.get(comp)
                if tp is None:
                    v2.load_tile_counts(comp)
                elif os.path.exists(tp):
                    v2.load_tile_counts(comp, tp)
                else:
                    v2.TILE_ROWS.clear()
                c2 = {nm: v2.cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, cal.get(v2.tmpl_name(nm, nq, nd, False)))[0]
                      for nm, (a, q, k) in names.items()}
                inv = {cfg: nm for nm, cfg in names.items()}
                lab = f"v2[{comp}]"
                picks[(lab, W, p)] = inv[v2.pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)]
                rank[(lab, W, p)] = sorted(c2, key=lambda k: (c2[k], k))
                pred[(lab, W, p)] = (min(c2[k] for k in names if names[k][0] == "direct")
                                     / min(c2[k] for k in names if names[k][0] == "eo"))
            picks[("Kempf", W, p)] = min(names, key=lambda k: (kempf.kempf_cost(names[k], nq, nd), k))
            picks[("FLOP", W, p)] = min(names, key=lambda k: (kempf.flops(names[k][0], nq, nd), -names[k][1] * names[k][2], k))
            picks[("FLOPfit", W, p)] = kempf.flopfit_pick(names, nq, nd, mach["isa_modes"][v1.mode_of(W)]["R"])
    return picks, rank, pred


# ------------------------------------------------------------------ scoring
def parts_pick(m, W, p, pick):
    names = v2.FAIR[W]
    best = max(m[(k, W, p)] for k in names)
    a = names[pick][0]
    best_a = max(m[(k, W, p)] for k in names if names[k][0] == a)
    return best / best_a, best_a / m[(pick, W, p)]


def parts_alg_anytile(m, W, p, alg):
    names = v2.FAIR[W]
    best = max(m[(k, W, p)] for k in names)
    tiles = [k for k in names if names[k][0] == alg]
    best_a = max(m[(k, W, p)] for k in tiles)
    return best / best_a, geo([best_a / m[(k, W, p)] for k in tiles])


def parts_alg_modeltile(m, W, p, alg, rk):
    names = v2.FAIR[W]
    pick = next(k for k in rk if names[k][0] == alg)
    return parts_pick(m, W, p, pick)


def thr_alg(t, p):
    return "eo" if p >= t else "direct"


THRESH = [("thr p>=2 (deal.II)", 2), ("thr p>=3", 3), ("thr p>=9 (libCEED)", 9), ("always even-odd", 1), ("always direct", 99)]
T_GRID = list(range(1, 10))   # 9 = never at p <= 8


def fit_threshold(m, W, degrees):
    """oracle threshold on these degrees: minimises geo-mean algorithm regret; ties -> smallest t."""
    best_t, best_v = None, None
    for t in T_GRID:
        v = geo([parts_alg_anytile(m, W, p, thr_alg(t, p))[0] for p in degrees])
        if best_v is None or v < best_v - 1e-12:
            best_t, best_v = t, v
    return best_t


def per_degree_parts(m, W, rule, comp, picks, rank, own_lab, train_runs=None):
    """list over p of (alg, tile) for one rule on medians m. train_runs only for 'best LORO'."""
    out = []
    if rule.startswith("best"):
        kind, tile = rule.split("|")
        if kind == "best":
            t = fit_threshold(m, W, P)
            ts = {p: t for p in P}
        elif kind == "best LODO":
            ts = {p: fit_threshold(m, W, [q for q in P if q != p]) for p in P}
        else:   # best LORO: fitted on training medians
            t = fit_threshold(train_runs, W, P)
            ts = {p: t for p in P}
        for p in P:
            a = thr_alg(ts[p], p)
            out.append(parts_alg_anytile(m, W, p, a) if tile == "any" else parts_alg_modeltile(m, W, p, a, rank[(own_lab, W, p)]))
        return out
    if "|" in rule:
        name, tile = rule.split("|")
        t = dict(THRESH)[name]
        for p in P:
            a = thr_alg(t, p)
            out.append(parts_alg_anytile(m, W, p, a) if tile == "any" else parts_alg_modeltile(m, W, p, a, rank[(own_lab, W, p)]))
        return out
    if rule == "FLOP (any tile)":
        for p in P:
            nq, nd = p + 2, p + 1
            a = kempf.flops("eo", nq, nd) < kempf.flops("direct", nq, nd) and "eo" or "direct"
            out.append(parts_alg_anytile(m, W, p, a))
        return out
    key = {"v2 own": own_lab, "v2 other": None}.get(rule, rule)
    if rule == "v2 other":
        key = [l for l in {k[0] for k in picks} if l.startswith("v2[") and l != own_lab]
        if not key:
            return None
        key = key[0]
    if (key, W, 1) not in picks:
        return None
    for p in P:
        out.append(parts_pick(m, W, p, picks[(key, W, p)]))
    return out


def summarise(parts):
    tot = [a * t for a, t in parts]
    return geo(tot), geo([a for a, _ in parts]), geo([t for _, t in parts]), tot


RULES = (["v1", "v2 own", "v2 other", "Kempf", "FLOP", "FLOP (any tile)", "FLOPfit"]
         + [f"{n}|{tile}" for n, _ in THRESH for tile in ("model", "any")]
         + [f"{b}|{tile}" for b in ("best", "best LODO", "best LORO") for tile in ("model", "any")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--march", default="native")
    ap.add_argument("--results", default=None)
    ap.add_argument("--fair-glob", default="fair_*_r*.csv")
    ap.add_argument("--cal", default=None, help="calibration CSV (default: model_v2's for --march)")
    ap.add_argument("--tile-trace", default=None, help="tile-trace CSV (default: model_v2's default; 'none' = loop audit only)")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--margin", type=float, default=0.03, help="tie margin (pre-registered in results/PREREG_v2.md)")
    ap.add_argument("--allow-dev-machine", action="store_true", help="permit the dev machine file on a non-dev run folder")
    a = ap.parse_args()
    results = os.path.abspath(a.results) if a.results else RES
    if a.machine.startswith("dev") and a.tag != "dev" and not a.allow_dev_machine:
        sys.exit(f"refusing: machine file '{a.machine}' is the development machine but --tag is '{a.tag}'; "
                 f"pass the run's own machine file (e.g. skylake_gold6148) or --allow-dev-machine")
    mach = model_v0.load_machine(a.machine)
    runs = load_runs(results, a.fair_glob)
    if not runs:
        sys.exit("no runs found")
    comps = sorted(runs)
    cals = {}
    for comp in comps:
        try:
            c = v2.load_calibration(a.march, comp, a.cal) if a.cal else v2.load_calibration(a.march, comp)
        except Exception as e:   # noqa: BLE001
            print(f"no v2 calibration for {comp}: {e}")
            continue
        if c:
            cals[comp] = c
    tile_paths = {comp: (None if a.tile_trace is None else (a.tile_trace if a.tile_trace != "none" else "/nonexistent"))
                  for comp in cals}
    picks, rank, pred = model_picks(mach, cals, tile_paths)
    print("runs:", {c: [n for n, _ in r] for c, r in runs.items()})

    sets = [(c, runs[c]) for c in comps] + [("pooled", [x for c in comps for x in runs[c]])]
    reg_rows, pair_rows, thr_rows, cross_rows, hit_rows = [], [], [], [], []
    random.seed(1)
    for comp, rs in sets:
        n = len(rs)
        data = [d for _, d in rs]
        allm = medians(data)
        own_comp = comp if comp in cals else None
        own_lab = f"v2[{own_comp}]" if own_comp else "v1"
        boots = [[random.choice(data) for _ in data] for _ in range(a.B)]
        boot_m = [medians(s) for s in boots]
        for W in (4, 8):
            if not all((k, W, p) in allm for k in v2.FAIR[W] for p in P):
                print(f"{comp} W={W}: incomplete data, skipped")
                continue
            res = {}
            for rule in RULES:
                if comp == "pooled" and rule in ("v2 own", "v2 other"):
                    continue   # no single 'own' compiler for pooled data; pooled scores v2 per calibration below
                if rule.endswith("LORO|model") or rule.endswith("LORO|any"):
                    per_run = []
                    for i in range(n):
                        if n < 2:
                            break
                        train = medians([d for j, d in enumerate(data) if j != i])
                        per_run.append(summarise(per_degree_parts(data[i], W, rule, comp, picks, rank, own_lab, train)))
                    if not per_run:
                        continue
                    totals = [x[0] for x in per_run]
                    res[rule] = (geo(totals), geo([x[1] for x in per_run]), geo([x[2] for x in per_run]), None)
                    reg_rows.append([comp, W, rule, n, f"{res[rule][0]:.4f}", f"{res[rule][1]:.4f}", f"{res[rule][2]:.4f}",
                                     f"{min(totals):.4f}", f"{max(totals):.4f}", "", "", 0, "", "", "", "held-out runs"])
                    continue
                pd = per_degree_parts(allm, W, rule, comp, picks, rank, own_lab)
                if pd is None:
                    continue
                tot, alg, tile, per_p = summarise(pd)
                res[rule] = (tot, alg, tile, per_p)
                run_tot = [summarise(per_degree_parts(d, W, rule, comp, picks, rank, own_lab))[0] for d in data]
                bt = sorted(summarise(per_degree_parts(m, W, rule, comp, picks, rank, own_lab))[0] for m in boot_m)
                lodo = [geo([x for j, x in enumerate(per_p) if j != i]) for i in range(len(P))]
                reg_rows.append([comp, W, rule, n, f"{tot:.4f}", f"{alg:.4f}", f"{tile:.4f}",
                                 f"{min(run_tot):.4f}", f"{max(run_tot):.4f}",
                                 f"{bt[int(0.025 * a.B)]:.4f}", f"{bt[int(0.975 * a.B) - 1]:.4f}", int(n >= 10),
                                 f"{min(lodo):.4f}", f"{max(lodo):.4f}", " ".join(f"{x:.3f}" for x in per_p), ""])
            if comp == "pooled":
                for lab in sorted(l for l in {k[0] for k in picks} if l.startswith("v2[")):
                    pd = [parts_pick(allm, W, p, picks[(lab, W, p)]) for p in P]
                    tot, alg, tile, per_p = summarise(pd)
                    reg_rows.append([comp, W, lab, n, f"{tot:.4f}", f"{alg:.4f}", f"{tile:.4f}", "", "", "", "", 0, "", "",
                                     " ".join(f"{x:.3f}" for x in per_p), "pooled extra (both compilers' runs)"])
                continue
            # paired differences: rule minus v2 own (total and algorithm regret, percentage points)
            if "v2 own" in res:
                for rule in RULES:
                    if rule in ("v2 own",) or rule not in res or "LORO" in rule:
                        continue
                    def diff(m):
                        r1 = summarise(per_degree_parts(m, W, rule, comp, picks, rank, own_lab))
                        r0 = summarise(per_degree_parts(m, W, "v2 own", comp, picks, rank, own_lab))
                        return pp(r1[0]) - pp(r0[0]), pp(r1[1]) - pp(r0[1])
                    pt = diff(allm)
                    per_run = [diff(d) for d in data]
                    bt = [diff(m) for m in boot_m]
                    bt_t = sorted(x[0] for x in bt)
                    bt_a = sorted(x[1] for x in bt)
                    pair_rows.append([comp, W, rule, n, f"{pt[0]:.2f}", f"{min(x[0] for x in per_run):.2f}", f"{max(x[0] for x in per_run):.2f}",
                                      f"{bt_t[int(0.025 * a.B)]:.2f}", f"{bt_t[int(0.975 * a.B) - 1]:.2f}",
                                      f"{pt[1]:.2f}", f"{min(x[1] for x in per_run):.2f}", f"{max(x[1] for x in per_run):.2f}",
                                      f"{bt_a[int(0.025 * a.B)]:.2f}", f"{bt_a[int(0.975 * a.B) - 1]:.2f}", int(n >= 10)])
            # thresholds actually fitted
            t_all = fit_threshold(allm, W, P)
            t_lodo = [fit_threshold(allm, W, [q for q in P if q != p]) for p in P]
            t_loro = [fit_threshold(medians([d for j, d in enumerate(data) if j != i]), W, P) for i in range(n)] if n > 1 else []
            thr_rows.append([comp, W, t_all, " ".join(map(str, t_lodo)), " ".join(map(str, t_loro))])
            # crossover (paired and unpaired) and three-way winner hits
            D = [k for k in v2.FAIR[W] if v2.FAIR[W][k][0] == "direct"]
            E = [k for k in v2.FAIR[W] if v2.FAIR[W][k][0] == "eo"]
            def ratios_paired(sample):
                return {p: st.median(max(d[(k, W, p)] for k in E) / max(d[(k, W, p)] for k in D) for d in sample) for p in P}
            def ratios_unpaired(m):
                return {p: max(m[(k, W, p)] for k in E) / max(m[(k, W, p)] for k in D) for p in P}
            def xover(rat):
                return (next((p for p in P if rat[p] >= 1.0), 9), next((p for p in P if all(rat[q] > 1.0 for q in range(p, 9))), 9))
            for est in ("paired", "unpaired"):
                rat = ratios_paired(data) if est == "paired" else ratios_unpaired(allm)
                xp = xover(rat)
                per_run = [xover(ratios_paired([d])) for d in data]
                bx = [xover(ratios_paired(s) if est == "paired" else ratios_unpaired(m)) for s, m in zip(boots, boot_m)]
                for i, nm in enumerate(("first-win", "always-wins")):
                    v = sorted(x[i] for x in bx)
                    cross_rows.append([comp, W, est, nm, xp[i], min(x[i] for x in per_run), max(x[i] for x in per_run),
                                       v[int(0.025 * a.B)], v[int(0.975 * a.B) - 1], int(n >= 10),
                                       " ".join(f"{rat[p]:.3f}" for p in P)])
            rat = ratios_paired(data)
            meas_call = {p: ("eo" if rat[p] > 1 + a.margin else "direct" if rat[p] < 1 - a.margin else "tie") for p in P}
            def model_call(lab, p):
                r = pred[(lab, W, p)]
                return "eo" if r > 1 + a.margin else "direct" if r < 1 - a.margin else "tie"
            predictors = [("v1", lambda p: model_call("v1", p))]
            if own_comp:
                predictors.append(("v2 own", lambda p: model_call(own_lab, p)))
            predictors += [("always even-odd", lambda p: "eo"), ("always direct", lambda p: "direct"),
                           ("thr p>=3", lambda p: thr_alg(3, p)), ("thr p>=2 (deal.II)", lambda p: thr_alg(2, p)),
                           ("thr p>=9 (libCEED)", lambda p: thr_alg(9, p))]
            for nm, f in predictors:
                calls = [f(p) for p in P]
                hits = sum(c == meas_call[p] for c, p in zip(calls, P))
                hit_rows.append([comp, W, nm, hits, len(P), " ".join(c[0] for c in calls), " ".join(meas_call[p][0] for p in P)])

    def write(name, header, rows):
        path = os.path.join(results, f"percomp_{name}_{a.tag}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        return path
    write("regret", ["compiler", "W", "rule", "n_runs", "total", "alg", "tile", "run_min", "run_max", "boot_lo", "boot_hi",
                     "ci_valid", "lodo_min", "lodo_max", "total_p1..p8", "note"], reg_rows)
    write("paired", ["compiler", "W", "rule", "n_runs", "d_total_pp", "d_total_run_min", "d_total_run_max", "d_total_boot_lo",
                     "d_total_boot_hi", "d_alg_pp", "d_alg_run_min", "d_alg_run_max", "d_alg_boot_lo", "d_alg_boot_hi", "ci_valid"], pair_rows)
    write("threshold", ["compiler", "W", "best_t_all", "best_t_lodo_p1..p8", "best_t_loro_per_run"], thr_rows)
    write("crossover", ["compiler", "W", "estimator", "definition", "crossover", "run_min", "run_max", "boot_lo", "boot_hi",
                        "ci_valid", "eo_over_direct_p1..p8"], cross_rows)
    write("hits", ["compiler", "W", "predictor", "hits", "n", "calls_p1..p8 (e/d/t)", "measured_p1..p8"], hit_rows)
    for r in reg_rows:
        if r[2] in ("v1", "v2 own", "v2 other", "FLOPfit", "FLOP (any tile)", "thr p>=3|model", "best|any", "best LODO|any") or r[2].startswith("v2["):
            print(f"{r[0]:8} W={r[1]} {r[2]:22} total {pp(float(r[4])):5.1f}%  alg {pp(float(r[5])):5.1f}%  tile {pp(float(r[6])):5.1f}%"
                  f"  runs [{r[7]}, {r[8]}]")
    for r in cross_rows:
        print("crossover", r[:9])
    print(f"wrote {results}/percomp_{{regret,paired,threshold,crossover,hits}}_{a.tag}.csv")


if __name__ == "__main__":
    main()
