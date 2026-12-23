#!/usr/bin/env python3
"""compare_frozen.py - verdict of the frozen model-v1 Skylake predictions against measured data.

    python3 mfgen/analysis/compare_frozen.py --machine shakti --results mfgen/results/shakti/<RUN_TAG>
    python3 mfgen/analysis/compare_frozen.py --machine dev        # pipeline test on the dev-VM CSVs

======================================================================================================
HIT / MISS RULES - written 2026-12-23, before any PARAM Shakti data exists. Do not edit after the
first Shakti run; a changed rule is a new rule set (v2) reported next to this one.
======================================================================================================
Data and estimator
  * Source of truth for predictions: results/frozen_pred_skylake_v1.txt, verified first (section 0).
  * One allocation (one SLURM job) gives one value of each measured quantity (the kernel benchmarks
    already take the median over 15-31 repetitions inside the job). The point estimate is the median
    over allocations; the 95% CI is the hierarchical bootstrap of bench/stats.py (boot_median, B=10000,
    seed 20270207) resampling allocations [24 Dec 2026, before any Shakti data: B 4000 -> 10000 and
    N_ALLOC 3 -> 10 for CI reporting only; no rule below changed]. The CI is reported, but the
    hit/miss decision uses the point estimate only (rule R0). The CI column says whether the whole
    interval lies on the same side (CI-firm) or crosses a class boundary (CI-straddles).
  * Primary compiler: gcc. icx is reported in its own column and does not enter the verdict.
  * Ratios are clock-free; only R6 uses a clock (the ISA-matched clock measured by microbench).

R1  even-odd / direct speedup, each (W, p), W in {4, 8}, p = 1..8.
    measured = (best even-odd GFLOP/s) / (best direct GFLOP/s) over the fair configs
               W=4: direct {fx4_q2k4, fx4_q4k2}, even-odd {eofx4_q1k4, eofx4_q2k2}
               W=8: direct {fx8_q4k4},           even-odd {eofx8_q2k4, eofx8_q4k2}
    class(r) = EO if r > 1.05, DIRECT if r < 0.95, TIE otherwise.
    HIT if class(measured) == class(predicted), or |measured - predicted| <= 0.05.
R2  crossover p, each W. crossover = smallest p such that eo/direct >= 1.00 for that p and every larger
    p in 1..8 ("none" if p=8 itself is < 1). HIT if both none, or both numbers and |diff| <= 1.
R3  headline claims. (a) AVX-512 (W=8): even-odd ahead (eo/direct > 1.00) at >= 7 of 8 p.
    (b) AVX2 (W=4): no clear even-odd win: eo/direct <= 1.05 at >= 6 of 8 p.
    Predicted: (a) holds, (b) holds. HIT if the measured claim holds.
R4  within-element pass x, BCAST time / PERM time, each (W, k, p) with data.
    measured = GFLOP/s(perm) / GFLOP/s(bcast)   (= time_bcast / time_perm)
    class(r) = PERM_SLOWER if r < 0.97, PERM_FASTER if r > 1.03, TIE otherwise.
    HIT if same class, or |measured - predicted| <= 0.05.
    R4-claim: "forced permute never clearly wins": PERM_FASTER in <= 10% of measured cells.
    (W=8 within_bench uses k4/k8; the frozen W=8 k2 row has no kernel and is reported NO DATA.)
R5  BP1 layout winner, each (W, p), p = 1..8.
    measured winner = C if best cross GFLOP/s >= best within (bcast or perm) GFLOP/s, else W;
    TIE if best-within / best-cross is within [0.97, 1.03] (a TIE is a HIT against either letter).
    R5-primary   : vs the frozen "predicted winner" row (default L1<->L2 = 32 B/cycle). THIS is the claim.
    R5-secondary : vs the frozen sensitivity row whose bw is the largest listed value <= the measured
                   L1<->L2 bandwidth (copy mode, largest buffer <= 3/4 of L2; see update_machine_file.py).
                   Diagnostic only: tells whether a miss is the one unmeasured input or the model.
R6  BP1 FLOP/cycle magnitude, each (W, p, layout in cross/within_bcast/within_perm):
    measured FLOP/cycle = best useful GFLOP/s of that layout * 1e9 / clock(ISA) from microbench
    (avx2 clock for W=4, avx512 clock for W=8). HIT if within +-25% of predicted.
Summary: hits / decidable cells per rule. NO DATA cells are listed, never counted.
Exit status is 0 whatever the verdict (the analysis job must still pack results); --strict makes a
hash mismatch exit 3.
======================================================================================================
"""
import argparse, glob, hashlib, os, re, subprocess, sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MFG = os.path.dirname(HERE)                      # .../mfgen
ROOT = os.path.dirname(MFG)
sys.path.insert(0, os.path.join(MFG, "bench"))
from stats import boot_median                     # noqa: E402

FROZEN_COMMIT = "7341445"
FROZEN_TXT = os.path.join(MFG, "results", "frozen_pred_skylake_v1.txt")
FROZEN_SHA = os.path.join(MFG, "results", "frozen_pred_skylake_v1.sha256")
B, SEED = 10000, 20270207
PS = list(range(1, 9))
FAIR = {4: (["fx4_q2k4", "fx4_q4k2"], ["eofx4_q1k4", "eofx4_q2k2"]),
        8: (["fx8_q4k4"], ["eofx8_q2k4", "eofx8_q4k2"])}


# ---------------------------------------------------------------- 0) frozen file: verify + parse
def sha256(b):
    return hashlib.sha256(b).hexdigest()


def verify_frozen():
    """Return (ok, lines). Checks every .sha256 entry against `git show 7341445:mfgen/<path>`,
    the working copy of the prediction file, and that the predict path still reproduces it."""
    lines, ok = [], True
    for ln in open(FROZEN_SHA):
        if not ln.strip():
            continue
        h, path = ln.split()
        try:
            blob = subprocess.run(["git", "-C", ROOT, "show", f"{FROZEN_COMMIT}:mfgen/{path}"],
                                  capture_output=True, check=True).stdout
            hc = sha256(blob)
            good = hc == h
            lines.append(f"  {'OK  ' if good else 'FAIL'} git {FROZEN_COMMIT}:mfgen/{path}  {hc[:16]}…")
            ok &= good
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            lines.append(f"  FAIL git show {FROZEN_COMMIT}:mfgen/{path} ({e.__class__.__name__}; shallow clone?)")
            ok = False
        if path.startswith("results/") or path.startswith("machines/"):
            wc = sha256(open(os.path.join(MFG, path), "rb").read())
            good = wc == h
            lines.append(f"  {'OK  ' if good else 'FAIL'} working copy mfgen/{path}")
            ok &= good
    try:
        out = subprocess.run([sys.executable, os.path.join(MFG, "model", "model_v1.py"), "predict"],
                             capture_output=True, text=True, check=True, cwd=ROOT).stdout
        good = out == open(FROZEN_TXT).read()
        lines.append(f"  {'OK  ' if good else 'FAIL'} model_v1.py predict (current) reproduces the frozen file")
        ok &= good
    except subprocess.CalledProcessError as e:
        lines.append(f"  FAIL model_v1.py predict did not run: {e.stderr.strip()[-200:]}")
        ok = False
    return ok, lines


def parse_frozen(path=FROZEN_TXT):
    """Robust parser: finds sections by their number, rows by their label, numbers/letters by regex."""
    txt = open(path).read()
    sec = {}
    for m in re.finditer(r"^(\d)\)\s.*?(?=^\d\)\s|\Z)", txt, re.S | re.M):
        sec[int(m.group(1))] = m.group(0)
    num = lambda s: [float(x) for x in re.findall(r"-?\d+\.\d+", s)]
    P = {"eo": {}, "within": {}, "flop": {}, "winner": {}, "l2share": {}, "sens": {}}
    for ln in sec[1].splitlines():
        m = re.match(r"\s*W=(\d+)\s+(.*)$", ln)
        if m:
            P["eo"][int(m.group(1))] = num(m.group(2))
    for ln in sec[2].splitlines():
        m = re.match(r"\s*W=(\d+)\s+k(\d+)\s+(.*)$", ln)
        if m:
            P["within"][(int(m.group(1)), int(m.group(2)))] = num(m.group(3))
    for ln in sec[3].splitlines():
        m = re.match(r"\s*W=(\d+)\s+(cross|within_bcast|within_perm)\s+(.*)$", ln)
        if m:
            P["flop"][(int(m.group(1)), m.group(2))] = num(m.group(3)); continue
        m = re.match(r"\s*W=(\d+)\s+predicted winner\s+(.*)$", ln)
        if m:
            P["winner"][int(m.group(1))] = re.findall(r"\b([CW])\b", m.group(2)); continue
        m = re.match(r"\s*W=(\d+)\s+cross: share.*?term\s+(.*)$", ln)
        if m:
            P["l2share"][int(m.group(1))] = [int(x) for x in re.findall(r"(\d+)%", m.group(2))]
    for ln in sec[4].splitlines():
        m = re.match(r"\s*bw=\s*(\S+)\s+W=(\d+)\s+(.*)$", ln)
        if m:
            bw = float("inf") if m.group(1) == "inf" else float(m.group(1))
            P["sens"][(bw, int(m.group(2)))] = re.findall(r"\b([CW])\b", m.group(3))
    # sanity: every row has 8 entries
    for k, d in P.items():
        for kk, v in d.items():
            assert len(v) == 8, f"frozen parse: {k} {kk} has {len(v)} entries"
    assert set(P["eo"]) == {4, 8} and set(P["winner"]) == {4, 8} and len(P["sens"]) == 12, "frozen parse incomplete"
    return P


# ---------------------------------------------------------------- measured data
def runs_for(machine, results, kind, cc):
    """List of CSV paths, one per allocation."""
    if machine == "dev":
        R = os.path.join(MFG, "results")
        pat = {"tiled": "fair_*_r*.csv", "within": "within_dev_*.csv", "layout": "layout_dev_*_r*.csv"}[kind]
        return sorted(glob.glob(os.path.join(R, pat)))
    name = {"tiled": "tiled.csv", "within": "within.csv", "layout": "layout.csv"}[kind]
    return sorted(glob.glob(os.path.join(results, f"{cc}_*", name)))


def per_run_eo(paths):
    out = defaultdict(list)                       # (W,p) -> [ratio per run]
    for f in paths:
        df = pd.read_csv(f)
        for p, g in df.groupby("p"):
            k = dict(zip(g["kernel"], g["gflops"]))
            for W, (d, e) in FAIR.items():
                if all(x in k for x in d + e):
                    out[(W, int(p))].append(max(k[x] for x in e) / max(k[x] for x in d))
    return out


def per_run_within(paths):
    out = defaultdict(list)                       # (W,k,p) -> [gflops_perm/gflops_bcast per run]
    for f in paths:
        df = pd.read_csv(f)
        for (W, p), g in df.groupby(["W", "p"]):
            k = dict(zip(g["kernel"], g["useful_gflops"]))
            pre = "avx2" if W == 4 else "avx512"
            for KB in (2, 4, 8):
                b, q = k.get(f"{pre}_bcast_k{KB}"), k.get(f"{pre}_perm_k{KB}")
                if b and q:
                    out[(int(W), KB, int(p))].append(q / b)
    return out


def per_run_layout(paths):
    out = defaultdict(list)                       # (W,p) -> [ {cross, within_bcast, within_perm} per run ]
    for f in paths:
        df = pd.read_csv(f)
        df = df[df["p"] <= 8]
        g = defaultdict(lambda: defaultdict(float))
        for r in df.itertuples():
            key = "cross" if r.layout == "cross" else ("within_perm" if "perm" in r.variant else "within_bcast")
            g[(int(r.W), int(r.p))][key] = max(g[(int(r.W), int(r.p))][key], float(r.useful_gflops))
        for wp, d in g.items():
            if len(d) == 3:
                out[wp].append(dict(d))
    return out


def load_microbench(machine, results):
    if machine == "dev":
        paths = [os.path.join(MFG, "results", "microbench_dev_workspace.csv")]
    else:
        paths = sorted(glob.glob(os.path.join(results, "microbench_*", "microbench_core0_pass*.csv"))) or \
                sorted(glob.glob(os.path.join(results, "*", "microbench.csv")))
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return None
    return pd.concat([pd.read_csv(p, dtype={"param1": str, "param2": str}) for p in paths], ignore_index=True)


def clock(mb, isa):
    if mb is None:
        return None
    v = mb[(mb["family"] == "clock") & (mb["isa"] == isa)]["value"]
    return float(v.median()) if len(v) else None


def l2bw_measured(mb, l2_kib=1024):
    """Pre-stated selector (same as update_machine_file.py): copy mode, largest buffer <= 3/4 L2,
    median over ISAs' maximum (the faster ISA is the real port limit)."""
    if mb is None:
        return None
    d = mb[(mb["family"] == "l2bw") & (mb["param2"] == "copy")].copy()
    if d.empty:
        return None
    d["kib"] = d["param1"].astype(int)
    d = d[d["kib"] <= 0.75 * l2_kib]
    d = d[d["kib"] == d["kib"].max()]
    return float(d.groupby("isa")["cycles_per_unit"].median().max())


# ---------------------------------------------------------------- stats helpers
def est(vals):
    """point = median over allocations; CI = hierarchical bootstrap over allocations."""
    if not vals:
        return None
    rng = np.random.default_rng(SEED)
    groups = [np.atleast_1d(np.asarray(v, float)) for v in vals]
    bm = boot_median(groups, B, rng)
    return float(np.median(np.concatenate(groups))), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), len(groups)


def cls_eo(r):
    return "EO" if r > 1.05 else ("DIRECT" if r < 0.95 else "TIE")


def cls_perm(r):
    return "PERM_SLOWER" if r < 0.97 else ("PERM_FASTER" if r > 1.03 else "TIE")


def ci_tag(classf, e):
    lo, hi = classf(e[1]), classf(e[2])
    return "CI-firm" if lo == hi == classf(e[0]) else "CI-straddles"


def fmt(e):
    return "NO DATA" if e is None else f"{e[0]:.3f} [{e[1]:.3f},{e[2]:.3f}] n={e[3]}"


# ---------------------------------------------------------------- verdict
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--machine", choices=["shakti", "dev"], required=True)
    ap.add_argument("--results", help="results/shakti/<RUN_TAG> (shakti mode)")
    ap.add_argument("--csv", help="write the verdict table here")
    ap.add_argument("--strict", action="store_true", help="exit 3 if the frozen hashes do not verify")
    a = ap.parse_args()
    if a.machine == "shakti" and not a.results:
        ap.error("--results is required for --machine shakti")

    if a.machine == "dev":
        print("#" * 78)
        print("# DEV MACHINE (not Skylake-SP): PIPELINE TEST ONLY. These hits/misses mean nothing")
        print("# about the frozen Skylake predictions; never quote them.")
        print("#" * 78)
    print(f"frozen-prediction verdict, machine={a.machine}, results={a.results or 'mfgen/results (dev CSVs)'}")
    print(f"rules: header of {os.path.relpath(__file__, ROOT)} (stated 2026-12-23, before Shakti data)\n")

    if a.machine == "shakti":   # confirm the data really came from Gold 6148 nodes
        envs = sorted(glob.glob(os.path.join(a.results, "*", "env.txt")))
        cpus = set()
        for f in envs:
            m = re.search(r"Model name:\s*(.+)", open(f, errors="replace").read())
            cpus.add(m.group(1).strip() if m else "?")
        print(f"CPU model in {len(envs)} job env.txt files: {', '.join(sorted(cpus)) or 'none found'}")
        if not any("6148" in c for c in cpus) or len(cpus) > 1:
            print("WARNING: not all jobs ran on Xeon Gold 6148 nodes - check before quoting this verdict")
        print()
    ok, lines = verify_frozen()
    print("0) frozen inputs (" + ("verified" if ok else "VERIFICATION FAILED") + ")")
    print("\n".join(lines))
    P = parse_frozen()

    rows = []                                     # rule, W, k, p, predicted, measured, ci_lo, ci_hi, n, icx, verdict, note

    def add(rule, W, k, p, pred, e, verdict, note="", icx=None):
        rows.append(dict(rule=rule, W=W, k=k, p=p, predicted=pred,
                         measured=None if e is None else round(e[0], 4),
                         ci_lo=None if e is None else round(e[1], 4), ci_hi=None if e is None else round(e[2], 4),
                         n_alloc=0 if e is None else e[3], icx=None if icx is None else round(icx[0], 4),
                         verdict=verdict, note=note))

    ccs = ["gcc", "icx"] if a.machine == "shakti" else ["dev"]
    EO = {cc: per_run_eo(runs_for(a.machine, a.results, "tiled", cc)) for cc in ccs}
    WI = {cc: per_run_within(runs_for(a.machine, a.results, "within", cc)) for cc in ccs}
    LA = {cc: per_run_layout(runs_for(a.machine, a.results, "layout", cc)) for cc in ccs}
    prim = ccs[0]
    sec = "icx" if a.machine == "shakti" else None
    mb = load_microbench(a.machine, a.results)

    # (reference, not pre-registered) trivial predictors for R1, class only, next to the model's class-only hits
    def trivial_r1(meas_eo, P):
        preds = {"model v1 (class only)": lambda W, p: cls_eo(P["eo"][W][p - 1]),
                 "always even-odd": lambda W, p: "EO", "always direct": lambda W, p: "DIRECT",
                 "threshold p>=3": lambda W, p: "EO" if p >= 3 else "DIRECT"}
        print("\n1b) R1 reference: trivial predictors (class match only; not part of the verdict)")
        for nm, f in preds.items():
            for W in (4, 8):
                ps = sorted(meas_eo[W])
                if not ps:
                    continue
                h = sum(cls_eo(meas_eo[W][p]) == f(W, p) for p in ps)
                add("R1-ref", W, nm, "", "", None, f"REF {h}/{len(ps)}", f"{nm}: {h}/{len(ps)} class hits")
                print(f"   W={W} {nm:24s} {h}/{len(ps)}")

    # R1 + R2 + R3
    print("\n1) R1 even-odd / direct   (pred | measured median [95% CI] n_alloc | verdict)")
    meas_eo = {W: {} for W in (4, 8)}
    for W in (4, 8):
        for p in PS:
            pv = P["eo"][W][p - 1]
            e = est(EO[prim].get((W, p), []))
            icx = est(EO[sec].get((W, p), [])) if sec else None
            if e is None:
                v = "NO DATA"
            else:
                meas_eo[W][p] = e[0]
                hit = cls_eo(e[0]) == cls_eo(pv) or abs(e[0] - pv) <= 0.05
                v = ("HIT" if hit else "MISS") + " " + ci_tag(cls_eo, e)
            add("R1", W, "", p, pv, e, v, f"pred {cls_eo(pv)}" + ("" if e is None else f", meas {cls_eo(e[0])}"), icx)
            print(f"   W={W} p={p}: {pv:.2f} | {fmt(e):34s} | {v}" + (f"   icx {icx[0]:.3f}" if icx else ""))

    trivial_r1(meas_eo, P)

    def crossover(vals):
        if 8 not in vals or vals[8] < 1.0:
            return None
        c = 8
        for p in range(7, 0, -1):
            if p in vals and vals[p] >= 1.0:
                c = p
            else:
                break
        return c
    print("\n2) R2 crossover p (eo/direct >= 1 from here to p=8)")
    for W in (4, 8):
        pc = crossover(dict(zip(PS, P["eo"][W])))
        if len(meas_eo[W]) < 8:
            add("R2", W, "", "", pc, None, "NO DATA"); print(f"   W={W}: pred {pc}, NO DATA"); continue
        mc = crossover(meas_eo[W])
        hit = (pc is None and mc is None) or (pc is not None and mc is not None and abs(pc - mc) <= 1)
        add("R2", W, "", "", str(pc), (mc if mc else float("nan"),) * 3 + (0,), "HIT" if hit else "MISS")
        print(f"   W={W}: pred {pc or 'none'}, meas {mc or 'none'} -> {'HIT' if hit else 'MISS'}")
    print("\n3) R3 headline claims")
    for W, desc, test in ((8, "AVX-512 even-odd ahead at >=7/8 p", lambda v: sum(x > 1.0 for x in v) >= 7),
                          (4, "AVX2 no clear even-odd win at >=6/8 p", lambda v: sum(x <= 1.05 for x in v) >= 6)):
        predv = test(P["eo"][W])
        if len(meas_eo[W]) < 8:
            add("R3", W, "", "", predv, None, "NO DATA", desc); print(f"   {desc}: NO DATA"); continue
        mv = test([meas_eo[W][p] for p in PS])
        add("R3", W, "", "", predv, None, "HIT" if mv == predv else "MISS", f"{desc}: measured {'holds' if mv else 'fails'}")
        print(f"   {desc}: predicted {'holds' if predv else 'fails'}, measured {'holds' if mv else 'fails'} -> {'HIT' if mv == predv else 'MISS'}")

    # R4
    print("\n4) R4 within pass x, BCAST time / PERM time")
    nfast = ncell = 0
    for (W, k), pr in sorted(P["within"].items()):
        cells = []
        for p in PS:
            pv = pr[p - 1]
            e = est(WI[prim].get((W, k, p), []))
            icx = est(WI[sec].get((W, k, p), [])) if sec else None
            if e is None:
                add("R4", W, k, p, pv, None, "NO DATA", "no kernel for this k" if W == 8 and k == 2 else ""); cells.append("  n/a"); continue
            ncell += 1; nfast += cls_perm(e[0]) == "PERM_FASTER"
            hit = cls_perm(e[0]) == cls_perm(pv) or abs(e[0] - pv) <= 0.05
            add("R4", W, k, p, pv, e, ("HIT" if hit else "MISS") + " " + ci_tag(cls_perm, e), "", icx)
            cells.append(f"{e[0]:.2f}{'' if hit else '*'}")
        print(f"   W={W} k{k}: pred " + " ".join(f"{x:5.2f}" for x in pr))
        print(f"          meas " + " ".join(f"{c:>5s}" for c in cells) + "   (* = miss)")
    if ncell:
        claim = nfast <= 0.10 * ncell
        add("R4-claim", "", "", "", True, None, "HIT" if claim else "MISS", f"PERM clearly faster in {nfast}/{ncell} cells")
        print(f"   R4-claim 'forced permute never clearly wins': PERM_FASTER in {nfast}/{ncell} -> {'HIT' if claim else 'MISS'}")

    # R5 + R6
    bw = l2bw_measured(mb)
    rows_bw = sorted(b for b in {k[0] for k in P["sens"]} if b != float("inf"))
    sel = max([b for b in rows_bw if bw is not None and b <= bw], default=rows_bw[0] if bw is not None else None)
    print(f"\n5) R5 BP1 layout winner (measured L1<->L2 = {'n/a' if bw is None else f'{bw:.1f}'} B/cycle"
          + ("" if sel is None else f" -> secondary uses sensitivity row bw={sel:g}") + ")")
    for W in (4, 8):
        mrow, prow, srow = [], P["winner"][W], P["sens"].get((sel, W)) if sel is not None else None
        for p in PS:
            runs = LA[prim].get((W, p), [])
            e = est([max(d["within_bcast"], d["within_perm"]) / d["cross"] for d in runs])
            if e is None:
                add("R5", W, "", p, prow[p - 1], None, "NO DATA"); mrow.append("-"); continue
            m = "TIE" if 0.97 <= e[0] <= 1.03 else ("C" if e[0] < 1 else "W")
            hit = m == "TIE" or m == prow[p - 1]
            note = f"within/cross={e[0]:.3f} -> {m}"
            if srow:
                note += f"; secondary(bw={sel:g}) pred {srow[p - 1]} -> {'hit' if m == 'TIE' or m == srow[p - 1] else 'miss'}"
            add("R5", W, "", p, prow[p - 1], e, "HIT" if hit else "MISS", note)
            mrow.append(m if hit else m + "*")
        print(f"   W={W} pred (bw=32) " + " ".join(f"{x:>4s}" for x in prow))
        if srow:
            print(f"        pred (bw={sel:g}) ".ljust(19) + " ".join(f"{x:>4s}" for x in srow))
        print(f"        measured     " + " ".join(f"{x:>4s}" for x in mrow) + "   (* = miss vs bw=32 row)")

    print("\n6) R6 BP1 FLOP/cycle magnitude (+-25%)")
    for W in (4, 8):
        f = clock(mb, "avx2" if W == 4 else "avx512")
        for lay in ("cross", "within_bcast", "within_perm"):
            pr = P["flop"][(W, lay)]
            out = []
            for p in PS:
                runs = LA[prim].get((W, p), [])
                if f is None or not runs:
                    add("R6", W, lay, p, pr[p - 1], None, "NO DATA", "no clock" if f is None else ""); out.append("  n/a"); continue
                e = est([d[lay] * 1e9 / f for d in runs])
                hit = abs(e[0] / pr[p - 1] - 1) <= 0.25
                add("R6", W, lay, p, pr[p - 1], e, "HIT" if hit else "MISS")
                out.append(f"{e[0]:5.2f}{'' if hit else '*'}")
            print(f"   W={W} {lay:13s} pred " + " ".join(f"{x:6.2f}" for x in pr))
            print(f"   {'':19s} meas " + " ".join(f"{x:>6s}" for x in out))

    df = pd.DataFrame(rows)
    print("\nSUMMARY (hits / decidable; NO DATA not counted)")
    for rule, g in df.groupby("rule", sort=False):
        if rule == "R1-ref":
            continue
        dec = g[~g["verdict"].str.startswith("NO DATA")]
        h = dec["verdict"].str.startswith("HIT").sum()
        firm = dec["verdict"].str.contains("CI-firm").sum()
        print(f"   {rule:9s} {h:3d} / {len(dec):3d}" + (f"   ({firm} CI-firm)" if firm else "")
              + (f"   [{len(g) - len(dec)} NO DATA]" if len(g) - len(dec) else ""))
    if a.machine == "dev":
        print("\n(DEV MACHINE - pipeline test only, not a verdict on the Skylake predictions)")
    if a.csv:
        df.insert(0, "machine", a.machine)
        df.to_csv(a.csv, index=False)
        print(f"wrote {a.csv}")
    if a.strict and not ok:
        sys.exit(3)


if __name__ == "__main__":
    main()
