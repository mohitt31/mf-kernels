#!/usr/bin/env python3
"""score_frozen_v1_1.py - score the frozen model-v1.1 predictions (and, for the held-out machines, the
frozen model-v1 files) against measured data, each against its own rules, with trivial predictors beside.

    python3 mfgen/analysis/score_frozen_v1_1.py --machine shakti --results mfgen/results/shakti/<RUN_TAG>
    python3 mfgen/analysis/score_frozen_v1_1.py --machine zen3   --results results_zen3/<timestamp> --v1
    python3 mfgen/analysis/score_frozen_v1_1.py --machine m4     --results results_m4/<timestamp>   --v1
    python3 mfgen/analysis/score_frozen_v1_1.py --machine dev                 # pipeline test on the dev-VM CSVs

Which file is scored by which rules (no rule of an existing frozen file is changed here):
  v1.1  frozen_pred_{skylake,zen3}_v1_1.{txt,csv}, frozen_pred_m4_v1n_1.{txt,csv}: the PREREG_v2 rules written at
        the end of each .txt (rules E, X, P, L, O; M4: O, X, W1-W3, L1-L2), three-way calls, tie margin from
        the file's own call column (TIE_MARGIN of results/PREREG_v2.md at freeze time), secondary 0.05.
  v1    Skylake: analysis/compare_frozen.py (rules R0-R6 in its header; run separately by
        slurm/shakti_analysis.sbatch, it already prints the trivial predictors as section 1b).
        Zen 3 / M4 (--v1): frozen_pred_zen3_v1.txt and frozen_pred_m4_v1.txt state no hit rules of their own.
        They are scored with the v1-era rules of compare_frozen.py, applied unchanged and imported from it
        (R1: class EO > 1.05 / DIRECT < 0.95 / TIE, HIT if same class or |meas - pred| <= 0.05; R2 crossover
        +-1; R4 within classes at 0.97/1.03 or |diff| <= 0.05; R5 layout letter, measured TIE hits either).
        On the M4 only the full-operator ratios (section 4 of the v1 file) are measured. The v1n file is
        scored by heldout/compare_m4_v1n.py (rules W1-W3, L1-L2), run by run_m4.sh.
Trivial predictors (same rule as the model each time): always even-odd, always direct, threshold p >= 3 (all
rule sets); for v1.1 also p >= 2, p >= 9 and the best single threshold fitted on the data (oracle).

Unit (PREREG_v2): each compiler is its own data set; one run = one allocation / run directory; point
estimate = median over the compiler's runs; min-max over runs reported. No pandas (runs on a Mac).
"""
import argparse, csv, glob, hashlib, os, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.dirname(HERE)
RES = os.path.join(MF, "results")
sys.path.insert(0, os.path.join(MF, "heldout"))
sys.path.insert(0, os.path.join(MF, "model"))
PS = list(range(1, 9))
FILES = {"shakti": "frozen_pred_skylake_v1_1", "dev": "frozen_pred_skylake_v1_1",
         "zen3": "frozen_pred_zen3_v1_1", "m4": "frozen_pred_m4_v1n_1"}
WHICH = {"shakti": "skylake", "dev": "skylake", "zen3": "zen3", "m4": "m4"}
FAIR = {4: (["fx4_q2k4", "fx4_q4k2"], ["eofx4_q1k4", "eofx4_q2k2"]), 8: (["fx8_q4k4"], ["eofx8_q2k4", "eofx8_q4k2"])}
OPV = {"zen3": (["fx_t4q2k4", "fx_t4q4k2"], ["fx_eo4q2k2", "fx_eo4q1k4"]),
       "m4": (["fx_n2q2k4", "fx_n2q4k4"], ["eo_n2q2k4", "eo_n2q4k2"])}
FOLDER_COMP = {"gcc": "g++", "g++": "g++", "clang": "clang++", "clang++": "clang++", "icx": "icpx", "icpx": "icpx"}
SECONDARY = 0.05


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ verification
def verify(base, which, render=True):
    ok, lines = True, []
    shaf = os.path.join(RES, base + ".sha256")
    if not os.path.exists(shaf):
        return False, [f"  FAIL no {os.path.relpath(shaf, MF)}: not frozen"]
    for ln in open(shaf):
        if not ln.strip():
            continue
        h, path = ln.split()
        p = os.path.join(MF, path)
        good = os.path.exists(p) and sha(p) == h
        ok &= good
        lines.append(f"  {'OK  ' if good else 'FAIL'} {path}")
    if render:
        import predict_v1_1 as pv
        txt, csv_text = pv.RENDER[which](pv.NAMES[which][1])
        for ext, s in (("txt", txt), ("csv", csv_text)):
            same = open(os.path.join(RES, f"{base}.{ext}")).read() == s
            ok &= same
            lines.append(f"  {'OK  ' if same else 'FAIL'} predict_v1_1.py {which} reproduces {base}.{ext}")
    return ok, lines


# ------------------------------------------------------------------ measured data
def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def comp_of(path, rows, machine):
    if machine == "m4":
        return "apple-clang"
    b = os.path.basename(path)
    m = re.match(r"(?:fair|within_dev|layout_dev)_(g\+\+|clang\+\+|icpx)", b)
    if m:
        return m.group(1)
    cands = [rows] + [read(os.path.join(os.path.dirname(path), sib))[:1] for sib in ("tiled.csv", "bench_op.csv", "layout.csv")
                      if os.path.exists(os.path.join(os.path.dirname(path), sib))]
    for rr in cands:   # provenance column of this CSV, else of a sibling CSV of the same run directory
        if rr and rr[0].get("compiler"):
            c = rr[0]["compiler"]
            for k, v in FOLDER_COMP.items():
                if c.startswith(k):
                    return v
            return c
    pre = os.path.basename(os.path.dirname(path)).split("_")[0]
    return FOLDER_COMP.get(pre, "unknown")


def find(machine, results, kind):
    if machine == "dev":
        pat = {"tiled": "fair_*_r*.csv", "within": "within_dev_*.csv", "layout": "layout_dev_*_r*.csv"}.get(kind)
        return sorted(glob.glob(os.path.join(RES, pat))) if pat else []
    name = {"tiled": "tiled.csv", "within": "within.csv", "layout": "layout.csv", "op": "bench_op.csv",
            "op_neon": "bench_op_neon.csv", "within_neon": "within_bench_neon.csv",
            "layout_neon": "layout_bench_neon.csv"}[kind]
    return sorted(set(glob.glob(os.path.join(results, name)) + glob.glob(os.path.join(results, "**", name), recursive=True)))


def runs(machine, results, kind, fn):
    """{compiler: [per-run dict]}"""
    out = defaultdict(list)
    for path in find(machine, results, kind):
        rows = read(path)
        if rows:
            out[comp_of(path, rows, machine)].append(fn(rows))
    return out


def eo_of(rows):
    g = defaultdict(dict)
    for r in rows:
        g[int(r["p"])][r["kernel"]] = float(r["gflops"])
    out = {}
    for p, k in g.items():
        for W, (d, e) in FAIR.items():
            if all(x in k for x in d + e):
                out[(W, p)] = max(k[x] for x in e) / max(k[x] for x in d)
    return out


def within_of(rows):
    g = defaultdict(dict)
    for r in rows:
        g[(int(r["W"]), int(r["p"]))][r["kernel"]] = float(r["useful_gflops"])
    out = {}
    for (W, p), k in g.items():
        pre = "avx2" if W == 4 else "avx512"
        for KB in (2, 4, 8):
            b, q = k.get(f"{pre}_bcast_k{KB}"), k.get(f"{pre}_perm_k{KB}")
            if b and q:
                out[(W, KB, p)] = q / b
    return out


def layout_of(rows):
    g = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if int(r["p"]) > 8:
            continue
        key = "cross" if r["layout"] == "cross" else "within"
        g[(int(r["W"]), int(r["p"]))][key] = max(g[(int(r["W"]), int(r["p"]))][key], float(r["useful_gflops"]))
    return {k: d["within"] / d["cross"] for k, d in g.items() if d.get("cross") and d.get("within")}


def op_of(dvars, evars):
    def f(rows):
        t = defaultdict(list)
        for r in rows:
            t[(r["bp"].upper().replace("BP", ""), int(r["p"]), r["variant"])].append(float(r["time_s"]))
        med = {k: st.median(v) for k, v in t.items()}
        out = {}
        for bp in ("1", "3"):
            for p in PS:
                d = [med[(bp, p, v)] for v in dvars if (bp, p, v) in med]
                e = [med[(bp, p, v)] for v in evars if (bp, p, v) in med]
                if d and e:
                    out[(int(bp), p)] = min(d) / min(e)
        return out
    return f


def neon_within_of(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["kernel"], int(r["p"]))].append(float(r["useful_gflops"]))
    return {k: st.median(v) for k, v in g.items()}


def neon_layout_of(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["layout"], r["variant"], int(r["p"]))].append(float(r["useful_gflops"]))
    return {k: st.median(v) for k, v in g.items()}


def agg(per_run, key):
    v = [d[key] for d in per_run if key in d]
    return (st.median(v), min(v), max(v), len(v)) if v else None


# ------------------------------------------------------------------ rules
def call3(r, m, hi="E", lo="D"):
    return hi if r > 1 + m else (lo if r < 1 - m else "T")


def crossover(vals):
    first = next((p for p in PS if p in vals and vals[p] >= 1.0), None)
    always = 9
    for p in reversed(PS):
        if p in vals and vals[p] > 1.0:
            always = p
        else:
            break
    return first, always


REF = {"always even-odd": lambda p: "E", "always direct": lambda p: "D", "even-odd p>=2": lambda p: "E" if p >= 2 else "D",
       "even-odd p>=3": lambda p: "E" if p >= 3 else "D", "even-odd p>=9": lambda p: "D"}


class Score:
    def __init__(self):
        self.rows = []

    def add(self, fileset, rule, comp, key, pred, meas, verdict, note=""):
        self.rows.append(dict(file=fileset, rule=rule, compiler=comp, case=key, predicted=pred,
                              measured="" if meas is None else meas, verdict=verdict, note=note))


def score_eo_like(S, fs, rule, comp, label, pred_calls, meas, m):
    """pred_calls {p: call}; meas {p: (median, lo, hi, n)} -> hits, with reference predictors"""
    ps = [p for p in PS if p in meas]
    if not ps:
        for p in PS:
            S.add(fs, rule, comp, f"{label} p={p}", pred_calls.get(p, ""), None, "NO DATA")
        print(f"   {comp} {label}: NO DATA")
        return
    mc = {p: call3(meas[p][0], m) for p in ps}
    mc2 = {p: call3(meas[p][0], SECONDARY) for p in ps}
    hits = 0
    for p in ps:
        h = pred_calls[p] == mc[p]
        hits += h
        S.add(fs, rule, comp, f"{label} p={p}", pred_calls[p], round(meas[p][0], 4), "HIT" if h else "MISS",
              f"measured {mc[p]} (range {meas[p][1]:.3f}-{meas[p][2]:.3f}, n={meas[p][3]}); at {SECONDARY:.2f}: {mc2[p]}")
    refs = {nm: sum(f(p) == mc[p] for p in ps) for nm, f in REF.items()}
    best_t = max(range(1, 10), key=lambda t: (sum(("E" if p >= t else "D") == mc[p] for p in ps), -t))
    refs[f"best threshold (oracle, p>={best_t})"] = sum(("E" if p >= best_t else "D") == mc[p] for p in ps)
    beats = all(hits > v for v in refs.values())
    print(f"   {comp} {label}: model {hits}/{len(ps)}  | " + ", ".join(f"{k} {v}/{len(ps)}" for k, v in refs.items())
          + f"  -> claim {'HOLDS' if beats else 'does NOT hold'} (must beat every reference)")
    print(f"      measured calls " + " ".join(mc[p] for p in ps) + "   predicted " + " ".join(pred_calls[p] for p in ps))
    S.add(fs, rule + "-headline", comp, label, f"{hits}/{len(ps)}", "", "HOLDS" if beats else "FAILS",
          "; ".join(f"{k} {v}/{len(ps)}" for k, v in refs.items()))
    fw, aw = crossover({p: meas[p][0] for p in ps})
    return fw, aw


def score_v1_1(S, machine, results, P, m):
    fs = "v1.1"
    pred = defaultdict(dict)
    for r in P:
        pred[r["quantity"]][(r["W"], r["k"], r["p"])] = r
    get = lambda q, W, k, p: pred[q].get((str(W), str(k), str(p)))
    calls = lambda q, W, k="": {p: get(q, W, k, p)["call"] for p in PS if get(q, W, k, p)}
    if machine in ("shakti", "dev", "zen3"):
        EO = runs(machine, results, "tiled", eo_of)
        WI = runs(machine, results, "within", within_of)
        LA = runs(machine, results, "layout", layout_of)
        Ws = (4, 8) if machine != "zen3" else (4,)
        print("\nE) even-odd / direct, x pass, three-way calls; X) crossover")
        if not EO:
            print("   NO DATA (no tiled.csv / fair_*.csv found)")
        for comp, rs in sorted(EO.items()):
            for W in Ws:
                meas = {p: agg(rs, (W, p)) for p in PS if agg(rs, (W, p))}
                x = score_eo_like(S, fs, "E", comp, f"W={W}", calls("eo_direct", W), meas, m)
                if x:
                    pf = get("eo_direct_crossover_first_win", W, "", "")["predicted"]
                    pa = get("eo_direct_crossover_always_wins", W, "", "")["predicted"]
                    S.add(fs, "X", comp, f"W={W}", f"first {pf}, always {pa}", f"first {x[0] or 9}, always {x[1]}", "REPORTED")
                    print(f"      X crossover: predicted first-win {pf}, always-wins {pa}; measured first-win {x[0] or 'none'}, always-wins {x[1]}")
        print("\nP) within pass x, BCAST time / PERM time, three-way (F / S / T)")
        for comp, rs in sorted(WI.items()):
            h = n = 0
            ref = {"always S": 0, "always T": 0}
            for W in Ws:
                for KB in (2, 4, 8):
                    for p in PS:
                        e = agg(rs, (W, KB, p))
                        pr = get("within_bcast_over_perm", W, KB, p)
                        if not e or not pr:
                            if pr:
                                S.add(fs, "P", comp, f"W={W} k{KB} p={p}", pr["call"], None, "NO DATA")
                            continue
                        mc = call3(e[0], m, "F", "S")
                        hit = pr["call"] == mc
                        h += hit; n += 1
                        ref["always S"] += mc == "S"; ref["always T"] += mc == "T"
                        S.add(fs, "P", comp, f"W={W} k{KB} p={p}", pr["call"], round(e[0], 4), "HIT" if hit else "MISS", f"measured {mc}")
            print(f"   {comp}: model {h}/{n}  | " + ", ".join(f"{k} {v}/{n}" for k, v in ref.items()))
        print("\nL) BP1 layout, best within / best cross, three-way (C / W / T)")
        for comp, rs in sorted(LA.items()):
            for W in Ws:
                h = n = 0
                ref = {"always C": 0, "always W": 0}
                mrow, prow = [], []
                for p in PS:
                    e = agg(rs, (W, p))
                    pr = get("layout_within_over_cross", W, "", p)
                    if not e:
                        S.add(fs, "L", comp, f"W={W} p={p}", pr["call"], None, "NO DATA"); continue
                    mc = call3(e[0], m, "W", "C")
                    hit = pr["call"] == mc
                    h += hit; n += 1; ref["always C"] += mc == "C"; ref["always W"] += mc == "W"
                    mrow.append(mc); prow.append(pr["call"])
                    S.add(fs, "L", comp, f"W={W} p={p}", pr["call"], round(e[0], 4), "HIT" if hit else "MISS", f"measured {mc}")
                if n:
                    print(f"   {comp} W={W}: model {h}/{n}  | " + ", ".join(f"{k} {v}/{n}" for k, v in ref.items())
                          + f"   measured {' '.join(mrow)} predicted {' '.join(prow)}")
        if machine == "zen3":
            OP = runs(machine, results, "op", op_of(*OPV["zen3"]))
            print("\nO) full element operator, even-odd / direct (bench_op), three-way")
            for comp, rs in sorted(OP.items()):
                for bp in (1, 3):
                    meas = {p: agg(rs, (bp, p)) for p in PS if agg(rs, (bp, p))}
                    score_eo_like(S, fs, "O", comp, f"BP{bp}", calls(f"op_bp{bp}_eo_direct", 4), meas, m)
            if not OP:
                print("   NO DATA")
    else:   # m4
        OP = runs(machine, results, "op_neon", op_of(*OPV["m4"]))
        print("\nO) full element operator, even-odd / direct (bench_op_neon), three-way; X) crossover")
        if not OP:
            print("   NO DATA (no bench_op_neon.csv)")
        for comp, rs in sorted(OP.items()):
            for bp in (1, 3):
                meas = {p: agg(rs, (bp, p)) for p in PS if agg(rs, (bp, p))}
                x = score_eo_like(S, fs, "O", comp, f"BP{bp}", calls(f"op_bp{bp}_eo_direct", 2), meas, m)
                if x:
                    pf = get(f"op_bp{bp}_eo_direct_crossover_first_win", 2, "", "")["predicted"]
                    pa = get(f"op_bp{bp}_eo_direct_crossover_always_wins", 2, "", "")["predicted"]
                    S.add(fs, "X", comp, f"BP{bp}", f"first {pf}, always {pa}", f"first {x[0] or 9}, always {x[1]}", "REPORTED")
                    print(f"      X crossover: predicted first-win {pf}, always-wins {pa}; measured first-win {x[0] or 'none'}, always-wins {x[1]}")
        WN = runs(machine, results, "within_neon", neon_within_of)
        LN = runs(machine, results, "layout_neon", neon_layout_of)
        forms = ("bcast", "scalar", "perm", "lane")
        print("\nW1-W3) within_bench_neon; L1-L2) layout_bench_neon (three-way)")
        tally = defaultdict(lambda: [0, 0])
        for comp, rs in sorted(WN.items()):
            for KB in (2, 4, 8):
                for p in PS:
                    vals = {f: agg(rs, (f"neon_{f}_k{KB}", p)) for f in forms}
                    if not all(vals.values()):
                        continue
                    r = {f: v[0] for f, v in vals.items()}
                    s_ = sorted(r.items(), key=lambda kv: -kv[1])
                    meas = {"W1": s_[0][0] if s_[0][1] > (1 + m) * s_[1][1] else "T",
                            "W2": call3(r["lane"] / r["perm"], m, "L", "P"),
                            "W3": call3(r["bcast"] / r["scalar"], m, "B", "S")}
                    pq = {"W1": "W1_fastest_form", "W2": "W2_lane_over_perm", "W3": "W3_bcast_over_scalar"}
                    for rule, q in pq.items():
                        pc = get(q, 2, KB, p)["call"]
                        hit = pc == meas[rule]
                        tally[rule][0] += hit; tally[rule][1] += 1
                        S.add(fs, rule, comp, f"k{KB} p={p}", pc, "", "HIT" if hit else "MISS", f"measured {meas[rule]}")
        for comp, rs in sorted(LN.items()):
            ref = {"always C": 0, "always W": 0}
            for p in PS:
                keys = [k for d in rs for k in d if k[2] == p]
                if not keys:
                    continue
                med = {k: st.median([d[k] for d in rs if k in d]) for k in set(keys)}
                c = max(v for k, v in med.items() if k[0] == "cross")
                w = max(v for k, v in med.items() if k[0] == "within")
                mc = call3(w / c, m, "W", "C")
                pc = get("layout_within_over_cross", 2, "", p)["call"]
                tally["L1"][0] += pc == mc; tally["L1"][1] += 1
                ref["always C"] += mc == "C"; ref["always W"] += mc == "W"
                S.add(fs, "L1", comp, f"p={p}", pc, round(w / c, 4), "HIT" if pc == mc else "MISS", f"measured {mc}")
                fr = {f: max([v for k, v in med.items() if k[0] == "within" and k[1].split("_")[1] == f] or [0]) for f in forms}
                s_ = sorted(fr.items(), key=lambda kv: -kv[1])
                mf = s_[0][0] if s_[0][1] > (1 + m) * s_[1][1] else "T"
                pf = get("L2_within_form", 2, "", p)["call"]
                tally["L2"][0] += pf == mf; tally["L2"][1] += 1
                S.add(fs, "L2", comp, f"p={p}", pf, "", "HIT" if pf == mf else "MISS", f"measured {mf}")
            if tally["L1"][1]:
                print(f"   L1 references: " + ", ".join(f"{k} {v}/{tally['L1'][1]}" for k, v in ref.items()))
        for rule in ("W1", "W2", "W3", "L1", "L2"):
            h, n = tally[rule]
            print(f"   {rule}: " + (f"{h}/{n} hits" if n else "NO DATA"))


# ------------------------------------------------------------------ v1 files of the held-out machines
def parse_v1_heldout(path):
    txt = open(path).read()
    sec = {int(mm.group(1)): mm.group(0) for mm in re.finditer(r"^(\d)\)\s.*?(?=^\d\)\s|\Z)", txt, re.S | re.M)}
    num = lambda s: [float(x) for x in re.findall(r"-?\d+\.\d+", s)]
    P = {}
    for ln in sec.get(1, "").splitlines():
        mm = re.match(r"\s*W=(\d+)\s+(.*)$", ln)
        if mm:
            P["eo"] = num(mm.group(2))
    for ln in sec.get(2, "").splitlines():
        mm = re.match(r"\s*(v1|addendum) k(\d)", ln)
        if mm:
            P[("within", mm.group(1), int(mm.group(2)))] = num(ln.split(")", 1)[1])
    for ln in sec.get(3, "").splitlines():
        mm = re.match(r"\s*predicted winner\s+(.*)$", ln)
        if mm:
            P["winner"] = re.findall(r"\b([CW])\b", mm.group(1))
    for ln in sec.get(4, "").splitlines():
        mm = re.match(r"\s*BP(\d)\s+(.*)$", ln)
        if mm:
            P[("op", int(mm.group(1)))] = num(mm.group(2))
    return P


def score_v1_heldout(S, machine, results):
    import importlib.util
    spec = importlib.util.spec_from_file_location("compare_frozen_rules", os.path.join(HERE, "compare_frozen.py"))
    try:
        cf = importlib.util.module_from_spec(spec); spec.loader.exec_module(cf)
        cls_eo, cls_perm = cf.cls_eo, cf.cls_perm
    except ImportError:   # compare_frozen needs numpy/pandas; the two class rules are copied verbatim as fallback
        cls_eo = lambda r: "EO" if r > 1.05 else ("DIRECT" if r < 0.95 else "TIE")
        cls_perm = lambda r: "PERM_SLOWER" if r < 0.97 else ("PERM_FASTER" if r > 1.03 else "TIE")
    base = {"zen3": "frozen_pred_zen3_v1", "m4": "frozen_pred_m4_v1"}[machine]
    fs = "v1"
    print(f"\n==== {base}.txt, model v1, v1-era rules of compare_frozen.py (the file states no rules of its own)")
    ok, lines = verify(base, None, render=False)
    print("0) frozen inputs (" + ("verified" if ok else "VERIFICATION FAILED") + ")")
    print("\n".join(lines))
    P = parse_v1_heldout(os.path.join(RES, base + ".txt"))
    triv = {"always even-odd": lambda p: "EO", "always direct": lambda p: "DIRECT", "threshold p>=3": lambda p: "EO" if p >= 3 else "DIRECT"}

    def r1(rule, comp, label, predv, meas):
        ps = [p for p in PS if p in meas]
        if not ps:
            print(f"   {comp} {label}: NO DATA"); return
        h = 0
        for p in ps:
            mv, pv = meas[p][0], predv[p - 1]
            hit = cls_eo(mv) == cls_eo(pv) or abs(mv - pv) <= 0.05
            h += hit
            S.add(fs, rule, comp, f"{label} p={p}", round(pv, 4), round(mv, 4), "HIT" if hit else "MISS", f"pred {cls_eo(pv)}, meas {cls_eo(mv)}")
        refs = {nm: sum(cls_eo(meas[p][0]) == f(p) for p in ps) for nm, f in triv.items()}
        hc = sum(cls_eo(meas[p][0]) == cls_eo(predv[p - 1]) for p in ps)
        print(f"   {comp} {label}: R1 {h}/{len(ps)} (class only {hc}/{len(ps)})  | trivial, class only: "
              + ", ".join(f"{k} {v}/{len(ps)}" for k, v in refs.items()))
        S.add(fs, rule + "-ref", comp, label, f"{hc}/{len(ps)}", "", "REF", "; ".join(f"{k} {v}/{len(ps)}" for k, v in refs.items()))
        if len(ps) == 8:
            def xo(vals):
                if vals[8] < 1.0:
                    return None
                c = 8
                for p in range(7, 0, -1):
                    if vals[p] >= 1.0: c = p
                    else: break
                return c
            pc, mc = xo(dict(zip(PS, predv))), xo({p: meas[p][0] for p in PS})
            hit = (pc is None and mc is None) or (pc is not None and mc is not None and abs(pc - mc) <= 1)
            S.add(fs, "R2", comp, label, str(pc), str(mc), "HIT" if hit else "MISS")
            print(f"      R2 crossover: pred {pc or 'none'}, meas {mc or 'none'} -> {'HIT' if hit else 'MISS'}")

    if machine == "zen3":
        EO = runs(machine, results, "tiled", eo_of)
        print("R1/R2 even-odd / direct, x pass")
        for comp, rs in sorted(EO.items()):
            r1("R1", comp, "W=4", P["eo"], {p: agg(rs, (4, p)) for p in PS if agg(rs, (4, p))})
        WI = runs(machine, results, "within", within_of)
        print("R4 within pass x (v1 rows and the 2-uop addendum, reported separately)")
        for comp, rs in sorted(WI.items()):
            for which in ("v1", "addendum"):
                h = n = 0
                for KB in (2, 4):
                    pr = P.get(("within", which, KB))
                    for p in PS:
                        e = agg(rs, (4, KB, p))
                        if not e or not pr:
                            continue
                        hit = cls_perm(e[0]) == cls_perm(pr[p - 1]) or abs(e[0] - pr[p - 1]) <= 0.05
                        h += hit; n += 1
                        S.add(fs, f"R4-{which}", comp, f"k{KB} p={p}", pr[p - 1], round(e[0], 4), "HIT" if hit else "MISS")
                print(f"   {comp} {which}: {h}/{n}")
        LA = runs(machine, results, "layout", layout_of)
        print("R5 BP1 layout winner")
        for comp, rs in sorted(LA.items()):
            h = n = 0
            refC = 0
            for p in PS:
                e = agg(rs, (4, p))
                if not e:
                    continue
                mm = "TIE" if 0.97 <= e[0] <= 1.03 else ("C" if e[0] < 1 else "W")
                hit = mm == "TIE" or mm == P["winner"][p - 1]
                h += hit; n += 1; refC += mm in ("TIE", "C")
                S.add(fs, "R5", comp, f"p={p}", P["winner"][p - 1], round(e[0], 4), "HIT" if hit else "MISS", f"measured {mm}")
            print(f"   {comp}: {h}/{n}  | trivial always C {refC}/{n}")
        OP = runs(machine, results, "op", op_of(*OPV["zen3"]))
    else:
        OP = runs(machine, results, "op_neon", op_of(*OPV["m4"]))
    print("R1 rule on the full-operator even-odd / direct ratio (section 4)")
    if not OP:
        print("   NO DATA")
    for comp, rs in sorted(OP.items()):
        for bp in (1, 3):
            r1("R1-op", comp, f"BP{bp}", P[("op", bp)], {p: agg(rs, (bp, p)) for p in PS if agg(rs, (bp, p))})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--machine", choices=sorted(FILES), required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--v1", action="store_true", help="held-out machines: also score the frozen model-v1 file")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    if a.machine != "dev" and not a.results:
        ap.error("--results is required except for --machine dev")
    base, which = FILES[a.machine], WHICH[a.machine]
    if a.machine == "dev":
        print("#" * 78 + "\n# DEV MACHINE (not Skylake-SP): PIPELINE TEST ONLY; the dev CSVs were measured on the OLD\n"
              "# kernels and the Skylake v1.1 predictions are for another machine. Never quote these hits.\n" + "#" * 78)
    S = Score()
    print(f"==== {base}.{{txt,csv}}, model v1.1, rules: PREREG_v2 as written in the frozen file")
    ok, lines = verify(base, which)
    print("0) frozen inputs (" + ("verified" if ok else "VERIFICATION FAILED") + ")")
    print("\n".join(lines))
    P = read(os.path.join(RES, base + ".csv"))
    txt = open(os.path.join(RES, base + ".txt")).read()
    mm = re.search(r"TIE_MARGIN = ([0-9.]+)", txt)
    m = float(mm.group(1)) if mm else 0.03
    print(f"tie margin m = {m} (from the frozen file), secondary {SECONDARY}")
    score_v1_1(S, a.machine, a.results, P, m)
    if a.machine in ("shakti", "dev"):
        print("\n(model v1 Skylake file: scored by analysis/compare_frozen.py against its own rules R0-R6, trivial"
              " predictors in its section 1b)")
    elif a.v1:
        score_v1_heldout(S, a.machine, a.results)
    print("\nSUMMARY (hits / decidable; NO DATA not counted; REPORTED/REF rows are not hit rules)")
    g = defaultdict(lambda: [0, 0, 0])
    for r in S.rows:
        k = (r["file"], r["rule"], r["compiler"])
        if r["verdict"] == "NO DATA":
            g[k][2] += 1
        elif r["verdict"] in ("HIT", "MISS"):
            g[k][0] += r["verdict"] == "HIT"; g[k][1] += 1
    for (f, rule, comp), (h, n, nd) in sorted(g.items()):
        if n or nd:
            print(f"   {f:5} {rule:9} {comp:12} {h:3d} / {n:3d}" + (f"   [{nd} NO DATA]" if nd else ""))
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(S.rows[0].keys()) if S.rows else ["file"], lineterminator="\n")
            w.writeheader(); w.writerows(S.rows)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
