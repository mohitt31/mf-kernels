#!/usr/bin/env python3
"""paper_numbers.py - every number quoted in the paper and on the poster, computed from the result CSVs.

    python3 mfgen/paper/paper_numbers.py                         # dev CSVs in mfgen/results
    python3 mfgen/paper/paper_numbers.py --results R --machine skylake_gold6148 --final

Writes
    mfgen/paper/numbers.tex   \\newcommand macros used by main.tex (each with a comment: CSV + statistic)
    mfgen/paper/numbers.json  the same values (and a few raw ones) for the poster
Without --final, numbers.tex also sets \\devdatatrue, so main.tex prints them orange ("development
machine, placeholder"); with --final it sets \\devdatafalse and they print black.

A number whose source CSV is missing is NOT invented: its macro becomes a red [missing: ...] marker and
the script lists it at the end. A handful of numbers have no regenerating CSV yet (marked STATIC below):
they come from interactive dev runs recorded only in README findings, and are flagged in numbers.json.
"""
import argparse, csv, glob, json, math, os, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))


# ------------------------------------------------------------------ helpers
def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def rng(lo, hi, nd=2, scale=1.0):
    a, b = round(lo * scale, nd), round(hi * scale, nd)
    return f"{a:.{nd}f}" if a == b else f"{a:.{nd}f}--{b:.{nd}f}"


def pct_loss(geo):            # regret r = best/picked speed  ->  "loss" in percent, as used in the text
    return (geo - 1.0) * 100.0


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


class Book:
    def __init__(self):
        self.tex, self.json, self.missing, self.static = [], {}, [], []

    def put(self, name, value, source, raw=None, static=False):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        self.tex.append(f"% {name}: {source}{'  [STATIC: not regenerated from a CSV]' if static else ''}")
        self.tex.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        self.json[name] = {"value": value, "source": source, "static": static}
        if raw is not None:
            self.json[name]["raw"] = raw
        if static:
            self.static.append(name)

    def miss(self, name, why):
        self.tex.append(f"% {name}: MISSING ({why})")
        safe = why.replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
        self.tex.append(f"\\newcommand{{\\{name}}}{{\\textcolor{{red}}{{[missing: {safe}]}}}}")
        self.json[name] = {"value": None, "source": why}
        self.missing.append((name, why))


# ------------------------------------------------------------------ sources
def fair_ratios(res):
    """per (W, p): list over runs of (best even-odd GFLOP/s / best direct GFLOP/s), fair kernels only."""
    out = defaultdict(list)
    for path in glob.glob(os.path.join(res, "fair_*_r*.csv")):
        g = defaultdict(dict)
        for r in csv.DictReader(open(path)):
            g[int(r["p"])][r["kernel"]] = float(r["gflops"])
        for p, k in g.items():
            for W, d, e in ((4, ["fx4_q2k4", "fx4_q4k2"], ["eofx4_q1k4", "eofx4_q2k2"]),
                            (8, ["fx8_q4k4"], ["eofx8_q2k4", "eofx8_q4k2"])):
                if all(x in k for x in d + e):
                    out[(W, p)].append(max(k[x] for x in e) / max(k[x] for x in d))
    return out


def layout_ratios(res):
    lay, perm, ws = defaultdict(list), defaultdict(list), {}
    for path in sorted(f for f in glob.glob(os.path.join(res, "layout*.csv")) if not f.endswith("summary.csv")):
        g = defaultdict(lambda: defaultdict(float))
        for r in csv.DictReader(open(path)):
            W, p = int(r["W"]), int(r["p"])
            key = "cross" if r["layout"] == "cross" else ("perm" if "perm" in r["variant"] else "bcast")
            g[(W, p)][key] = max(g[(W, p)][key], float(r["useful_gflops"]))
            if r["layout"] == "cross":
                ws[(W, p)] = float(r["ws_kib"])
        for k, d in g.items():
            if "cross" in d and ("bcast" in d or "perm" in d):
                lay[k].append(max(d.get("bcast", 0), d.get("perm", 0)) / d["cross"])
            if d.get("bcast") and d.get("perm") and k[1] <= 8:
                perm[k].append(d["perm"] / d["bcast"])
    return lay, perm, ws


def bench_medians(path, metric="gflops"):
    g = defaultdict(list)
    for r in rows(path):
        g[(r["bp"], int(r["p"]), r["variant"])].append(float(r[metric]))
    return {k: st.median(v) for k, v in g.items()}


def geo(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


# ------------------------------------------------------------------ main
def build(res, machine):
    B = Book()

    # 1) even-odd vs direct, fair comparison (claim C1)
    fr = fair_ratios(res)
    if fr:
        med = {k: st.median(v) for k, v in fr.items()}
        low = [med[(W, p)] for W in (4, 8) for p in (1, 2) if (W, p) in med]
        high = [med[(W, p)] for W in (4, 8) for p in range(4, 9) if (W, p) in med]
        high_win = [x for x in high if x >= 1.0]
        exc = sorted({p for W in (4, 8) for p in range(4, 9) if med.get((W, p), 2) < 1.0})
        nruns = max(len(v) for v in fr.values())
        B.put("eoLowRange", rng(min(low), max(low)), "fair_*_r*.csv: min--max over W in {4,8}, p in {1,2} of the per-(W,p) median over runs of best-EO/best-direct GFLOP/s")
        B.put("eoHighRange", rng(min(high_win), max(high_win)), "fair_*_r*.csv: min--max of those medians for p>=4 that are >=1 (the 'mostly' range)")
        B.put("eoHighExceptions", ", ".join(map(str, exc)) if exc else "none", "fair_*_r*.csv: degrees p>=4 where some width's median is <1")
        B.put("eoRuns", str(nruns), "fair_*_r*.csv: number of runs per (W,p)")
        for W, nm in ((8, "Wide"), (4, "Two")):
            mp = next((p for p in range(1, 9) if med.get((W, p), 0) >= 1.0), None)
            B.put(f"crossMeas{nm}", str(mp), f"fair_*_r*.csv: first p where the W={W} median even-odd/direct ratio is >=1")
        try:
            from model_v0 import load_machine
            from model_v1 import eo_vs_direct
            mach = load_machine(machine)
            for W, nm in ((8, "Wide"), (4, "Two")):
                pp = next((p for p in range(1, 9) if eo_vs_direct(W, p, mach) >= 1.0), None)
                B.put(f"crossPred{nm}", str(pp), f"model_v1.eo_vs_direct on machines/{machine}.yaml: first p with predicted ratio >=1 (W={W})")
        except Exception as e:
            for nm in ("Wide", "Two"):
                B.miss(f"crossPred{nm}", f"model v1 not importable: {e}")
    else:
        for n in ("eoLowRange", "eoHighRange", "eoHighExceptions", "eoRuns", "crossMeasWide", "crossMeasTwo", "crossPredWide", "crossPredTwo"):
            B.miss(n, "no fair_*_r*.csv")

    summ = os.path.join(res, "fair_eo_vs_direct_summary.csv")
    if os.path.exists(summ):
        rr = list(csv.reader(open(summ)))[3:]
        old = [float(r[7]) for r in rr if len(r) > 7 and r[7]]
        B.put("oldEoBlockedRange", rng(min(old), max(old)), "fair_eo_vs_direct_summary.csv: min--max over p of the median 'old eo/blocked' speed ratio")
    else:
        B.miss("oldEoBlockedRange", "no fair_eo_vs_direct_summary.csv")

    # 2) full operator (bench_op)
    opfile = next((f for f in [os.path.join(res, "bench_op.csv"), os.path.join(res, "bench_op_dev_fx.csv")] if os.path.exists(f)), None)
    if opfile:
        m = bench_medians(opfile)
        ratios = []
        for bp in ("BP1", "BP3"):
            for p in range(1, 9):
                fx = [m.get((bp, p, v)) for v in ("fx_t4q2k4", "fx_t4q4k2")]
                bl = m.get((bp, p, "blocked"))
                if bl and all(fx):
                    ratios.append(max(fx) / bl)
        if ratios:
            q = st.quantiles(ratios, n=4)
            B.put("fxVsBlockedMedian", fmt(st.median(ratios), 1), f"{os.path.basename(opfile)}: median over BP1/BP3, p=1..8 of best-direct-fx / blocked GFLOP/s (each a median over reps)")
            B.put("fxVsBlockedIQR", rng(q[0], q[2], 1), f"{os.path.basename(opfile)}: inter-quartile range of the same 16 ratios")
            B.put("fxVsBlockedMin", fmt(min(ratios), 2), f"{os.path.basename(opfile)}: smallest of the same ratios")
        eo8 = max((m.get(("BP3", 8, v)) or 0) for v in ("fx_eo4q2k2", "fx_eo4q1k4"))
        bl8 = m.get(("BP3", 8, "blocked"))
        if eo8 and bl8:
            B.put("bpThreeEightEo", fmt(eo8, 1), f"{os.path.basename(opfile)}: BP3 p=8 best fx even-odd GFLOP/s (median over reps)")
            B.put("bpThreeEightBlocked", fmt(bl8, 1), f"{os.path.basename(opfile)}: BP3 p=8 blocked GFLOP/s (median over reps)")
    else:
        for n in ("fxVsBlockedMedian", "fxVsBlockedIQR", "fxVsBlockedMin", "bpThreeEightEo", "bpThreeEightBlocked"):
            B.miss(n, "no bench_op CSV")

    # gather/scatter share: shakti_bench.sbatch writes bench_op_gsline.csv and bench_op_nogs.csv into the same
    # job directory (results/shakti/<cc>_<job>/); every directory under --results holding both is used and the
    # per-(BP3, p, variant) shares are pooled. No such pair on the dev VM (the 18-24% of README finding 25 came
    # from interactive runs that were not saved), so the number is reported missing until Shakti produces it.
    pairs = [(os.path.join(d, "bench_op_gsline.csv"), os.path.join(d, "bench_op_nogs.csv"))
             for d, _, files in os.walk(res) if "bench_op_gsline.csv" in files and "bench_op_nogs.csv" in files]
    sh = []
    for full, nogs in pairs:
        a, b = bench_medians(full, "time_s"), bench_medians(nogs, "time_s")
        sh += [1 - b[k] / a[k] for k in a if k in b and k[0] == "BP3" and k[1] >= 4]
    if sh:
        B.put("gsShareRange", rng(min(sh) * 100, max(sh) * 100, 0),
              f"bench_op_gsline.csv vs bench_op_nogs.csv ({len(pairs)} job dir(s)): 1 - t(no G/G^T)/t(full), BP3 p>=4, min--max in %")
    else:
        B.miss("gsShareRange", "no bench_op_gsline.csv + bench_op_nogs.csv pair; produced by slurm/shakti_bench.sbatch")

    # 3) layout (C1, layout part)
    lay, perm, ws = layout_ratios(res)
    if lay:
        if (8, 4) in ws:
            B.put("crossWsLowKiB", fmt(ws[(8, 4)], 0), "layout*.csv: ws_kib of the cross-element scratch, W=8, p=4")
        if (8, 14) in ws:
            B.put("crossWsHighMiB", fmt(ws[(8, 14)] / 1024, 1), "layout_ext*.csv: ws_kib/1024 of the cross-element scratch, W=8, p=14")
        else:
            B.miss("crossWsHighMiB", "no layout_ext CSV with p=14")
        wins = sorted((p, st.median(lay[(8, p)])) for (W, p) in lay if W == 8 and st.median(lay[(8, p)]) > 1.0)
        if wins:
            ps = [p for p, _ in wins]
            B.put("withinWinPRange", f"{min(ps)}--{max(ps)}" if len(ps) > 1 else str(ps[0]), "layout*.csv: degrees where the W=8 median within/cross speed ratio is >1")
            B.put("withinWinPctRange", rng((min(v for _, v in wins) - 1) * 100, (max(v for _, v in wins) - 1) * 100, 0), "layout*.csv: (ratio-1) in % at those degrees, min--max")
        else:
            B.put("withinWinPRange", "none", "layout*.csv: no degree where within-element beats cross-element (W=8)")
            B.put("withinWinPctRange", "0", "layout*.csv: idem")
        pw = [st.median(perm[(8, p)]) for p in range(1, 8) if (8, p) in perm]
        pt = [st.median(perm[(4, p)]) for p in range(1, 9) if (4, p) in perm]
        if pw:
            B.put("permTaxRange", rng((1 - max(pw)) * 100, (1 - min(pw)) * 100, 0), "layout*.csv: 1 - median(perm/bcast speed) in %, W=8, p=1..7, min--max")
            B.put("permMedianWide", fmt(st.median([st.median(perm[(8, p)]) for p in range(1, 9) if (8, p) in perm]), 2), "layout*.csv: median over p=1..8 of the per-p median perm/bcast speed, W=8 (poster bar)")
        if pt:
            B.put("permMedianTwo", fmt(st.median(pt), 2), "layout*.csv: median over p=1..8 of the per-p median perm/bcast speed, W=4 (poster bar)")
    else:
        for n in ("crossWsLowKiB", "crossWsHighMiB", "withinWinPRange", "withinWinPctRange", "permTaxRange", "permMedianWide", "permMedianTwo"):
            B.miss(n, "no layout CSV")

    # 4) static llvm-mca C1 result (audit.csv, clang, Skylake, p=6 within kernels)
    au = {(r["compiler"], r["target"], r["kernel"]): r for r in rows(os.path.join(res, "audit.csv"))}
    def mca(comp, k):
        r = au.get((comp, "skylake-avx512", k))
        return float(r["mca_cycles_per_iter"]) if r and r["mca_cycles_per_iter"] else None
    a8, b8, a4, b4 = mca("clang++", "wx8_perm_p6"), mca("clang++", "wx8_bcast_p6"), mca("clang++", "wx4_perm_p6"), mca("clang++", "wx4_bcast_p6")
    if all((a8, b8, a4, b4)):
        B.put("mcaPermRatioWide", fmt(a8 / b8, 1), "audit.csv: llvm-mca cycles/iter, clang, skylake-avx512, wx8_perm_p6 / wx8_bcast_p6")
        B.put("mcaPermPctTwo", fmt((a4 / b4 - 1) * 100, 0), "audit.csv: (wx4_perm_p6 / wx4_bcast_p6 - 1) in %, same setting")
    else:
        B.miss("mcaPermRatioWide", "within-element rows missing in audit.csv"); B.miss("mcaPermPctTwo", "idem")

    # 5) model validation
    mm = rows(os.path.join(res, "model_vs_mca.csv"))
    if mm:
        errs = [abs(float(r["err_pct"])) for r in mm]
        B.put("modelMcaMedianErr", fmt(st.median(errs), 1), "model_vs_mca.csv: median |err_pct| of model v0 vs llvm-mca over all audited loops")
        B.put("modelMcaLoops", str(len(errs)), "model_vs_mca.csv: number of audited loops")
    cnt = rows(os.path.join(res, "model_v1_counts.csv"))
    if cnt:
        ok = sum(1 for r in cnt if r["matched_body"] != "UNMATCHED")
        B.put("countsMatch", str(ok), "model_v1_counts.csv: audited loops whose FMA count equals a source loop body")
        B.put("countsTotal", str(len(cnt)), "model_v1_counts.csv: audited specialised loops")
    val = rows(os.path.join(res, "model_v1_validation.csv"))
    if val:
        def agree(q, W):
            rr = [r for r in val if r["quantity"] == q and r["W"] == str(W)]
            return sum((float(r["predicted"]) >= 1) == (float(r["measured_dev"]) >= 1) for r in rr), len(rr)
        for q, nm in (("eo/direct", "eoAgree"), ("within/cross", "layoutAgree")):
            for W, w in ((8, "Wide"), (4, "Two")):
                a, n = agree(q, W)
                B.put(f"{nm}{w}", f"{a} of {n}", f"model_v1_validation.csv: degrees where predicted and measured {q} fall on the same side of 1, W={W}")

    fp = os.path.join(res, "frozen_pred_skylake_v1.txt")
    if os.path.exists(fp):
        txt = open(fp).read()
        for W, nm in ((8, "Wide"), (4, "Two")):
            sec1 = txt.split("2)")[0]
            line = next(l for l in sec1.splitlines() if l.strip().startswith(f"W={W} ") or l.strip() == f"W={W}")
            v = [float(x) for x in line.split()[1:]]
            B.put(f"frozenEo{nm}Range", rng(min(v), max(v)), f"frozen_pred_skylake_v1.txt section 1: min--max over p of predicted even-odd/direct, W={W}")
    else:
        B.miss("frozenEoWideRange", "no frozen Skylake predictions"); B.miss("frozenEoTwoRange", "idem")

    # 6) mf-gen end to end + selection regret (C3)
    auto = defaultdict(list)
    for path in glob.glob(os.path.join(res, "mfgen_auto_*.csv")):
        g = defaultdict(list)
        for r in csv.DictReader(open(path)):
            g[(r["bp"], int(r["p"]), r["variant"])].append(float(r["time_s"]))
        for bp in ("BP1", "BP3"):
            for p in range(1, 9):
                try:
                    t = {v: st.median(g[(bp, p, v)]) for v in ("fx_t4q2k4", "fx_eo4q2k2", "mfgen_auto")}
                except st.StatisticsError:
                    continue
                auto[(bp, p)].append(t["mfgen_auto"] / min(t["fx_t4q2k4"], t["fx_eo4q2k2"]))
    if auto:
        med = [st.median(v) for v in auto.values()]
        worst = max(auto, key=lambda k: st.median(auto[k]))
        B.put("mfgenGeoPct", fmt(pct_loss(geo(med)), 1), "mfgen_auto_*.csv: (geo-mean over BP1/BP3, p=1..8 of median-over-runs t(mfgen_auto)/min(t(direct q2k4), t(eo q2k2)) - 1) in %")
        B.put("mfgenWins", str(sum(x < 1 for x in med)), "mfgen_auto_*.csv: cases where that median ratio is <1")
        B.put("mfgenCases", str(len(med)), "mfgen_auto_*.csv: number of (BP, p) cases")
        B.put("mfgenWorstPct", fmt(pct_loss(max(med)), 0), "mfgen_auto_*.csv: worst case, in % slower")
        B.put("mfgenWorstCase", f"{worst[0]}, $p={worst[1]}$", "mfgen_auto_*.csv: which case is worst")
        B.put("mfgenRuns", str(max(len(v) for v in auto.values())), "mfgen_auto_*.csv: number of runs")
    else:
        for n in ("mfgenGeoPct", "mfgenWins", "mfgenCases", "mfgenWorstPct", "mfgenWorstCase", "mfgenRuns"):
            B.miss(n, "no mfgen_auto CSV")

    def regret_file(name, cols):
        rr = rows(os.path.join(res, name))
        out = {}
        for c, key in cols:
            for W in (4, 8):
                v = [float(r[c]) for r in rr if r["W"] == str(W) and r[c] not in ("", None)]
                if v:
                    out[(key, W)] = (geo(v), max(v), sum(x < 1.0001 for x in v), len(v))
        return out
    # one source for every selection rule: gen/compare_selection.py (same measured kernels, same candidates).
    # "flop" is the honest no-timing rule (fewest FLOPs per call, ties -> larger tile); the older
    # mfgen_regret_dev.csv column "regret_flop_rule" was "always even-odd with the measured-best tile",
    # which uses timings and is not a FLOP rule, so it is no longer used. v2 = track F default matcher (tiered).
    rg = regret_file("compare_selection_dev.csv", [("regret_v1", "v1"), ("regret_FLOP", "flop"), ("regret_v2_g++", "vtwogcc"),
                                                    ("regret_v2_clang", "vtwoclang"), ("regret_Kempf", "kempf"),
                                                    ("regret_FLOP_anytile", "flopany"),
                                                    ("algregret_v1", "algv1"), ("algregret_v2_clang", "algvtwoclang"),
                                                    ("algregret_FLOP", "algflop"), ("algregret_Kempf", "algkempf"),
                                                    ("tileregret_v1", "tilev1"), ("tileregret_v2_clang", "tilevtwoclang"),
                                                    ("regret_FLOPfit", "flopfit"), ("algregret_FLOPfit", "algflopfit"),
                                                    ("tileregret_FLOPfit", "tileflopfit"), ("tileregret_v2_g++", "tilevtwogcc"),
                                                    ("algregret_v2_g++", "algvtwogcc"), ("tileregret_Kempf", "tilekempf")])
    rg.update(regret_file("mfgen_regret_dev.csv", [("regret_fixed_default", "fixed")]))
    names = {"v1": "Vone", "flop": "Flop", "fixed": "Fixed", "vtwogcc": "VtwoGcc", "vtwoclang": "VtwoClang", "kempf": "Kempf",
             "flopany": "FlopAny", "algv1": "AlgVone", "algvtwoclang": "AlgVtwoClang", "algflop": "AlgFlop",
             "algkempf": "AlgKempf", "tilev1": "TileVone", "tilevtwoclang": "TileVtwoClang",
             "flopfit": "FlopFit", "algflopfit": "AlgFlopFit", "tileflopfit": "TileFlopFit",
             "tilevtwogcc": "TileVtwoGcc", "algvtwogcc": "AlgVtwoGcc", "tilekempf": "TileKempf"}
    for key, nm in names.items():
        for W, w in ((8, "Wide"), (4, "Two")):
            if (key, W) in rg:
                g_, mx, perfect, n = rg[(key, W)]
                B.put(f"regret{nm}{w}", fmt(pct_loss(g_), 1), f"regret CSV, column for '{key}', W={W}: (geo-mean regret - 1) in %", raw=g_)
                B.put(f"regret{nm}{w}Worst", fmt(pct_loss(mx), 0), f"idem: worst case in %")
                B.put(f"regret{nm}{w}Perfect", f"{perfect} of {n}", "idem: picks equal to the measured best")
            else:
                B.miss(f"regret{nm}{w}", f"no regret CSV for {key}")

    # 7) emitted vs template kernel (audit_gen.csv vs audit.csv): clang, AVX-512, direct q4k4, p=8
    ag = {(r["compiler"], r["target"], r["kernel"]): r for r in rows(os.path.join(res, "audit_gen.csv"))}
    g_ = ag.get(("clang++", "skylake-avx512", "gen_d8_10x9_q4k4"))
    t_ = au.get(("clang++", "skylake-avx512", "fx8_p8"))
    if g_ and t_:
        B.put("genSpills", g_["spill_st"], "audit_gen.csv: spill stores, clang, skylake-avx512, gen_d8_10x9_q4k4")
        B.put("tplSpills", t_["spill_st"], "audit.csv: spill stores, clang, skylake-avx512, fx8_p8 (template)")
        B.put("genMca", fmt(float(g_["mca_cycles_per_iter"]), 1), "audit_gen.csv: llvm-mca cycles/iter, same kernel")
        B.put("tplMca", fmt(float(t_["mca_cycles_per_iter"]), 1), "audit.csv: llvm-mca cycles/iter, fx8_p8")
    else:
        for n in ("genSpills", "tplSpills", "genMca", "tplMca"):
            B.miss(n, "audit rows for the emitted/template AVX-512 direct kernel missing")
    us = {(r["compiler"], r["variant"]): r for r in rows(os.path.join(res, "unroll_spills.csv"))}
    for name, var, what in (("tplUnrollSpills", "tpl_unrolled", "template AVX-512 direct p=8 with the q-block loop unrolled"),
                            ("gccUnrollSpills", "gen_pragma_only", "emitted AVX-512 direct p=8 relying on '#pragma GCC unroll 1' only")):
        r = us.get(("g++", var))
        if r:
            B.put(name, r["spill_st"], f"unroll_spills.csv (audit/unroll_spills.py): g++ spill stores, {what}")
        else:
            B.miss(name, "no unroll_spills.csv row; run mfgen/audit/unroll_spills.py")

    # 9) bootstrap CIs over runs (analysis/boot_select.py; review rows 13, 12, 5). Every value is \prelim in the text.
    WN = {"4": "Two", "8": "Wide"}
    NUM = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]
    bc = rows(os.path.join(res, "boot_crossover_dev.csv"))
    if bc:
        for r in bc:
            nm = ("crossFirst" if r["definition"] == "first-win" else "crossAlways") + ("Paired" if r["estimator"] == "paired" else "Unpaired") + WN[r["W"]]
            src = (f"boot_crossover_dev.csv: {r['definition']} crossover, {r['estimator']} estimator, W={r['W']}, run-level bootstrap B=10000")
            B.put(nm, "never" if r["crossover"] == "9" else r["crossover"], src + " (point)")
            B.put(nm + "CI", rng(int(r["ci95_lo"]), int(r["ci95_hi"]), 0), src + " (95% CI)")
            B.put(nm + "AtThree", fmt(float(r["share_at_p3"]), 2), src + " (share of replicates with crossover at p=3)")
    else:
        B.miss("crossFirstPairedWide", "no boot_crossover_dev.csv; run mfgen/analysis/boot_select.py")
    br = rows(os.path.join(res, "boot_eo_ratio_dev.csv"))
    if br:
        for r in br:
            if r["estimator"] != "paired":
                continue
            nm = "pEo" + WN[r["W"]] + NUM[int(r["p"]) - 1]
            B.put(nm, fmt(float(r["P_eo_faster"]), 2), f"boot_eo_ratio_dev.csv: P(even-odd faster), paired, W={r['W']}, p={r['p']}")
            B.put("eoRatio" + WN[r["W"]] + NUM[int(r["p"]) - 1] + "CI", rng(float(r["ci95_lo"]), float(r["ci95_hi"])),
                  f"boot_eo_ratio_dev.csv: 95% CI of the paired even-odd/direct ratio, W={r['W']}, p={r['p']}")
        # ready-made table: per degree, paired ratio [CI] and P(even-odd faster), both widths
        cells = {(r["W"], int(r["p"])): r for r in br if r["estimator"] == "paired"}
        lines = ["\\begin{tabular}{rcccc}\\toprule",
                 " & \\multicolumn{2}{c}{AVX2 ($W=4$)} & \\multicolumn{2}{c}{AVX-512 ($W=8$)}\\\\",
                 "$p$ & even-odd/direct [95\\% CI] & $P$(eo faster) & even-odd/direct [95\\% CI] & $P$(eo faster)\\\\\\midrule"]
        for p_ in range(1, 9):
            row = [str(p_)]
            for W in ("4", "8"):
                c = cells.get((W, p_))
                row += ([f"\\prelim{{{float(c['eo_over_direct']):.2f} [{float(c['ci95_lo']):.2f}, {float(c['ci95_hi']):.2f}]}}",
                         f"\\prelim{{{float(c['P_eo_faster']):.2f}}}"] if c else ["--", "--"])
            lines.append(" & ".join(row) + "\\\\")
        lines.append("\\bottomrule\\end{tabular}")
        B.put("crossoverTable", "%\n" + "\n".join(lines) + "%\n",
              "boot_eo_ratio_dev.csv: table of paired even-odd/direct ratios with run-level bootstrap CIs and P(even-odd faster)")
    ab = rows(os.path.join(res, "boot_ablation_dev.csv"))
    if ab:
        RN = {"v1": "Vone", "v2 clang": "VtwoClang", "v2 g++": "VtwoGcc", "FLOPfit": "FlopFit"}
        DN = {"none": "None", "latency": "NoLat", "spill": "NoSpill", "tiebreak": "NoTie"}
        for r in ab:
            nm = "abl" + RN[r["rule"]] + DN[r["drop"]] + WN[r["W"]]
            src = f"boot_ablation_dev.csv: total selection regret (loss %), {r['rule']}, drop={r['drop']}, W={r['W']}"
            B.put(nm, fmt(pct_loss(float(r["total"])), 1), src)
            B.put(nm + "CI", rng(pct_loss(float(r["total_lo"])), pct_loss(float(r["total_hi"])), 1), src + " (95% CI)")
    al = rows(os.path.join(res, "boot_ablation_layout_dev.csv"))
    for r in al:
        if r["drop"] in ("none", "ecm"):
            nm = "layoutHits" + ("None" if r["drop"] == "none" else "NoEcm") + WN[r["W"]]
            B.put(nm, f"{r['hits']}/{r['n_degrees']}", f"boot_ablation_layout_dev.csv: BP1 layout winner predicted right, drop={r['drop']}, W={r['W']}")
    at = rows(os.path.join(res, "boot_autotune_dev.csv"))
    TN = {"model v1 (no timing)": "ModelVone", "model v2 clang (no timing)": "ModelVtwoClang", "v1 top-2 timed": "VoneTopTwo",
          "v1 top-3 timed": "VoneTopThree", "v2 clang top-2 timed": "VtwoClangTopTwo", "v2 clang top-3 timed": "VtwoClangTopThree",
          "time all (autotuner)": "All", "FLOP + register-fit (no timing)": "FlopFit",
          "model v2 g++ (no timing)": "ModelVtwoGcc", "v2 g++ top-2 timed": "VtwoGccTopTwo", "v2 g++ top-3 timed": "VtwoGccTopThree"}
    for r in at:
        nm = "tune" + TN[r["tuner"]] + WN[r["W"]]
        B.put(nm, fmt(pct_loss(float(r["regret_geomean_over_tuning_runs"])), 1),
              f"boot_autotune_dev.csv: held-out loss % (tuned on one run, scored on the other five), {r['tuner']}, W={r['W']}, "
              f"{r['kernel_timings_for_8_degrees']} kernel timings")
    # Per-compiler autotuning proxy. Development: boot_autotune_dev_{gcc,clang}.csv. Cluster: the analysis job's
    # boot_select.py --tag shakti_{g,clang} (shell ${bc%%+*} turns g++ into "g"), whose model v2 rankings come from the
    # node's own calibrate outputs (audit_v2_skylake-avx512.csv + tile_trace_shakti.csv), the inputs freeze_v2.py froze.
    # The autotune job's autotune_r*.csv (pick_v2_* from compare_selection_dev.csv) is never read here.
    for tag, cn in (("dev_gcc", "Gcc"), ("dev_clang", "Clang"), ("shakti_g", "Gcc"), ("shakti_clang", "Clang")):
        for r in rows(os.path.join(res, f"boot_autotune_{tag}.csv")):
            if r["tuner"] in TN:
                B.put("tune" + TN[r["tuner"]] + cn + WN[r["W"]], fmt(pct_loss(float(r["regret_geomean_over_tuning_runs"])), 1),
                      f"boot_autotune_{tag}.csv: held-out loss % within {cn} runs (tuned on one run, scored on the others), "
                      f"{r['tuner']}, W={r['W']}, {r['kernel_timings_for_8_degrees']} kernel timings")
    # Track J (Shakti only; the analysis job writes these files into the run folder = --results)
    # quadrature rules n_q = p+1, p+2, p+3: regret of the frozen model v1 picks (frozen_pred_quad_*), clang
    qr = os.path.join(res, "trackj_quad_regret.csv")
    wname = {4: "Two", 8: "Wide"}
    if os.path.exists(qr):
        R = rows(qr)
        for W in (4, 8):
            for col, nm in (("regret_model", "QuadModel"), ("regret_model_alg", "QuadModelAlg"),
                            ("regret_flops_mean_tile", "QuadFlopAny"), ("regret_flops_alg", "QuadFlopAlg"),
                            ("regret_fixed", "QuadFixed"), ("regret_flopfit", "QuadFlopFit")):
                v = [float(r[col]) for r in R if int(r["W"]) == W and r[col] not in ("", "nan")]
                if v:
                    B.put("regret" + nm + wname[W], fmt(pct_loss(geo(v)), 1),
                          f"trackj_quad_regret.csv: {col}, W={W}, {len(v)} points (3 rules x p x orient x value/deriv), geo-mean loss %", raw=geo(v))
                else:
                    B.miss("regret" + nm + wname[W], f"no W={W} rows in trackj_quad_regret.csv")
        B.put("quadPoints", str(len(R)), "trackj_quad_regret.csv: points scored (both widths)")
    else:
        for W in (4, 8):
            for nm in ("QuadModel", "QuadModelAlg", "QuadFlopAny", "QuadFlopAlg", "QuadFixed", "QuadFlopFit"):
                B.miss("regret" + nm + wname[W], "no trackj_quad_regret.csv (Shakti Track J bench + analysis)")
        B.miss("quadPoints", "no trackj_quad_regret.csv")
    # node scaling: parallel efficiency of the best variant at 40 copies (rate mode, compact), BP3
    sc = os.path.join(res, "trackj_scale.csv")
    eff = [float(r["parallel_efficiency"]) for r in rows(sc) if os.path.exists(sc) and r["ncopies"] == "40"
           and r["bp"] == "BP3" and r["parallel_efficiency"] not in ("", "nan")] if os.path.exists(sc) else []
    if eff:
        B.put("scaleEffFortyRange", rng(min(eff), max(eff), 2), "trackj_scale.csv: BP3, 40 copies, node throughput / (40 x single core), min--max over p and variants")
    else:
        B.miss("scaleEffFortyRange", "no trackj_scale.csv with 40-copy BP3 rows (Shakti tj_scale)")
    # effective clock of the full operator, AVX-512 vs AVX2-only build (perf_clock.sh, difference method)
    import glob as _g
    ck = defaultdict(list)
    for f in _g.glob(os.path.join(res, "trackj", "clock", "clock_*.csv")):
        for r in rows(f):
            if r.get("eff_ghz"):
                ck[r["build"]].append(float(r["eff_ghz"]))
    for build, nm in (("avx512", "effGhzAvxFiveTwelve"), ("avx2", "effGhzAvxTwo")):
        if ck.get(build):
            B.put(nm, fmt(st.median(ck[build]), 2), f"trackj/clock/clock_*.csv: median eff_ghz over variants and p, {build} build, {len(ck[build])} rows")
        else:
            B.miss(nm, f"no {build} rows in trackj/clock/clock_*.csv (Shakti tj_clock)")
    # 10) per-compiler scoring (analysis/score_percomp.py, track R): each compiler's runs scored alone,
    #     with that compiler's own model v2; threshold baselines; paired differences; winner hits.
    #     With fewer than 10 runs per compiler the spread is the run range (min--max over single runs), not a CI.
    CMP = {"g++": "Gcc", "clang++": "Clang", "icpx": "Icx", "pooled": "Pooled"}
    RULEN = {"v1": "Vone", "v2 own": "VtwoOwn", "v2 other": "VtwoOther", "Kempf": "Kempf", "FLOP": "FlopName",
             "FLOP (any tile)": "FlopAny", "FLOPfit": "FlopFit",
             "thr p>=2 (deal.II)|model": "ThrDealiiModel", "thr p>=2 (deal.II)|any": "ThrDealiiAny",
             "thr p>=3|model": "ThrThreeModel", "thr p>=3|any": "ThrThreeAny",
             "thr p>=9 (libCEED)|model": "ThrLibceedModel", "thr p>=9 (libCEED)|any": "ThrLibceedAny",
             "always even-odd|model": "AlwaysEoModel", "always even-odd|any": "AlwaysEoAny",
             "always direct|model": "AlwaysDirectModel", "always direct|any": "AlwaysDirectAny",
             "best|model": "BestModel", "best|any": "BestAny", "best LODO|model": "BestLodoModel",
             "best LODO|any": "BestLodoAny", "best LORO|model": "BestLoroModel", "best LORO|any": "BestLoroAny",
             "v2[g++]": "VtwoGccCal", "v2[clang++]": "VtwoClangCal"}
    pr = rows(os.path.join(res, "percomp_regret_dev.csv"))
    if pr:
        for r in pr:
            if r["rule"] not in RULEN or r["compiler"] not in CMP:
                continue
            base = "pc" + RULEN[r["rule"]] + CMP[r["compiler"]] + WN[r["W"]]
            src = f"percomp_regret_dev.csv: {r['rule']} scored on {r['compiler']} runs ({r['n_runs']} runs), W={r['W']}, geo-mean p=1..8"
            for part, col in (("Total", "total"), ("Alg", "alg"), ("Tile", "tile")):
                B.put(base + part, fmt(pct_loss(float(r[col])), 1), src + f", {col} regret (% loss)")
            if r["run_min"]:
                B.put(base + "Range", rng(pct_loss(float(r["run_min"])), pct_loss(float(r["run_max"])), 1),
                      src + ", total regret: min--max over single runs (" + ("95% CI in boot columns" if r["ci_valid"] == "1" else "n < 10: range, not a CI") + ")")
            if r["lodo_min"]:
                B.put(base + "Lodo", rng(pct_loss(float(r["lodo_min"])), pct_loss(float(r["lodo_max"])), 1),
                      src + ", total regret with one degree left out: min--max over the 8 choices")
        nr = sorted({int(r["n_runs"]) for r in pr if r["compiler"] in ("g++", "clang++")})
        B.put("devRunsPerComp", str(nr[0]) if len(nr) == 1 else f"{nr[0]}--{nr[-1]}",
              "percomp_regret_dev.csv: runs per compiler (n_runs) on the development machine")
    else:
        B.miss("pcVtwoOwnClangTwoTotal", "no percomp_regret_dev.csv; run mfgen/analysis/score_percomp.py")
    pdd = rows(os.path.join(res, "percomp_paired_dev.csv"))
    for r in pdd:
        if r["rule"] not in RULEN or r["compiler"] not in CMP:
            continue
        base = "pd" + RULEN[r["rule"]] + CMP[r["compiler"]] + WN[r["W"]]
        src = f"percomp_paired_dev.csv: ({r['rule']}) minus (v2 own), {r['compiler']} runs, W={r['W']}, percentage points"
        for part, c0 in (("Total", "d_total"), ("Alg", "d_alg")):
            B.put(base + part, fmt(float(r[c0 + "_pp"]), 1), src + f", {part.lower()} regret (point)")
            lo, hi = (r[c0 + "_boot_lo"], r[c0 + "_boot_hi"]) if r["ci_valid"] == "1" else (r[c0 + "_run_min"], r[c0 + "_run_max"])
            B.put(base + part + "Range", f"[{float(lo):.1f}, {float(hi):.1f}]",
                  src + f", {part.lower()} regret: " + ("95% bootstrap CI" if r["ci_valid"] == "1" else "min--max over single runs (n < 10)"))
    for r in rows(os.path.join(res, "percomp_crossover_dev.csv")):
        if r["compiler"] not in CMP:
            continue
        nm = "pcCross" + ("First" if r["definition"] == "first-win" else "Always") + ("Paired" if r["estimator"] == "paired" else "Unpaired") + CMP[r["compiler"]] + WN[r["W"]]
        src = f"percomp_crossover_dev.csv: {r['definition']}, {r['estimator']}, {r['compiler']} runs, W={r['W']}"
        B.put(nm, "never" if r["crossover"] == "9" else r["crossover"], src + " (point)")
        lo, hi = (r["boot_lo"], r["boot_hi"]) if r["ci_valid"] == "1" else (r["run_min"], r["run_max"])
        B.put(nm + "Range", rng(int(lo), int(hi), 0), src + (" (95% bootstrap CI)" if r["ci_valid"] == "1" else " (min--max over single runs, n < 10)"))
    PRN = {"v1": "Vone", "v2 own": "VtwoOwn", "always even-odd": "AlwaysEo", "always direct": "AlwaysDirect",
           "thr p>=3": "ThrThree", "thr p>=2 (deal.II)": "ThrDealii", "thr p>=9 (libCEED)": "ThrLibceed"}
    for r in rows(os.path.join(res, "percomp_hits_dev.csv")):
        if r["predictor"] in PRN and r["compiler"] in CMP:
            B.put("pcHits" + PRN[r["predictor"]] + CMP[r["compiler"]] + WN[r["W"]], f"{r['hits']}/{r['n']}",
                  f"percomp_hits_dev.csv: three-way winner calls (tie margin results/PREREG_v2.md), {r['predictor']}, {r['compiler']} runs, W={r['W']}")
    for r in rows(os.path.join(res, "percomp_threshold_dev.csv")):
        if r["compiler"] in CMP:
            B.put("pcBestT" + CMP[r["compiler"]] + WN[r["W"]], r["best_t_all"],
                  f"percomp_threshold_dev.csv: best single even-odd threshold (oracle, fitted on the scored data), {r['compiler']} runs, W={r['W']}")
    # per-compiler ablation (boot_select.py --compiler, tags dev_clang / dev_gcc): each compiler's runs alone,
    # that compiler's own model v2. With 3 runs the bootstrap bounds are the run range, so only points are used.
    DN2 = {"none": "None", "latency": "NoLat", "spill": "NoSpill", "tiebreak": "NoTie"}
    for tag, cn, own in (("dev_clang", "Clang", "v2 clang"), ("dev_gcc", "Gcc", "v2 g++")):
        for r in rows(os.path.join(res, f"boot_ablation_{tag}.csv")):
            rn = {"v1": "Vone", own: "VtwoOwn"}.get(r["rule"])
            if rn is None or r["drop"] not in DN2:
                continue
            B.put("ablPc" + rn + cn + DN2[r["drop"]] + WN[r["W"]], fmt(pct_loss(float(r["total"])), 1),
                  f"boot_ablation_{tag}.csv: total selection regret (loss %), {r['rule']} on {cn} runs only, drop={r['drop']}, W={r['W']}")
    # frozen Skylake-SP v1 prediction, R1 classes (compare_frozen.py: EO if r > 1.05, DIRECT if r < 0.95, else TIE)
    if os.path.exists(fp):
        sec1 = open(fp).read().split("2)")[0]
        for W, nm in ((8, "Wide"), (4, "Two")):
            line = next(l for l in sec1.splitlines() if l.strip().startswith(f"W={W} "))
            v = [float(x) for x in line.split()[1:]]
            cls = ["Eo" if x > 1.05 else ("Direct" if x < 0.95 else "Tie") for x in v]
            for c in ("Eo", "Direct", "Tie"):
                B.put(f"frozenClass{nm}{c}", str(cls.count(c)),
                      f"frozen_pred_skylake_v1.txt section 1, W={W}: degrees of p=1..8 in R1 class {c} (EO > 1.05, DIRECT < 0.95)")
    # size of mf-gen's candidate space on the target machine file (gen/mfgen.py candidates())
    try:
        sys.path.insert(0, os.path.join(HERE, "..", "gen"))
        from model_v0 import load_machine as _lm
        import mfgen as _mg
        _sk = _lm("skylake_gold6148")
        for W, nm in ((4, "Two"), (8, "Wide")):
            cs = _mg.candidates(W, _sk)
            B.put(f"nCand{nm}", str(len(cs)), f"gen/mfgen.py candidates(W={W}) on machines/skylake_gold6148.yaml: all tiles")
            B.put(f"nCandEo{nm}", str(sum(c[0] == "eo" for c in cs)), f"idem: even-odd tiles")
    except Exception as e:
        B.miss("nCandTwo", f"mfgen.candidates not importable: {e}")
    # latency-term check (analysis/latency_overlap.py)
    lo_ = rows(os.path.join(res, "latency_overlap_mca.csv"))
    if lo_:
        low = [float(r["v1_over_mca"]) for r in lo_ if int(r["A_chains"]) <= 4]
        high = [float(r["v1_over_mca"]) for r in lo_ if int(r["A_chains"]) >= 8]
        B.put("latVoneOverMcaLowChains", rng(min(low), max(low), 1), "latency_overlap_mca.csv: model v1 / llvm-mca cycles per tile, tiles with <= 4 chains (Skylake-SP)")
        B.put("latVoneOverMcaHighChains", rng(min(high), max(high), 1), "latency_overlap_mca.csv: model v1 / llvm-mca cycles per tile, tiles with >= 8 chains (Skylake-SP)")

    # 10) BP3 gradient scheme: multiply-add counts of the rectangular-pass gradient (operator_fused.hpp)
    #     vs the collocation gradient (colloc.hpp, deal.II's scheme for p >= 2); exact counts of the calls
    #     the code makes (analysis/bp3_fma_counts.py -> results/bp3_fma_counts.csv), no timing
    fc = {int(r["p"]): r for r in rows(os.path.join(res, "bp3_fma_counts.csv"))}
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
    if fc:
        for p, r in sorted(fc.items()):
            extra = (float(r["direct_rect_over_colloc"]) - 1.0) * 100.0
            B.put(f"colGradExtraPct{words[p]}", fmt(extra, 0),
                  f"bp3_fma_counts.csv: (rect / collocation direct multiply-adds - 1) in %, BP3, p={p}")
        B.put("colGradCallsRect", fc[1]["rect_calls"], "bp3_fma_counts.csv: contractions per element, rectangular-pass gradient + transpose")
        B.put("colGradCallsColloc", fc[1]["colloc_calls"], "bp3_fma_counts.csv: contractions per element, collocation gradient + transpose")
        ps = [p for p, r in sorted(fc.items()) if float(r["direct_rect_over_colloc"]) > 1.0]
        B.put("colGradFromP", str(min(ps)) if ps else "none", "bp3_fma_counts.csv: smallest p where the collocation gradient needs fewer direct multiply-adds")
        B.put("colGradExtraRange", rng((float(fc[min(ps)]["direct_rect_over_colloc"]) - 1) * 100,
                                       (float(fc[8]["direct_rect_over_colloc"]) - 1) * 100, 0) if ps else "none",
              "bp3_fma_counts.csv: extra direct multiply-adds of the rectangular-pass gradient, p from colGradFromP to 8, in %")
    else:
        B.miss("colGradExtraPctFour", "results/bp3_fma_counts.csv missing (python3 analysis/bp3_fma_counts.py)")
    return B


def write(B, out_dir, final):
    os.makedirs(out_dir, exist_ok=True)
    head = ["% GENERATED by mfgen/paper/paper_numbers.py - do not edit by hand.",
            "\\newif\\ifdevdata", "\\devdata" + ("false" if final else "true"), ""]
    open(os.path.join(out_dir, "numbers.tex"), "w").write("\n".join(head + B.tex) + "\n")
    json.dump({"final": final, "numbers": B.json, "static": B.static, "missing": [m[0] for m in B.missing]},
              open(os.path.join(out_dir, "numbers.json"), "w"), indent=1, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--machine", default="dev_goldencove", help="machine file for the model-predicted crossover")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--final", action="store_true", help="numbers come from the paper machine: print them black")
    a = ap.parse_args()
    B = build(a.results, a.machine)
    write(B, a.out, a.final)
    print(f"wrote {len(B.json)} numbers to {a.out}/numbers.tex and numbers.json")
    if B.static:
        print("STATIC (not regenerated from a CSV):", ", ".join(B.static))
    if B.missing:
        print("MISSING:", "; ".join(f"{n} ({w})" for n, w in B.missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
