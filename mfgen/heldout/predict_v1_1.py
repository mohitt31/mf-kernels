#!/usr/bin/env python3
"""predict_v1_1.py - frozen predictions of model v1.1 (model/model_v1_1.py) for Skylake-SP, Zen 3 and the
Apple M4, with the scoring rules of results/PREREG_v2.md written into each file.

Model v1.1 = model v1 with the five kernel-count changes of the repaired (track Q) kernels
(notes/trackQ.md section 7). Every quantity below is the one the v1 freezes predict, computed with the
same code (model_v1, predict_heldout, model_v1n, gen/mfgen are imported and re-bound to the v1.1 kernel
counts with model_v1_1.view; none of them is edited):

  skylake  same content and format as frozen_pred_skylake_v1.txt (model_v1.py predict), plus the
           predicted crossover (both definitions), the three-way calls of PREREG_v2, mf-gen's picks
           and the rules
  zen3     same content and format as frozen_pred_zen3_v1.txt (predict_heldout.py zen3), plus the same
  m4       model v1n.1 (model_v1n_1.py): within_bench_neon and layout_bench_neon (as
           frozen_pred_m4_v1n.txt), the full-operator even-odd / direct ratio of bench_op_neon and the
           kernel-level ratio (as frozen_pred_m4_v1.txt), with two-sided rules

Each target writes a readable .txt and a .csv (one row per predicted quantity, read by
analysis/score_frozen_v1_1.py). The tie margin is read from results/PREREG_v2.md (TIE_MARGIN = ...).

    python3 mfgen/heldout/predict_v1_1.py skylake|zen3|m4            # print
    python3 mfgen/heldout/predict_v1_1.py skylake|zen3|m4 --write    # write results/frozen_pred_*_v1_1.*
                                                                      # (refuses to overwrite a different file)
"""
import copy, csv, io, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MF, "model"))
sys.path.insert(0, os.path.join(MF, "gen"))
sys.path.insert(0, HERE)
import model_v1_1 as m11  # noqa: E402
import model_v1n_1 as n11  # noqa: E402
import predict_heldout as _ph  # noqa: E402
import mfgen as _mfgen  # noqa: E402
from model_v0 import load_machine  # noqa: E402

PH = m11.view(_ph, "m1")          # predict_heldout's op_cycles / passx_within_2uop on model v1.1
MG = m11.view(_mfgen)             # mf-gen's cost / select on model v1.1
PS = list(range(1, 9))
RES = os.path.join(MF, "results")
PREREG = os.path.join(RES, "PREREG_v2.md")
PREREG_COMMIT = "1687fc9"
SECONDARY = 0.05
NAMES = {"skylake": ("frozen_pred_skylake_v1_1", "skylake_gold6148"),
         "zen3": ("frozen_pred_zen3_v1_1", "zen3_epyc7763"),
         "m4": ("frozen_pred_m4_v1n_1", "apple_m4_v1n")}


def tie_margin():
    m = re.search(r"^TIE_MARGIN = ([0-9.]+)\s*$", open(PREREG).read(), re.M)
    if not m:
        raise SystemExit("results/PREREG_v2.md has no 'TIE_MARGIN = ...' line")
    return float(m.group(1))


def call3(r, m, hi="E", lo="D"):
    return hi if r > 1 + m else (lo if r < 1 - m else "T")


def crossover(vals):
    return m11.crossover(vals, PS)


def cells(vals, fmt="{:7.2f}"):
    return "".join(fmt.format(v) for v in vals)


def letters(vals, w=7):
    return "".join(f"{v:>{w}}" for v in vals)


class Out:
    def __init__(self):
        self.lines, self.rows = [], []

    def __call__(self, s=""):
        self.lines.append(s)

    def row(self, quantity, W="", k="", p="", predicted="", call="", call_secondary="", note=""):
        if isinstance(predicted, float):
            predicted = round(predicted, 4)
        self.rows.append(dict(quantity=quantity, W=W, k=k, p=p, predicted=predicted, call=call,
                              call_secondary=call_secondary, note=note))

    def render(self):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["quantity", "W", "k", "p", "predicted", "call", "call_secondary", "note"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(self.rows)
        return "\n".join(self.lines) + "\n", buf.getvalue()


def eo_block(o, W, vals, m, label, qty):
    """crossover + calls for one even-odd/direct row"""
    fw, aw = crossover(vals)
    o(f"   {label} predicted crossover: first-win p = {fw if fw else 'none'}, always-wins p = {aw} (9 = never)")
    o(f"   {label} call (margin {m:.2f})   " + letters([call3(v, m) for v in vals]))
    o(f"   {label} call (margin {SECONDARY:.2f})   " + letters([call3(v, SECONDARY) for v in vals]))
    for p, v in zip(PS, vals):
        o.row(qty, W, "", p, v, call3(v, m), call3(v, SECONDARY))
    o.row(qty + "_crossover_first_win", W, "", "", fw if fw else 9)
    o.row(qty + "_crossover_always_wins", W, "", "", aw)


def picks_section(o, W, mach, num):
    t = MG.select(W, mach)
    cnt = {}
    for (r, c, d), (cfg, cyc, _) in sorted(t.items()):
        cnt[cfg] = cnt.get(cfg, 0) + 1
    o(f"{num}) mf-gen picks for this machine, W = {W} (model v1.1 costs; shapes x value/deriv, 32 entries):")
    o("   " + ", ".join(f"{a} q{q}k{k} x{n}" for (a, q, k), n in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))))
    for p in PS:
        cfg = t[(p + 2, p + 1, False)][0]
        o(f"   p={p}: interpolation shape {p + 2}x{p + 1} -> {cfg[0]} q{cfg[1]}k{cfg[2]}")
    for (r, c, d), (cfg, cyc, _) in sorted(t.items()):
        o.row("mfgen_pick", W, "deriv" if d else "value", f"{r}x{c}", f"{cfg[0]}:q{cfg[1]}k{cfg[2]}")


RULES_X86 = """rules (results/PREREG_v2.md, commit {commit}; applied by analysis/score_frozen_v1_1.py; fixed with this file,
before any measurement of the repaired kernels on this machine; m = TIE_MARGIN = {m:.2f}, secondary {s:.2f}):
  Unit: each compiler is its own data set; one allocation (job or run directory) = one run; point estimate =
     median over the compiler's runs; the min-max over runs is reported (a 95% bootstrap CI only with >= 10 runs).
  E  even-odd / direct, x pass (fair configs as in section 1), each (compiler, W, p): measured ratio = best
     even-odd GFLOP/s / best direct GFLOP/s; class E if ratio > 1+m, D if < 1-m, T (no clear winner) otherwise.
     HIT iff the predicted class (the call rows) equals the measured class: a T call hits only a measured T,
     and E never hits D. Headline per (compiler, W): share of degrees with a HIT, next to the same share for
     the reference predictors (never predicting T): always even-odd, always direct, even-odd from p >= 2,
     p >= 3, p >= 9, and the best single threshold fitted on the data (oracle). The model's claim holds at a
     (compiler, W) only if its share exceeds every reference predictor's share there.
  X  crossover per (compiler, W): first-win and always-wins, paired estimator (each run's own ratio, median
     over runs); predicted vs measured reported, no hit rule.
  P  within-element pass x, BCAST time / PERM time, each (compiler, W, k, p) measured: class F (permute faster)
     if > 1+m, S (permute slower) if < 1-m, T otherwise; HIT iff equal; references: always S, always T.
  L  BP1 layout, each (compiler, W, p): ratio = best within (bcast or perm) / best cross useful GFLOP/s;
     class W if > 1+m, C if < 1-m, T otherwise; HIT iff equal (the predicted ratio is the frozen FLOP/cycle
     rows of section 3); references: always C, always W.{extra}
  Every case without data is listed as NO DATA and never counted. No rule is changed after data are seen."""

RULE_O = """
  O  full element operator even-odd / direct (section 4), each (compiler, BP, p): measured ratio = best time of
     the direct variants / best time of the even-odd variants (median over repetitions per variant); same
     three classes and HIT rule as E, same reference predictors."""


# ------------------------------------------------------------------ Skylake
def render_skylake(machine="skylake_gold6148"):
    mach = load_machine(machine)
    m = tie_margin()
    o = Out()
    o(f"model v1.1, machine = {mach['name']} (cycles from YAML only; ratios are clock-free)")
    o("model/model_v1_1.py = model v1 + the five track-Q count changes (notes/trackQ.md section 7);")
    o(f"three-way calls: E = even-odd, D = direct, T = no clear winner (|ratio - 1| <= {m:.2f}); rules at the end")
    o("")
    o("1) even-odd / direct speedup, x pass (n_out = n_q n_d, n_in = 1; best fair config each):")
    o("   p    " + "".join(f"{p:>7}" for p in PS))
    eo = {W: [m11.eo_vs_direct(W, p, mach) for p in PS] for W in (4, 8)}
    for W in (4, 8):
        o(f"   W={W}  " + cells(eo[W]))
    for W in (4, 8):
        eo_block(o, W, eo[W], m, f"W={W}", "eo_direct")
    o("")
    o("2) within-element pass x, BCAST time / PERM time  (<1 = PERM slower):")
    for W in (4, 8):
        for KB in (2, 4):
            v = [m11.perm_vs_bcast(W, p, KB, mach) for p in PS]
            o(f"   W={W} k{KB} " + cells(v))
            for p, x in zip(PS, v):
                o.row("within_bcast_over_perm", W, KB, p, x, call3(x, m, "F", "S"), call3(x, SECONDARY, "F", "S"))
    for W in (4, 8):
        for KB in (2, 4):
            v = [m11.perm_vs_bcast(W, p, KB, mach) for p in PS]
            o(f"   W={W} k{KB} call (F/S/T, margin {m:.2f}) " + letters([call3(x, m, "F", "S") for x in v], 3))
    o("")
    o("3) BP1 mass operator, FLOP/cycle per core (best config per layout):")
    for W in (4, 8):
        rows = {"cross": [], "within_bcast": [], "within_perm": []}
        for p in PS:
            c, wb, wp = m11.bp1_best(W, p, mach)
            f = m11.bp1_flops(p + 2, p + 1)
            rows["cross"].append(f / c); rows["within_bcast"].append(f / wb); rows["within_perm"].append(f / wp)
        for k, v in rows.items():
            o(f"   W={W} {k:13}" + cells(v))
            for p, x in zip(PS, v):
                o.row(f"bp1_flop_per_cycle_{k}", W, "", p, x)
        win = [("C" if rows["cross"][i] >= max(rows["within_bcast"][i], rows["within_perm"][i]) else "W") for i in range(8)]
        o(f"   W={W} predicted winner  " + letters(win))
        lr = [max(rows["within_bcast"][i], rows["within_perm"][i]) / rows["cross"][i] for i in range(8)]
        o(f"   W={W} call (C/W/T, margin {m:.2f})" + letters([call3(x, m, "W", "C") for x in lr]))
        for p, x in zip(PS, lr):
            o.row("layout_within_over_cross", W, "", p, x, call3(x, m, "W", "C"), call3(x, SECONDARY, "W", "C"))
        l2 = [m11.bp1_cross(W, p + 2, p + 1, 2, 4, mach)[1] / m11.bp1_cross(W, p + 2, p + 1, 2, 4, mach)[0] for p in PS]
        o(f"   W={W} cross: share of time in L2 term " + "".join(f"{x:6.0%}" for x in l2))
    o("")
    o("4) sensitivity: predicted BP1 winner vs the one unmeasured input (L1<->L2 B/cycle):")
    base = mach["caches"].get("L1_L2_bytes_per_cycle", 32)
    for bw in (16, 24, 32, 48, 64, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        for W in (4, 8):
            win = []
            for p in PS:
                c, wb, wp = m11.bp1_best(W, p, mach)
                win.append("C" if c <= min(wb, wp) else "W")
            lab = "inf" if bw > 1e6 else f"{bw:g}"
            o(f"   bw={lab:>4} W={W}  " + "".join(f"{x:>3}" for x in win))
            o.row("layout_winner_sensitivity", W, lab, "", "".join(win))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base
    o("")
    for i, W in enumerate((4, 8)):
        picks_section(o, W, mach, 5 + i)
        o("")
    o(RULES_X86.format(commit=PREREG_COMMIT, m=m, s=SECONDARY, extra=""))
    return o.render()


# ------------------------------------------------------------------ Zen 3
def render_zen3(machine="zen3_epyc7763"):
    mach = load_machine(machine)
    m = tie_margin()
    W = 4
    o = Out()
    o(f"held-out predictions, model v1.1 (model/model_v1_1.py) via heldout/predict_v1_1.py, machine = {mach['name']}")
    o("(cycles from the machine file only; ratios are clock-free; AVX2, W = 4)")
    o(f"three-way calls: E = even-odd, D = direct, T = no clear winner (|ratio - 1| <= {m:.2f}); rules at the end")
    o("")
    o("1) even-odd / direct speedup, x pass (fair configs: direct q2k4/q4k2, eo q1k4/q2k2):")
    o("   p                     " + "".join(f"{p:>7}" for p in PS))
    eo = [m11.eo_vs_direct(W, p, mach) for p in PS]
    o(PH.row("W=4", eo))
    eo_block(o, W, eo, m, "W=4", "eo_direct")
    o("")
    o("2) within-element pass x, BCAST time / PERM time (< 1 = PERM slower), n_lines = 2048:")
    for KB in (2, 4):
        v = [m11.perm_vs_bcast(W, p, KB, mach) for p in PS]
        o(PH.row(f"v1.1 k{KB} (1 uop)", v))
    for KB in (2, 4):
        vals = []
        for p in PS:
            nd, nq = p + 1, p + 2
            vals.append(PH.passx_within_2uop(W, nq, nd, KB, False, 2048, mach) / PH.passx_within_2uop(W, nq, nd, KB, True, 2048, mach))
        o(PH.row(f"addendum k{KB} (2 uops)", vals))
        o(f"   call k{KB} (F/S/T)       " + letters([call3(x, m, "F", "S") for x in vals]))
        for p, x in zip(PS, vals):   # the addendum (real 2-uop permute) is the prediction scored by rule P
            o.row("within_bcast_over_perm", W, KB, p, x, call3(x, m, "F", "S"), call3(x, SECONDARY, "F", "S"))
    o("   (the call rows use the addendum, the permute's two Zen 3 uops; the within pass has no contract_fx, so v1.1 = v1 here)")
    o("")
    o("3) BP1 mass operator, FLOP/cycle per core (best config per layout):")
    rows = {"cross": [], "within_bcast": [], "within_perm": []}
    for p in PS:
        c, wb, wp = m11.bp1_best(W, p, mach)
        f = m11.bp1_flops(p + 2, p + 1)
        rows["cross"].append(f / c); rows["within_bcast"].append(f / wb); rows["within_perm"].append(f / wp)
    for k, v in rows.items():
        o(PH.row(k, v))
        for p, x in zip(PS, v):
            o.row(f"bp1_flop_per_cycle_{k}", W, "", p, x)
    win = [("C" if rows["cross"][i] >= max(rows["within_bcast"][i], rows["within_perm"][i]) else "W") for i in range(8)]
    o("   predicted winner      " + letters(win))
    lr = [max(rows["within_bcast"][i], rows["within_perm"][i]) / rows["cross"][i] for i in range(8)]
    o(f"   call (C/W/T)          " + letters([call3(x, m, "W", "C") for x in lr]))
    for p, x in zip(PS, lr):
        o.row("layout_within_over_cross", W, "", p, x, call3(x, m, "W", "C"), call3(x, SECONDARY, "W", "C"))
    base = mach["caches"]["L1_L2_bytes_per_cycle"]
    o("   sensitivity of the winner to L1<->L2 B/cycle (the one unmeasured input):")
    for bw in (16, 24, 32, 48, 64, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        ws = ["C" if (lambda c, wb, wp: c <= min(wb, wp))(*m11.bp1_best(W, p, mach)) else "W" for p in PS]
        lab = "inf" if bw > 1e6 else f"{bw:g}"
        o(f"   bw={lab:>4}             " + letters(ws))
        o.row("layout_winner_sensitivity", W, lab, "", "".join(ws))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base
    o("")
    o("4) full element operator, even-odd / direct speedup (bench_op fx_t4q2k4/fx_t4q4k2 vs fx_eo4q2k2/fx_eo4q1k4;")
    o("   element kernels only, gather/scatter and quadrature step excluded):")
    for bp in (1, 3):
        v = [PH.op_eo_over_direct(W, p, bp, [(2, 4), (4, 2)], [(2, 2), (1, 4)], mach) for p in PS]
        o(PH.row(f"BP{bp}", v))
        eo_block(o, W, v, m, f"BP{bp}", f"op_bp{bp}_eo_direct")
    o("")
    picks_section(o, W, mach, 5)
    o("")
    o(RULES_X86.format(commit=PREREG_COMMIT, m=m, s=SECONDARY, extra=RULE_O))
    return o.render()


# ------------------------------------------------------------------ Apple M4
RULES_M4 = """rules (results/PREREG_v2.md, commit {commit}; applied by analysis/score_frozen_v1_1.py; fixed with this file,
before any M4 run of the repaired kernels; m = TIE_MARGIN = {m:.2f}, secondary {s:.2f}; one run directory = one run,
point estimate = median over runs, min-max over runs reported):
  O  full operator even-odd / direct (section 2), each (BP, p): measured ratio = best time of fx_n2q2k4/fx_n2q4k4 /
     best time of eo_n2q2k4/eo_n2q4k2 (median over repetitions per variant); class E if > 1+m, D if < 1-m, T
     otherwise; HIT iff the call equals the measured class (T hits only T; E never hits D). Reference predictors
     (never T): always even-odd, always direct, even-odd from p >= 2, p >= 3, p >= 9, best single threshold
     (oracle). The claim holds per BP only if the model's hit share exceeds every reference share.
  X  crossover of O per BP (first-win, always-wins), predicted vs measured, reported. Section 1 (kernel level) is
     not measured by heldout/run_m4.sh and is reported only.
  W1 within_bench_neon, each (KB, p): measured class = the fastest form if it beats the second fastest by more
     than m, else T; the call is the same rule on the predicted rates; HIT iff equal.
  W2 within_bench_neon, each (KB, p): lane / perm speed, class L if > 1+m, P if < 1-m, T otherwise; HIT iff equal.
  W3 within_bench_neon, each (KB, p): bcast / scalar speed, classes B / S / T as W2; HIT iff equal.
  L1 layout_bench_neon, each p: best within / best cross useful FLOP rate, class W if > 1+m, C if < 1-m, T;
     HIT iff equal; references: always C, always W.
  L2 layout_bench_neon, each p: within form (best over k2/k4 per form) as W1; HIT iff equal.
  Every case without data is listed as NO DATA and never counted. No rule is changed after data are seen."""


def top_call(rates, m):
    s = sorted(rates.items(), key=lambda kv: -kv[1])
    return s[0][0] if s[0][1] > (1 + m) * s[1][1] else "T"


def render_m4(machine="apple_m4_v1n"):
    mach = n11.load_neon_machine(machine)
    m = tie_margin()
    W = 2
    o = Out()
    o(f"held-out predictions, model v1n.1 (model/model_v1n_1.py = model v1n on model v1.1), machine = {mach['name']}")
    o("(cycles from the machine file only; ratios are clock-free; NEON, W = 2)")
    o("NOTE: almost every M4 parameter is carried over from M1 measurements and marked assumed in the YAML.")
    o("NOTE: the kernels keep MFG_MIN_CHAINS = 8 on NEON (4 FMA pipes x latency 4 would need 16); v1.1 follows the kernels.")
    o(f"three-way calls: E = even-odd, D = direct, T = no clear winner (|ratio - 1| <= {m:.2f}); rules at the end")
    o("")
    direct, eo = [(2, 4), (4, 4)], [(2, 4), (4, 2)]
    o("1) even-odd / direct speedup, x pass (direct q2k4/q4k4, eo q2k4/q4k2; not measured by run_m4.sh, reported only):")
    o("   p                     " + "".join(f"{p:>7}" for p in PS))
    mid = []
    for p in PS:
        nd, nq = p + 1, p + 2
        s = nq * nd
        td = min(m11.contract_fx(W, nq, nd, q, k, s, 1, mach).cyc for q, k in direct)
        te = min(m11.contract_eo_fx(W, nq, nd, q, k, s, 1, False, mach).cyc for q, k in eo)
        mid.append(td / te)
    o(PH.row("W=2", mid))
    eo_block(o, W, mid, m, "W=2", "eo_direct")
    o("")
    o("2) full element operator, even-odd / direct speedup (bench_op_neon fx_n2q2k4/fx_n2q4k4 vs")
    o("   eo_n2q2k4/eo_n2q4k2; element kernels only):")
    for bp in (1, 3):
        v = [PH.op_eo_over_direct(W, p, bp, direct, eo, mach) for p in PS]
        o(PH.row(f"BP{bp}", v))
        eo_block(o, W, v, m, f"BP{bp}", f"op_bp{bp}_eo_direct")
    o("   which direct tile wins (model), per p, BP3:")
    o("   " + "  ".join(f"p{p}:" + ("q4k4" if PH.op_cycles(W, p, 3, "direct", 4, 4, mach) < PH.op_cycles(W, p, 3, "direct", 2, 4, mach)
                                     else "q2k4") for p in PS))
    o("")
    o("3) within_bench_neon: within-element x pass, useful FLOP/cycle, n_lines = 2048 (no contract_fx: v1n.1 = v1n)")
    for KB in n11.WITHIN_BENCH_KB:
        o(f"   KB = {KB}" + " " * 14 + "".join(f"{'p' + str(p):>7}" for p in PS))
        sp = {f: [n11.within_bench(p, KB, f, mach) for p in PS] for f in n11.FORMS}
        for f in n11.FORMS:
            o(f"   {('neon_' + f + '_k' + str(KB)):<22}" + cells(sp[f]))
            for p, x in zip(PS, sp[f]):
                o.row("within_rate", W, KB, p, x, note=f"neon_{f}_k{KB}")
        w1 = [top_call({f: sp[f][i] for f in n11.FORMS}, m) for i in range(8)]
        w2 = [call3(sp["lane"][i] / sp["perm"][i], m, "L", "P") for i in range(8)]
        w3 = [call3(sp["bcast"][i] / sp["scalar"][i], m, "B", "S") for i in range(8)]
        o("   W1 call (fastest)      " + letters(w1))
        o("   W2 call lane/perm      " + letters(w2))
        o("   W3 call bcast/scalar   " + letters(w3))
        for i, p in enumerate(PS):
            o.row("W1_fastest_form", W, KB, p, "", w1[i], top_call({f: sp[f][i] for f in n11.FORMS}, SECONDARY))
            o.row("W2_lane_over_perm", W, KB, p, sp["lane"][i] / sp["perm"][i], w2[i],
                  call3(sp["lane"][i] / sp["perm"][i], SECONDARY, "L", "P"))
            o.row("W3_bcast_over_scalar", W, KB, p, sp["bcast"][i] / sp["scalar"][i], w3[i],
                  call3(sp["bcast"][i] / sp["scalar"][i], SECONDARY, "B", "S"))
        o("")
    o("4) layout_bench_neon: BP1 mass operator, useful FLOP/cycle per element (gather/scatter excluded)")
    o("   variant" + " " * 15 + "".join(f"{'p' + str(p):>7}" for p in PS))
    lay = {p: n11.layout_bench(p, mach) for p in PS}
    for key in lay[1]:
        o(f"   {key[0][0]}:{key[1]:<20}" + "".join(f"{lay[p][key]:7.2f}" for p in PS))
        for p in PS:
            o.row("layout_rate", W, key[0], p, lay[p][key], note=key[1])
    lr, l2, l2s = [], [], []
    for p in PS:
        c = max(v for k, v in lay[p].items() if k[0] == "cross")
        w = max(v for k, v in lay[p].items() if k[0] == "within")
        lr.append(w / c)
        forms = {f: max(lay[p][("within", f"neon_{f}_k{k}")] for k in n11.WITHIN_KBX) for f in n11.FORMS}
        l2.append(top_call(forms, m)); l2s.append(top_call(forms, SECONDARY))
    o("   L1 call (C/W/T)        " + letters([call3(x, m, "W", "C") for x in lr]))
    o("   L2 call (within form)  " + letters(l2))
    for i, p in enumerate(PS):
        o.row("layout_within_over_cross", W, "", p, lr[i], call3(lr[i], m, "W", "C"), call3(lr[i], SECONDARY, "W", "C"))
        o.row("L2_within_form", W, "", p, "", l2[i], l2s[i])
    base = mach["caches"]["L1_L2_bytes_per_cycle"]
    o("   sensitivity of the layout winner to L1<->L2 B/cycle (assumed 64 in the machine file):")
    for bw in (16, 32, 48, 64, 128, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        ws = []
        for p in PS:
            ll = n11.layout_bench(p, mach)
            c = max(v for k, v in ll.items() if k[0] == "cross"); w = max(v for k, v in ll.items() if k[0] == "within")
            ws.append("C" if c >= w else "W")
        lab = "inf" if bw > 1e6 else f"{bw:g}"
        o(f"   bw={lab:>4}                 " + letters(ws))
        o.row("layout_winner_sensitivity", W, lab, "", "".join(ws))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base
    o("")
    o(RULES_M4.format(commit=PREREG_COMMIT, m=m, s=SECONDARY))
    return o.render()


RENDER = {"skylake": render_skylake, "zen3": render_zen3, "m4": render_m4}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in RENDER:
        sys.exit("usage: predict_v1_1.py skylake|zen3|m4 [--write]")
    which = sys.argv[1]
    base, mname = NAMES[which]
    txt, csv_text = RENDER[which](mname)
    if "--write" in sys.argv:
        for ext, s in (("txt", txt), ("csv", csv_text)):
            path = os.path.join(RES, f"{base}.{ext}")
            if os.path.exists(path) and open(path).read() != s:
                sys.exit(f"{path} exists and differs: a frozen file is never overwritten")
            open(path, "w").write(s)
            print(f"wrote {path}")
        deps = [f"results/{base}.txt", f"results/{base}.csv", "heldout/predict_v1_1.py", "heldout/predict_heldout.py",
                "model/model_v1_1.py", "model/model_v1.py", "model/model_v0.py", "gen/mfgen.py"]
        if which == "m4":
            deps += ["model/model_v1n_1.py", "model/model_v1n.py"]
        deps += ["results/PREREG_v2.md", f"machines/{mname}.yaml"]
        import hashlib
        lines = [f"{hashlib.sha256(open(os.path.join(MF, d), 'rb').read()).hexdigest()}  {d}" for d in deps]
        sp = os.path.join(RES, f"{base}.sha256")
        new = "\n".join(lines) + "\n"
        if os.path.exists(sp) and open(sp).read() != new:
            sys.exit(f"{sp} exists and differs: a frozen file is never overwritten")
        open(sp, "w").write(new)
        print(f"wrote {sp}")
    else:
        print(txt, end="")


if __name__ == "__main__":
    main()
