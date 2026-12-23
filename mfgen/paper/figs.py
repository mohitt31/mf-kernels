#!/usr/bin/env python3
"""figs.py - every figure of the poster and the paper, drawn from the result CSVs.

    python3 mfgen/paper/figs.py                       # dev CSVs in mfgen/results -> mfgen/paper/figures
    python3 mfgen/paper/figs.py --results R --out O --machine skylake_gold6148 --tag shakti

Same script for the dev VM and for PARAM Shakti: point --results at the Shakti
CSVs and the figures regenerate. Plain matplotlib, one-column (3.5 in) figures,
smallest text 7 pt, so they drop into an ACM/IEEE two-column paper as they are.
For the A0 poster pass --poster (larger type, 8 in wide panels).

Figures
  fig_crossover  even-odd vs direct speed ratio vs p, measured (median, range over runs)
                 and model-predicted; > 1 = even-odd faster              (claim C1, H1/H2)
  fig_layout     WITHIN / CROSS element-layout speed vs p (p = 1..15)    (claim C1, layout)
  fig_permute    forced-permute / broadcast speed in the WITHIN layout, AVX2 vs AVX-512
  fig_mfgen      model-selected operator time / better of two hand-picked variants (claim C3)
  fig_roofline   single-core roofline: measured FMA peak (microbench) + STREAM triad (if a CSV
                 exists) + bench_op operator points; AI = FLOP / compulsory vector bytes  (P3)
  fig_scaling    node DoF/s vs cores, throughput mode 1..40 copies (Shakti only; skipped if absent)
  fig_scaling_size  DoF/s vs problem size at one core (needs >= 2 sizes per series; else skipped)
"""
import argparse, csv, glob, os, statistics, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))

C_AVX2 = "#1f77b4"     # blue
C_AVX512 = "#d95f02"   # orange (blue/orange: safe under deuteranopia)
GREY = "#6B6B6B"


POSTER = False


def style(poster=False):
    global POSTER
    POSTER = poster
    s = (32, 28, 24) if poster else (9, 8, 7)
    plt.rcParams.update({
        "font.size": s[0], "axes.labelsize": s[0], "axes.titlesize": s[0],
        "legend.fontsize": s[1], "xtick.labelsize": s[2], "ytick.labelsize": s[2],
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.linewidth": 3.0 if poster else 1.4, "lines.markersize": 14 if poster else 4.5,
    })
    return (7.88, 6.6) if poster else (3.38, 2.6)  # 0.12 in narrower: the tight box adds the outside legend back


def med_rng(v):
    return statistics.median(v), min(v), max(v)


# ----------------------------------------------------------------- loaders
def load_fair(res):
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


def load_layout(res):
    """within/cross best-speed ratio per (W, p) and permute/broadcast ratio, one value per run file."""
    out, perm = defaultdict(list), defaultdict(list)
    files = sorted(f for f in glob.glob(os.path.join(res, "layout*.csv")) if not f.endswith("summary.csv"))
    for path in files:
        g = defaultdict(lambda: defaultdict(float))
        for r in csv.DictReader(open(path)):
            W, p = int(r["W"]), int(r["p"])
            key = "cross" if r["layout"] == "cross" else ("perm" if "perm" in r["variant"] else "bcast")
            g[(W, p)][key] = max(g[(W, p)][key], float(r["useful_gflops"]))
        for k, d in g.items():
            if "cross" in d and ("bcast" in d or "perm" in d):
                out[k].append(max(d.get("bcast", 0), d.get("perm", 0)) / d["cross"])
            if d.get("bcast") and d.get("perm") and k[1] <= 8:
                perm[k].append(d["perm"] / d["bcast"])
    return out, perm


def load_mfgen(res):
    out = defaultdict(list)
    for path in glob.glob(os.path.join(res, "mfgen_auto_*.csv")):
        g = defaultdict(list)
        for r in csv.DictReader(open(path)):
            g[(r["bp"], int(r["p"]), r["variant"])].append(float(r["time_s"]))
        for bp in ("BP1", "BP3"):
            for p in range(1, 9):
                try:
                    t = {v: statistics.median(g[(bp, p, v)]) for v in ("fx_t4q2k4", "fx_eo4q2k2", "mfgen_auto")}
                except statistics.StatisticsError:
                    continue
                out[(bp, p)].append(t["mfgen_auto"] / min(t["fx_t4q2k4"], t["fx_eo4q2k2"]))
    return out


# ----------------------------------------------------------------- figures
def ref_line(ax, y=1.0):
    ax.axhline(y, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=0)


def load_fair_by_compiler(res):
    """{compiler: {(W, p): [best-EO / best-direct per run]}}, compiler taken from fair_<compiler>_r<k>.csv."""
    out = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(res, "fair_*_r*.csv")):
        comp = os.path.basename(path)[len("fair_"):].rsplit("_r", 1)[0]
        for k, v in load_fair_one(path).items():
            out[comp][k] += v
    return out


def load_fair_one(path):
    out = defaultdict(list)
    g = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        g[int(r["p"])][r["kernel"]] = float(r["gflops"])
    for p, k in g.items():
        for W, d, e in ((4, ["fx4_q2k4", "fx4_q4k2"], ["eofx4_q1k4", "eofx4_q2k2"]),
                        (8, ["fx8_q4k4"], ["eofx8_q2k4", "eofx8_q4k2"])):
            if all(x in k for x in d + e):
                out[(W, p)].append(max(k[x] for x in e) / max(k[x] for x in d))
    return out


COMP_LABEL = {"g++": "GCC", "clang++": "Clang", "icpx": "Intel icx"}


def fig_crossover(res, machine, size, tag):
    """One panel per compiler (each compiler's runs are a separate data set); per run the paired
    even-odd/direct ratio of the best tile of each algorithm; line = median over runs, band = min-max
    over runs (the only interval type: with fewer than 10 runs a bootstrap interval is the run range)."""
    byc = load_fair_by_compiler(res)
    comps = [c for c in ("g++", "clang++", "icpx") if c in byc] + sorted(c for c in byc if c not in COMP_LABEL)
    if not comps:
        print("fig_crossover skipped: no fair_*_r*.csv"); return None
    try:
        from model_v0 import load_machine
        from model_v1 import eo_vs_direct
        mach = load_machine(machine)
    except Exception as e:  # model unavailable: measured only
        print("model not drawn:", e); mach = None
    fig, axes = plt.subplots(1, len(comps), figsize=(size[0] * 0.62 * len(comps), size[1]),
                             layout="constrained", sharey=True, squeeze=False)
    n_runs = 0
    for ax, comp in zip(axes[0], comps):
        fair = byc[comp]
        for W, c, lab, mk in ((4, C_AVX2, "AVX2", "o"), (8, C_AVX512, "AVX-512", "s")):
            ps = [p for p in range(1, 9) if fair.get((W, p))]
            if not ps:
                continue
            m = [med_rng(fair[(W, p)]) for p in ps]
            n_runs = max(n_runs, max(len(fair[(W, p)]) for p in ps))
            ax.fill_between(ps, [x[1] for x in m], [x[2] for x in m], color=c, alpha=0.18, lw=0)
            ax.plot(ps, [x[0] for x in m], marker=mk, color=c,
                    label=(f"{lab} measured" if ax is axes[0][0] else None))
            if mach:
                ax.plot(ps, [eo_vs_direct(W, p, mach) for p in ps], ls=(0, (2, 2)), marker=mk,
                        mfc="white", color=c, label=(f"{lab} model v1" if ax is axes[0][0] else None))
        ref_line(ax)
        ax.set_title(COMP_LABEL.get(comp, comp))
        ax.set_xlabel("Polynomial degree p")
        ax.set_xticks(range(1, 9))
        ax.margins(x=0.04)
    axes[0][0].set_ylabel("Even-odd / direct speed")
    fig.legend(loc="outside lower center", ncols=4 if not POSTER else 2, columnspacing=0.8,
               handlelength=1.6, handletextpad=0.4)
    caption = (f"One 1D pass with contiguous contracted index (x pass, n_out = n_q n_d, n_in = 1, in cache), best tile "
               f"per algorithm, one panel per compiler. Line: median, band: min-max over the compiler's {n_runs} runs "
               f"({tag}); above 1 even-odd is faster. Open markers: model v1 ({machine}), machine file only.")
    return fig, caption


def fig_layout(res, size, tag):
    lay, _ = load_layout(res)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    for W, c, lab, mk in ((4, C_AVX2, "AVX2" if POSTER else "AVX2 (W = 4)", "o"),
                          (8, C_AVX512, "AVX-512" if POSTER else "AVX-512 (W = 8)", "s")):
        ps = sorted(p for (w, p) in lay if w == W)
        if not ps:
            continue
        m = [med_rng(lay[(W, p)]) for p in ps]
        ax.fill_between(ps, [x[1] for x in m], [x[2] for x in m], color=c, alpha=0.18, lw=0)
        ax.plot(ps, [x[0] for x in m], marker=mk, color=c, label=lab)
        sweet = [p for p in ps if (p + 2) % W == 0]
        ax.plot(sweet, [statistics.median(lay[(W, p)]) for p in sweet], ls="none", marker=mk,
                ms=plt.rcParams["lines.markersize"] * 2.0, mfc="none", mec=c, mew=1.0)
    ax.plot([], [], ls="none", marker="o", mfc="none", mec=GREY, ms=plt.rcParams["lines.markersize"] * 2.0,
            mew=1.0, label="no padding" if POSTER else "no lane padding")
    ref_line(ax)
    ax.set_xlabel("Polynomial degree p")
    ax.set_ylabel("Within / cross speed" if POSTER else "Within / cross-element speed")
    ax.set_xticks(range(1, 16, 2))
    ax.text(0.99, 0.02, "above 1: within-element faster", transform=ax.transAxes, ha="right",
            va="bottom", color=GREY, fontsize=plt.rcParams["legend.fontsize"])
    ax.margins(x=0.03)
    fig.legend(loc="outside lower center", ncols=(2 if POSTER else 2))
    caption = ("Full BP1 mass operator, best configuration per layout, L2-resident pool of elements, "
               f"gather/scatter excluded ({tag}). Line: median, band: min-max (6 runs for p <= 8, 2 for p > 8). "
               "Ringed points: n_q a multiple of W (no lane padding).")
    return fig, caption


def fig_permute(res, size, tag):
    _, perm = load_layout(res)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    for W, c, lab, mk in ((4, C_AVX2, "AVX2", "o"), (8, C_AVX512, "AVX-512", "s")):
        ps = sorted(p for (w, p) in perm if w == W)
        if not ps:
            continue
        m = [med_rng(perm[(W, p)]) for p in ps]
        ax.fill_between(ps, [x[1] for x in m], [x[2] for x in m], color=c, alpha=0.18, lw=0)
        ax.plot(ps, [x[0] for x in m], marker=mk, color=c, label=lab)
    ref_line(ax)
    ax.set_xlabel("Polynomial degree p")
    ax.set_ylabel("Permute / broadcast speed")
    ax.set_xticks(range(1, 9))
    ax.text(0.99, 0.98, "below 1: permute slower", transform=ax.transAxes, ha="right", va="top",
            color=GREY, fontsize=plt.rcParams["legend.fontsize"])
    ax.margins(x=0.04)
    fig.legend(loc="outside lower center", ncols=(2 if POSTER else 2))
    caption = ("Within-element BP1 operator with the contiguous-axis pass done by in-register lane "
               "broadcast (vpermpd, forced via inline asm) vs broadcast from memory, best tile each. "
               f"Median and min-max over 6 runs ({tag}).")
    return fig, caption


def fig_mfgen(res, size, tag):
    d = load_mfgen(res)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    for bp, c, mk, off in (("BP1", C_AVX2, "o", -0.12), ("BP3", C_AVX512, "s", 0.12)):
        ps = sorted(p for (b, p) in d if b == bp)
        for p in ps:
            v = sorted(d[(bp, p)])
            n = len(v)
            xs = [p + off + (i - (n - 1) / 2) * 0.05 for i in range(n)]
            ax.plot(xs, v, ls="none", marker=mk, mfc="none", mec=c, ms=plt.rcParams["lines.markersize"] * 0.8, mew=0.8)
        ax.plot([p + off for p in ps], [statistics.median(d[(bp, p)]) for p in ps], ls="none",
                marker="_", ms=plt.rcParams["lines.markersize"] * 2.2, mew=2.0, color=c, label=f"{bp} median")
    ax.plot([], [], ls="none", marker="o", mfc="none", mec=GREY, ms=plt.rcParams["lines.markersize"] * 0.8,
            mew=0.8, label="single run")
    ref_line(ax)
    ax.set_xlabel("Polynomial degree p")
    ax.set_ylabel("Time vs best hand-picked" if POSTER else "Time / better hand-picked variant")
    ax.set_xticks(range(1, 9))
    ax.text(0.99, 0.98, "below 1: model pick faster", transform=ax.transAxes, ha="right", va="top",
            color=GREY, fontsize=plt.rcParams["legend.fontsize"])
    ax.margins(x=0.04, y=0.08)
    fig.legend(loc="outside lower center", ncols=(2 if POSTER else 3), columnspacing=0.9, handletextpad=0.4)
    allv = [statistics.median(v) for v in d.values()]
    gm = statistics.geometric_mean(allv) if allv else float("nan")
    caption = ("Full operator with every pass's kernel chosen by mf-gen from model v1 alone, relative to "
               "the faster of direct q2k4 and even-odd q2k2 (which itself needs a measurement per p). "
               f"Open markers: runs; bar: median ({tag}). Geo-mean {gm:.3f}.")
    return fig, caption


# ----------------------------------------------------------------- P3: roofline and scaling
# Byte count used for arithmetic intensity (AI = FLOP / byte), per unique DoF and per operator apply:
#   u read 8 B + v read 8 B + v write 8 B (scatter-add is read-modify-write)  = 24 B / DoF.
# This is the compulsory L-vector traffic, so the AI is an upper bound (bytes a lower bound). Not counted:
#   * the element map (int32, (p+1)^3 per element ~ 4 (p+1)^3/p^3 B/DoF with index gather; far less with
#     the line gather),
#   * quadrature data: bench_op uses affine geometry with ONE cached qdata block, so it costs no memory
#     traffic; a general mesh would add 8 n_q^3/p^3 B/DoF (BP1) or 48 n_q^3/p^3 B/DoF (BP3).
# FLOP per DoF comes from the CSV itself (gflops * 1e9 / dofs_per_s), i.e. the shared standard sum-
# factorisation count used by bench_op, never from the hardware counters.
BYTES_PER_DOF = 24.0
W_OF_ISA = {"avx2": 4, "avx512": 8}


def _first(res, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(res, pat), recursive=True))
        if hits:
            return hits
    return []


def load_fma_peak(res, machine):
    """{isa: GFLOP/s per core} from the microbench 'port' family with zero permutes:
    each row is k FMAs (param1) of W doubles in value seconds -> 2 k W / value FLOP/s. Max over k."""
    files = _first(res, ["microbench*.csv", "**/microbench*.csv"])
    tok = machine.split("_")[0]
    pref = [f for f in files if tok in os.path.basename(f)] or files
    peak = {}
    if not pref:
        return peak, None
    for r in csv.DictReader(open(pref[0])):
        if r["family"] == "port" and r["param2"] == "0" and r["isa"] in W_OF_ISA:
            g = 2 * int(r["param1"]) * W_OF_ISA[r["isa"]] / float(r["value"]) * 1e-9
            peak[r["isa"]] = max(peak.get(r["isa"], 0.0), g)
    return peak, pref[0]


def load_stream(res):
    """{threads: median triad GB/s over files} from slurm/shakti_stream.sbatch output."""
    vals = defaultdict(list)
    for path in _first(res, ["stream*.csv", "**/stream*.csv"]):
        for r in csv.DictReader(open(path)):
            try:
                vals[int(r["threads"])].append(float(r["triad_MBps"]) * 1e-3)
            except (KeyError, ValueError):
                pass
    return {t: statistics.median(v) for t, v in vals.items()}


def load_bench_points(res):
    """{(bp, p): (gflops, flop_per_dof, variant, isa)} best variant by median GFLOP/s, single rank."""
    files = _first(res, ["bench_op.csv", "bench_op_dev_fx.csv", "shakti/bench_op*.csv"])
    g = defaultdict(list)
    for path in files[:1]:
        for r in csv.DictReader(open(path)):
            if r.get("nranks", "1") != "1" or r["variant"] == "naive":
                continue
            g[(r["bp"], int(r["p"]), r["variant"], r["isa"])].append(
                (float(r["gflops"]), float(r["gflops"]) * 1e9 / float(r["dofs_per_s"])))
    best = {}
    for (bp, p, v, isa), xs in g.items():
        gf = statistics.median(x[0] for x in xs)
        fpd = statistics.median(x[1] for x in xs)
        if (bp, p) not in best or gf > best[(bp, p)][0]:
            best[(bp, p)] = (gf, fpd, v, isa)
    return best, (files[0] if files else None)


def fig_roofline(res, machine, size, tag):
    peak, mb_file = load_fma_peak(res, machine)
    stream = load_stream(res)
    pts, bo_file = load_bench_points(res)
    if not peak or not pts:
        print(f"fig_roofline skipped: need a microbench CSV (found {mb_file}) and a bench_op CSV (found {bo_file})")
        return None
    bw1 = stream.get(1)
    if bw1 is None:
        print("fig_roofline: no STREAM CSV (stream*.csv) in", res, "- memory roof not drawn")
    ais = [fpd / BYTES_PER_DOF for (_, fpd, _, _) in pts.values()]
    xlo, xhi = min(ais) / 2.5, max(ais) * 3.0
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_xscale("log"); ax.set_yscale("log")
    xs = [xlo * (xhi / xlo) ** (i / 200) for i in range(201)]
    for isa, c, lab in (("avx2", C_AVX2, "AVX2"), ("avx512", C_AVX512, "AVX-512")):
        if isa not in peak:
            continue
        y = [min(peak[isa], bw1 * x) if bw1 else peak[isa] for x in xs]
        ax.plot(xs, y, color=c, lw=plt.rcParams["lines.linewidth"] * 0.8,
                label=f"{lab} FMA peak" if POSTER else f"{lab} FMA peak {peak[isa]:.0f}")
    if bw1:
        ax.plot([], [], color=GREY, lw=0.8, label=f"STREAM 1 core {bw1:.0f} GB/s")
    yv_all = [v[0] for v in pts.values()]
    for bp, mk in (("BP1", "o"), ("BP3", "s")):
        ks = sorted(p for (b, p) in pts if b == bp)
        if not ks:
            continue
        xv = [pts[(bp, p)][1] / BYTES_PER_DOF for p in ks]
        yv = [pts[(bp, p)][0] for p in ks]
        c = C_AVX512 if pts[(bp, ks[0])][3] == "avx512" else C_AVX2
        ax.plot(xv, yv, ls="none", marker=mk, mfc=("none" if bp == "BP1" else c), mec=c, color=c,
                label=f"{bp}, p = {ks[0]}..{ks[-1]}")
        for p, x, y in zip(ks, xv, yv):
            if p in (ks[0], ks[-1]):
                ax.annotate(f"p={p}", (x, y), textcoords="offset points", xytext=(5, 0),
                            ha="left", va="center",
                            fontsize=plt.rcParams["xtick.labelsize"], color=GREY)
    ax.set_xlabel("FLOP per byte (24 B per DoF)" if not POSTER else "FLOP / byte")
    ax.set_ylabel("GFLOP/s (one core)")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.7 * min(yv_all), 1.35 * max(peak.values()))
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(plain); a.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([t for t in (5, 10, 20, 50, 100, 200) if 0.6 * min(yv_all) <= t <= 1.6 * max(peak.values())])
    fig.legend(loc="outside lower center", ncols=2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
    caption = ("Single-core roofline. Horizontal roofs: FMA peak measured by the microbenchmark "
               f"({os.path.basename(mb_file)}: 2 k W / t for k independent FMA chains). "
               + (f"Slanted roof: STREAM triad, 1 thread ({bw1:.1f} GB/s). " if bw1 else
                  "No STREAM measurement on this machine, so no memory roof. ")
               + "Points: best bench_op variant per p (median over reps), FLOP from the standard sum-factorisation "
               "count; intensity uses the compulsory 24 B per unique DoF (u read, v read+write), an upper "
               f"bound that excludes index and quadrature-data traffic ({tag}).")
    return fig, caption


def load_throughput(res):
    """{(series, bp, p, N): node DoF/s} from throughput_*_N<N>.csv: per rank median DoF/s, summed."""
    out = {}
    for path in _first(res, ["throughput_*_N*.csv", "**/throughput_*_N*.csv"]):
        base = os.path.basename(path)
        dev = base[len("throughput_"):base.rfind("_N")]
        N = int(base[base.rfind("_N") + 2:-4])
        g = defaultdict(list)
        for r in csv.DictReader(open(path)):
            g[(r["variant"], r["bp"], int(r["p"]), r["binding"])].append(float(r["dofs_per_s"]))
        per = defaultdict(list)
        for (v, bp, p, _rank), xs in g.items():
            per[(v if dev == "bench_op" else dev, bp, p)].append(statistics.median(xs))
        for (ser, bp, p), xs in per.items():
            out.setdefault((ser, bp, p, N), []).append(sum(xs))  # several job files -> list
    return {k: statistics.median(v) for k, v in out.items()}


def _series_label(s):
    return {"cpu": "MFEM PA", "ceed-cpu__cpu_self_xsmm_blocked": "libCEED xsmm",
            "ceed-cpu__cpu_self_mfgen_blocked": "libCEED+mf-gen", "fx_t4q2k4": "direct q2k4",
            "fx_eo4q2k2": "even-odd q2k2", "mfgen_auto": "mf-gen"}.get(s, s)


SCALING_BP, SCALING_P = "BP3", 4


def fig_scaling(res, size, tag, bp=SCALING_BP, p=SCALING_P):
    thr = load_throughput(res)
    sel = {k: v for k, v in thr.items() if k[1] == bp and k[2] == p}
    if not sel:
        print(f"fig_scaling skipped: no throughput_*_N*.csv rows for {bp}, p={p} under {res} "
              "(produced by mfgen/baselines/shakti_baselines.sbatch on PARAM Shakti)")
        return None
    stream = load_stream(res)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    series = sorted({k[0] for k in sel})
    cyc = [C_AVX512, C_AVX2, "#1b9e77", "#7570b3", GREY, "#e7298a"]
    mks = "so^Dvx"
    for i, s in enumerate(series):
        Ns = sorted(k[3] for k in sel if k[0] == s)
        ax.plot(Ns, [sel[(s, bp, p, N)] * 1e-9 for N in Ns], marker=mks[i % 6], color=cyc[i % 6],
                label=_series_label(s))
    if stream:
        Ts = sorted(stream)
        ax.plot(Ts, [stream[t] / BYTES_PER_DOF for t in Ts], color=GREY, ls=(0, (4, 3)), lw=0.9,
                label="STREAM / 24 B")
    ax.set_xlabel("Cores (pinned copies)")
    ax.set_ylabel("GDoF/s (node)")
    ax.margins(x=0.03)
    fig.legend(loc="outside lower center", ncols=2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
    caption = (f"{bp}, p = {p}: node throughput with N independent single-core problems pinned to cores "
               "0..N-1 (throughput mode), per-rank median over reps, summed over ranks, median over jobs. "
               + ("Dashed: STREAM triad bandwidth at the same thread count divided by the compulsory 24 B per DoF. "
                  if stream else "") + f"({tag})")
    return fig, caption


def fig_scaling_size(res, size, tag, bp=SCALING_BP, p=SCALING_P):
    """DoF/s vs unique DoFs at one core, any CSV in bench_op's schema (nranks = 1)."""
    g = defaultdict(lambda: defaultdict(list))
    for path in _first(res, ["**/single*.csv", "**/bench_op*size*.csv"]):
        for r in csv.DictReader(open(path)):
            if r["bp"] == bp and int(r["p"]) == p and r.get("nranks", "1") == "1":
                g[r["variant"]][int(r["ndofs"])].append(float(r["dofs_per_s"]))
    g = {v: d for v, d in g.items() if len(d) >= 2}
    if not g:
        print(f"fig_scaling_size skipped: no series with >= 2 problem sizes for {bp}, p={p} under {res} "
              "(rerun the single-core part with several --target values)")
        return None
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_xscale("log")
    cyc = [C_AVX512, C_AVX2, "#1b9e77", "#7570b3", GREY, "#e7298a"]
    for i, (v, d) in enumerate(sorted(g.items())):
        n = sorted(d)
        ax.plot(n, [statistics.median(d[x]) * 1e-9 for x in n], marker="so^Dvx"[i % 6], color=cyc[i % 6],
                label=_series_label(v))
    ax.set_xlabel("Unique DoFs")
    ax.set_ylabel("GDoF/s (one core)")
    fig.legend(loc="outside lower center", ncols=2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
    return fig, f"{bp}, p = {p}, one pinned core, median over reps vs problem size ({tag})."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    ap.add_argument("--machine", default="dev_goldencove")
    ap.add_argument("--tag", default="dev VM")
    ap.add_argument("--poster", action="store_true")
    ap.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    args = ap.parse_args()
    size = style(args.poster)
    os.makedirs(args.out, exist_ok=True)
    figs = {
        "fig_crossover": fig_crossover(args.results, args.machine, size, args.tag),
        "fig_layout": fig_layout(args.results, size, args.tag),
        "fig_permute": fig_permute(args.results, size, args.tag),
        "fig_mfgen": fig_mfgen(args.results, size, args.tag),
        "fig_roofline": fig_roofline(args.results, args.machine, size, args.tag),
        "fig_scaling": fig_scaling(args.results, size, args.tag),
        "fig_scaling_size": fig_scaling_size(args.results, size, args.tag),
    }
    figs = {k: v for k, v in figs.items() if v is not None}  # absent data: skipped with a message above
    with open(os.path.join(args.out, "captions.md"), "w") as f:
        for name, (fig, cap) in figs.items():
            path = os.path.join(args.out, f"{name}{'_poster' if args.poster else ''}.{args.fmt}")
            fig.savefig(path)
            f.write(f"**{name}**: {cap}\n\n")
            print("wrote", path)
    return figs


if __name__ == "__main__":
    main()
