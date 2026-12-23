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
"""
import argparse, csv, glob, os, statistics, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def fig_crossover(res, machine, size, tag):
    fair = load_fair(res)
    try:
        from model_v0 import load_machine
        from model_v1 import eo_vs_direct
        mach = load_machine(machine)
    except Exception as e:  # model unavailable: measured only
        print("model not drawn:", e); mach = None
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    n_runs = 0
    for W, c, lab, mk in ((4, C_AVX2, "AVX2", "o"), (8, C_AVX512, "AVX-512", "s")):
        ps = [p for p in range(1, 9) if fair.get((W, p))]
        if not ps:
            continue
        m = [med_rng(fair[(W, p)]) for p in ps]
        n_runs = max(n_runs, max(len(fair[(W, p)]) for p in ps))
        ax.fill_between(ps, [x[1] for x in m], [x[2] for x in m], color=c, alpha=0.18, lw=0)
        ax.plot(ps, [x[0] for x in m], marker=mk, color=c, label=(lab if POSTER else f"{lab} measured"))
        if mach:
            ax.plot(ps, [eo_vs_direct(W, p, mach) for p in ps], ls=(0, (2, 2)), marker=mk,
                    mfc="white", color=c, label=f"{lab} model")
    ref_line(ax)
    ax.set_xlabel("Polynomial degree p")
    ax.set_ylabel("Even-odd / direct speed")
    ax.set_xticks(range(1, 9))
    ax.text(0.99, 0.02, "above 1: even-odd faster", transform=ax.transAxes, ha="right", va="bottom",
            color=GREY, fontsize=plt.rcParams["legend.fontsize"])
    ax.margins(x=0.04)
    fig.legend(loc="outside lower center", ncols=2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4)
    caption = (f"Strided middle pass, best tile per algorithm, both compile-time specialised. "
               f"Line: median, band: min-max over {n_runs} runs ({tag}). Open markers: model v1 "
               f"({machine}), parameters from the machine file only.")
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
    }
    with open(os.path.join(args.out, "captions.md"), "w") as f:
        for name, (fig, cap) in figs.items():
            path = os.path.join(args.out, f"{name}{'_poster' if args.poster else ''}.{args.fmt}")
            fig.savefig(path)
            f.write(f"**{name}**: {cap}\n\n")
            print("wrote", path)
    return figs


if __name__ == "__main__":
    main()
