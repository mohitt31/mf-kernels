#!/usr/bin/env python3
"""baseline_kempf.py - Kempf et al.'s hardware-agnostic fallback cost (TOMS 2020, Sec. 4.2, Eq. 23)
applied to mf-gen's candidate kernels, as a selection baseline for claim C3.

Their cost:  cost = flops x ilp x loads
    flops  : non-parallel floating point operations of the sum-factorization kernel
    ilp    : 1 + c0 * log2(s),  s = splitting size (c0 = 0.5)
    loads  : 1 + c1 * log2(p),  p = number of input coefficients used for loop fusion (c1 = 0.25)
It "does not take into account specific hardware features". Their primary method is autotuning
(timing one generated kernel per candidate on the target); that is the 'measured best' oracle here.

Mapping onto our candidates (stated so a reader can disagree with it):
    flops : per-call FLOPs of the contraction (direct: 2*NQ*ND per spectator vector;
            even-odd: pre-combine adds + (2HD+odd)*HQ FMAs*2 + recombine + odd middle row)
    s     : 1 (our kernels do not split quadrature points across lanes), so ilp = 1
    p     : KB, the number of spectator vectors fused in one register tile
So among tiles of one algorithm the rule prefers small KB, and between algorithms it prefers the
one with fewer FLOPs. Run on the same fair-comparison CSVs as mfgen.py regret; no new timing.

  python3 baseline_kempf.py
"""
import csv, glob, math, os, statistics, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FAIR = {4: {"fx4_q2k4": ("direct", 2, 4), "fx4_q4k2": ("direct", 4, 2),
            "eofx4_q1k4": ("eo", 1, 4), "eofx4_q2k2": ("eo", 2, 2)},
        8: {"fx8_q4k4": ("direct", 4, 4), "eofx8_q2k4": ("eo", 2, 4), "eofx8_q4k2": ("eo", 4, 2)}}


R_OF_W = {2: 32, 4: 16, 8: 32}   # vector registers: NEON 32 (v0-v31), AVX2 16 (ymm), AVX-512 32 (zmm)


def live_regs(alg, nd, qb, kb):
    """vector registers live in one register tile; the same count as model_v2.live_regs (checked there):
    direct = QB*KB accumulators + KB inputs + 1 coefficient; even-odd = E/O for KB spectators (2*NI*KB)
    + X/Y accumulators (2*QB*KB) + 3 (coefficient, temporaries). nd = contracted length."""
    if alg == "direct":
        return qb * kb + kb + 1
    ni = nd // 2 + nd % 2
    return 2 * ni * kb + 2 * qb * kb + 3


def flopfit_pick(cands, nq, nd, R):
    """FLOP + register-fit baseline (no timing, no model): the algorithm with fewer FLOPs per call
    (direct on a tie), then, among that algorithm's tiles, the one with the most independent accumulator
    chains (QB*KB) whose live registers fit the register file R; ties -> larger KB, then name.
    If no tile of that algorithm fits, the one with the fewest live registers (least spilling).
    cands: {name: (alg, QB, KB)}; nq, nd: rows and contracted length of the contraction."""
    fe, fd = flops("eo", nq, nd), flops("direct", nq, nd)
    fa = "eo" if fe < fd else "direct"
    tiles = sorted(n for n, c in cands.items() if c[0] == fa)
    fit = [n for n in tiles if live_regs(fa, nd, cands[n][1], cands[n][2]) <= R]
    if fit:
        return max(fit, key=lambda n: (cands[n][1] * cands[n][2], cands[n][2], [-ord(ch) for ch in n]))
    return min(tiles, key=lambda n: (live_regs(fa, nd, cands[n][1], cands[n][2]), -cands[n][1] * cands[n][2], -cands[n][2], n))


def flops(alg, nq, nd):
    if alg == "direct":
        return 2 * nq * nd
    hq, hd, od, oq = nq // 2, nd // 2, nd % 2, nq % 2
    pre = 2 * hd                         # E/O adds and subtracts
    core = 2 * (2 * hd + od) * hq        # X and Y channel FMAs
    post = 4 * hq                        # add, sub, two scalings per output pair
    mid = 2 * (hd + od) if oq else 0     # odd middle row
    return pre + core + post + mid


def kempf_cost(cfg, nq, nd, c0=0.5, c1=0.25, s=1):
    alg, qb, kb = cfg
    return flops(alg, nq, nd) * (1 + c0 * math.log2(s)) * (1 + c1 * math.log2(kb))


def main():
    meas = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RES, "fair_*_r*.csv")):
        for r in csv.DictReader(open(path)):
            meas[(int(r["W"]), int(r["p"]))][r["kernel"]].append(float(r["gflops"]))
    # model v1 picks, for the side-by-side (read from mfgen.py's own output)
    v1 = {}
    path = os.path.join(RES, "mfgen_regret_dev.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            v1[(int(r["W"]), int(r["p"]))] = float(r["regret_model"])
    rows, summ = [], defaultdict(list)
    print("regret = measured best / measured speed of the pick (1.00 = the autotuning oracle's pick)")
    print(f"{'W':>2} {'p':>2} {'Kempf pick':12} {'measured best':14} {'Kempf':>6} {'model v1':>8}")
    for W in (4, 8):
        names = FAIR[W]
        for p in range(1, 9):
            m = {k: statistics.median(v) for k, v in meas[(W, p)].items() if k in names}
            if len(m) < len(names):
                continue
            nq, nd = p + 2, p + 1
            pick = min(names, key=lambda k: (kempf_cost(names[k], nq, nd), k))
            best = max(m.values())
            r_k = best / m[pick]
            rows.append([W, p, pick, max(m, key=m.get), round(r_k, 3), v1.get((W, p), "")])
            summ[W].append(r_k)
            print(f"{W:>2} {p:>2} {pick:12} {max(m, key=m.get):14} {r_k:6.2f} {v1.get((W, p), float('nan')):8.2f}")
    print()
    for W in (4, 8):
        v = summ[W]
        if v:
            print(f"W={W} Kempf fallback: geo-mean regret {statistics.geometric_mean(v):.3f}, worst {max(v):.2f}, "
                  f"perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    out = os.path.join(RES, "kempf_regret_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["W", "p", "kempf_pick", "measured_best", "regret_kempf", "regret_model_v1"])
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
