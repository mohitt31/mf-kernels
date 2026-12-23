#!/usr/bin/env python3
"""model_v1.py - kernel- and operator-level model for the P0 part-3/4 kernels.

v0 modelled one loop body at a time. v1 composes whole kernels from their
source structure (blueprint section 2.5-2.9):

  contract_fx      direct strided contraction, QB x KB tile, q-tails, spectator tail
  contract_eo_fx   even-odd: pre-combine, X/Y channels, recombine, odd middle row,
                   register-pressure term (E/O must stay live across q-blocks)
  passx_within     within-element pass along the contiguous axis, BCAST vs PERM
  bp1_cross / bp1_within   full mass operator in both layouts, with an ECM-style
                   L1<->L2 term per pass:  T_pass = max(T_core, T_nOL + T_L2)

Per loop body:   T_core = max(exact port bound, N_fma * L / A, N_inst / issue)  (v0)
Registers:       live vectors > R  ->  spilled operands come from memory: extra load
                 uops (+ one store per spilled vector per block)
L2 term:         if a pass's working set (input + output) exceeds L1, its traffic
                 (input + 2 x output, write-allocate) crosses L1<->L2 at
                 L1_L2_bytes_per_cycle, not overlapped with load/store uops (Intel ECM)

Parameters come ONLY from the machine YAML. Kernel timings are never used to fit
anything: the 'validate' command compares predicted RATIOS (clock-free) with the
dev CSVs, and reports where the model is wrong.

  python3 model_v1.py predict  --machine skylake_gold6148     # frozen-style table
  python3 model_v1.py validate --machine dev_goldencove       # shape check vs dev data
"""
import argparse, csv, glob, math, os, statistics, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from model_v0 import load_machine, core_cycles, ROOT  # noqa: E402

RES = os.path.join(ROOT, "mfgen", "results")


def padw(n, W):
    return ((n + W - 1) // W) * W


def mode_of(W):
    return "avx512" if W == 8 else "avx2"


# ------------------------------------------------------------------ helpers
class Acc:
    """Accumulates cycles and uop/byte totals over the blocks of one kernel call."""
    def __init__(self):
        self.cyc = 0.0
        self.fma = 0.0
        self.ld = 0.0
        self.st = 0.0
        self.notes = set()

    def block(self, counts, A, reps, mach, mode, extra_cycles=0.0):
        if reps <= 0:
            return
        T, bound, hot, _ = core_cycles(counts, A, mach, mode)
        self.cyc += reps * (T + extra_cycles)
        self.fma += reps * counts.get("fma", 0)
        self.ld += reps * counts.get("load", 0)
        self.st += reps * counts.get("store_data", 0)
        self.notes.add(bound)


def body(fma=0, load=0, shuf=0, add=0, store=0, other=0):
    c = {"fma": fma, "load": load, "shuf": shuf, "add": add,
         "store_data": store, "store_addr_simple": store,
         "inst": fma + load + shuf + add + store + other}
    return c


def spill_extra(live, R, reserve=1):
    return max(0, live - (R - reserve))


# --------------------------------------------------------------- contract_fx
def contract_fx(W, NQ, ND, QB, KB, n_out, n_in, mach):
    mode = mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    a = Acc()
    n_spec = n_out * n_in
    n_tiles = n_spec // KB
    for q0 in range(0, NQ, QB):
        nqb = min(QB, NQ - q0)
        live = nqb * KB + KB + 1
        sp = spill_extra(live, R)
        # per i: KB vector loads, nqb broadcasts (load uop each), nqb*KB FMAs (+3 loop insts)
        it = body(fma=nqb * KB, load=KB + nqb + sp, store=0, other=3)
        a.block(it, nqb * KB, n_tiles * ND, mach, mode)
        a.block(body(store=nqb * KB, other=nqb * KB), 1e9, n_tiles, mach, mode)   # zero + store accumulators
    tail = n_spec - n_tiles * KB
    if tail:
        it = body(fma=NQ, load=1 + NQ, other=2)
        a.block(it, NQ, tail * ND, mach, mode)
        a.block(body(store=NQ, other=NQ), 1e9, tail, mach, mode)
    a.notes.add(f"spill+{spill_extra(QB * KB + KB + 1, R)}" if spill_extra(QB * KB + KB + 1, R) else "")
    return a


# ------------------------------------------------------------ contract_eo_fx
def contract_eo_fx(W, NQ, ND, QB, KB, n_out, n_in, deriv, mach):
    mode = mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    a = Acc()
    HQ, HD = NQ // 2, ND // 2
    oddd, oddq = ND % 2, NQ % 2
    NI = HD + oddd
    n_spec = n_out * n_in
    n_blocks = math.ceil(n_spec / KB)          # tails duplicate the last spectator (same cost)
    # pre-combine: per spectator 2*HD loads + 2*HD add/sub (+ mid load)
    pre = body(load=KB * (2 * HD + oddd), add=KB * 2 * HD, other=0)
    a.block(pre, 1e9, n_blocks, mach, mode)
    eo_live = 2 * NI * KB
    for q0 in range(0, HQ, QB):
        nqb = min(QB, HQ - q0)
        live = eo_live + 2 * nqb * KB + 2 + 1
        sp = spill_extra(live, R)
        frac = min(1.0, sp / eo_live) if eo_live else 0.0
        # per i (NI terms; the mid term feeds one channel only): 2*nqb bcasts, 2*nqb*KB FMAs
        n_terms_fma = (2 * HD + oddd) * nqb * KB
        n_bc = (2 * HD + oddd) * nqb
        fma_ld = frac * n_terms_fma               # spilled E/O operands come from memory
        blk = body(fma=n_terms_fma, load=n_bc + fma_ld, other=3 * NI)
        a.block(blk, 2 * nqb * KB, n_blocks, mach, mode)
        # recombine: add, sub, 2 mul, 2 stores per (a, b)
        rc = body(add=2 * nqb * KB, fma=2 * nqb * KB, store=2 * nqb * KB)
        a.block(rc, 1e9, n_blocks, mach, mode)
        if sp:
            a.notes.add(f"eo-spill+{sp}")
            a.block(body(store=sp), 1e9, n_blocks, mach, mode)
    if oddq:
        nt = HD + (1 if (oddd and not deriv) else 0)
        mid = body(fma=nt * KB, load=nt * KB, store=KB)
        a.block(mid, KB, n_blocks, mach, mode)
    return a


# ------------------------------------------------------------- passx_within
def passx_within(W, NQ, ND, KB, perm, n_lines, mach):
    mode = mode_of(W)
    a = Acc()
    NQB, NDB = padw(NQ, W) // W, padw(ND, W) // W
    nblk = n_lines // KB
    A = KB * NQB
    if perm:
        a.block(body(load=KB * NDB), 1e9, nblk, mach, mode)
        it = body(fma=KB * NQB, load=NQB, shuf=KB)
    else:
        it = body(fma=KB * NQB, load=NQB + KB)
    # the i-loop is fully unrolled: model it as ND repetitions of the same body but
    # with the latency bound applied to the whole chain (ND FMAs per accumulator)
    T_i, _, _, _ = core_cycles(it, A, mach, mode)
    lat = mach["latency"]["fma"]
    T_blk = max(ND * T_i, ND * lat if A < 2 * lat else 0.0)
    a.cyc += nblk * T_blk
    a.fma += nblk * ND * KB * NQB
    a.ld += nblk * ND * it["load"]
    a.block(body(store=KB * NQB, other=KB * NQB), 1e9, nblk, mach, mode)
    tl = n_lines - nblk * KB
    if tl:
        a.block(body(fma=NQB, load=1 + NQB), NQB, tl * ND, mach, mode)
        a.block(body(store=NQB), 1e9, tl, mach, mode)
    return a


# ------------------------------------------------------------ BP1 operators
def ecm_pass(acc, ws_bytes, traffic_bytes, mach, mode):
    """T = max(T_core, T_nOL + T_L2) when the pass's working set leaves L1."""
    L1 = mach["caches"]["L1d_bytes"]
    bw = mach["caches"].get("L1_L2_bytes_per_cycle", 32)
    ports = mach["isa_modes"][mode]["ports"]
    t_nol = max(acc.ld / len(ports["load"]), acc.st / len(ports["store_data"]))
    if ws_bytes <= L1:
        return acc.cyc, 0.0
    t_l2 = traffic_bytes / bw
    return max(acc.cyc, t_nol + t_l2), t_l2


def bp1_cross(W, NQ, ND, QB, KB, mach):
    """cycles per ELEMENT (one batch of W elements / W)"""
    mode = mode_of(W)
    B = 8 * W
    passes = [  # (NQo, NDc, n_out, n_in, in_doubles, out_doubles)  per lane
        (NQ, ND, ND * ND, 1, ND ** 3, ND * ND * NQ),
        (NQ, ND, ND, NQ, ND * ND * NQ, ND * NQ * NQ),
        (NQ, ND, 1, NQ * NQ, ND * NQ * NQ, NQ ** 3),
        (ND, NQ, 1, NQ * NQ, NQ ** 3, ND * NQ * NQ),
        (ND, NQ, ND, NQ, ND * NQ * NQ, ND * ND * NQ),
        (ND, NQ, ND * ND, 1, ND * ND * NQ, ND ** 3),
    ]
    tot, tl2 = 0.0, 0.0
    for nqo, ndc, no, ni, din, dout in passes:
        a = contract_fx(W, nqo, ndc, QB, KB, no, ni, mach)
        t, l2 = ecm_pass(a, (din + dout) * B, (din + 2 * dout) * B, mach, mode)
        tot += t; tl2 += l2
    # Q *= qd: per vector 2 loads, 1 mul, 1 store
    nv = NQ ** 3
    sc = Acc(); sc.block(body(fma=1, load=2, store=1), 1e9, nv, mach, mode)
    t, l2 = ecm_pass(sc, 3 * nv * B, 4 * nv * B, mach, mode)
    tot += t; tl2 += l2
    return tot / W, tl2 / W


def bp1_within(W, NQ, ND, KBX, perm, QB, KB, mach):
    mode = mode_of(W)
    NQP, NDP = padw(NQ, W), padw(ND, W)
    NQB = NQP // W
    tot, tl2 = 0.0, 0.0
    steps = [
        ("x", passx_within(W, NQ, ND, KBX, perm, ND * ND, mach), ND * ND * NDP, ND * ND * NQP),
        ("y", contract_fx(W, NQ, ND, QB, KB, ND, NQB, mach), ND * ND * NQP, ND * NQ * NQP),
        ("z", contract_fx(W, NQ, ND, QB, KB, 1, NQ * NQB, mach), ND * NQ * NQP, NQ * NQ * NQP),
        ("zT", contract_fx(W, ND, NQ, QB, KB, 1, NQ * NQB, mach), NQ * NQ * NQP, ND * NQ * NQP),
        ("yT", contract_fx(W, ND, NQ, QB, KB, ND, NQB, mach), ND * NQ * NQP, ND * ND * NQP),
        ("xT", passx_within(W, ND, NQ, KBX, perm, ND * ND, mach), ND * ND * NQP, ND * ND * NDP),
    ]
    for _, a, din, dout in steps:
        t, l2 = ecm_pass(a, (din + dout) * 8, (din + 2 * dout) * 8, mach, mode)
        tot += t; tl2 += l2
    nv = NQ * NQ * NQB
    sc = Acc(); sc.block(body(fma=1, load=2, store=1), 1e9, nv, mach, mode)
    tot += sc.cyc
    return tot, tl2


def bp1_flops(nq, nd):
    c = nq * nd ** 3 + nq * nq * nd * nd + nq ** 3 * nd
    return 4.0 * c + nq ** 3


# ------------------------------------------------------------- predictions
FAIR_DIRECT = {4: [(2, 4), (4, 2)], 8: [(4, 4)]}
FAIR_EO = {4: [(1, 4), (2, 2)], 8: [(2, 4), (4, 2)]}


def eo_vs_direct(W, p, mach):
    nd, nq = p + 1, p + 2
    s = nq * nd
    td = min(contract_fx(W, nq, nd, QB, KB, s, 1, mach).cyc for QB, KB in FAIR_DIRECT[W])
    te = min(contract_eo_fx(W, nq, nd, QB, KB, s, 1, False, mach).cyc for QB, KB in FAIR_EO[W])
    return td / te


def perm_vs_bcast(W, p, KB, mach, n_lines=2048):
    nd, nq = p + 1, p + 2
    tb = passx_within(W, nq, nd, KB, False, n_lines, mach).cyc
    tp = passx_within(W, nq, nd, KB, True, n_lines, mach).cyc
    return tb / tp        # < 1: PERM slower


CROSS_CFG = [(2, 4), (4, 2)]
WITHIN_CFG = [(2, False), (4, False), (2, True), (4, True)]


def bp1_best(W, p, mach):
    nd, nq = p + 1, p + 2
    c = min(bp1_cross(W, nq, nd, QB, KB, mach)[0] for QB, KB in CROSS_CFG)
    wb = min(bp1_within(W, nq, nd, k, False, 4, 2, mach)[0] for k in (2, 4))
    wp = min(bp1_within(W, nq, nd, k, True, 4, 2, mach)[0] for k in (2, 4))
    return c, wb, wp


def cmd_predict(args):
    mach = load_machine(args.machine)
    if args.l2bw:
        mach["caches"]["L1_L2_bytes_per_cycle"] = args.l2bw
        print(f"(override: L1_L2_bytes_per_cycle = {args.l2bw})")
    ps = range(1, args.pmax + 1)
    print(f"model v1, machine = {mach['name']} (cycles from YAML only; ratios are clock-free)\n")
    print("1) even-odd / direct speedup, strided middle pass (best fair config each):")
    print("   p    " + "".join(f"{p:>7}" for p in ps))
    for W in (4, 8):
        print(f"   W={W}  " + "".join(f"{eo_vs_direct(W, p, mach):7.2f}" for p in ps))
    print("\n2) within-element pass x, BCAST time / PERM time  (<1 = PERM slower):")
    for W in (4, 8):
        for KB in (2, 4):
            print(f"   W={W} k{KB} " + "".join(f"{perm_vs_bcast(W, p, KB, mach):7.2f}" for p in ps))
    print("\n3) BP1 mass operator, FLOP/cycle per core (best config per layout):")
    for W in (4, 8):
        rows = {"cross": [], "within_bcast": [], "within_perm": []}
        for p in ps:
            c, wb, wp = bp1_best(W, p, mach)
            f = bp1_flops(p + 2, p + 1)
            rows["cross"].append(f / c); rows["within_bcast"].append(f / wb); rows["within_perm"].append(f / wp)
        for k, v in rows.items():
            print(f"   W={W} {k:13}" + "".join(f"{x:7.2f}" for x in v))
        win = [("C" if rows["cross"][i] >= max(rows["within_bcast"][i], rows["within_perm"][i]) else "W") for i in range(len(rows["cross"]))]
        print(f"   W={W} predicted winner  " + "".join(f"{x:>7}" for x in win))
        l2 = [bp1_cross(W, p + 2, p + 1, 2, 4, mach)[1] / bp1_cross(W, p + 2, p + 1, 2, 4, mach)[0] for p in ps]
        print(f"   W={W} cross: share of time in L2 term " + "".join(f"{x:6.0%}" for x in l2))
    print("\n4) sensitivity: predicted BP1 winner vs the one unmeasured input (L1<->L2 B/cycle):")
    base = mach["caches"].get("L1_L2_bytes_per_cycle", 32)
    for bw in (16, 24, 32, 48, 64, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        for W in (4, 8):
            win = []
            for p in ps:
                c, wb, wp = bp1_best(W, p, mach)
                win.append("C" if c <= min(wb, wp) else "W")
            lab = "inf" if bw > 1e6 else f"{bw:g}"
            print(f"   bw={lab:>4} W={W}  " + "".join(f"{x:>3}" for x in win))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base


# --------------------------------------------------------------- validation
def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        for k, i in enumerate(o): r[i] = k
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    if n < 3: return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def load_fair():
    """median over the fair_* runs of best-direct / best-eo GFLOP/s ratio (time ratio)."""
    out = defaultdict(list)
    for path in glob.glob(os.path.join(RES, "fair_*_r*.csv")):
        g = defaultdict(dict)
        for r in csv.DictReader(open(path)):
            g[int(r["p"])][r["kernel"]] = float(r["gflops"])
        for p, k in g.items():
            for W, d, e in ((4, ["fx4_q2k4", "fx4_q4k2"], ["eofx4_q1k4", "eofx4_q2k2"]),
                            (8, ["fx8_q4k4"], ["eofx8_q2k4", "eofx8_q4k2"])):
                if all(x in k for x in d + e):
                    out[(W, p)].append(max(k[x] for x in e) / max(k[x] for x in d))
    return {key: statistics.median(v) for key, v in out.items()}


def load_within():
    out = defaultdict(list)
    for path in glob.glob(os.path.join(RES, "within_dev_*.csv")):
        g = defaultdict(dict)
        for r in csv.DictReader(open(path)):
            g[(int(r["W"]), int(r["p"]))][r["kernel"]] = float(r["useful_gflops"])
        for (W, p), k in g.items():
            for KB in (2, 4, 8):
                pre = "avx2" if W == 4 else "avx512"
                b, q = k.get(f"{pre}_bcast_k{KB}"), k.get(f"{pre}_perm_k{KB}")
                if b and q:
                    out[(W, KB, p)].append(q / b)      # time_b / time_p = gflops_p / gflops_b
    return {key: statistics.median(v) for key, v in out.items()}


def load_layout():
    out = defaultdict(list)
    for path in glob.glob(os.path.join(RES, "layout_dev_*.csv")):
        g = defaultdict(lambda: defaultdict(float))
        for r in csv.DictReader(open(path)):
            W, p = int(r["W"]), int(r["p"])
            key = "cross" if r["layout"] == "cross" else ("within_perm" if "perm" in r["variant"] else "within_bcast")
            g[(W, p)][key] = max(g[(W, p)][key], float(r["useful_gflops"]))
        for wp, d in g.items():
            if len(d) == 3:
                out[wp].append(d)
    res = {}
    for wp, ds in out.items():
        res[wp] = {k: statistics.median(d[k] for d in ds) for k in ds[0]}
    return res


def cmd_validate(args):
    mach = load_machine(args.machine)
    print(f"model v1 shape check, machine = {mach['name']} vs dev CSVs in mfgen/results/")
    print("(ratios only; the dev VM is noisy and is not the paper machine)\n")
    rows = []
    fair = load_fair()
    if fair:
        print("1) even-odd / direct     p:  pred  meas")
        for W in (4, 8):
            pr, me = [], []
            for p in range(1, 9):
                if (W, p) in fair:
                    pv = eo_vs_direct(W, p, mach); mv = fair[(W, p)]
                    pr.append(pv); me.append(mv)
                    rows.append(("eo/direct", W, "", p, pv, mv))
            xp = next((p for p in range(1, 9) if eo_vs_direct(W, p, mach) >= 1.0), None)
            xm = next((p for p in range(1, 9) if fair.get((W, p), 0) >= 1.0), None)
            agree = sum((a >= 1) == (b >= 1) for a, b in zip(pr, me))
            print(f"   W={W}: pred " + " ".join(f"{x:.2f}" for x in pr))
            print(f"        meas " + " ".join(f"{x:.2f}" for x in me))
            print(f"        crossover p: pred {xp}, meas {xm};  winner agrees {agree}/{len(pr)};  Spearman {spearman(pr, me):.2f}")
    wit = load_within()
    if wit:
        print("\n2) within pass x, BCAST time / PERM time")
        for W in (4, 8):
            for KB in (2, 4, 8):
                if not any((W, KB, p) in wit for p in range(1, 9)):
                    continue
                pr = [perm_vs_bcast(W, p, KB, mach) for p in range(1, 9) if (W, KB, p) in wit]
                me = [wit[(W, KB, p)] for p in range(1, 9) if (W, KB, p) in wit]
                for p, a, b in zip(range(1, 9), pr, me):
                    rows.append(("bcast/perm", W, KB, p, a, b))
                mae = statistics.mean(abs(a - b) for a, b in zip(pr, me))
                print(f"   W={W} k{KB}: pred " + " ".join(f"{x:.2f}" for x in pr))
                print(f"          meas " + " ".join(f"{x:.2f}" for x in me) + f"   mean |err| {mae:.2f}")
    lay = load_layout()
    if lay:
        print("\n3) BP1 operator: within(best) / cross(best) speed")
        for W in (4, 8):
            pr, me = [], []
            for p in range(1, 9):
                if (W, p) not in lay: continue
                c, wb, wp = bp1_best(W, p, mach)
                pv = c / min(wb, wp)
                d = lay[(W, p)]; mv = max(d["within_bcast"], d["within_perm"]) / d["cross"]
                pr.append(pv); me.append(mv); rows.append(("within/cross", W, "", p, pv, mv))
            agree = sum((a >= 1) == (b >= 1) for a, b in zip(pr, me))
            print(f"   W={W}: pred " + " ".join(f"{x:.2f}" for x in pr))
            print(f"        meas " + " ".join(f"{x:.2f}" for x in me) + f"   winner agrees {agree}/{len(pr)}, Spearman {spearman(pr, me):.2f}")
    out = os.path.join(RES, "model_v1_validation.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["quantity", "W", "KB", "p", "predicted", "measured_dev"]); w.writerows(rows)
    print(f"\nwrote {out}")


# --------------------------------------------------- count check vs the audit
# Which loop body did the audit pick, and do the model's per-body counts match it?
# (blueprint 2.2: the model's FLOP/load/store counts must equal the compiled code's)
AUDIT_SHAPES = {   # audit name -> (kind, W, NQ, ND, QB_or_KBX, KB)
    "fx4_p8": ("fx", 4, 10, 9, 2, 4), "fx4_p4": ("fx", 4, 6, 5, 2, 4), "fx8_p8": ("fx", 8, 10, 9, 4, 4),
    "eofx4_p8": ("eo", 4, 10, 9, 2, 2), "eofx4_p4": ("eo", 4, 6, 5, 2, 2), "eofx8_p8": ("eo", 8, 10, 9, 4, 2),
    "wx4_bcast_p6": ("wb", 4, 8, 7, 4, 0), "wx4_perm_p6": ("wp", 4, 8, 7, 4, 0),
    "wx8_bcast_p6": ("wb", 8, 8, 7, 4, 0), "wx8_perm_p6": ("wp", 8, 8, 7, 4, 0),
}


def loop_candidates(kind, W, NQ, ND, A, B):
    """(label, fma, loads, stores) of every loop body the source can produce."""
    c = []
    if kind == "fx":
        QB, KB = A, B
        c.append(("q-block (main)", ND * QB * KB, ND * (KB + QB), QB * KB))
        if NQ % QB:
            r = NQ % QB; c.append(("q-block (q tail)", ND * r * KB, ND * (KB + r), r * KB))
        c.append(("spectator tail", ND * NQ, ND * (1 + NQ), NQ))
        c.append(("all q-blocks unrolled", ND * NQ * KB, ND * (KB + NQ), NQ * KB))
    elif kind == "eo":
        QB, KB = A, B
        HQ, HD, od = NQ // 2, ND // 2, ND % 2
        t = 2 * HD + od
        c.append(("q-block (main)", t * QB * KB, t * QB, 2 * QB * KB))
        if HQ % QB:
            r = HQ % QB; c.append(("q-block (tail)", t * r * KB, t * r, 2 * r * KB))
        c.append(("all q-blocks unrolled", t * HQ * KB, t * HQ + KB * (2 * HD + od), 2 * HQ * KB))
    else:
        KBX = A; NQB, NDB = padw(NQ, W) // W, padw(ND, W) // W
        ld = ND * NQB + (KBX * NDB if kind == "wp" else ND * KBX)
        c.append(("line block (main)", ND * KBX * NQB, ld, KBX * NQB))
        c.append(("line tail", ND * NQB, ND * (1 + NQB), NQB))
    return c


def cmd_counts(args):
    rows = []
    print(f"{'compiler':8} {'kernel':14} {'N_FMA':>5} {'matched loop body':24} {'ld pred':>7} {'ld audit':>8} {'spill st/ld':>11}")
    for r in csv.DictReader(open(args.audit)):
        if r["target"] != "skylake-avx512" or r["kernel"] not in AUDIT_SHAPES:
            continue
        kind, W, NQ, ND, A, B = AUDIT_SHAPES[r["kernel"]]
        nf = int(r["N_FMA"] or 0)
        cands = loop_candidates(kind, W, NQ, ND, A, B)
        m = next((x for x in cands if x[1] == nf), None)
        lab = m[0] if m else "UNMATCHED"
        ldp = m[2] if m else ""
        print(f"{r['compiler']:8} {r['kernel']:14} {nf:5} {lab:24} {ldp!s:>7} {r['N_LD']:>8} {r['spill_st'] + '/' + r['spill_ld']:>11}")
        rows.append([r["compiler"], r["kernel"], nf, lab, ldp, r["N_LD"], r["spill_st"], r["spill_ld"]])
    n = len(rows); main = sum(1 for x in rows if "main" in x[3]); un = sum(1 for x in rows if x[3] == "UNMATCHED")
    print(f"\n{n} audited loops: {main} are the main body, {n - main - un} a tail/unrolled variant, {un} unmatched")
    out = os.path.join(RES, "model_v1_counts.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["compiler", "kernel", "N_FMA", "matched_body", "loads_pred", "loads_audit", "spill_st", "spill_ld"]); w.writerows(rows)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict"); a.add_argument("--machine", default="skylake_gold6148"); a.add_argument("--pmax", type=int, default=8)
    a.add_argument("--l2bw", type=float, help="override L1_L2_bytes_per_cycle")
    b = sub.add_parser("validate"); b.add_argument("--machine", default="dev_goldencove")
    c = sub.add_parser("counts"); c.add_argument("--audit", default=os.path.join(RES, "audit.csv"))
    args = ap.parse_args()
    {"predict": cmd_predict, "validate": cmd_validate, "counts": cmd_counts}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
