#!/usr/bin/env python3
"""model_v0.py - analytical in-core model for sum-factorization contraction loops.

Implements blueprint section 2 (v0): port throughput (2.3) as an exact bipartite
scheduling bound, latency/accumulator bound (2.4), front-end bound (2.10), and a
kernel-level composition for the tiled seed kernels including tails. The ECM /
memory terms (2.7, 2.8) are added in v1 once STREAM numbers exist (P1).

Two entry points:
  python3 model_v0.py audit   -> model vs llvm-mca on every audited loop (mfgen/results/audit.csv)
  python3 model_v0.py tiled   -> predicted GFLOP/s shape vs p for the tiled kernels, and
                                 comparison with a measured dev CSV if given (--measured)

Model parameters come ONLY from the machine YAML (mfgen/machines/*.yaml), never
from kernel timings. That is what makes the frozen-prediction step (P1) honest.
"""
import argparse, csv, itertools, math, os, sys
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_machine(name):
    path = name if name.endswith(".yaml") else os.path.join(ROOT, "mfgen", "machines", name + ".yaml")
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------- port bound
def port_bound(counts, ports):
    """Exact lower bound on cycles for a uop multiset on a port map.

    counts: {class: n_uops}, ports: {class: [port names]}.
    For every union U of the classes' port sets, all uops whose port set lies in
    U must issue on |U| ports, so T >= sum / |U|. The max over all unions is the
    optimal-scheduling throughput bound (Hall-type argument; exact for this
    bipartite structure)."""
    classes = [c for c, n in counts.items() if n > 0 and c in ports]
    psets = {c: frozenset(ports[c]) for c in classes}
    best, arg = 0.0, None
    for r in range(1, len(classes) + 1):
        for combo in itertools.combinations(classes, r):
            U = frozenset().union(*(psets[c] for c in combo))
            load = sum(counts[c] for c in classes if psets[c] <= U)
            t = load / len(U)
            if t > best:
                best, arg = t, "+".join(sorted(U))
    return best, arg


def core_cycles(counts, A, mach, mode):
    """counts: per-iteration uops {fma, add, shuf, load, store_data, store_addr_simple,
    store_addr_indexed, inst}. A: independent FMA accumulator chains."""
    m = mach["isa_modes"][mode]
    t_port, hot = port_bound({k: v for k, v in counts.items() if k != "inst"}, m["ports"])
    L = mach["latency"]["fma"]
    t_lat = counts.get("fma", 0) * L / A if A > 0 and counts.get("fma", 0) > 0 else 0.0
    t_fe = counts.get("inst", 0) / mach["issue_width_fused"]
    dsb = mach.get("dsb_uops")
    fe_note = ""
    if dsb and counts.get("inst", 0) > dsb:
        fe_note = "exceeds DSB: legacy-decode rate unknown until dsb microbench"
    terms = {"port": t_port, "latency": t_lat, "frontend": t_fe}
    bound = max(terms, key=terms.get)
    return max(terms.values()), bound, hot, fe_note


# ---------------------------------------------------------- audit validation
def from_audit_row(r):
    n_fma = int(r["N_FMA"] or 0)
    counts = {
        "fma": n_fma,
        "add": int(r["N_ADD"] or 0) + int(r["N_SCALAR"] or 0),
        "shuf": int(r["N_SH"] or 0),
        "load": int(r["N_LD"] or 0),
        "store_data": int(r["N_ST"] or 0),
        "store_addr_simple": int(r["N_ST"] or 0) - int(r["N_ST_IDX"] or 0),
        "store_addr_indexed": int(r["N_ST_IDX"] or 0),
        "inst": int(r["N_INST"] or 0),
    }
    return counts, int(r["A_chains"] or 0)


def cmd_audit(args):
    target_map = {"skylake-avx512": ("skylake_gold6148", None), "znver3": ("zen3_epyc7763", "avx2")}
    rows_out = []
    print(f"{'compiler':8} {'target':15} {'kernel':20} {'model':>7} {'mca':>7} {'err%':>6}  bound    hot ports")
    for r in csv.DictReader(open(args.audit)):
        if r["target"] not in target_map or not r["N_FMA"] or int(r["N_FMA"]) == 0:
            continue
        mname, mode = target_map[r["target"]]
        mach = load_machine(mname)
        counts, A = from_audit_row(r)
        if mode is None:   # Skylake: existing kernels are AVX2 code even on skylake-avx512
            mode = "avx512" if r["kernel"].startswith("t8") else "avx2"
        T, bound, hot, note = core_cycles(counts, A, mach, mode)
        mca = float(r["mca_cycles_per_iter"]) if r["mca_cycles_per_iter"] else None
        err = (T - mca) / mca * 100 if mca else float("nan")
        rows_out.append(dict(compiler=r["compiler"], target=r["target"], kernel=r["kernel"], mode=mode,
                             model_cycles=round(T, 3), mca_cycles=mca, err_pct=round(err, 1),
                             bound=bound, hot=hot, A=A, N_FMA=counts["fma"]))
        print(f"{r['compiler']:8} {r['target']:15} {r['kernel']:20} {T:7.2f} {mca or 0:7.2f} {err:6.1f}  {bound:8} {hot}")
    errs = [abs(x["err_pct"]) for x in rows_out if not math.isnan(x["err_pct"])]
    if errs:
        errs.sort()
        print(f"\n|model - llvm-mca| / llvm-mca: median {errs[len(errs)//2]:.1f}%, "
              f"90th pct {errs[int(0.9*(len(errs)-1))]:.1f}%, n={len(errs)}")
    out = os.path.join(ROOT, "mfgen", "results", "model_vs_mca.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    print(f"wrote {out}")


# ------------------------------------------------------------ tiled kernels
def tile_counts(W, QB, KB, bcast_mem, mode_cfg):
    folds = bcast_mem and mode_cfg.get("bcast_mem_folds_into_fma", False)
    n_fma = QB * KB
    n_load = KB + (QB * KB if folds else QB)     # u loads + S broadcasts (folded: one per FMA)
    inst = n_fma + KB + (0 if folds else QB) + 3  # + loop counter/compare/branch
    return {"fma": n_fma, "load": n_load, "inst": inst}, n_fma


def tiled_cycles(W, QB, KB, bcast_mem, n_q, n_d, n_spec, mach, mode):
    cfg = mach["isa_modes"][mode]
    counts, A = tile_counts(W, QB, KB, bcast_mem, cfg)
    T_tile, bound, hot, _ = core_cycles(counts, A, mach, mode)
    qfull, kfull = (n_q // QB) * QB, (n_spec // KB) * KB
    n_tiles = (qfull // QB) * (kfull // KB)
    cyc = n_tiles * n_d * T_tile
    # tails run one output at a time: a single accumulator chain -> latency bound
    tail_outputs = (n_q - qfull) * kfull + n_q * (n_spec - kfull)
    L = mach["latency"]["fma"]
    cyc += tail_outputs * n_d * max(L, 1.0)
    # per-tile fixed cost: zeroing + stores of QB*KB accumulators (store port, 1/cycle)
    cyc += n_tiles * QB * KB * 1.0
    return cyc, bound, hot


def cmd_tiled(args):
    mach = load_machine(args.machine)
    kernels = [("t4_q2k4", 4, 2, 4, False, "avx2"), ("t4_q4k2", 4, 4, 2, False, "avx2"),
               ("t4_q4k3", 4, 4, 3, False, "avx2"), ("t8_q4k4_reg", 8, 4, 4, False, "avx512"),
               ("t8_q4k4_mem", 8, 4, 4, True, "avx512"), ("t8_q4k6_reg", 8, 4, 6, False, "avx512")]
    measured = {}
    if args.measured:
        for r in csv.DictReader(open(args.measured)):
            measured[(r["kernel"], int(r["p"]))] = float(r["gflops"])
    print(f"machine={mach['name']}  (FLOP/cycle predictions; multiply by measured clock for GFLOP/s)")
    print(f"{'kernel':14}" + "".join(f"{p:>8}" for p in range(1, 9)))
    pred_all, meas_all = [], []
    for name, W, QB, KB, bm, mode in kernels:
        if mode not in mach["isa_modes"]:
            continue
        line = f"{name:14}"
        for p in range(1, 9):
            nd, nq = p + 1, p + 2
            ns = nq * nd                     # middle pass, as in test_tiled.cpp
            cyc, bound, hot = tiled_cycles(W, QB, KB, bm, nq, nd, ns, mach, mode)
            fpc = 2.0 * nq * nd * ns * W / cyc
            line += f"{fpc:8.2f}"
            if (name, p) in measured:
                pred_all.append(fpc); meas_all.append(measured[(name, p)])
        print(line)
    if pred_all:
        # shape agreement: Pearson correlation of predicted FLOP/cycle vs measured GFLOP/s
        n = len(pred_all); mp = sum(pred_all) / n; mm = sum(meas_all) / n
        cov = sum((a - mp) * (b - mm) for a, b in zip(pred_all, meas_all))
        sp = math.sqrt(sum((a - mp) ** 2 for a in pred_all)); sm = math.sqrt(sum((b - mm) ** 2 for b in meas_all))
        implied_f = [b / a for a, b in zip(pred_all, meas_all)]
        implied_f.sort()
        print(f"\nshape check vs {os.path.basename(args.measured)}: Pearson r = {cov/(sp*sm):.3f} (n={n}); "
              f"implied clock (measured GFLOP/s / predicted FLOP/cycle) median {implied_f[n//2]:.2f} GHz, "
              f"IQR {implied_f[n//4]:.2f}-{implied_f[3*n//4]:.2f}")
        print("NOTE: dev-machine check only (different microarchitecture, noisy VM). Paper validation = Shakti, frozen predictions.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit"); a.add_argument("--audit", default=os.path.join(ROOT, "mfgen", "results", "audit.csv"))
    t = sub.add_parser("tiled"); t.add_argument("--machine", default="skylake_gold6148"); t.add_argument("--measured")
    args = ap.parse_args()
    {"audit": cmd_audit, "tiled": cmd_tiled}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
