#!/usr/bin/env python3
"""predict_heldout.py - frozen predictions for the held-out machines (Zen 3, Apple M4).

model_v1.py's `predict` command loops over W = 4 and 8 and needs an avx512 mode, so it
cannot run on Zen 3 (AVX2 only) or the M4 (NEON, W = 2). This wrapper imports model v1's
functions unchanged (model_v1.py is frozen and hashed; it is NOT modified) and evaluates
exactly the quantities the held-out runs will measure:

  zen3 (W = 4, from test_tiled, within_bench, layout_bench, bench_op):
    1  even-odd / direct, strided middle pass (fair configs, = model_v1.eo_vs_direct)
    2  within-element pass x, BCAST time / PERM time (= model_v1.perm_vs_bcast), plus an
       ADDENDUM that counts vpermpd ymm,imm as its real 2 uops (FP01 + FP12, uops.info)
    3  BP1 operator layout, cross vs within (= model_v1.bp1_best), with L2-bandwidth sensitivity
    4  full-operator even-odd / direct for BP1 and BP3 (element kernels only; gather/scatter
       and the pointwise quadrature step are excluded, they are the same for both algorithms)
    5  mf-gen's kernel picks for this machine (gen/mfgen.py select logic)
  m4 (W = 2, from bench_op_neon):
    4  full-operator even-odd / direct for BP1 and BP3 with bench_op_neon's configs

For the M4 the NEON port map is passed to model v1 under the "avx2" key in memory only,
because model v1 picks the mode from W (W != 8 -> "avx2"); the YAML file is not changed.

  python3 mfgen/heldout/predict_heldout.py zen3 > mfgen/results/frozen_pred_zen3_v1.txt
  python3 mfgen/heldout/predict_heldout.py m4   > mfgen/results/frozen_pred_m4_v1.txt
"""
import copy, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
from model_v0 import load_machine, core_cycles  # noqa: E402
import model_v1 as m1  # noqa: E402

PS = range(1, 9)


def row(label, vals, fmt="{:7.2f}"):
    return f"   {label:<22}" + "".join(fmt.format(v) for v in vals)


# ---------------------------------------------------------- full operator composition
def op_passes(nq, nd, bp):
    """(kind, rows_out, contracted, n_out, n_in) of the element operator's contractions, in the
    order operator_fused.hpp issues them. kind: 'v' value matrix, 'd' derivative matrix."""
    interp = [("v", nq, nd, nd * nd, 1), ("v", nq, nd, nd, nq), ("v", nq, nd, 1, nq * nq)]
    integ = [("v", nd, nq, 1, nq * nq), ("v", nd, nq, nd, nq), ("v", nd, nq, nd * nd, 1)]
    if bp == 1:
        return interp + integ
    grad = [("d", nq, nd, nd * nd, 1), ("v", nq, nd, nd, nq), ("v", nq, nd, 1, nq * nq),
            ("v", nq, nd, nd * nd, 1), ("d", nq, nd, nd, nq), ("v", nq, nd, 1, nq * nq),
            ("v", nq, nd, nd, nq), ("d", nq, nd, 1, nq * nq)]
    grad_t = [("v", nd, nq, 1, nq * nq), ("d", nd, nq, nd, nq), ("d", nd, nq, 1, nq * nq),
              ("v", nd, nq, nd, nq), ("v", nd, nq, nd * nd, 1), ("v", nd, nq, 1, nq * nq),
              ("v", nd, nq, nd, nq), ("d", nd, nq, nd * nd, 1)]
    return grad + grad_t


def op_cycles(W, p, bp, alg, QB, KB, mach):
    nd, nq = p + 1, p + 2
    t = 0.0
    for kind, r, c, no, ni in op_passes(nq, nd, bp):
        if alg == "direct":
            t += m1.contract_fx(W, r, c, QB, KB, no, ni, mach).cyc
        else:
            t += m1.contract_eo_fx(W, r, c, QB, KB, no, ni, kind == "d", mach).cyc
    return t


def op_eo_over_direct(W, p, bp, direct_cfgs, eo_cfgs, mach):
    td = min(op_cycles(W, p, bp, "direct", q, k, mach) for q, k in direct_cfgs)
    te = min(op_cycles(W, p, bp, "eo", q, k, mach) for q, k in eo_cfgs)
    return td / te


# -------------------------------------------- Zen 3 addendum: vpermpd ymm,imm = 2 uops
def passx_within_2uop(W, NQ, ND, KB, perm, n_lines, mach):
    """model_v1.passx_within with the permute split into its two Zen 3 uops (shuf on FP01,
    shuf2 on FP12). Same structure otherwise; BCAST is identical to v1."""
    if not perm:
        return m1.passx_within(W, NQ, ND, KB, False, n_lines, mach).cyc
    mode = m1.mode_of(W)
    NQB, NDB = m1.padw(NQ, W) // W, m1.padw(ND, W) // W
    nblk = n_lines // KB
    A = KB * NQB
    cyc = 0.0
    T_ld, _, _, _ = core_cycles(m1.body(load=KB * NDB), 1e9, mach, mode)
    cyc += nblk * T_ld
    it = m1.body(fma=KB * NQB, load=NQB, shuf=KB)
    it["shuf2"] = KB
    it["inst"] += KB
    T_i, _, _, _ = core_cycles(it, A, mach, mode)
    lat = mach["latency"]["fma"]
    cyc += nblk * max(ND * T_i, ND * lat if A < 2 * lat else 0.0)
    T_st, _, _, _ = core_cycles(m1.body(store=KB * NQB, other=KB * NQB), 1e9, mach, mode)
    cyc += nblk * T_st
    tl = n_lines - nblk * KB
    if tl:
        T_t, _, _, _ = core_cycles(m1.body(fma=NQB, load=1 + NQB), NQB, mach, mode)
        T_ts, _, _, _ = core_cycles(m1.body(store=NQB), 1e9, mach, mode)
        cyc += tl * (ND * T_t + T_ts)
    return cyc


def zen3(mname):
    mach = load_machine(mname)
    W = 4
    out = [f"held-out predictions, model v1 (frozen, unmodified) via predict_heldout.py, machine = {mach['name']}",
           "(cycles from the machine file only; ratios are clock-free; AVX2, W = 4)", ""]
    out.append("1) even-odd / direct speedup, strided middle pass (fair configs: direct q2k4/q4k2, eo q1k4/q2k2):")
    out.append("   p                     " + "".join(f"{p:>7}" for p in PS))
    out.append(row("W=4", [m1.eo_vs_direct(W, p, mach) for p in PS]))
    xp = next((p for p in PS if m1.eo_vs_direct(W, p, mach) >= 1.0), None)
    out.append(f"   predicted crossover (first p with even-odd >= direct): {xp}")
    out.append("")
    out.append("2) within-element pass x, BCAST time / PERM time (< 1 = PERM slower), n_lines = 2048:")
    for KB in (2, 4):
        out.append(row(f"v1 k{KB} (1 uop)", [m1.perm_vs_bcast(W, p, KB, mach) for p in PS]))
    for KB in (2, 4):
        vals = []
        for p in PS:
            nd, nq = p + 1, p + 2
            tb = passx_within_2uop(W, nq, nd, KB, False, 2048, mach)
            tp = passx_within_2uop(W, nq, nd, KB, True, 2048, mach)
            vals.append(tb / tp)
        out.append(row(f"addendum k{KB} (2 uops)", vals))
    out.append("   (Skylake-SP AVX2 predicts ~free permutes; on Zen 3 a lane-crossing permute uses an FMA pipe)")
    out.append("")
    out.append("3) BP1 mass operator, FLOP/cycle per core (best config per layout):")
    rows = {"cross": [], "within_bcast": [], "within_perm": []}
    for p in PS:
        c, wb, wp = m1.bp1_best(W, p, mach)
        f = m1.bp1_flops(p + 2, p + 1)
        rows["cross"].append(f / c); rows["within_bcast"].append(f / wb); rows["within_perm"].append(f / wp)
    for k, v in rows.items():
        out.append(row(k, v))
    out.append("   predicted winner      " + "".join(
        f"{('C' if rows['cross'][i] >= max(rows['within_bcast'][i], rows['within_perm'][i]) else 'W'):>7}" for i in range(8)))
    base = mach["caches"]["L1_L2_bytes_per_cycle"]
    out.append("   sensitivity of the winner to L1<->L2 B/cycle (the one unmeasured input):")
    for bw in (16, 24, 32, 48, 64, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        win = ["C" if (lambda c, wb, wp: c <= min(wb, wp))(*m1.bp1_best(W, p, mach)) else "W" for p in PS]
        out.append(f"   bw={'inf' if bw > 1e6 else f'{bw:g}':>4}             " + "".join(f"{x:>7}" for x in win))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base
    out.append("")
    out.append("4) full element operator, even-odd / direct speedup (bench_op fx_t4q2k4/fx_t4q4k2 vs fx_eo4q2k2/fx_eo4q1k4;")
    out.append("   element kernels only, gather/scatter and quadrature step excluded):")
    for bp in (1, 3):
        out.append(row(f"BP{bp}", [op_eo_over_direct(W, p, bp, [(2, 4), (4, 2)], [(2, 2), (1, 4)], mach) for p in PS]))
    out.append("")
    try:
        import mfgen
        t = mfgen.select(W, mach)
        picks = {}
        for (r, c, d), (cfg, cyc, _) in sorted(t.items()):
            picks.setdefault(cfg, 0)
            picks[cfg] += 1
        out.append("5) mf-gen picks for this machine (shapes x value/deriv, 32 entries):")
        out.append("   " + ", ".join(f"{a} q{q}k{k} x{n}" for (a, q, k), n in sorted(picks.items(), key=lambda x: -x[1])))
        for p in PS:
            cfg = t[(p + 2, p + 1, False)][0]
            out.append(f"   p={p}: interpolation shape {p + 2}x{p + 1} -> {cfg[0]} q{cfg[1]}k{cfg[2]}")
    except Exception as e:  # selection is a bonus; the frozen numbers above do not depend on it
        out.append(f"5) mf-gen picks: not available ({type(e).__name__}: {e})")
    return "\n".join(out)


def m4(mname):
    mach = copy.deepcopy(load_machine(mname))
    mach["isa_modes"]["avx2"] = mach["isa_modes"]["neon"]   # in memory only: model v1 maps W != 8 to "avx2"
    W = 2
    out = [f"held-out predictions, model v1 (frozen, unmodified) via predict_heldout.py, machine = {mach['name']}",
           "(cycles from the machine file only; ratios are clock-free; NEON, W = 2)",
           "NOTE: almost every M4 parameter is carried over from M1 measurements and marked assumed in the YAML.", ""]
    direct, eo = [(2, 4), (4, 4)], [(2, 4), (4, 2)]
    out.append("1) even-odd / direct speedup, strided middle pass (direct q2k4/q4k4, eo q2k4/q4k2):")
    out.append("   p                     " + "".join(f"{p:>7}" for p in PS))
    mid = []
    for p in PS:
        nd, nq = p + 1, p + 2
        s = nq * nd
        td = min(m1.contract_fx(W, nq, nd, q, k, s, 1, mach).cyc for q, k in direct)
        te = min(m1.contract_eo_fx(W, nq, nd, q, k, s, 1, False, mach).cyc for q, k in eo)
        mid.append(td / te)
    out.append(row("W=2", mid))
    out.append("")
    out.append("4) full element operator, even-odd / direct speedup (bench_op_neon fx_n2q2k4/fx_n2q4k4 vs")
    out.append("   eo_n2q2k4/eo_n2q4k2; element kernels only):")
    for bp in (1, 3):
        out.append(row(f"BP{bp}", [op_eo_over_direct(W, p, bp, direct, eo, mach) for p in PS]))
    out.append("")
    out.append("   which direct tile wins (model), per p, BP3:")
    out.append("   " + "  ".join(
        f"p{p}:" + ("q4k4" if op_cycles(W, p, 3, "direct", 4, 4, mach) < op_cycles(W, p, 3, "direct", 2, 4, mach) else "q2k4")
        for p in PS))
    return "\n".join(out)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("zen3", "m4"):
        sys.exit("usage: predict_heldout.py zen3|m4 [machine-name]")
    which = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else ("zen3_epyc7763" if which == "zen3" else "apple_m4")
    print(zen3(name) if which == "zen3" else m4(name))


if __name__ == "__main__":
    main()
