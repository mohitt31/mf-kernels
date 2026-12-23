#!/usr/bin/env python3
"""trace_counts_v1_1.py - executed FMA and add counts per spectator group of the even-odd template
kernels vs model v1.1 (and v1). Static audit, no timing.

Uses audit/audit_eo.py's tracer unchanged (trace_driver.cpp, ptrace single-step of one call with
2*KB and 3*KB spectators; per group = difference). Adds per group = vaddpd + vsubpd + vmulpd in the
executed sequence (the class audit.py calls N_ADD). Kernels: contract_eo_fx values, W = 4 tiles
q2k2/q1k4 (-march=skylake) and W = 8 tiles q2k4/q4k2 (-march=skylake-avx512), shapes p = 3..8.

    python3 mfgen/analysis/trace_counts_v1_1.py      # writes results/model_v1_1_trace_counts.csv
"""
import csv, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import audit_eo as ae  # noqa: E402
import check_counts_v1_1 as cc  # noqa: E402
from model_v0 import load_machine  # noqa: E402

ARITH = ("vaddpd", "vsubpd", "vmulpd")


def counts(seq):
    f = sum(1 for s in seq if ae.FMA_RE.match(s.split()[0]))
    a = sum(1 for s in seq if s.split()[0] in ARITH)
    return f, a


def main():
    mach = load_machine("skylake_gold6148")
    rows = []
    for cxx in ("g++", "clang++"):
        for W in (4, 8):
            binp = os.path.join(tempfile.gettempdir(), f"trackT_trace_{cxx}_W{W}")
            ae.build(cxx, binp, W)
            ins, funcs = ae.disasm(binp)
            for QB, KB in ae.TILES[W]:
                for nq, nd in ae.SHAPES:
                    sym = f"audit_tmpl_e{W}_{nq}x{nd}_q{QB}k{KB}"
                    lo, hi = funcs[sym]
                    c = []
                    for nblk in (2, 3):
                        rips = [x for x in ae.trace(binp, sym, nq, nd, nblk * KB) if lo <= x <= hi]
                        c.append(counts([ins[x] for x in rips]))
                    f, a = c[1][0] - c[0][0], c[1][1] - c[0][1]
                    m11 = cc.blocks("v1.1", "eo", W, nq, nd, QB, KB, False, mach)["spectator group"]
                    m1 = cc.blocks("v1", "eo", W, nq, nd, QB, KB, False, mach)["spectator group"]
                    rows.append([cxx, W, nq, nd, QB, KB, f, a, m11[0], m11[1], m1[0], m1[1]])
                    print(f"{cxx:8} e{W}_{nq}x{nd}_q{QB}k{KB}: trace fma {f:4} add {a:4} | v1.1 {m11[0]:4} {m11[1]:4} | v1 {m1[0]:4} {m1[1]:4}", flush=True)
    out = os.path.join(HERE, "..", "results", "model_v1_1_trace_counts.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["compiler", "W", "nq", "nd", "QB", "KB", "trace_fma", "trace_add", "v1_1_fma", "v1_1_add", "v1_fma", "v1_add"])
        w.writerows(rows)
    n = len(rows)
    e11 = sum(r[6] == r[8] and r[7] == r[9] for r in rows)
    e1 = sum(r[6] == r[10] and r[7] == r[11] for r in rows)
    f11 = sum(r[6] == r[8] for r in rows)
    print(f"\nexecuted per spectator group, {n} even-odd template kernels: v1.1 FMA and add equal {e11}/{n} (FMA {f11}/{n}); v1 {e1}/{n}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
