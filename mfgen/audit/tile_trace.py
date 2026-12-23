#!/usr/bin/env python3
"""tile_trace.py - track M: dynamic instruction counts per register tile (direct) or spectator block
(even-odd) of the FAIR template kernels, from the code the compiler actually produced.

Static, no timing. Same method as Track K's audit_eo.py: build tile_driver.cpp (-O3 -march=native,
the calibration flags), single-step one call with ptrace for n_spec = 2*KB and 3*KB spectators
(n_out = n_spec, n_in = 1: the fair benchmark geometry), keep the RIPs inside the kernel, map them to the disassembly and take
(3-block run) - (2-block run) = one steady-state tile. The counts are classified like model_v0's
audit rows (fma, add, shuffle, load, store, inst) so model v2 can cost the WHOLE tile, including the
work outside the innermost loop that the loop audit (audit_v2_native.csv) does not see: q-loop
control, the q tail block, pointer set-up and the spectator walk.

    python3 mfgen/audit/tile_trace.py [--compilers g++,clang++] [--out mfgen/results/tile_trace_native.csv]
"""
import argparse, csv, os, re, subprocess, sys, tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import audit_eo as ae   # disasm(), trace()

KERNELS = {4: [("fx4_q2k4", 2, 4), ("fx4_q4k2", 4, 2), ("eofx4_q1k4", 1, 4), ("eofx4_q2k2", 2, 2)],
           8: [("fx8_q4k4", 4, 4), ("eofx8_q2k4", 2, 4), ("eofx8_q4k2", 4, 2)]}
FMA_RE = re.compile(r"^v?f(n)?m(add|sub)\d*[ps]d")
VEC = re.compile(r"\b[xyz]mm\d+\b")
SHUF_RE = re.compile(r"^v(perm|shuf|unpck|insert|extract|blend|movddup|pshufd)")
ADD_RE = re.compile(r"^v(add|sub|mul)[ps]d")


def classify(seq):
    c = Counter()
    for s in seq:
        mn = s.split()[0]
        ops = s[len(mn):]
        c["inst"] += 1
        if mn.startswith("j"):
            c["branch"] += 1
            continue
        mem = "ptr" in ops
        first = ops.split(",")[0]
        is_store = mem and "ptr" in first and mn.startswith(("vmov", "mov"))
        if is_store:
            if VEC.search(ops):
                c["store"] += 1
                if re.search(r"\[(rsp|rbp)", first):
                    c["spill_st"] += 1
            else:
                c["gpr_store"] += 1
            continue
        if mem and VEC.search(ops) or mn.startswith("vbroadcast"):
            c["load"] += 1                       # vector load, broadcast, or a memory operand of an FMA/add
            if re.search(r"\[(rsp|rbp)", ops):
                c["spill_ld"] += 1
        if FMA_RE.match(mn):
            c["fma"] += 1
        elif ADD_RE.match(mn):
            c["add"] += 1
        elif SHUF_RE.match(mn):
            c["shuf"] += 1
        elif not VEC.search(ops):
            c["gpr"] += 1                        # integer: address arithmetic, loop control, spectator walk
    return c


def build(cxx, out, W):
    cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-DNDEBUG", f"-DMFG_TILE_W={W}", "-rdynamic", "-fno-pie", "-no-pie",
           f"-I{os.path.join(ROOT, 'mfgen', 'kernels')}", os.path.join(HERE, "tile_driver.cpp"), "-o", out, "-ldl"]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compilers", default="g++,clang++")
    ap.add_argument("--out", default=os.path.join(ROOT, "mfgen", "results", "tile_trace_native.csv"))
    args = ap.parse_args()
    rows = []
    for cxx in args.compilers.split(","):
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        for W, ks in KERNELS.items():
            binp = os.path.join(tempfile.gettempdir(), f"trackM_tile_{cxx}_W{W}")
            build(cxx, binp, W)
            ins, funcs = ae.disasm(binp)
            for name, QB, KB in ks:
                for p in range(1, 9):
                    nq, nd = p + 2, p + 1
                    sym = f"tile_{name.split('_')[0]}_q{QB}k{KB}_{nq}x{nd}"
                    lo, hi = funcs[sym]
                    cs = []
                    for nblk in (2, 3):
                        rips = [a for a in ae.trace(binp, sym, nq, nd, nblk * KB) if lo <= a <= hi]
                        cs.append(classify([ins[a] for a in rips]))
                    blk = {k: cs[1][k] - cs[0][k] for k in set(cs[0]) | set(cs[1])}
                    row = dict(compiler=cxx, compiler_version=ver, march="native", kernel=name, W=W, p=p, NQ=nq, ND=nd,
                               **{k: blk.get(k, 0) for k in ("inst", "fma", "add", "shuf", "load", "store", "gpr", "gpr_store",
                                                              "branch", "spill_st", "spill_ld")})
                    rows.append(row)
                    print(f"{cxx:8} {name:11} p={p} inst={row['inst']:4} fma={row['fma']:4} ld={row['load']:4} st={row['store']:3} "
                          f"add={row['add']:3} gpr={row['gpr']:3} br={row['branch']:2} spill={row['spill_st']}/{row['spill_ld']}", flush=True)
    keys = list(rows[0].keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
