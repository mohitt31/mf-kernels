#!/usr/bin/env python3
"""audit_eo.py - Track K audit of the 12 AVX-512 even-odd kernels per compiler:
mf-gen EMITTED (gen::gen_e8_*) vs the hand-written template (contract_eo_fx).

Static analysis only (no timing). For each kernel it:
  1. builds trace_driver.cpp (the kernels of eo512_tu.cpp, -O3 -march=skylake-avx512),
  2. single-steps one call with ptrace for n_spec = 2*KB and 3*KB spectators
     (n_out = 1), keeping the RIPs inside the kernel's own function,
  3. maps RIPs to llvm-objdump's disassembly (exact executed instruction sequence),
  4. per spectator block = (3-block run) - (2-block run): dynamic instructions,
     FMAs, loads, stores, stack spill stores/reloads, broadcasts,
  5. replays both executed sequences through llvm-mca -mcpu=skylake-avx512 and
     takes the cycle difference as the cost of one steady-state block.
A kernel is "at template level" when its block costs <= 1.01 x the template's.

    python3 mfgen/audit/audit_eo.py [--out mfgen/results/audit_eo512.csv] [--tag before]
"""
import argparse, csv, os, re, subprocess, sys, tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SHAPES = [(p + 2, p + 1) for p in range(3, 9)]
TILES = {8: [(2, 4), (4, 2)], 4: [(2, 2), (1, 4)]}
MARCH = {8: ("skylake-avx512", "skylake-avx512"), 4: ("skylake", "skylake")}   # (-march, llvm-mca -mcpu)
FMA_RE = re.compile(r"^v?f(n)?m(add|sub)\d*p")
VEC = re.compile(r"\b[xyz]mm\d+\b")


def build(cxx, out, W, kdir=None, rx=False):
    kdir = kdir or os.path.join(ROOT, 'mfgen', 'kernels')
    cmd = [cxx, "-O3", f"-march={MARCH[W][0]}", "-std=c++17", "-rdynamic", "-fno-pie", "-no-pie",
           f"-I{kdir}", os.path.join(HERE, "trace_driver.cpp"), "-o", out, "-ldl"] + (["-DMFG_AUDIT_RX"] if rx else [])
    subprocess.run(cmd, check=True)


def disasm(binary):
    txt = subprocess.run(["llvm-objdump", "-d", "--no-show-raw-insn", "--x86-asm-syntax=intel", binary],
                         capture_output=True, text=True, check=True).stdout
    ins, funcs, cur = {}, {}, None
    for ln in txt.splitlines():
        m = re.match(r"^([0-9a-f]+) <([^>]+)>:", ln)
        if m:
            cur = m.group(2); funcs[cur] = [int(m.group(1), 16), None]; continue
        m = re.match(r"^\s+([0-9a-f]+):\s+(.*)$", ln)
        if m and cur:
            a = int(m.group(1), 16); ins[a] = m.group(2).split("#")[0].strip(); funcs[cur][1] = a
    return ins, funcs


def trace(binary, sym, nq, nd, ni):
    with tempfile.NamedTemporaryFile(suffix=".rip", delete=False) as f:
        path = f.name
    subprocess.run([binary, sym, str(nq), str(nd), str(ni), path], check=True, capture_output=True)
    rips = [int(x, 16) for x in open(path).read().split()]
    os.unlink(path)
    return rips


def classify(seq):
    c = Counter()
    for s in seq:
        mn = s.split()[0]
        ops = s[len(mn):]
        c["insn"] += 1
        if mn.startswith("j"):
            c["branch"] += 1; continue
        mem = "ptr" in ops
        first = ops.split(",")[0]
        if FMA_RE.match(mn):
            c["fma"] += 1
        if mn.startswith("vbroadcast"):
            c["bcast"] += 1
        if "{1to" in ops:
            c["emb_bcast"] += 1
        if mem and "ptr" in first and mn.startswith("vmov"):
            c["store"] += 1
            if re.search(r"\[(rsp|rbp)", first): c["spill_st"] += 1
        elif mem:
            c["load"] += 1
            if re.search(r"\[(rsp|rbp)", ops) and mn.startswith("vmov") and VEC.search(first): c["spill_ld"] += 1
            elif re.search(r"\[(rsp|rbp)", ops) and VEC.search(ops): c["stack_operand"] += 1
    return c


def mca_cycles(seq, W):
    body = [s for s in seq if not s.split()[0].startswith(("j", "call", "ret"))]
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
        f.write(".intel_syntax noprefix\n" + "\n".join(body) + "\n")
        path = f.name
    r = subprocess.run(["llvm-mca", f"-mcpu={MARCH[W][1]}", "-iterations=1", path], capture_output=True, text=True)
    os.unlink(path)
    if r.returncode:
        raise RuntimeError(r.stderr[:1500])
    return int(re.search(r"Total Cycles:\s*(\d+)", r.stdout).group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "mfgen", "results", "audit_eo512.csv"))
    ap.add_argument("--compilers", default="g++,clang++")
    ap.add_argument("--keep", default=None, help="dir to save the executed block sequences")
    ap.add_argument("--width", type=int, default=8, choices=(4, 8))
    ap.add_argument("--kinds", default="tmpl,gen", help="track M: add r,x for the Track D schedules")
    ap.add_argument("--kernels-dir", default=None, help="track M: kernels/ dir to audit (e.g. a copy with an older gen_kernels.hpp)")
    args = ap.parse_args()
    kinds = args.kinds.split(",")
    rows = []
    for cxx in args.compilers.split(","):
        W = args.width
        binp = os.path.join(tempfile.gettempdir(), f"trackK_trace_{cxx}_W{W}")
        build(cxx, binp, W, args.kernels_dir, rx=any(k in ("r", "x") for k in kinds))
        ins, funcs = disasm(binp)
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        for QB, KB in TILES[W]:
            for nq, nd in SHAPES:
                for kind in kinds:
                    sym = f"audit_{kind}_e{W}_{nq}x{nd}_q{QB}k{KB}"
                    lo, hi = funcs[sym]
                    seqs = []
                    for nblk in (2, 3):
                        rips = [a for a in trace(binp, sym, nq, nd, nblk * KB) if lo <= a <= hi]
                        seqs.append([ins[a] for a in rips])
                    c2, c3 = classify(seqs[0]), classify(seqs[1])
                    blk = {k: c3[k] - c2[k] for k in set(c2) | set(c3)}
                    cyc = mca_cycles(seqs[1], W) - mca_cycles(seqs[0], W)
                    if args.keep:
                        os.makedirs(args.keep, exist_ok=True)
                        open(os.path.join(args.keep, f"{cxx}_{sym}.trace.s"), "w").write("\n".join(seqs[1]) + "\n")
                    p = nd - 1
                    row = dict(compiler=cxx, compiler_version=ver, kernel=f"e{W}_{nq}x{nd}_q{QB}k{KB}", p=p,
                               kind=kind, mca_cycles_per_block=cyc,
                               **{k: blk.get(k, 0) for k in ("insn", "fma", "load", "store", "bcast", "emb_bcast",
                                                              "spill_st", "spill_ld", "stack_operand", "branch")})
                    row["fma_per_cycle"] = round(row["fma"] / cyc, 3) if cyc else ""
                    rows.append(row)
                    print(f"{cxx:8} {row['kernel']:16} {kind:4} cyc/blk={cyc:5} insn={row['insn']:4} fma={row['fma']:3} "
                          f"ld={row['load']:3} st={row['store']:3} spill={row['spill_st']}/{row['spill_ld']}+{row['stack_operand']} "
                          f"bc={row['bcast']}", flush=True)
    keys = ["compiler", "compiler_version", "kernel", "p", "kind", "mca_cycles_per_block", "insn", "fma", "load", "store",
            "bcast", "emb_bcast", "spill_st", "spill_ld", "stack_operand", "branch", "fma_per_cycle"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    # summary: emitted vs template
    print("\nemitted / template, mca cycles per spectator block (<= 1.01 counts as template level)")
    for cxx in args.compilers.split(","):
        ok = 0; tot = 0
        for QB, KB in TILES[args.width]:
            for nq, nd in SHAPES:
                k = f"e{args.width}_{nq}x{nd}_q{QB}k{KB}"
                t = next(r for r in rows if r["compiler"] == cxx and r["kernel"] == k and r["kind"] == "tmpl")
                for kind in [x for x in kinds if x != "tmpl"]:
                    g = next(r for r in rows if r["compiler"] == cxx and r["kernel"] == k and r["kind"] == kind)
                    ratio = g["mca_cycles_per_block"] / t["mca_cycles_per_block"]
                    tot += 1; ok += ratio <= 1.01
                    print(f"  {cxx:8} {k:16} {kind:4} {ratio:5.2f}  spills {kind} {g['spill_st']}/{g['spill_ld']} tmpl {t['spill_st']}/{t['spill_ld']}")
        print(f"  {cxx}: {ok}/{tot} at template level or better ({','.join(x for x in kinds if x != 'tmpl')})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
