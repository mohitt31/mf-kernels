#!/usr/bin/env python3
"""audit.py - static instruction audit of mf-kernels' 1D contraction kernels.

For every (compiler, target) pair it:
  1. compiles mfgen/audit/kernels_tu.cpp to Intel-syntax assembly,
  2. finds each audit_* function and its innermost loop that contains an FMA,
  3. classifies the loop body into the instruction classes the model uses
     (N_FMA, N_LD, N_ST, N_SH, N_ADD, N_SCALAR, N_OTHER, N_INST),
  4. counts independent FMA accumulator chains (distinct FMA destinations),
  5. counts vector spills/reloads in the whole function (stack-relative vector moves),
  6. runs llvm-mca on the innermost loop for the matching CPU model and records
     its block reciprocal throughput and the most loaded resource.

Output: one CSV row per (compiler, target, kernel). This is the P0 "count sheet":
the model's inputs come from here, not from hand-written formulas.

Usage:  python3 mfgen/audit/audit.py [--out mfgen/results/audit.csv]
"""
import argparse, csv, os, re, shutil, subprocess, sys, tempfile
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TU = os.path.join(ROOT, "mfgen", "audit", "kernels_tu.cpp")
INCLUDES = [os.path.join(ROOT, "include", "mfk"), os.path.join(ROOT, "mfgen", "kernels"),
            os.path.join(ROOT, "benchmarks", "mfem-comparison", "include")]

# (label, -march value, llvm-mca -mcpu value)
TARGETS = [
    ("skylake-avx512", "skylake-avx512", "skylake-avx512"),
    ("znver3",         "znver3",         "znver3"),
    ("haswell",        "haswell",        "haswell"),
]
COMPILERS = [c for c in ("g++", "clang++", "icpx") if shutil.which(c)]

FMA_RE   = re.compile(r"^v?f(n)?m(add|sub)")
ARITH    = {"vaddpd", "vsubpd", "vmulpd", "vaddps", "vsubps", "vmulps"}
SCALAR   = {"vaddsd", "vsubsd", "vmulsd", "addsd", "subsd", "mulsd", "vfmadd231sd"}
SHUF_PFX = ("vperm", "vshuf", "vunpck", "vinsertf", "vinserti", "vextractf", "vextracti",
            "valign", "vpalignr", "vmovddup", "vblend")
VEC_REG  = re.compile(r"\b[xyz]mm\d+\b")


def compile_asm(cxx, march, out_s, tu=None):
    cmd = [cxx, "-O3", f"-march={march}", "-std=c++17", "-S", "-masm=intel",
           "-fno-asynchronous-unwind-tables", "-fno-exceptions", "-DNDEBUG",
           "-o", out_s, tu or TU] + [f"-I{p}" for p in INCLUDES]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cxx} {march} failed:\n{r.stderr[:2000]}")
    return " ".join(cmd)


def split_functions(lines):
    """Return {name: [lines]} for audit_* functions (label 'audit_xxx:')."""
    funcs, cur, buf = {}, None, []
    for ln in lines:
        m = re.match(r"^(audit_\w+):", ln)
        if m:
            if cur: funcs[cur] = buf
            cur, buf = m.group(1), []
            continue
        if cur is not None:
            if re.match(r"^\s*\.size\s+" + re.escape(cur), ln) or re.match(r"^\s*\.cfi_endproc", ln):
                funcs[cur] = buf; cur, buf = None, []
                continue
            buf.append(ln)
    if cur: funcs[cur] = buf
    return funcs


def is_insn(ln):
    s = ln.strip()
    return bool(s) and not s.startswith((".", "#", "/")) and not s.endswith(":")


def find_loops(body):
    """Loops = (label line, backward jump line). Returns list of (start, end)."""
    labels = {}
    for i, ln in enumerate(body):
        m = re.match(r"^(\.?L\w+):", ln.strip())
        if m: labels[m.group(1)] = i
    loops = []
    for j, ln in enumerate(body):
        m = re.match(r"^\s*j\w+\s+(\.?L\w+)", ln)
        if m and m.group(1) in labels and labels[m.group(1)] < j:
            loops.append((labels[m.group(1)], j))
    return loops


def mnemonic(ln):
    return ln.strip().split()[0].lower()


def operands(ln):
    parts = ln.strip().split(None, 1)
    if len(parts) < 2: return []
    # split on commas not inside brackets
    ops, depth, cur = [], 0, ""
    for ch in parts[1]:
        if ch == "[": depth += 1
        if ch == "]": depth -= 1
        if ch == "," and depth == 0:
            ops.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip(): ops.append(cur.strip())
    return ops


def fma_acc_operand(mn, ops):
    """Index of the accumulator (addend) operand for FMA3 forms, Intel syntax.
    231: d = a*b + d  -> d ;  213: d = a*d + b -> b (op 2) ;  132: d = d*b + a -> a (op 1)."""
    if "231" in mn: return 0
    if "213" in mn: return 2
    if "132" in mn: return 1
    return 0


def classify(insns):
    c = Counter()
    chain_of, n_chain = {}, 0   # register -> dependency-chain id (true recurrences, not register names)
    fma_chains = set()
    for ln in insns:
        mn, ops = mnemonic(ln), operands(ln)
        has_mem = any("[" in o for o in ops)
        dst_mem = bool(ops) and "[" in ops[0]
        src_mem = any("[" in o for o in ops[1:])
        c["N_INST"] += 1
        if ops and not FMA_RE.match(mn) and ops[0] in chain_of:
            del chain_of[ops[0]]
        if dst_mem and mn.startswith(("vmov", "mov")) and VEC_REG.search(" ".join(ops[1:])):
            c["N_ST"] += 1
            if re.search(r"\[[^\]]*\*", ops[0]): c["N_ST_IDX"] += 1
            continue
        if src_mem:
            c["N_LD"] += 1   # load uop (micro-fused or standalone)
        if FMA_RE.match(mn) and VEC_REG.search(ops[0] if ops else ""):
            if mn.endswith("sd") or mn.endswith("ss"):
                c["N_SCALAR"] += 1
            else:
                c["N_FMA"] += 1
                acc = ops[fma_acc_operand(mn, ops)] if len(ops) > 2 else ops[0]
                if acc in chain_of:
                    cid = chain_of[acc]
                else:
                    cid = n_chain; n_chain += 1
                chain_of[ops[0]] = cid
                fma_chains.add(cid)
        elif mn in ARITH:
            c["N_ADD"] += 1
        elif mn in SCALAR or (mn.startswith("v") and mn.endswith("sd") and not mn.startswith(("vmov", "vbroadcast"))):
            c["N_SCALAR"] += 1
        elif mn.startswith("vbroadcast"):
            if not src_mem: c["N_SH"] += 1     # reg->reg broadcast is a shuffle uop (p5 on Intel)
        elif mn.startswith(SHUF_PFX):
            if mn.startswith("vblend"): c["N_BLEND"] += 1
            else: c["N_SH"] += 1
        elif mn.startswith(("vmov", "mov")) and src_mem:
            pass  # pure load, already counted
        elif not has_mem:
            c["N_OTHER"] += 1
    c["A_chains"] = len(fma_chains)
    return c


def count_spills(body):
    n_st = n_ld = 0
    for ln in body:
        if not is_insn(ln): continue
        mn, ops = mnemonic(ln), operands(ln)
        if not mn.startswith("vmov") or len(ops) < 2: continue
        if re.search(r"\[(rsp|rbp)", ops[0]) and VEC_REG.search(ops[1]): n_st += 1
        elif re.search(r"\[(rsp|rbp)", ops[1]) and VEC_REG.search(ops[0]): n_ld += 1
    return n_st, n_ld


def run_mca(insns, mcpu):
    if not shutil.which("llvm-mca"): return None, None, None
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
        f.write(".intel_syntax noprefix\n")
        for ln in insns:
            f.write(ln.strip() + "\n")
        path = f.name
    r = subprocess.run(["llvm-mca", f"-mcpu={mcpu}", "-iterations=200", path],
                       capture_output=True, text=True)
    os.unlink(path)
    if r.returncode != 0: return None, None, None
    rt = re.search(r"Block RThroughput:\s*([\d.]+)", r.stdout)
    # resource pressure per iteration: find the header row and the values row
    hot = None
    m = re.search(r"Resource pressure per iteration:\n(.*)\n(.*)\n", r.stdout)
    if m:
        heads = re.findall(r"\[[^\]]+\]", m.group(1))
        vals = m.group(2).split()
        best = -1.0
        for h, v in zip(heads, vals):
            try: x = float(v)
            except ValueError: continue
            if x > best: best, hot = x, h
        # map [index] back to resource names
        names = dict(re.findall(r"(\[[^\]]+\])\s+-\s+(\S+)", r.stdout))
        hot = f"{names.get(hot, hot)}={best:.2f}"
    tc = re.search(r"Total Cycles:\s*(\d+)", r.stdout)
    it = re.search(r"Iterations:\s*(\d+)", r.stdout)
    cyc = (int(tc.group(1)) / int(it.group(1))) if (tc and it) else None
    return (float(rt.group(1)) if rt else None), hot, cyc


UICA_ARCH = {"skylake-avx512": "SKX", "haswell": "HSW"}   # uiCA models Intel cores only (no Zen 3)


def run_uica(insns, uica_dir, arch):
    """Cycles per iteration from uiCA (github.com/andreas-abel/uiCA, after its setup.sh), or None.
    The same instruction list llvm-mca gets (loop branch removed) is assembled with `as` and analysed
    with -unroll, i.e. as a straight-line body repeated, which is what llvm-mca's -iterations does."""
    if not uica_dir or not arch or not shutil.which("as"):
        return None
    script = os.path.join(uica_dir, "uiCA.py")
    if not os.path.exists(script):
        return None
    with tempfile.TemporaryDirectory() as td:
        src, obj = os.path.join(td, "loop.s"), os.path.join(td, "loop.o")
        with open(src, "w") as f:
            f.write(".intel_syntax noprefix\n" + "\n".join(ln.strip() for ln in insns) + "\n")
        if subprocess.run(["as", src, "-o", obj], capture_output=True).returncode != 0:
            return None
        r = subprocess.run([sys.executable, script, obj, "-arch", arch, "-unroll", "-TPonly"],
                           capture_output=True, text=True, cwd=uica_dir)
        m = re.search(r"([\d.]+)", r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
        return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "mfgen", "results", "audit.csv"))
    ap.add_argument("--keep-asm", default=os.path.join(ROOT, "mfgen", "results", "asm"))
    # optional (defaults keep the original behaviour): another translation unit, a subset of
    # targets, and no aarch64 pass -- used by the emitted-kernel audit (gen_tu.cpp)
    ap.add_argument("--tu", default=None)
    ap.add_argument("--targets", default=None, help="comma-separated labels from TARGETS")
    ap.add_argument("--no-neon", action="store_true")
    ap.add_argument("--uica", default=None, help="uiCA checkout (after setup.sh): adds uica_cycles_per_iter "
                    "for the Intel targets next to llvm-mca. Off by default (output unchanged).")
    args = ap.parse_args()
    targets = [t for t in TARGETS if not args.targets or t[0] in args.targets.split(",")]
    tag = "" if not args.tu else os.path.splitext(os.path.basename(args.tu))[0] + "_"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(args.keep_asm, exist_ok=True)
    rows = []
    for cxx in COMPILERS:
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        for label, march, mcpu in targets:
            s_path = os.path.join(args.keep_asm, f"{tag}{os.path.basename(cxx)}_{label}.s")
            compile_asm(cxx, march, s_path, args.tu)
            lines = open(s_path).read().splitlines()
            for fname, body in sorted(split_functions(lines).items()):
                loops = find_loops(body)
                fma_loops = [(a, b) for a, b in loops
                             if any(FMA_RE.match(mnemonic(l)) for l in body[a:b + 1] if is_insn(l))]
                sp_st, sp_ld = count_spills(body)
                row = dict(compiler=os.path.basename(cxx), compiler_version=ver, target=label,
                           kernel=fname.replace("audit_", ""), spill_st=sp_st, spill_ld=sp_ld)
                if not fma_loops:
                    row["note"] = "no FMA loop found (fully unrolled or not vectorized)"
                    rows.append(row); continue
                # innermost loops = loops that contain no other loop; hot loop = the
                # innermost FMA loop with the most FMAs (skips tails / middle rows)
                inner = [(a, b) for a, b in fma_loops
                         if not any((a2, b2) != (a, b) and a <= a2 and b2 <= b for a2, b2 in loops)]
                cand = inner or fma_loops
                def nfma(t):
                    return sum(1 for l in body[t[0]:t[1] + 1]
                               if is_insn(l) and FMA_RE.match(mnemonic(l)) and not mnemonic(l).endswith(("sd", "ss")))
                a, b = max(cand, key=lambda t: (nfma(t), -(t[1] - t[0])))
                row["n_fma_loops"] = len(inner)
                insns = [l for l in body[a + 1:b + 1] if is_insn(l)]
                c = classify(insns)
                row.update({k: c.get(k, 0) for k in
                            ("N_INST", "N_FMA", "N_LD", "N_ST", "N_ST_IDX", "N_SH", "N_BLEND",
                             "N_ADD", "N_SCALAR", "N_OTHER", "A_chains")})
                rt, hot, cyc = run_mca([l for l in insns if not mnemonic(l).startswith("j")], mcpu)
                row["mca_rthroughput"] = rt            # resource-only bound (no dependencies)
                row["mca_cycles_per_iter"] = round(cyc, 3) if cyc else None  # with loop-carried deps
                row["mca_hot_resource"] = hot
                row["fma_per_cycle_mca"] = (round(c["N_FMA"] / cyc, 3) if cyc else None)
                row["latency_bound"] = (cyc is not None and rt is not None and cyc > 1.2 * rt)
                if args.uica:
                    u = run_uica([l for l in insns if not mnemonic(l).startswith("j")], args.uica, UICA_ARCH.get(label))
                    row["uica_cycles_per_iter"] = round(u, 3) if u else None
                rows.append(row)
    if not args.no_neon:
        audit_aarch64(rows, args.keep_asm)
    keys = ["compiler", "compiler_version", "target", "kernel", "N_INST", "N_FMA", "N_LD", "N_ST",
            "N_ST_IDX", "N_SH", "N_BLEND", "N_ADD", "N_SCALAR", "N_OTHER", "A_chains",
            "spill_st", "spill_ld", "n_fma_loops", "mca_rthroughput", "mca_cycles_per_iter",
            "fma_per_cycle_mca", "latency_bound", "mca_hot_resource", "note"]
    if args.uica:
        keys.insert(keys.index("fma_per_cycle_mca"), "uica_cycles_per_iter")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in keys})
    print(f"wrote {len(rows)} rows -> {args.out}")



# =============================================================== aarch64 / NEON
# Cross-compiled with clang --target=aarch64-linux-gnu -mcpu=apple-m1 and analysed
# with llvm-mca's apple-m1 model: an ESTIMATE for Apple M-series until the M4
# microbench calibrates the real descriptor.
NEON_TU = os.path.join(ROOT, "mfgen", "audit", "neon_tu.cpp")
A64_BR = re.compile(r"^\s*(b\.\w+|cbnz|cbz|tbnz|tbz|b)\s+(?:[wx]\d+,\s*)?(?:#\d+,\s*)?(\.L\w+)")


def a64_classify(insns):
    c = Counter(); chain_of, n_chain, chains = {}, 0, set()
    for ln in insns:
        mn = ln.strip().split()[0].lower()
        ops = [o.strip() for o in ln.strip().split(None, 1)[1].split(",")] if len(ln.strip().split(None, 1)) > 1 else []
        c["N_INST"] += 1
        if mn in ("fmla", "fmls"):
            c["N_FMA"] += 1
            d = ops[0].split(".")[0]
            cid = chain_of.get(d)
            if cid is None: cid = n_chain; n_chain += 1
            chain_of[d] = cid; chains.add(cid)
        elif mn in ("ldr", "ldur", "ld1", "ld1r", "ldp") and ops and ops[0].startswith(("q", "v", "{", "d")):
            c["N_LD"] += 2 if mn == "ldp" else 1
            if ops[0].strip("{").split(".")[0] in chain_of: del chain_of[ops[0].strip("{").split(".")[0]]
        elif mn in ("str", "stur", "st1", "stp") and ops and ops[0].startswith(("q", "v", "{", "d")):
            c["N_ST"] += 2 if mn == "stp" else 1
        elif mn in ("fadd", "fsub", "fmul"):
            c["N_ADD"] += 1
        elif mn in ("dup", "zip1", "zip2", "ext", "trn1", "trn2", "mov") and ops and ops[0].startswith("v"):
            c["N_SH"] += 1
        else:
            c["N_OTHER"] += 1
    c["A_chains"] = len(chains)
    return c


def audit_aarch64(rows, keep_asm):
    if not shutil.which("clang++"):
        return
    s_path = os.path.join(keep_asm, "clang_aarch64_apple-m1.s")
    r = subprocess.run(["clang++", "--target=aarch64-linux-gnu", "-O3", "-mcpu=apple-m1", "-std=c++17", "-S",
                        "-fno-asynchronous-unwind-tables", "-fno-exceptions", "-ffreestanding",
                        f"-I{os.path.join(ROOT, 'mfgen', 'kernels')}", NEON_TU, "-o", s_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("aarch64 cross-compile skipped:", r.stderr[:300]); return
    lines = open(s_path).read().splitlines()
    for fname, body in sorted(split_functions(lines).items()):
        labels = {m.group(1): i for i, l in enumerate(body) if (m := re.match(r"^(\.L\w+):", l.strip()))}
        loops = []
        for j, l in enumerate(body):
            m = A64_BR.match(l)
            if m and m.group(2) in labels and labels[m.group(2)] < j:
                loops.append((labels[m.group(2)], j))
        isins = lambda l: l.strip() and not l.strip().startswith(("//", ".")) and not l.strip().endswith(":")
        fl = [(a, b) for a, b in loops if any(isins(x) and x.split()[0] == "fmla" for x in body[a:b + 1])]
        inner = [(a, b) for a, b in fl if not any((a2, b2) != (a, b) and a <= a2 and b2 <= b for a2, b2 in loops)]
        row = dict(compiler="clang++", compiler_version="cross aarch64", target="apple-m1(est)",
                   kernel=fname.replace("audit_", ""))
        if not inner:
            row["note"] = "no FMA loop"; rows.append(row); continue
        a, b = max(inner, key=lambda t: sum(1 for x in body[t[0]:t[1] + 1] if isins(x) and x.split()[0] == "fmla"))
        insns = [x.split("//")[0] for x in body[a + 1:b + 1] if isins(x)]
        c = a64_classify(insns)
        row.update({k: c.get(k, 0) for k in ("N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "N_OTHER", "A_chains")})
        body_for_mca = [x for x in insns if not A64_BR.match(x)]
        with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
            f.write("\n".join(body_for_mca) + "\n"); path = f.name
        m = subprocess.run(["llvm-mca", "-mtriple=aarch64", "-mcpu=apple-m1", "-iterations=200", path],
                           capture_output=True, text=True, timeout=60)
        os.unlink(path)
        tc = re.search(r"Total Cycles:\s*(\d+)", m.stdout); it = re.search(r"Iterations:\s*(\d+)", m.stdout)
        rt = re.search(r"Block RThroughput:\s*([\d.]+)", m.stdout)
        if tc and it:
            cyc = int(tc.group(1)) / int(it.group(1))
            row["mca_cycles_per_iter"] = round(cyc, 3)
            row["mca_rthroughput"] = float(rt.group(1)) if rt else None
            row["fma_per_cycle_mca"] = round(c["N_FMA"] / cyc, 3)
            row["latency_bound"] = bool(rt and cyc > 1.2 * float(rt.group(1)))
        else:
            row["note"] = "llvm-mca failed: " + (m.stderr or "")[:120].replace("\n", " ")
        rows.append(row)


if __name__ == "__main__":
    sys.exit(main())
