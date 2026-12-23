#!/usr/bin/env python3
"""trackQ_static.py - Track Q: static before/after audit of the fair kernels (no timing).

Same method as audit_eo.py / tile_trace.py: build a driver with every fair template kernel
(kernels/fixed.hpp contract_fx / contract_eo_fx: fx4_q2k4, fx4_q4k2, eofx4_q1k4, eofx4_q2k2,
fx8_q4k4, eofx8_q2k4, eofx8_q4k2) for all 16 shapes (p+2, p+1) and (p+1, p+2), p = 1..8, even-odd
for values and derivatives; single-step one call with ptrace for n_spec = 4 KB and 8 KB
(n_out = n_spec, n_in = 1, the fair geometry), keep the RIPs inside the kernel, and

  block    = ((8-group run) - (4-group run)) / 4: one steady-state spectator group (full q-blocks,
             the q remainder block and the even-odd middle row), dynamic counts + llvm-mca cycles
  per_call = (4-group run) - 4 x block: work done once per call (before Track Q this holds the
             even-odd half-size table build)

for the kernels/ directory of a given tree. Run it on the base tree and on the Track Q tree:

  python3 audit/trackQ_static.py --kernels /tmp/base/mfgen/kernels --tag before --out results/trackQ_static_before.csv
  python3 audit/trackQ_static.py --tag after --out results/trackQ_static_after.csv
  python3 audit/trackQ_static.py --compare results/trackQ_static_before.csv results/trackQ_static_after.csv

Flags: -O3 -march=skylake-avx512 -mprefer-vector-width=512 (the Shakti kernel flags), llvm-mca
-mcpu=skylake-avx512, for g++ and clang++.
"""
import argparse, csv, os, re, subprocess, sys, tempfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_eo as ae  # noqa: E402  disasm(), trace()

KERNELS = {4: [("direct", 2, 4), ("direct", 4, 2), ("eo", 1, 4), ("eo", 2, 2)],
           8: [("direct", 4, 4), ("eo", 2, 4), ("eo", 4, 2)]}
SHAPES = [(p + 2, p + 1) for p in range(1, 9)] + [(p + 1, p + 2) for p in range(1, 9)]
FMA_RE = re.compile(r"^v?f(n)?m(add|sub)\d*[ps]d")
VEC = re.compile(r"\b[xyz]mm\d+\b")
MCPU = "skylake-avx512"
FLAGS = ["-O3", "-march=skylake-avx512", "-mprefer-vector-width=512", "-std=c++17", "-DNDEBUG"] + os.environ.get("TQ_EXTRA", "").split()

DRIVER = r'''
#if __has_include("eo_basis.hpp")
#include "eo_basis.hpp"
#define TQ_EXTEND(S, q, d) mfg::eo_extend(S, q, d)
#else
#define TQ_EXTEND(S, q, d) (void)0
#endif
#include "fixed.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <csignal>
#include <random>
#include <vector>
#include <dlfcn.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#define A extern "C" __attribute__((noinline))
using namespace mfg;
%(defs)s
extern "C" __attribute__((noinline)) void trace_end() { asm volatile("" ::: "memory"); }
typedef void (*KFn)(const double*, const double*, double*, int, int);
int main(int argc, char** argv) {
  if (argc < 6) return 2;
  KFn f = (KFn)dlsym(RTLD_DEFAULT, argv[1]);
  if (!f) { fprintf(stderr, "no symbol %%s\n", argv[1]); return 2; }
  const int NQ = atoi(argv[2]), ND = atoi(argv[3]), nspec = atoi(argv[4]);
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> d(-1, 1);
  std::vector<double> S((size_t)NQ * ND);
  for (auto& x : S) x = d(rng);
  TQ_EXTEND(S, NQ, ND);
  double* u = (double*)aligned_alloc(64, (size_t)ND * nspec * 64 + 64);
  double* v = (double*)aligned_alloc(64, (size_t)NQ * nspec * 64 + 64);
  for (size_t j = 0; j < (size_t)ND * nspec * 8; ++j) u[j] = d(rng);
  pid_t pid = fork();
  if (pid == 0) {
    ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
    f(S.data(), u, v, nspec, 1);
    raise(SIGSTOP);
    f(S.data(), u, v, nspec, 1);
    trace_end();
    _exit(0);
  }
  int st; waitpid(pid, &st, 0);
  FILE* out = fopen(argv[5], "w");
  const uint64_t stop = (uint64_t)(uintptr_t)&trace_end;
  for (;;) {
    if (ptrace(PTRACE_SINGLESTEP, pid, nullptr, nullptr) < 0) break;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st)) break;
    user_regs_struct r; ptrace(PTRACE_GETREGS, pid, nullptr, &r);
    if (r.rip == stop) break;
    fprintf(out, "%%llx\n", (unsigned long long)r.rip);
  }
  fclose(out);
  kill(pid, SIGKILL); waitpid(pid, &st, 0);
  return 0;
}
'''


def sym(W, alg, QB, KB, nq, nd, deriv):
    k = "fx" if alg == "direct" else "eofx"
    return f"tq_{k}{W}_q{QB}k{KB}_{nq}x{nd}" + ("_d" if deriv else "")


def entries(W):
    for alg, QB, KB in KERNELS[W]:
        for nq, nd in SHAPES:
            for deriv in ((False, True) if alg == "eo" else (False,)):
                yield alg, QB, KB, nq, nd, deriv


def build(cxx, kdir, W, out):
    defs = []
    for alg, QB, KB, nq, nd, deriv in entries(W):
        s = sym(W, alg, QB, KB, nq, nd, deriv)
        body = (f"contract_fx<{W}, {nq}, {nd}, {QB}, {KB}>(S, u, v, no, ni);" if alg == "direct" else
                f"contract_eo_fx<{W}, {nq}, {nd}, {QB}, {KB}, {'true' if deriv else 'false'}>(S, u, v, no, ni);")
        defs.append(f"A void {s}(const double* S, const double* u, double* v, int no, int ni) {{ {body} }}")
    src = out + ".cpp"
    open(src, "w").write(DRIVER % {"defs": "\n".join(defs)})
    subprocess.run([cxx] + FLAGS + ["-rdynamic", "-fno-pie", "-no-pie", f"-I{kdir}", src, "-o", out, "-ldl"], check=True)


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
        if mem and "ptr" in first and mn.startswith(("vmov", "mov")):
            if VEC.search(ops):
                c["store"] += 1
                if re.search(r"\[(rsp|rbp)", first):
                    c["spill_st"] += 1
            continue
        if (mem and VEC.search(ops)) or mn.startswith("vbroadcast"):
            c["load"] += 1
            if re.search(r"\[(rsp|rbp)", ops) and mn.startswith("vmov"):
                c["spill_ld"] += 1
        if FMA_RE.match(mn):
            c["fma"] += 1
        elif re.match(r"^vmul[ps]d", mn):
            c["mul"] += 1
        elif re.match(r"^v(add|sub)[ps]d", mn):
            c["add"] += 1
    return c


def mca(seq):
    body = [s for s in seq if not s.split()[0].startswith(("j", "call", "ret"))]
    if not body:
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
        f.write(".intel_syntax noprefix\n" + "\n".join(body) + "\n")
        path = f.name
    r = subprocess.run(["llvm-mca", f"-mcpu={MCPU}", "-iterations=1", path], capture_output=True, text=True)
    os.unlink(path)
    if r.returncode:
        raise RuntimeError(r.stderr[:800])
    return int(re.search(r"Total Cycles:\s*(\d+)", r.stdout).group(1))


KEYS = ("inst", "fma", "mul", "add", "load", "store", "spill_st", "spill_ld")


def run(args):
    kdir = os.path.abspath(args.kernels)
    rows = []
    for cxx in args.compilers.split(","):
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        for W in (4, 8):
            binp = os.path.join(tempfile.gettempdir(), f"trackQ_static_{args.tag}_{cxx}_W{W}")
            build(cxx, kdir, W, binp)
            ins, funcs = ae.disasm(binp)
            for alg, QB, KB, nq, nd, deriv in entries(W):
                s = sym(W, alg, QB, KB, nq, nd, deriv)
                lo, hi = funcs[s]
                seqs = []
                for ng in (4, 8):
                    rips = [a for a in ae.trace(binp, s, nq, nd, ng * KB) if lo <= a <= hi]
                    seqs.append([ins[a] for a in rips])
                c2, c3 = classify(seqs[0]), classify(seqs[1])
                m2, m3 = mca(seqs[0]), mca(seqs[1])
                blk = {k: (c3[k] - c2[k]) / 4 for k in KEYS}
                call = {k: c2[k] - 4 * blk[k] for k in KEYS}
                kname = f"{'fx' if alg == 'direct' else 'eofx'}{W}_q{QB}k{KB}"
                row = dict(tag=args.tag, compiler=cxx, compiler_version=ver, kernel=kname, W=W, NQ=nq, ND=nd,
                           kind="deriv" if deriv else "value", p=min(nq, nd) - 1,
                           mca_block=(m3 - m2) / 4, mca_call=m2 - (m3 - m2),
                           **{f"blk_{k}": blk[k] for k in KEYS}, **{f"call_{k}": call[k] for k in KEYS})
                rows.append(row)
                print(f"{args.tag:6} {cxx:8} {kname:11} {nq}x{nd} {row['kind']:5} mca/blk={row['mca_block']:4} "
                      f"fma={blk['fma']:5.1f} mul={blk['mul']:4.1f} add={blk['add']:4.1f} spill={blk['spill_st']:.1f}/{blk['spill_ld']:.1f} "
                      f"call: inst={call['inst']:.0f} mca={row['mca_call']:.0f}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out)


def compare(before, after, md):
    B = {(r["compiler"], r["kernel"], r["NQ"], r["ND"], r["kind"]): r for r in csv.DictReader(open(before))}
    A = {(r["compiler"], r["kernel"], r["NQ"], r["ND"], r["kind"]): r for r in csv.DictReader(open(after))}
    agg = defaultdict(lambda: Counter())
    L = ["# Track Q static audit: fair kernels before (ab94d58) vs after", "",
         "llvm-mca -mcpu=skylake-avx512 cycles of one steady-state spectator group ('block') and of the",
         "once-per-call work ('call'), from the executed instruction trace (ptrace), -O3 -march=skylake-avx512",
         "-mprefer-vector-width=512. Ratios are after / before; geometric means over shapes.", "",
         "| compiler | kernel | kind | shapes | block cyc ratio (gmean) | min | max | mul/blk before -> after | per-call inst before -> after (gmean) | spill per blk (sum over shapes) before -> after |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    import math
    groups = defaultdict(list)
    for k, a in A.items():
        if k in B:
            groups[(k[0], k[1], k[4])].append((B[k], a))
    for (c, kn, kind), lst in sorted(groups.items()):
        rs = [float(a["mca_block"]) / max(0.25, float(b["mca_block"])) for b, a in lst]
        g = math.exp(sum(math.log(r) for r in rs) / len(rs))
        mb = sum(float(b["blk_mul"]) for b, _ in lst) / len(lst)
        ma = sum(float(a["blk_mul"]) for _, a in lst) / len(lst)
        cb = math.exp(sum(math.log(max(1.0, float(b["call_inst"]))) for b, _ in lst) / len(lst))
        ca = math.exp(sum(math.log(max(1.0, float(a["call_inst"]))) for _, a in lst) / len(lst))
        sb = sum(float(b["blk_spill_st"]) + float(b["blk_spill_ld"]) for b, _ in lst)
        sa = sum(float(a["blk_spill_st"]) + float(a["blk_spill_ld"]) for _, a in lst)
        L.append(f"| {c} | {kn} | {kind} | {len(lst)} | {g:.3f} | {min(rs):.3f} | {max(rs):.3f} | {mb:.1f} -> {ma:.1f} | {cb:.0f} -> {ca:.0f} | {sb:.0f} -> {sa:.0f} |")
    L += ["", "## Per shape (block cycles before -> after)", "",
          "| compiler | kernel | kind | " + " | ".join(f"{q}x{d}" for q, d in SHAPES) + " |",
          "|---|---|---|" + "---|" * len(SHAPES)]
    for (c, kn, kind), lst in sorted(groups.items()):
        cells = []
        for q, d in SHAPES:
            k = (c, kn, str(q), str(d), kind)
            cells.append(f"{float(B[k]['mca_block']):.0f}->{float(A[k]['mca_block']):.0f}" if k in A and k in B else "")
        L.append(f"| {c} | {kn} | {kind} | " + " | ".join(cells) + " |")
    open(md, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:7 + len(groups)]))
    print("wrote", md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=os.path.join(HERE, "..", "kernels"))
    ap.add_argument("--compilers", default="g++,clang++")
    ap.add_argument("--tag", default="after")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--md", default=os.path.join(HERE, "..", "results", "trackQ_static.md"))
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare[0], a.compare[1], a.md)
    a.out = a.out or os.path.join(HERE, "..", "results", f"trackQ_static_{a.tag}.csv")
    run(a)


if __name__ == "__main__":
    sys.exit(main())
