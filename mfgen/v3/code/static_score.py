#!/usr/bin/env python3
"""static_score.py BINARY TRACE.txt OUT.csv --mcpu CPU [--llvm-mca BIN] [--jobs N] [--tmp DIR]
Reads the instruction addresses that trace_all recorded for every kernel, turns them into the executed
instruction list with objdump, and runs llvm-mca once per kernel. No timing. cycles and uops are per call;
divide by n_out before comparing tiles."""
import argparse, concurrent.futures as cf, csv, os, re, subprocess, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("binary"); ap.add_argument("trace"); ap.add_argument("out")
ap.add_argument("--mcpu", required=True); ap.add_argument("--llvm-mca", default="llvm-mca"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--tmp")
a = ap.parse_args(); tmp = tempfile.mkdtemp(dir=a.tmp); dis = {}
for l in subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "att", a.binary], capture_output=True, text=True, check=True).stdout.splitlines():
    m = re.match(r"\s+([0-9a-f]+):\t(.*)", l)
    if m: dis[int(m[1], 16)] = re.sub(r"\s*(#.*|<.*>)$", "", m[2]).strip()
cases = []
for l in open(a.trace):
    if l[0] == "#": cases.append((l[2:].split(), []))
    else: cases[-1][1].append(int(l, 16))
SKIP = re.compile(r"(j|call|ret|endbr|notrack|bnd|leave|cs nop|nop|data16)")
def run(i):
    h, r = cases[i]; ins = [dis[x] for x in r if x in dis]; ins = [s for s in ins if s and not SKIP.match(s)]
    if not ins: return h, 0, None, "empty trace"
    p = os.path.join(tmp, f"{i}.s"); open(p, "w").write("\n".join(ins) + "\n")
    o = subprocess.run([a.llvm_mca, f"-mcpu={a.mcpu}", "-iterations=1", "-resource-pressure=false", "-instruction-info=false", p], capture_output=True, text=True); os.unlink(p)
    c, u = re.search(r"Total Cycles:\s+(\d+)", o.stdout), re.search(r"Total uOps:\s+(\d+)", o.stdout)
    return (h, len(ins), int(c[1]), int(u[1])) if c else (h, len(ins), None, o.stderr[:300])
with cf.ThreadPoolExecutor(a.jobs) as ex: R = list(ex.map(run, range(len(cases))))
bad = [r for r in R if r[2] is None]
w = csv.writer(open(a.out, "w")); w.writerow("W nq nd deriv alg QB KB n_out insts cycles uops".split())
for h, n, c, u in R:
    if c is not None: w.writerow(h + [n, c, u])
print(f"{len(R)} kernels, {len(bad)} failed", bad[:2]); raise SystemExit(1 if bad else 0)
