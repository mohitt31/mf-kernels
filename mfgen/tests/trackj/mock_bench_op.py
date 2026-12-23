#!/usr/bin/env python3
"""mock_bench_op.py - stand-in for bench_op in DRY RUNS of the Track J shell scripts.
Same command line and CSV schema as mfgen/bench/bench_op.cpp; burns CPU in proportion
to reps so the perf difference method has something to subtract. Never a result."""
import sys, time, os
a = sys.argv[1:]
def opt(k, d):
    return a[a.index(k) + 1] if k in a else d
reps = int(opt("--reps", "3")); op = opt("--op", "both"); csv = opt("--csv", None)
pmin = int(opt("--pmin", "1")); pmax = int(opt("--pmax", "2")); sel = opt("--variant", "all")
names = ["naive", "fx_t4q2k4", "fx_eo4q2k2", "mfgen_auto", "mfgen_gen"]
vs = ["naive"] + [n for n in names[1:] if sel == "all" or n in sel]
cost = {"naive": 4e-3, "fx_t4q2k4": 1e-3, "fx_eo4q2k2": 8e-4, "mfgen_auto": 9e-4, "mfgen_gen": 9e-4}
rows = []
env = lambda k, d: os.environ.get(k, d)
for bp in (["BP1", "BP3"] if op == "both" else [op.upper()]):
    for p in range(pmin, pmax + 1):
        for v in vs:
            for r in range(reps):
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < cost[v] * p: pass
                dt = time.perf_counter() - t0
                rows.append(f"{int(time.time())},{env('MFG_GIT_SHA','unknown')},{env('MFG_JOB_ID','local')},{env('MFG_ALLOC_ID','0')},"
                            f"{env('MFG_NODE','local')},{env('MFG_ARCH','unknown')},avx2,{env('MFG_COMPILER','unknown')},\"{env('MFG_FLAGS','')}\","
                            f"{v},cross_element_strided+gs_base,direct,q2k4,{p},{p+2},{bp},affine,1000,8000,1,1,{env('MFG_BINDING','unknown')},"
                            f"{r},{dt:.6e},{8000/dt:.6e},1.0,0.000e+00")
if csv:
    with open(csv, "w") as f:
        f.write("timestamp,git_sha,job_id,alloc_id,node,arch,isa,compiler,flags,variant,layout,eo_mode,tile,p,q,bp,geometry,"
                "nelem,ndofs,nranks,nthreads,binding,rep,time_s,dofs_per_s,gflops,max_rel_err_vs_naive\n")
        f.write("\n".join(rows) + "\n")
print(f"mock bench_op: {len(rows)} rows")
