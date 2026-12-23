#!/usr/bin/env python3
"""check_counts_v1_1.py - do model v1.1's per-block FMA and add counts equal the compiled kernels'?

Static only (no timing). Two audits of the repaired (track Q) kernels:

  A. results/audit_v2_native.csv: every innermost FMA loop of the FAIR template kernels
     (t_<fair>_<NQ>x<ND>_<v|d>, unit-stride body, g++ and clang++ -O3 -march=native), with its
     N_FMA and N_ADD (vaddpd + vsubpd + vmulpd; zeroing is not in N_ADD).
  B. results/trackQ_audit_eo_w{4,8}_after.csv: FMAs per spectator group of the executed trace
     (ptrace, one steady-state block), even-odd value template kernels ("tmpl" rows).

The model side comes from the blocks model_v1_1.contract_fx / contract_eo_fx actually charge
(Acc.blocks), not from a second count formula. A loop body of the compiled code holds one or more of
the model's blocks, so each audited loop is compared with these candidates:
  direct:   q-block (main), row remainder, spectator tail (x u, u = 1..4: compilers unroll the tail
            loop), one whole spectator group (all q-blocks, when they are straight-line)
  even-odd: q-block (main), row-pair remainder, middle row, one whole spectator group
            (pre-combine + q-blocks + middle row), the group without its rolled main blocks
A loop matches exactly when one candidate has the audit's N_FMA AND N_ADD. The audit's "loops" are
textual ranges (label .. backward jump) of the assembly; for the even-odd kernels many ranges hold
part of a straight-line spectator group or code laid out around a rolled loop, so they equal no
model block. analysis/trace_counts_v1_1.py checks the even-odd kernels on the EXECUTED instruction
sequence instead (per spectator group), which is the stronger test. The same check is run with
model v1's counts (no split, two multiplies per recombined output) for comparison.

    python3 mfgen/analysis/check_counts_v1_1.py [--reg-split]
writes results/model_v1_1_counts.csv
"""
import argparse, csv, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import model_v1_1 as v11  # noqa: E402
import model_v2 as v2  # noqa: E402
from model_v0 import load_machine  # noqa: E402

RES = os.path.join(HERE, "..", "results")
FAIR = {nm: (W, alg, q, k) for W, d in v2.FAIR.items() for nm, (alg, q, k) in d.items()}


def blocks(model, alg, W, NQ, ND, QB, KB, deriv, mach):
    """{label: (fma, add)} per execution of each block, plus derived loop candidates"""
    saved = v11.MIN_CHAINS
    if model == "v1":
        v11.MIN_CHAINS = 1          # NA = 1 everywhere: v1's chains
    try:
        if alg == "direct":
            a = v11.contract_fx(W, NQ, ND, QB, KB, KB + 1, 1, mach)    # one tile + one tail spectator
        else:
            a = v11.contract_eo_fx(W, NQ, ND, QB, KB, KB, 1, deriv, mach)
    finally:
        v11.MIN_CHAINS = saved
    b, seen = {}, set()
    for lab, c, A, reps in a.blocks:
        if lab in seen:          # the same block again (next q-block of the group): counted per execution
            continue
        seen.add(lab)
        if alg == "direct":
            base = lab.split("/")[0]
            f, ad = b.get(base, (0, 0))
            if lab.endswith("/step"):
                f += c["fma"] * ND
            else:
                ad += c["add"]
            b[base] = (f, ad)
        else:
            base = lab.split("/")[0]
            f, ad = b.get(base, (0, 0))
            f += c.get("fma", 0)
            ad += c.get("add", 0)
            if model == "v1" and lab.endswith("/recombine"):
                ad += c["store_data"]    # v1: two multiplies by 1/2 per (a, b) = one per store (vmulpd: in N_ADD)
            b[base] = (f, ad)
    cand = dict(b)
    if alg == "direct":
        nfull, rt = NQ // QB, NQ % QB
        main, rem = b.get("q-block (main)", (0, 0)), b.get("q-block (row remainder)", (0, 0))
        cand["spectator group"] = (nfull * main[0] + rem[0], nfull * main[1] + rem[1])
        t = b.get("spectator tail")
        if t:
            for u in (2, 3, 4):
                cand[f"spectator tail x{u}"] = (u * t[0], u * t[1])
    else:
        HQ = NQ // 2
        hfull = HQ // QB
        pre = b.get("pre-combine", (0, 0))
        main = b.get("q-block (main)", (0, 0))
        rest = [b.get(k, (0, 0)) for k in ("q-block (row-pair remainder)", "middle row")]
        rs = (pre[0] + sum(x[0] for x in rest), pre[1] + sum(x[1] for x in rest))
        cand["spectator group"] = (rs[0] + hfull * main[0], rs[1] + hfull * main[1])
        cand["group without main blocks"] = rs
        del cand["pre-combine"]
    return cand


def parse_t(name):
    m = re.match(r"t_(\w+?)_(\d+)x(\d+)_([vd])$", name)
    if not m or m.group(1) not in FAIR:
        return None
    W, alg, q, k = FAIR[m.group(1)]
    return W, alg, int(m.group(2)), int(m.group(3)), q, k, m.group(4) == "d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="skylake_gold6148")
    ap.add_argument("--reg-split", action="store_true", help="print the REG_SPLIT sensitivity of eo/direct")
    a = ap.parse_args()
    mach = load_machine(a.machine)
    out = []
    tally = {m: Counter() for m in ("v1", "v1.1")}
    per = {m: Counter() for m in ("v1", "v1.1")}
    for r in csv.DictReader(open(os.path.join(RES, "audit_v2_native.csv"))):
        k = parse_t(r["kernel"])
        if not k:
            continue
        W, alg, NQ, ND, QB, KB, deriv = k
        nf, na = int(r["N_FMA"]), int(r["N_ADD"])
        row = [r["compiler"], r["kernel"], r["loop"], nf, na]
        for model in ("v1", "v1.1"):
            cand = blocks(model, alg, W, NQ, ND, QB, KB, deriv, mach)
            ex = [lab for lab, (f, ad) in cand.items() if f == nf and ad == na]
            fo = [lab for lab, (f, ad) in cand.items() if f == nf]
            status = "exact" if ex else ("fma only" if fo else "unmatched")
            tally[model][status] += 1
            per[model][(r["compiler"], alg, status)] += 1
            lab = ex[0] if ex else (fo[0] + f" (model add {cand[fo[0]][1]})" if fo else "")
            row += [status, lab]
        out.append(row)
    n = len(out)
    print(f"A. audit_v2_native.csv, FAIR template kernels: {n} innermost FMA loops "
          f"({len({(x[0], x[1]) for x in out})} compiled kernels)")
    for model in ("v1", "v1.1"):
        t = tally[model]
        print(f"   model {model:4}: exact (FMA and add) {t['exact']:4}/{n}, FMA only {t['fma only']:4}, unmatched {t['unmatched']:4}")
        for comp in ("g++", "clang++"):
            for alg in ("direct", "eo"):
                m = sum(per[model][(comp, alg, s)] for s in ("exact", "fma only", "unmatched"))
                print(f"        {comp:8} {alg:6} exact {per[model][(comp, alg, 'exact')]:4}/{m:<4} "
                      f"FMA only {per[model][(comp, alg, 'fma only')]:4}  unmatched {per[model][(comp, alg, 'unmatched')]:4}")
    path = os.path.join(RES, "model_v1_1_counts.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["compiler", "kernel", "loop", "N_FMA", "N_ADD", "v1_status", "v1_block", "v1_1_status", "v1_1_block"])
        w.writerows(out)
    # the unmatched v1.1 loops, grouped
    um = Counter((x[0], x[1].rsplit("_", 2)[0] if False else re.sub(r"_\d+x\d+_[vd]$", "", x[1])) for x in out if x[7] != "exact")
    if um:
        print("   v1.1 loops without an exact match, by compiler and tile: " + ", ".join(f"{c} {t}: {n_}" for (c, t), n_ in sorted(um.items())))

    # B. executed-trace FMAs per spectator group
    tot = ok = ok1 = 0
    for Wt in (4, 8):
        p = os.path.join(RES, f"trackQ_audit_eo_w{Wt}_after.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if r["kind"] != "tmpl":
                continue
            m = re.match(r"e(\d)_(\d+)x(\d+)_q(\d)k(\d)", r["kernel"])
            W, NQ, ND, QB, KB = map(int, m.groups())
            g = blocks("v1.1", "eo", W, NQ, ND, QB, KB, False, mach)["spectator group"]
            g1 = blocks("v1", "eo", W, NQ, ND, QB, KB, False, mach)["spectator group"]
            tot += 1
            ok += int(r["fma"]) == g[0]
            ok1 += int(r["fma"]) == g1[0]
    print(f"B. trackQ_audit_eo_w{{4,8}}_after.csv (executed trace, FMAs per spectator group, even-odd templates): "
          f"v1.1 {ok}/{tot} equal, v1 {ok1}/{tot}")
    print(f"wrote {path}")

    if a.reg_split:
        print("\nREG_SPLIT sensitivity (even-odd / direct, fair configs), frozen v1.1 vs REG_SPLIT = True:")
        for mn, Ws in (("skylake_gold6148", (4, 8)), ("zen3_epyc7763", (4,)), ("dev_goldencove", (4, 8))):
            mm = load_machine(mn)
            for W in Ws:
                base = [v11.eo_vs_direct(W, p, mm) for p in range(1, 9)]
                v11.REG_SPLIT = True
                alt = [v11.eo_vs_direct(W, p, mm) for p in range(1, 9)]
                v11.REG_SPLIT = False
                print(f"   {mn:17} W={W} frozen " + " ".join(f"{x:.2f}" for x in base))
                print(f"   {'':17}     split  " + " ".join(f"{x:.2f}" for x in alt))


if __name__ == "__main__":
    main()
