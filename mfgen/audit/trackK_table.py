#!/usr/bin/env python3
"""Summarise the Track K audit CSVs: emitted/template llvm-mca cycles per block, before vs after."""
import csv, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
def load(n):
    return {(r["compiler"], r["kernel"], r["kind"]): r for r in csv.DictReader(open(os.path.join(R, n)))}
sp = lambda r: int(r["spill_st"]) + int(r["spill_ld"]) + int(r["stack_operand"])
for w in (8, 4):
    b, a = load(f"trackK_audit_w{w}_before.csv"), load(f"trackK_audit_w{w}_after.csv")
    print(f"\nW = {w} ({'AVX-512, skylake-avx512' if w == 8 else 'AVX2, skylake'}): emitted / template cycles per spectator block (llvm-mca), spill traffic gen/tmpl")
    print(f"| compiler | kernel | p | before | after | spills before | spills after |")
    print("|---|---|---|---|---|---|---|")
    for c in ("g++", "clang++"):
        for k in sorted({k for (cc, k, _) in a if cc == c}, key=lambda k: (k.split("_q")[1], int(k.split("_")[1].split("x")[0]))):
            t, gb, ga = a[(c, k, "tmpl")], b[(c, k, "gen")], a[(c, k, "gen")]
            rb = int(gb["mca_cycles_per_block"]) / int(t["mca_cycles_per_block"]); ra = int(ga["mca_cycles_per_block"]) / int(t["mca_cycles_per_block"])
            print(f"| {c} | {k} | {t['p']} | {rb:.2f} | {ra:.2f} | {sp(gb)}/{sp(t)} | {sp(ga)}/{sp(t)} |")
