#!/usr/bin/env python3
"""unroll_spills.py - the unrolling/spill numbers of README finding 14 and notes/trackA.md, from code.

Builds one translation unit with four AVX-512 direct kernels for p = 8 (NQ = 10, ND = 9, 4 x 4 tile)
and counts vector spill stores/loads in each compiled function (audit.count_spills):
  tpl_rolled      fixed.hpp contract_fx as committed (full q-blocks in a rolled loop, trip count
                  hidden with MFG_OPAQUE since Track Q; before: '#pragma GCC unroll 1' only)
  tpl_unrolled    the same template with the q-block loop fully unrolled ('unroll 16', no MFG_OPAQUE)
  gen_opaque      emit.py's gen_d8_10x9_q4k4 as committed (trip count hidden with MFG_OPAQUE)
  gen_pragma_only the same emitted kernel without MFG_OPAQUE, i.e. relying on '#pragma GCC unroll 1'
for every compiler found (g++, clang++, icpx), target skylake-avx512. No timing. Since Track Q every kernel
dispatches on n_in == 1; the functions here hold only the unit-stride body (one copy of the code).
Writes results/unroll_spills.csv (read by paper/paper_numbers.py).

  python3 mfgen/audit/unroll_spills.py
"""
import csv, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
import audit as au  # noqa: E402
import emit  # noqa: E402

KDIR = os.path.join(HERE, "..", "kernels")
RES = os.path.join(HERE, "..", "results")
NQ, ND, QB, KB, W = 10, 9, 4, 4, 8
# Track Q: the template's full q-blocks run in a rolled loop whose trip count is hidden with
# MFG_OPAQUE (as in the emitted kernels); tpl_unrolled replaces it with a fully unrolled loop.
QLOOP = ("      int nfull = NFULL; MFG_OPAQUE(nfull);\n#pragma GCC unroll 1\n"
         "      for (int blk = 0; blk < nfull; ++blk) fx_block<W, ND, QB, KB>(S, up, vp, blk * QB, is);")
QUNR = ("#pragma GCC unroll 16\n"
        "      for (int blk = 0; blk < NFULL; ++blk) fx_block<W, ND, QB, KB>(S, up, vp, blk * QB, is);")


def main():
    tmp = tempfile.mkdtemp(prefix="unroll-")
    fixed = open(os.path.join(KDIR, "fixed.hpp")).read()
    if fixed.count(QLOOP) != 1:
        sys.exit("fixed.hpp: the rolled q-block loop of contract_fx was not found exactly once")
    unr = fixed.replace(QLOOP, QUNR).replace("namespace mfg {", "namespace mfg_unr { using namespace mfg;")
    unr = unr.replace("#pragma once", "#pragma once\n#include \"fixed.hpp\"")
    open(os.path.join(tmp, "fixed_unrolled.hpp"), "w").write(unr)
    gen = emit.emit_direct(W, NQ, ND, QB, KB, False)
    name = emit.dname(W, NQ, ND, QB, KB, False)
    opaque_line = re.compile(r"int qfull = (\d+); MFG_OPAQUE\(qfull\);")
    if not opaque_line.search(gen):
        sys.exit("emit_direct no longer hides the trip count with MFG_OPAQUE; update this script")
    plain = opaque_line.sub(r"const int qfull = \1;", gen).replace(name, name + "_plain")
    tu = os.path.join(tmp, "unroll_tu.cpp")
    sig = "(const double* S, const double* u, double* v, int no, int ni)"
    lines = ['#include "fixed.hpp"', '#include "fixed_unrolled.hpp"', '#include "gen/gen_kernels.hpp"',
             "namespace mfg { namespace gen {", plain, "}}",
             '#define A extern "C" __attribute__((noinline))',
             "#if defined(__AVX512F__)",
             f"A void audit_tpl_rolled{sig} {{ mfg::contract_fx_s<{W}, {NQ}, {ND}, {QB}, {KB}, true>(S, u, v, no, 1); (void)ni; }}",
             f"A void audit_tpl_unrolled{sig} {{ mfg_unr::contract_fx_s<{W}, {NQ}, {ND}, {QB}, {KB}, true>(S, u, v, no, 1); (void)ni; }}",
             f"A void audit_gen_opaque{sig} {{ mfg::gen::{name}_s<true>(S, u, v, no, 1); (void)ni; }}",
             f"A void audit_gen_pragma_only{sig} {{ mfg::gen::{name}_plain_s<true>(S, u, v, no, 1); (void)ni; }}",
             "#endif"]
    open(tu, "w").write("\n".join(lines) + "\n")
    au.INCLUDES.insert(0, tmp)
    rows = []
    for cxx in au.COMPILERS:
        s_path = os.path.join(tmp, os.path.basename(cxx) + ".s")
        try:
            au.compile_asm(cxx, "skylake-avx512", s_path, tu)
        except RuntimeError as e:
            print(f"{cxx}: compile failed, skipped\n{str(e)[:400]}")
            continue
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        for fn, body in sorted(au.split_functions(open(s_path).read().splitlines()).items()):
            st, ld = au.count_spills(body)
            rows.append(dict(compiler=os.path.basename(cxx), compiler_version=ver, target="skylake-avx512",
                             variant=fn[len("audit_"):], kernel=f"direct W={W} NQ={NQ} ND={ND} q{QB}k{KB}",
                             spill_st=st, spill_ld=ld))
    if not rows:
        sys.exit("no compiler produced the four kernels")
    out = os.path.join(RES, "unroll_spills.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['compiler']:8} {r['variant']:16} spill stores {r['spill_st']:4}  spill loads {r['spill_ld']:4}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
