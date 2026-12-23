#!/usr/bin/env bash
# run_dryrun.sh - dry run of every Track J script on a laptop or VM (no Shakti, no timings
# that mean anything). Uses stand-ins: mock_bench_op.py for bench_op, mock_perf.sh for
# perf, stub/fixed.hpp for the mf-gen kernels in bench_quad. Checks that every script runs,
# every CSV is written and the analysis scripts read them.
#   bash mfgen/tests/trackj/run_dryrun.sh            (from the repository root)
# Leaves its output in results_trackj_dryrun/ and build_trackj/ (delete both afterwards).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
printf '#!/bin/sh\nexec python3 %s "$@"\n' "$ROOT/mfgen/tests/trackj/mock_bench_op.py" > "$T/bench_op"
chmod +x "$T/bench_op"
export TJ_DRYRUN_BENCH_OP=$T/bench_op PERF=$ROOT/mfgen/tests/trackj/mock_perf.sh NOMINAL_GHZ=2.4
export MFGQ_KERNEL_INC=$ROOT/mfgen/tests/trackj/stub
rm -rf results_trackj results_trackj_dryrun
fail=0
step() { echo "== $*"; }
check() { if [ -s "$1" ]; then echo "   ok: $1"; else echo "   MISSING: $1"; fail=1; fi; }

step "bench (clang + gcc, bench_op stand-in, bench_quad on the stub kernels)"
COMPILERS="clang gcc" REPS=2 TARGET=3000 QUAD_REPS=2 FLAGS=-march=native \
  bash mfgen/slurm/shakti_trackj_bench.sbatch > "$T/bench.log" 2>&1 || { cat "$T/bench.log"; fail=1; }
check results_trackj/bench/bench_op_clang_a0.csv
check results_trackj/bench/bench_quad_W4_q1_gcc_a0.csv
grep -h "entries" results_trackj/bench/bench_quad_*.log | sort | uniq -c

step "clock (perf difference method, mock perf: eff_ghz must read 2.0)"
COMPILERS=gcc VARIANTS=fx_eo4q2k2 RLO=1 RHI=60 REPEAT=1 bash mfgen/slurm/shakti_trackj_clock.sbatch > "$T/clock.log" 2>&1 || { cat "$T/clock.log"; fail=1; }
check results_trackj/clock/clock_gcc_avx512_a0.csv
awk -F, 'NR>1 && $18!="" {print "   eff_ghz", $18, "lic2_frac", $21}' results_trackj/clock/clock_gcc_avx512_a0.csv | head -2

step "scale (rate mode 1, 2, 4 copies)"
NCOPIES="1 2 4" REPS=2 TARGET=3000 bash mfgen/slurm/shakti_trackj_scale.sbatch > "$T/scale.log" 2>&1 || { cat "$T/scale.log"; fail=1; }
python3 mfgen/bench/scale_summary.py results_trackj/scale --out "$T/scale.csv" | tail -2

step "gather/scatter (bench_gs real, in situ with stand-ins)"
REPS=2 TARGET=3000 PLIST=2 VARIANTS=fx_t4q2k4 FLAGS=-march=native bash mfgen/slurm/shakti_trackj_gs.sbatch > "$T/gs.log" 2>&1 || { cat "$T/gs.log"; fail=1; }
check results_trackj/gs/bench_gs_clang_a0.csv
check results_trackj/gs/insitu_clang_a0.csv

step "min / median / max"
python3 mfgen/bench/stats_mmm.py "results_trackj/bench/*.csv" --out "$T/mmm.csv" | grep -E "^==|wrote"

step "frozen prediction (real model v1, into a temp folder) + regret on the stand-in timings"
python3 mfgen/gen/freeze_quad.py --machine skylake_gold6148 --outdir "$T/frozen" > "$T/freeze.log"; head -1 "$T/freeze.log"
python3 mfgen/bench/quad/quad_regret.py "results_trackj/bench/bench_quad_*_gcc_a0.csv" --compiler g++ \
  --frozen "$T/frozen/frozen_pred_quad_skylake_gold6148_v1.csv" | grep -E "verified|points|rule=all" | head -8

mv results_trackj results_trackj_dryrun
if [ $fail = 0 ]; then echo "DRY RUN PASSED (output in results_trackj_dryrun/; numbers are stand-ins, never results)"; else echo "DRY RUN FAILED"; fi
exit $fail
