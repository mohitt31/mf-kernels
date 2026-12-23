#!/bin/bash
# shakti_bench.sbatch - one exclusive Skylake node: microbench + kernel test + full-operator bench,
# for one compiler, with every row tagged for the hierarchical bootstrap (alloc_id = job id).
#
# Submit 3+ times (different nodes) per compiler to get allocation-level variance:
#   for c in gcc icx clang; do for r in 1 2 3; do sbatch --export=ALL,MFG_CC=$c mfgen/slurm/shakti_bench.sbatch; done; done
#
#SBATCH -J mfgen-p1
# partition: given on the command line by run_all_shakti.sh (-p from shakti.conf)
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail

# ---- edit after running shakti_env.sh
# all site values live in mfgen/slurm/shakti.conf (partition goes on the sbatch command line from run_all_shakti.sh)
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/mfgen/slurm/shakti.conf"
SHAKTI_MODULES_GCC="$SHAKTI_GCC_MODULE"; SHAKTI_MODULES_ICX="$SHAKTI_ICX_MODULE"
MFG_CC="${MFG_CC:-gcc}"

module purge
case "$MFG_CC" in
  icx)   module load $SHAKTI_MODULES_ICX; CXX=icpx ;;
  clang) module load $SHAKTI_GCC_MODULE $SHAKTI_CLANG_MODULE; CXX=clang++ ;;   # gcc module first: libstdc++ for clang
  gcc)   module load $SHAKTI_MODULES_GCC; CXX=g++ ;;
  *) echo "unknown MFG_CC=$MFG_CC (gcc, icx or clang)" >&2; exit 2 ;;
esac

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
mkdir -p logs mfgen/results/shakti build_shakti
# one build dir per job: the N allocations can run at the same time on a shared home file system
BUILD="build_shakti/job_${SLURM_JOB_ID:-local}"; mkdir -p "$BUILD"

export MFG_JOB_ID="${SLURM_JOB_ID:-local}"
export MFG_ALLOC_ID="${SLURM_JOB_ID:-0}"
export MFG_NODE="$(hostname)"
export MFG_GIT_SHA="$(git rev-parse --short HEAD)"
export MFG_ARCH="skylake_gold6148"
export MFG_COMPILER="$($CXX --version | head -1 | tr ',' ' ')"
export MFG_BINDING="core0_taskset"
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/${MFG_CC}_${MFG_JOB_ID}"
mkdir -p "$OUT"

{ date; hostname; module list 2>&1; lscpu; numactl -H; $CXX --version; } > "$OUT/env.txt" 2>&1

INC="-Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels"
FLAGS512="-O3 -march=skylake-avx512 -mprefer-vector-width=512 -std=c++17 -DNDEBUG"
export MFG_FLAGS="$FLAGS512"

# 1) static audit of what THIS compiler emits (count sheet + spills)
python3 mfgen/audit/audit.py --out "$OUT/audit.csv" --keep-asm "$OUT/asm" || true

# 2) microbenchmarks (clock, port/C1, stores, DSB, L2 bw) - pinned to one core.
#    run_all_shakti.sh runs these in their own job first (shakti_microbench.sbatch) and sets MFG_SKIP_MICROBENCH=1.
if [ "${MFG_SKIP_MICROBENCH:-0}" != 1 ]; then
python3 mfgen/microbench/gen_microbench.py > $BUILD/microbench_gen.cpp
$CXX -O2 -march=skylake-avx512 -std=c++17 $BUILD/microbench_gen.cpp -o $BUILD/microbench_$MFG_CC
taskset -c 0 $BUILD/microbench_$MFG_CC --reps 11 --csv "$OUT/microbench.csv"
if command -v perf >/dev/null; then   # clock cross-check with real core cycles
  perf stat -e cycles,ref-cycles,instructions -x, -o "$OUT/perf_microbench.txt" \
    taskset -c 0 $BUILD/microbench_$MFG_CC --reps 3 > /dev/null || true
fi
fi

# 3) 1D kernel correctness + in-cache throughput (AVX2 vs AVX-512 seeds vs mf-kernels)
$CXX $FLAGS512 $INC mfgen/kernels/test_tiled.cpp -o $BUILD/test_tiled_$MFG_CC
taskset -c 0 $BUILD/test_tiled_$MFG_CC --reps 31 --csv "$OUT/tiled.csv"

# 3b) Claim C1 at kernel level: within-element contiguous-axis contraction, broadcast-load vs forced permute
$CXX $FLAGS512 -Imfgen/kernels mfgen/kernels/within_bench.cpp -o $BUILD/within_$MFG_CC
taskset -c 0 $BUILD/within_$MFG_CC --reps 31 --csv "$OUT/within.csv"

# 3c) Claim C1 end to end: BP1 operator in CROSS vs WITHIN layout (p=1..8 and the p=9..15 extension).
#     Compare with the frozen model-v1 predictions (results/frozen_pred_skylake_v1.txt, sha256 recorded).
$CXX $FLAGS512 -Imfgen/kernels mfgen/kernels/layout_bench.cpp -o $BUILD/layout_$MFG_CC
taskset -c 0 $BUILD/layout_$MFG_CC --reps 31 --csv "$OUT/layout.csv"
$CXX $FLAGS512 -DMFG_LAYOUT_EXT -Imfgen/kernels mfgen/kernels/layout_bench.cpp -o $BUILD/layout_ext_$MFG_CC
taskset -c 0 $BUILD/layout_ext_$MFG_CC --reps 15 --csv "$OUT/layout_ext.csv"

# 4) full BP1/BP3 operator, every rep as a row (section 6.6 schema).
#    mfgen_auto uses kernels/mfgen_auto_W4.hpp, generated from machines/skylake_gold6148.yaml
#    (committed before any Shakti run; regenerate only after P1 microbench fills the machine file).
$CXX $FLAGS512 $INC mfgen/bench/bench_op.cpp -o $BUILD/bench_op_$MFG_CC
taskset -c 0 $BUILD/bench_op_$MFG_CC --target 2000000 --reps 31 --csv "$OUT/bench_op.csv"
# 4b) same, line-contiguous gather/scatter, and the element op alone (G/G^T share), best variants only
taskset -c 0 $BUILD/bench_op_$MFG_CC --variant fx_t4q2k4,fx_eo4q2k2,mfgen_auto --gs line --target 2000000 --reps 31 --csv "$OUT/bench_op_gsline.csv"
MFG_SKIP_GS=1 taskset -c 0 $BUILD/bench_op_$MFG_CC --variant fx_t4q2k4,fx_eo4q2k2 --no-check --target 2000000 --reps 31 --csv "$OUT/bench_op_nogs.csv"

# publish bench_op for the baselines job (atomic replace; several allocations may finish together)
cp "$BUILD/bench_op_$MFG_CC" "build_shakti/.bench_op_$MFG_CC.$$" && mv -f "build_shakti/.bench_op_$MFG_CC.$$" "build_shakti/bench_op_$MFG_CC"
echo "done -> $OUT"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
