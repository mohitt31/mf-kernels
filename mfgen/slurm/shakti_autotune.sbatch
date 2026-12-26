#!/bin/bash
# shakti_autotune.sbatch - review row 5: exhaustive autotuning baseline vs the model's picks.
# One exclusive Skylake node, one core. Times every fair candidate per shape (W = 4 and 8, p = 1..8),
# records tuning wall time, then re-times the autotuner's pick and the model's picks interleaved.
# Model picks come from results/compare_selection_dev.csv (made without timing), so they are fixed
# before this job runs.
#
#   sbatch --export=ALL,MFG_CC=gcc mfgen/slurm/shakti_autotune.sbatch      (or clang / icx)
#
#SBATCH -J mfgen-autotune
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail

ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/mfgen/slurm/shakti.conf"
MFG_CC="${MFG_CC:-gcc}"

module purge
case "$MFG_CC" in
  icx)   module load $SHAKTI_ICX_MODULE; CXX=icpx ;;
  clang) module load $SHAKTI_GCC_MODULE ${SHAKTI_CLANG_MODULE:-CHANGE_ME_clang_module}; CXX=clang++ ;;   # gcc module first: libstdc++ for clang
  *)     module load $SHAKTI_GCC_MODULE; CXX=g++ ;;
esac

cd "$ROOT"
mkdir -p logs mfgen/results/shakti build_shakti
BUILD="build_shakti/job_${SLURM_JOB_ID:-local}"; mkdir -p "$BUILD"
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/autotune_${MFG_CC}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
{ date; hostname; module list 2>&1; lscpu; $CXX --version; git rev-parse --short HEAD; } > "$OUT/env.txt" 2>&1
export MFG_GIT_SHA="$(git rev-parse --short=12 HEAD)" MFG_NODE="$(hostname)" MFG_ARCH="skylake_gold6148" \
       MFG_COMPILER="$($CXX --version | head -1 | tr ',' ' ')"   # provenance columns (provenance.hpp)

INC="-Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels"
$CXX -O3 -march=skylake-avx512 -mprefer-vector-width=512 -std=c++17 -DNDEBUG $INC \
    mfgen/bench/autotune.cpp -o "$BUILD/autotune_$MFG_CC"
"$BUILD/autotune_$MFG_CC" --check
PICKS=mfgen/results/compare_selection_dev.csv
# full-cost tuner (31 reps per candidate) and a cheap one (5 reps), same evaluation protocol
taskset -c 0 "$BUILD/autotune_$MFG_CC" --reps 31 --tune-reps 31 --picks "$PICKS" \
    --rules pick_v1,pick_v2_clang,pick_v2_g++,pick_FLOP,pick_FLOPfit --csv "$OUT/autotune_r31.csv" | tee "$OUT/autotune_r31.txt"
taskset -c 0 "$BUILD/autotune_$MFG_CC" --reps 31 --tune-reps 5 --picks "$PICKS" \
    --rules pick_v1,pick_v2_clang,pick_v2_g++,pick_FLOP,pick_FLOPfit --csv "$OUT/autotune_r5.csv" | tee "$OUT/autotune_r5.txt"
echo "done: $OUT"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
