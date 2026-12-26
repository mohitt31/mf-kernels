#!/bin/bash
# shakti_cg.sbatch - track M: end-to-end BP3 conjugate-gradient solve (bench/cg_bp3.cpp) with the
# naive reference, the fair direct and even-odd kernels and the mf-gen dispatch table (model v2).
# One exclusive Skylake node, one pinned core: CG iterations, nodal error against the manufactured
# solution, and seconds per CG iteration (operator apply + vector updates) at p = 1..8, ~2M dofs.
# The run stops with a non-zero exit if a variant does not converge or differs from the naive solution.
#
#   sbatch --export=ALL,MFG_CC=gcc mfgen/slurm/shakti_cg.sbatch      (or clang / icx)
#
#SBATCH -J mfgen-cg
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH -t 02:00:00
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
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/cg_${MFG_CC}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
{ date; hostname; module list 2>&1; lscpu; $CXX --version; git rev-parse --short HEAD; } > "$OUT/env.txt" 2>&1
export MFG_GIT_SHA="$(git rev-parse --short=12 HEAD)" MFG_NODE="$(hostname)" MFG_ARCH="skylake_gold6148" \
       MFG_COMPILER="$($CXX --version | head -1 | tr ',' ' ')"   # provenance columns (provenance.hpp)

INC="-Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels -Imfgen/kernels/gen"
$CXX -O3 -march=skylake-avx512 -std=c++17 -DNDEBUG $INC mfgen/bench/cg_bp3.cpp -o "$BUILD/cg_bp3_$MFG_CC"
# correctness first: fixed small mesh, error must fall with p, every variant equal to naive
"$BUILD/cg_bp3_$MFG_CC" --n 4 --pmax 6 | tee "$OUT/cg_check.txt"
# the measured run
taskset -c 0 "$BUILD/cg_bp3_$MFG_CC" --target 2000000 --csv "$OUT/cg_bp3.csv" | tee "$OUT/cg_bp3.txt"
touch "${MFG_MARKER:-/dev/null}" 2>/dev/null || true
echo "done: $OUT"
