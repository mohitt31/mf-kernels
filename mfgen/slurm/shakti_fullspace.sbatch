#!/bin/bash
# shakti_fullspace.sbatch - full-candidate-space kernel benchmark (Track Q).
# One exclusive Skylake node, one core. Times every tile gen/mfgen.py candidates() can pick
# (25 for AVX2 W = 4, 37 for AVX-512 W = 8, from machines/skylake_gold6148.yaml) on all 16 shapes
# x (values, derivatives) = 32 points per width, in two geometries: the fair x pass
# (n_out = n_q n_d, n_in = 1) and the three real BP1/BP3 operator passes. One CSV row per
# (geometry, W, shape, kind, candidate): 2 x (800 + 1184) = 3968 rows. Correctness of every
# entry against the scalar reference runs first; the job stops on any WRONG.
#
#   sbatch --export=ALL,MFG_CC=gcc mfgen/slurm/shakti_fullspace.sbatch      (or clang / icx)
#   FS_REPS (default 15), FS_GEOM (default both)
#   FS_NOSPLIT (default 1): also time the x geometry with a build at -DMFG_MIN_CHAINS=1 (no
#   partial-sum splitting of leftover blocks), fullspace_nosplit.csv: measures Track Q's chain fix,
#   which the static audit (results/trackQ_static.md) does not predict to help.
#
#SBATCH -J mfgen-fullspace
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH -t 03:30:00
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
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/fullspace_${MFG_CC}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
{ date; hostname; module list 2>&1; lscpu; $CXX --version; git rev-parse --short HEAD; } > "$OUT/env.txt" 2>&1
export MFG_GIT_SHA="$(git rev-parse --short=12 HEAD)" MFG_NODE="$(hostname)" MFG_ARCH="skylake_gold6148" \
       MFG_COMPILER="$($CXX --version | head -1 | tr ',' ' ')"   # provenance columns (provenance.hpp)

# tables from the frozen Skylake machine file; flags as every other Skylake kernel job
bash mfgen/bench/fullspace/build_fullspace.sh "$CXX" "$BUILD/fullspace_$MFG_CC" \
    -march=skylake-avx512 -mprefer-vector-width=512 -DNDEBUG > "$OUT/build.log" 2>&1
"$BUILD/fullspace_$MFG_CC" --check | tee "$OUT/check.txt"
taskset -c 0 "$BUILD/fullspace_$MFG_CC" --geom "${FS_GEOM:-both}" --reps "${FS_REPS:-15}" \
    --csv "$OUT/fullspace.csv" | tee "$OUT/fullspace.txt"
if [ "${FS_NOSPLIT:-1}" = 1 ]; then
  bash mfgen/bench/fullspace/build_fullspace.sh "$CXX" "$BUILD/fullspace_nosplit_$MFG_CC" \
      -march=skylake-avx512 -mprefer-vector-width=512 -DNDEBUG -DMFG_MIN_CHAINS=1 > "$OUT/build_nosplit.log" 2>&1
  "$BUILD/fullspace_nosplit_$MFG_CC" --check | tee "$OUT/check_nosplit.txt"
  taskset -c 0 "$BUILD/fullspace_nosplit_$MFG_CC" --geom x --reps "${FS_REPS:-15}" \
      --csv "$OUT/fullspace_nosplit.csv" | tee "$OUT/fullspace_nosplit.txt"
fi
echo "done: $OUT"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
