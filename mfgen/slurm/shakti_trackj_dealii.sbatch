#!/usr/bin/env bash
#SBATCH -J mfg_trackj_dealii
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -o logs/%x_%A_%a.out
# Track J, job 5: deal.II matrix-free baseline (BP1/BP3, p = 1..8, n_q = p+1, p+2, p+3).
# The first allocation to run builds deal.II (pinned tag, on the compute node so that
# -march=native means skylake-avx512; about an hour with 40 cores) unless
# $DEALII_PREFIX/install already exists. Later allocations reuse it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. mfgen/slurm/trackj_lib.sh
tj_load_conf
tj_module "${MODULE_CMAKE:-}"
COMP=${COMPILER:-gcc}
CXX=$(tj_cxx_for "$COMP")
DEALII_PREFIX=${DEALII_PREFIX:-$TJ_ROOT/build_trackj/dealii_${COMP}}
ALLOC=$(tj_alloc_id)
OUT=$(tj_results dealii)
CPU0=$(tj_cores 1)
LOCK="$DEALII_PREFIX.lock"
mkdir -p "$(dirname "$DEALII_PREFIX")"
(
  flock 9
  if [ ! -f "$DEALII_PREFIX/dealii_build_info.txt" ]; then
    tj_log "building deal.II into $DEALII_PREFIX"
    CXX=$CXX JOBS=${SLURM_CPUS_PER_TASK:-40} DEALII_MARCH=${DEALII_MARCH:-skylake-avx512} \
      bash mfgen/baselines/dealii/build_dealii.sh "$DEALII_PREFIX" > "$OUT/dealii_build.log" 2>&1
  fi
) 9> "$LOCK"
cp "$DEALII_PREFIX/dealii_build_info.txt" "$OUT/" 2>/dev/null || true
BD="$(tj_build_dir dealii_bp_${COMP})"
if [ ! -x "$BD/dealii_bp" ]; then
  cmake -S mfgen/baselines/dealii -B "$BD" -DDEAL_II_DIR="$DEALII_PREFIX/install" -DCMAKE_CXX_COMPILER="$CXX" > "$OUT/dealii_bp_build.log"
  cmake --build "$BD" -j "${SLURM_CPUS_PER_TASK:-8}" >> "$OUT/dealii_bp_build.log"
fi
tj_export_row_env "$CXX" "deal.II $(sed -n 's/^tag=//p' "$DEALII_PREFIX/dealii_build_info.txt" 2>/dev/null) -march=skylake-avx512" "taskset -c $CPU0" "$ALLOC"
taskset -c "$CPU0" "$BD/dealii_bp" --nq-offset "${NQ_OFFSETS:-1,2,3}" --reps "${REPS:-21}" --target "${TARGET:-2000000}" \
  --csv "$OUT/dealii_${COMP}_a${ALLOC}.csv" | tee "$OUT/dealii_${COMP}_a${ALLOC}.log"
grep -q WRONG "$OUT/dealii_${COMP}_a${ALLOC}.log" && tj_log "WARNING: deal.II invariant check failed somewhere"
tj_log "done: $OUT"
tj_done
