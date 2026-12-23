#!/usr/bin/env bash
#SBATCH -J mfg_trackj_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -o logs/%x_%A_%a.out
# Track J, job 1 (one allocation; submit_trackj.sh submits NALLOC of them as an array):
# per compiler in $COMPILERS (default "clang"; the existing shakti_bench.sbatch already
# covers gcc and icx, add them here only if you want everything from one script):
#   - build bench_op (full BP1/BP3 operator, all variants) and run it pinned to core 0
#   - build bench_quad for all (W, quadrature rule) tables and run it (kernel level,
#     three rules, per-kernel cycles/ref-cycles + Skylake license counters)
#   - optional: static audit with this compiler (RUN_AUDIT=1), which model v2's clang
#     calibration needs from the real Skylake toolchain
# Builds use -march=skylake-avx512 (bench_quad needs it for the W = 8 tables).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. mfgen/slurm/trackj_lib.sh
tj_load_conf
COMPILERS=${COMPILERS:-clang}
FLAGS=${FLAGS:-"-march=skylake-avx512"}
REPS=${REPS:-21}
TARGET=${TARGET:-2000000}
ALLOC=$(tj_alloc_id)
OUT=$(tj_results bench)
tj_module "${MODULE_PYTHON:-}"
CPU0=$(tj_cores 1)
for comp in $COMPILERS; do
  CXX=$(tj_cxx_for "$comp")
  command -v "$CXX" >/dev/null 2>&1 || { tj_log "compiler $CXX ($comp) not found, skipping"; continue; }
  B="$(tj_build_dir ${comp}_bench)"
  tj_log "[$comp] building bench_op with $CXX $FLAGS"
  # shellcheck disable=SC2086
  tj_build_bench_op "$CXX" "$B/bench_op" $FLAGS
  tj_export_row_env "$CXX" "$FLAGS" "taskset -c $CPU0" "$ALLOC"
  tj_log "[$comp] bench_op alloc $ALLOC"
  taskset -c "$CPU0" "$B/bench_op" --reps "$REPS" --target "$TARGET" --csv "$OUT/bench_op_${comp}_a${ALLOC}.csv" \
    > "$OUT/bench_op_${comp}_a${ALLOC}.log"
  grep -q WRONG "$OUT/bench_op_${comp}_a${ALLOC}.log" && tj_log "WARNING: bench_op reported WRONG results ($comp)"

  tj_log "[$comp] building bench_quad tables"
  # shellcheck disable=SC2086
  bash mfgen/bench/quad/build_quad.sh "$CXX" "$B/quad" $FLAGS | tee "$OUT/build_quad_${comp}_a${ALLOC}.log"
  export MFG_PERF_RAW=${MFG_PERF_RAW:-skx}
  export MFG_NOMINAL_GHZ=${NOMINAL_GHZ:-$(tj_nominal_ghz)}
  for bq in "$B"/quad/bench_quad_W*_q*; do
    [ -x "$bq" ] || continue
    name=$(basename "$bq")
    taskset -c "$CPU0" "$bq" --reps "${QUAD_REPS:-11}" --csv "$OUT/${name}_${comp}_a${ALLOC}.csv" \
      > "$OUT/${name}_${comp}_a${ALLOC}.log" || tj_log "WARNING: $name reported wrong kernels ($comp), see its log"
  done
  if [ "${RUN_AUDIT:-0}" = 1 ] && [ -f mfgen/audit/audit.py ]; then
    tj_log "[$comp] static audit"
    python3 mfgen/audit/audit.py --out "$OUT/audit_${comp}.csv" --keep-asm "$OUT/asm_${comp}" || tj_log "audit failed ($comp)"
  fi
done
tj_log "done: $OUT"
tj_done
