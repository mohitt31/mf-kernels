#!/usr/bin/env bash
#SBATCH -J mfg_trackj_clock
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -o logs/%x_%A_%a.out
# Track J, job 2: effective core clock of the full operator per variant (perf_clock.sh),
# for every build in CLOCK_BUILDS (AVX-512 vs AVX2-only code: Skylake-SP drops the
# clock for heavy AVX-512) and every compiler in $COMPILERS (default "clang gcc").
# Kernel-level clocks come from bench_quad in job 1 (no subtraction needed there).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. mfgen/slurm/trackj_lib.sh
tj_load_conf
tj_module "${MODULE_PERF:-}"
COMPILERS=${COMPILERS:-"clang gcc"}
VARIANTS=${VARIANTS:-"fx_t4q2k4 fx_eo4q2k2 mfgen_auto mfgen_gen"}
ALLOC=$(tj_alloc_id)
OUT=$(tj_results clock)
CPU0=$(tj_cores 1)
for comp in $COMPILERS; do
  CXX=$(tj_cxx_for "$comp")
  command -v "$CXX" >/dev/null 2>&1 || { tj_log "compiler $CXX ($comp) not found, skipping"; continue; }
  for build in $(echo "$CLOCK_BUILDS" | grep -o '\(^\| \)[a-z0-9_]*:' | tr -d ' :'); do
    flags=$(tj_build_flags "$build")
    B="$(tj_build_dir ${comp}_${build})"
    # shellcheck disable=SC2086
    tj_build_bench_op "$CXX" "$B/bench_op" $flags
    tj_export_row_env "$CXX" "$flags" "taskset -c $CPU0" "$ALLOC"
    bash mfgen/slurm/perf_clock.sh --bin "$B/bench_op" --out "$OUT/clock_${comp}_${build}_a${ALLOC}.csv" \
      --variants "$VARIANTS" --cpu "$CPU0" --build "$build" --compiler "$comp" \
      --reps-lo "${RLO:-3}" --reps-hi "${RHI:-23}" --repeat "${REPEAT:-3}"
  done
done
tj_log "done: $OUT"
tj_done
