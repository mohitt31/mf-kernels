#!/usr/bin/env bash
#SBATCH -J mfg_trackj_gs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -o logs/%x_%A_%a.out
# Track J, job 4: hardware counters for gather/scatter.
#  (a) bench_gs: gather and scatter alone (idx and line modes, W = 8 batches), with
#      in-process counters: generic L1D/LLC/dTLB read misses + Skylake-SP
#      MEM_LOAD_RETIRED.{L1,L2,L3}_MISS, DTLB walks, L3-miss stall cycles (MFG_PERF_RAW=skx_mem)
#  (b) in situ: perf stat on bench_op with and without MFG_SKIP_GS=1 (the existing
#      diagnostic switch that drops gather/scatter); the difference is the share of
#      cycles, instructions and misses that gather/scatter costs inside the operator.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. mfgen/slurm/trackj_lib.sh
tj_load_conf
tj_module "${MODULE_PERF:-}"
COMP=${COMPILER:-clang}
FLAGS=${FLAGS:-"-march=skylake-avx512"}
ALLOC=$(tj_alloc_id)
OUT=$(tj_results gs)
CXX=$(tj_cxx_for "$COMP")
CPU0=$(tj_cores 1)
B="$(tj_build_dir ${COMP}_gs)"
mkdir -p "$B"
# shellcheck disable=SC2086
"$CXX" -O3 -std=c++17 $FLAGS mfgen/bench/bench_gs.cpp -o "$B/bench_gs"
tj_export_row_env "$CXX" "$FLAGS" "taskset -c $CPU0" "$ALLOC"
MFG_PERF_RAW=${MFG_PERF_RAW:-skx_mem} taskset -c "$CPU0" "$B/bench_gs" --W 8 --reps "${REPS:-11}" \
  --csv "$OUT/bench_gs_${COMP}_a${ALLOC}.csv" > "$OUT/bench_gs_${COMP}_a${ALLOC}.log"

# (b) in situ difference with perf stat
if command -v "$PERF" >/dev/null 2>&1; then
  BO="$(tj_build_dir ${COMP}_bench/bench_op)"
  # shellcheck disable=SC2086
  [ -x "$BO" ] || tj_build_bench_op "$CXX" "$BO" $FLAGS
  EV=$(tj_perf_usable_events cycles instructions L1-dcache-load-misses LLC-load-misses dTLB-load-misses \
       mem_load_retired.l1_miss mem_load_retired.l2_miss mem_load_retired.l3_miss cycle_activity.stalls_l3_miss)
  CSV="$OUT/insitu_${COMP}_a${ALLOC}.csv"
  echo "op,p,variant,skip_gs,event,count" > "$CSV"
  for op in bp1 bp3; do
    for p in ${PLIST:-2 4 6 8}; do
      for v in naive ${VARIANTS:-fx_t4q2k4 fx_eo4q2k2 mfgen_gen}; do   # naive alone first: bench_op always runs it too
        for skip in 0 1; do
          pf="$OUT/.perf_$$.txt"
          if [ "$skip" = 1 ]; then export MFG_SKIP_GS=1; else unset MFG_SKIP_GS; fi
          "$PERF" stat -x, -o "$pf" -e "$EV" -- taskset -c "$CPU0" "$BO" --op "$op" --pmin "$p" --pmax "$p" \
            --variant "$v" --reps "${REPS:-11}" --no-check --target "${TARGET:-2000000}" > /dev/null
          awk -F, -v op="$op" -v p="$p" -v v="$v" -v s="$skip" '$1 ~ /^[0-9.]+$/ {ev=$3; sub(/:.*/,"",ev); print op","p","v","s","ev","$1}' "$pf" >> "$CSV"
          rm -f "$pf"
        done
      done
    done
  done
  unset MFG_SKIP_GS
  tj_log "in-situ counters: $CSV (gs(V) = [full(V) - skip(V)] - [full(naive) - skip(naive)], see README)"
else
  tj_log "perf not available: in-situ part skipped (bench_gs counters still recorded)"
fi
tj_log "done: $OUT"
tj_done
