#!/usr/bin/env bash
#SBATCH -J mfg_trackj_scale
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -o logs/%x_%A_%a.out
# Track J, job 3: multicore runs (1, 10, 20 and 40 cores) in rate mode: N pinned copies
# of the single-core operator, one per physical core, all started together. 20 copies
# fill one Gold 6148 socket (shared L3 and 6 memory channels), 40 fill the node. This is
# the throughput question reviewer R2 asked (finding 26): where does the operator stop
# being core bound and become memory bound? Compare against shakti_stream.sbatch.
# Placement: compact (socket 0 first) by default; PLACEMENT=spread alternates sockets.
# Every copy writes its own CSV under scale/ncopies_<N>/; scale_summary.py sums them.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. mfgen/slurm/trackj_lib.sh
tj_load_conf
COMP=${COMPILER:-clang}
FLAGS=${FLAGS:-"-march=skylake-avx512"}
NCOPIES=${NCOPIES:-"1 10 20 40"}
PLACEMENT=${PLACEMENT:-compact}
VARIANTS=${VARIANTS:-"fx_t4q2k4,fx_eo4q2k2,mfgen_gen"}
REPS=${REPS:-11}
TARGET=${TARGET:-2000000}
ALLOC=$(tj_alloc_id)
OUT=$(tj_results scale)
CXX=$(tj_cxx_for "$COMP")
B="$(tj_build_dir ${COMP}_bench)"
[ -x "$B/bench_op" ] || { # shellcheck disable=SC2086
  tj_build_bench_op "$CXX" "$B/bench_op" $FLAGS; }
NPHYS=$(tj_core_table | wc -l)
for n in $NCOPIES; do
  if [ "$n" -gt "$NPHYS" ]; then tj_log "skip $n copies: only $NPHYS physical cores"; continue; fi
  d="$OUT/ncopies_${n}/${PLACEMENT}_a${ALLOC}"
  mkdir -p "$d"
  cores=$(tj_cores "$n" "$PLACEMENT")
  tj_log "$n copies on cores: $cores"
  k=0
  for c in $cores; do
    tj_export_row_env "$CXX" "$FLAGS" "rate:$n:$PLACEMENT:core$c" "$ALLOC"
    # the variant list goes as one --variant string: bench_op keeps every listed name
    taskset -c "$c" "$B/bench_op" --reps "$REPS" --target "$TARGET" --no-check --variant "$VARIANTS" \
      --csv "$d/copy_${k}.csv" > "$d/copy_${k}.log" 2>&1 &
    k=$((k + 1))
  done
  wait
done
tj_log "done: $OUT  (python3 mfgen/bench/scale_summary.py $OUT)"
tj_done
