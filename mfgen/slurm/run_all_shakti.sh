#!/bin/bash
# run_all_shakti.sh - the whole PARAM Shakti campaign in one command (run on the LOGIN node, from the repo).
#
#   bash mfgen/slurm/run_all_shakti.sh             # submit everything (or resume)
#   bash mfgen/slurm/run_all_shakti.sh --status    # show what is done / queued / missing
#   bash mfgen/slurm/run_all_shakti.sh --dry-run   # print the sbatch commands, submit nothing
#   RUN_TAG=2027-01-10 bash mfgen/slurm/run_all_shakti.sh   # resume a campaign started on another day
#
# Pipeline (all jobs are separate SLURM allocations, chained with --dependency):
#   calibrate (compile-only audit for model v2 + frozen v2 picks, no dependency; all timing waits for it)
#   microbench ──afterok──> stream ──afterok──> bench <c> x N_ALLOC for c in COMPILERS (gcc icx clang)
#                                         bench gcc #1 ──afterok──> baselines x N_ALLOC_BASELINES
#   calibrate, microbench, stream ──afterok──> autotune <c>, cg <c>, fullspace <c> (full candidate space, track Q)
#   Track J (TRACKJ_STEPS, after stream): tj_bench / tj_clock / tj_scale / tj_gs x N_ALLOC,
#             tj_dealii_1 ──afterok──> tj_dealii_2 ... (the first one builds deal.II)
#   analysis (afterany of everything above): measured machine file + frozen-prediction VERDICT.txt,
#             Track J tables (min/median/max, quadrature regret vs the frozen picks, scaling)
#
# Idempotent / resumable: every step has a name; a finished step leaves a marker
#   results/shakti/<RUN_TAG>/.done_<step>
# and a submitted step is recorded in results/shakti/<RUN_TAG>/jobs.tsv. On a re-run, a step is
#   skipped if its marker exists, re-used (as a dependency) if its job is still pending/running,
#   and resubmitted otherwise (failed, cancelled, timed out). The analysis job is always resubmitted
#   if its marker is missing, so a resume ends with a fresh verdict.
# Everything (driver log, job logs, CSVs, verdict) goes to mfgen/results/shakti/<RUN_TAG>/.
set -euo pipefail

MODE=submit
for a in "$@"; do
  case "$a" in
    --dry-run) MODE=dry ;;
    --status)  MODE=status ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CONF="${MFG_CONF:-mfgen/slurm/shakti.conf}"   # MFG_CONF: only for testing the driver
# shellcheck source=shakti.conf
source "$CONF"

RUN_TAG="${RUN_TAG:-$(date +%F)}"
RUN="mfgen/results/shakti/$RUN_TAG"
mkdir -p "$RUN/logs"
LOG="$RUN/driver.log"
JOBS="$RUN/jobs.tsv"
touch "$JOBS"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# ---------------------------------------------------------------- checks (login node)
if [ "$MODE" != status ]; then
  if grep -q '^[A-Z_]*="CHANGE_ME' "$CONF"; then
    if [ "$MODE" = dry ]; then log "WARNING: $CONF still has CHANGE_ME values (ok for --dry-run)"
    else echo "fill the CHANGE_ME values in $CONF first (see SHAKTI_DAY1.md, step 3)" >&2; exit 1; fi
  fi
  for s in mfgen/slurm/shakti_microbench.sbatch mfgen/slurm/shakti_stream.sbatch mfgen/slurm/shakti_bench.sbatch \
           mfgen/baselines/shakti_baselines.sbatch mfgen/slurm/shakti_analysis.sbatch mfgen/slurm/shakti_calibrate.sbatch \
           mfgen/slurm/shakti_fullspace.sbatch; do
    [ -f "$s" ] || { echo "missing $s" >&2; exit 1; }
  done
  for t in ${TRACKJ_STEPS:-}; do [ -f "mfgen/slurm/shakti_trackj_$t.sbatch" ] || { echo "missing mfgen/slurm/shakti_trackj_$t.sbatch" >&2; exit 1; }; done
  if [[ " ${TRACKJ_STEPS:-} " == *" bench "* ]] && ! ls mfgen/results/frozen_pred_quad_skylake_gold6148_v1.csv >/dev/null 2>&1; then
    echo "Track J bench needs the frozen quadrature predictions first: python3 mfgen/gen/freeze_quad.py (see SHAKTI_DAY1.md)" >&2; exit 1
  fi
  if [ -n "$(git status --porcelain --untracked-files=no -- mfgen kernels include 2>/dev/null)" ]; then
    log "WARNING: uncommitted changes under mfgen/ kernels/ include/ - results will record a dirty git SHA"
  fi
fi

# ---------------------------------------------------------------- helpers
SB_COMMON=(-p "$SHAKTI_PARTITION")
[ -n "${SHAKTI_ACCOUNT:-}" ] && SB_COMMON+=(-A "$SHAKTI_ACCOUNT")
[ -n "${SHAKTI_QOS:-}" ] && SB_COMMON+=(--qos "$SHAKTI_QOS")

recorded_id() { awk -F'\t' -v s="$1" '$1==s{id=$2} END{print id}' "$JOBS"; }
job_alive() {   # pending / running / configuring -> 0
  local st; st="$(squeue -h -j "$1" -o %T 2>/dev/null || true)"
  case "$st" in PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED) return 0 ;; *) return 1 ;; esac
}
DRY_N=900000

# submit STEP DEP_SPEC SCRIPT EXTRA_EXPORTS [extra sbatch args...]; sets $ID ("" if already done)
submit() {
  local step="$1" dep="$2" script="$3" xexp="$4"; shift 4
  ID=""
  if [ -f "$RUN/.done_$step" ]; then log "skip   $step (done)"; return 0; fi
  local old; old="$(recorded_id "$step")"
  if [ -n "$old" ] && [ "$MODE" != dry ] && job_alive "$old"; then
    ID="$old"; log "reuse  $step job $old (still queued/running)"; return 0
  fi
  [ -n "$old" ] && log "resub  $step (previous job $old did not finish)"
  local args=("${SB_COMMON[@]}" -J "mfg-$step" -o "$RUN/logs/%x-%j.out"
              --export="ALL,MFG_OUTROOT=$RUN,MFG_MARKER=$ROOT/$RUN/.done_$step${xexp:+,$xexp}" "$@")
  [ -n "$dep" ] && args+=(--dependency="$dep")
  if [ "$MODE" = dry ]; then
    DRY_N=$((DRY_N + 1)); ID="$DRY_N"
    log "DRY    sbatch ${args[*]} $script   -> $ID"
  else
    ID="$(sbatch --parsable "${args[@]}" "$script" | cut -d';' -f1)"
    [[ "$ID" =~ ^[0-9]+$ ]] || { log "sbatch failed for $step: $ID"; exit 1; }
    printf '%s\t%s\t%s\n' "$step" "$ID" "$(date '+%F %T')" >> "$JOBS"
    log "submit $step -> job $ID ${dep:+(dep $dep)}"
  fi
}
dep_ok() {   # afterok:<ids that are still pending>; done steps impose no dependency
  local ids=() i; for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done
  [ ${#ids[@]} -eq 0 ] && return 0
  local IFS=:; echo "afterok:${ids[*]}"
}
dep_any() { local ids=() i; for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done
  [ ${#ids[@]} -eq 0 ] && return 0; local IFS=:; echo "afterany:${ids[*]}"; }

# ---------------------------------------------------------------- status
if [ "$MODE" = status ]; then
  steps=(); [ "${RUN_CALIBRATE:-1}" = 1 ] && steps+=(calibrate)
  steps+=(microbench stream); for c in $COMPILERS; do for r in $(seq 1 "$N_ALLOC"); do steps+=("bench_${c}_$r"); done; done
  if [ "$RUN_BASELINES" = 1 ]; then for r in $(seq 1 "$N_ALLOC_BASELINES"); do steps+=("baselines_$r"); done; fi
  for t in ${TRACKJ_STEPS:-}; do for r in $(seq 1 "$N_ALLOC"); do steps+=("tj_${t}_$r"); done; done
  [ "${RUN_AUTOTUNE:-1}" = 1 ] && for c in $COMPILERS; do steps+=("autotune_$c"); done
  [ "${RUN_CG:-1}" = 1 ] && for c in $COMPILERS; do steps+=("cg_$c"); done
  [ "${RUN_FULLSPACE:-1}" = 1 ] && for c in $COMPILERS; do steps+=("fullspace_$c"); done
  steps+=(analysis)
  printf '%-16s %-10s %s\n' STEP JOB STATE
  for s in "${steps[@]}"; do
    id="$(recorded_id "$s")"; st="-"
    if [ -f "$RUN/.done_$s" ]; then st=DONE
    elif [ -n "$id" ]; then st="$(squeue -h -j "$id" -o %T 2>/dev/null || true)"; st="${st:-FINISHED-NO-MARKER (failed?)}"; fi
    printf '%-16s %-10s %s\n' "$s" "${id:--}" "$st"
  done
  [ -f "$RUN/VERDICT.txt" ] && echo && echo "verdict: $RUN/VERDICT.txt"
  exit 0
fi

log "=== run_all_shakti.sh mode=$MODE run=$RUN git=$(git rev-parse --short HEAD) N_ALLOC=$N_ALLOC compilers=[$COMPILERS]"

# ---------------------------------------------------------------- login-node prep (compute nodes may have no internet)
if [ ! -f build_shakti/stream.c ]; then
  mkdir -p build_shakti
  if [ "$MODE" = dry ]; then log "DRY    would fetch stream.c to build_shakti/"
  else curl -fsSL https://www.cs.virginia.edu/stream/FTP/Code/stream.c -o build_shakti/stream.c \
         && log "fetched stream.c" || log "WARNING: could not fetch stream.c; copy it to build_shakti/stream.c"; fi
fi
if [ "$RUN_BASELINES" = 1 ] && [ ! -x "$HOME/mfgen-ext/gcc/bp_baseline" ]; then
  log "WARNING: $HOME/mfgen-ext/gcc/bp_baseline missing -> baselines job will fail fast."
  log "         build it once on the login node: bash mfgen/baselines/shakti_build_baselines.sh   (or set RUN_BASELINES=0)"
fi

# ---------------------------------------------------------------- the chain
CAL=""
if [ "${RUN_CALIBRATE:-1}" = 1 ]; then submit calibrate "" mfgen/slurm/shakti_calibrate.sbatch ""; CAL="$ID"; fi
# every timing job waits for the compile-only calibrate job, which freezes model v2's picks (track N)
submit microbench "$(dep_ok "${CAL:-}")" mfgen/slurm/shakti_microbench.sbatch "";            MB="$ID"
submit stream "$(dep_ok "$MB")" mfgen/slurm/shakti_stream.sbatch "";      ST="$ID"

ALL=("$CAL" "$MB" "$ST"); FIRST_GCC=""
for c in $COMPILERS; do
  for r in $(seq 1 "$N_ALLOC"); do
    submit "bench_${c}_$r" "$(dep_ok "$MB" "$ST")" mfgen/slurm/shakti_bench.sbatch \
           "MFG_CC=$c,MFG_SKIP_MICROBENCH=1"
    ALL+=("$ID")
    if [ "$c" = gcc ] && [ "$r" = 1 ]; then FIRST_GCC="$ID"; fi
  done
done

if [ "$RUN_BASELINES" = 1 ]; then
  for r in $(seq 1 "$N_ALLOC_BASELINES"); do
    # needs build_shakti/bench_op_gcc, published by the first gcc bench job
    submit "baselines_$r" "$(dep_ok "$FIRST_GCC")" mfgen/baselines/shakti_baselines.sbatch \
           "MFG_CC=gcc"
    ALL+=("$ID")
  done
fi

# Autotuning baseline (review row 5): time every candidate per shape, one job per compiler (track X)
if [ "${RUN_AUTOTUNE:-1}" = 1 ]; then
  for c in $COMPILERS; do
    submit "autotune_$c" "$(dep_ok "$MB" "$ST")" mfgen/slurm/shakti_autotune.sbatch "MFG_CC=$c"
    ALL+=("$ID")
  done
fi
# BP3 CG solve through our operator, one job per compiler (track M)
if [ "${RUN_CG:-1}" = 1 ]; then
  for c in $COMPILERS; do
    submit "cg_$c" "$(dep_ok "$MB" "$ST")" mfgen/slurm/shakti_cg.sbatch "MFG_CC=$c"
    ALL+=("$ID")
  done
fi

# Full candidate space (track Q): every mf-gen tile, 32 points per width, one job per compiler;
# afterok on calibrate (explicit) and on microbench + stream, like the other timing jobs
if [ "${RUN_FULLSPACE:-1}" = 1 ]; then
  for c in $COMPILERS; do
    submit "fullspace_$c" "$(dep_ok "${CAL:-}" "$MB" "$ST")" mfgen/slurm/shakti_fullspace.sbatch "MFG_CC=$c"
    ALL+=("$ID")
  done
fi

# Track J: each allocation is its own job (ALLOC=r), results under $RUN/trackj/<experiment>/
for t in ${TRACKJ_STEPS:-}; do
  PREV=""
  for r in $(seq 1 "$N_ALLOC"); do
    dep="$(dep_ok "$MB" "$ST")"
    if [ "$t" = dealii ] && [ -n "$PREV" ]; then dep="$(dep_ok "$PREV")"; fi   # one deal.II build, then in turn
    case "$t" in bench|clock|dealii) wall=06:00:00 ;; *) wall=02:00:00 ;; esac
    submit "tj_${t}_$r" "$dep" "mfgen/slurm/shakti_trackj_$t.sbatch" "ALLOC=$r,TJ_OUTROOT=$ROOT/$RUN/trackj" -t "$wall"
    ALL+=("$ID"); PREV="$ID"
  done
done

AP="${SHAKTI_ANALYSIS_PARTITION:-$SHAKTI_PARTITION}"
submit analysis "$(dep_any "${ALL[@]}")" mfgen/slurm/shakti_analysis.sbatch "" -p "$AP"

log "all submitted. watch:  bash mfgen/slurm/run_all_shakti.sh --status   (RUN_TAG=$RUN_TAG)"
log "when analysis is DONE: cat $RUN/VERDICT.txt ; send back mfgen/results/shakti/shakti_${RUN_TAG}_sendback.tgz"
