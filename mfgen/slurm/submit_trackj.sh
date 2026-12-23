#!/usr/bin/env bash
# submit_trackj.sh - submit the Track J jobs on PARAM Shakti, NALLOC allocations each.
#
#   bash mfgen/slurm/submit_trackj.sh [--dry-run] [--only "bench clock scale gs dealii"]
#
# Reads partition, account, QOS, walltimes and NALLOC (default 5) from trackj.conf.
# Each experiment is one SLURM job array of NALLOC tasks: every task is its own
# allocation and its own MFG_ALLOC_ID, which is what the hierarchical bootstrap in
# stats.py and the min/median/max tables in stats_mmm.py group by.
# The deal.II array runs one task at a time (%1): the first task builds deal.II.
# Run from the repository root.
set -euo pipefail
. "$(dirname "$0")/trackj_lib.sh"
tj_load_conf
DRY=0
ONLY="bench clock scale gs dealii"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --only) ONLY=$2; shift 2 ;;
    *) tj_die "unknown option $1" ;;
  esac
done
cd "$TJ_ROOT"
if [ "$DRY" = 0 ]; then
  [ "${PARTITION:-CHANGE_ME}" != CHANGE_ME ] || tj_die "fill mfgen/slurm/trackj.conf first (PARTITION is CHANGE_ME)"
  command -v sbatch >/dev/null || tj_die "sbatch not found: run this on a Shakti login node"
fi
mkdir -p results_trackj/logs
common=(-p "$PARTITION")
[ -n "${ACCOUNT:-}" ] && common+=(-A "$ACCOUNT")
[ -n "${QOS:-}" ] && common+=(--qos "$QOS")
submit() {
  local name=$1 wall=$2 arr=$3
  local cmd=(sbatch "${common[@]}" -t "$wall" --array="$arr" "mfgen/slurm/shakti_trackj_${name}.sbatch")
  if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
}
for job in $ONLY; do
  case "$job" in
    bench)  submit bench  "$WALLTIME_LONG"  "1-$NALLOC" ;;
    clock)  submit clock  "$WALLTIME_LONG"  "1-$NALLOC" ;;
    scale)  submit scale  "$WALLTIME_SHORT" "1-$NALLOC" ;;
    gs)     submit gs     "$WALLTIME_SHORT" "1-$NALLOC" ;;
    dealii) submit dealii "$WALLTIME_LONG"  "1-$NALLOC%1" ;;
    *) tj_die "unknown job $job" ;;
  esac
done
[ "$DRY" = 1 ] && tj_log "dry run: nothing submitted (config: $TJ_CONF_FILE)"
exit 0
