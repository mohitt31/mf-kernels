#!/bin/bash
# shakti_baselines.sbatch - MFEM PA and libCEED CPU backends (opt, avx, xsmm, mf-gen) on one exclusive
# Skylake node: BP1/BP3, p = 1..8, ~2M unique DoFs (same n as bench_op), CSV rows in bench_op's schema.
#   part 1: single core, pinned to core 0, 31 reps each
#   part 2: throughput mode, N = 1..40 concurrent pinned copies, per-copy size TARGET_PER_RANK
# Build first with shakti_build_baselines.sh. Submit 3+ times (different nodes) for allocation variance:
#   for r in 1 2 3; do sbatch mfgen/baselines/shakti_baselines.sbatch; done
#
#SBATCH -J mfgen-baselines
# partition: given on the command line by run_all_shakti.sh (-p from shakti.conf)
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail

# all site values live in mfgen/slurm/shakti.conf (partition goes on the sbatch command line from run_all_shakti.sh)
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "$ROOT/mfgen/slurm/shakti.conf"
SHAKTI_MODULES_GCC="$SHAKTI_GCC_MODULE"; SHAKTI_MODULES_ICX="$SHAKTI_ICX_MODULE"
MFG_CC="${MFG_CC:-gcc}"
module purge; module load $SHAKTI_MODULES_GCC

ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT"
EXT="${EXT:-$HOME/mfgen-ext/$MFG_CC}"
BIN="$EXT/bp_baseline"
[ -x "$BIN" ] || { echo "build first: mfgen/baselines/shakti_build_baselines.sh"; exit 1; }
mkdir -p logs mfgen/results/shakti

export MFG_JOB_ID="${SLURM_JOB_ID:-local}" MFG_ALLOC_ID="${SLURM_JOB_ID:-0}" MFG_NODE="$(hostname)"
export MFG_GIT_SHA="$(git rev-parse --short HEAD)" MFG_ARCH="skylake_gold6148" MFG_ISA="avx512"
export MFG_COMPILER="$(g++ --version | head -1 | tr ',' ' ')" MFG_FLAGS="-O3 -march=skylake-avx512 -mprefer-vector-width=512"
export OMP_NUM_THREADS=1
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/baselines_${MFG_CC}_${MFG_JOB_ID}"; mkdir -p "$OUT"
{ date; hostname; lscpu; numactl -H; git -C "$EXT/libCEED" log --oneline -2; git -C "$EXT/mfem" log --oneline -1; } > "$OUT/env.txt" 2>&1

DEVICES=(cpu ceed-cpu:/cpu/self/opt/blocked ceed-cpu:/cpu/self/avx/blocked ceed-cpu:/cpu/self/xsmm/blocked ceed-cpu:/cpu/self/mfgen/blocked)

# part 1: single core, pinned
for d in "${DEVICES[@]}"; do
  MFG_BINDING="core0_taskset" env -u CEED_CONTRACT_USE_EVEN_ODD taskset -c 0 "$BIN" --device "$d" --op both --target 2000000 --reps 31 --csv "$OUT/single.csv"
done

# part 1b: libCEED with its generic even-odd forced on (CEED_CONTRACT_USE_EVEN_ODD=1), same driver, sizes and reps;
# rows relabelled eo_mode=even_odd_forced (bp_baseline writes library_default), then appended to single.csv
for d in ceed-cpu:/cpu/self/opt/blocked ceed-cpu:/cpu/self/avx/blocked ceed-cpu:/cpu/self/xsmm/blocked; do
  MFG_BINDING="core0_taskset" CEED_CONTRACT_USE_EVEN_ODD=1 taskset -c 0 "$BIN" --device "$d" --op both --target 2000000 --reps 31 --csv "$OUT/forced_raw.csv"
done
if [ -s "$OUT/forced_raw.csv" ]; then
  sed 's/,libceed_blocked8,library_default,/,libceed_blocked8,even_odd_forced,/' "$OUT/forced_raw.csv" | tail -n +2 >> "$OUT/single.csv"
  rm "$OUT/forced_raw.csv"
fi
# error check (same as the dev run): every row's max_rel_err_vs_naive must stay at round-off
awk -F, 'NR>1 && $27+0 > 1e-10 {bad++} END {if (bad) {print bad " rows with max_rel_err_vs_naive > 1e-10" > "/dev/stderr"; exit 1} else print "single.csv: all rows max_rel_err_vs_naive <= 1e-10"}' "$OUT/single.csv" | tee "$OUT/err_check.txt"

# part 2: node throughput, 1..40 cores (MFEM PA, best libCEED backend, mf-gen backend, and our own bench_op)
TARGET_PER_RANK="${TARGET_PER_RANK:-200000}"
for N in 1 2 4 8 10 16 20 30 40; do
  for d in cpu ceed-cpu:/cpu/self/xsmm/blocked ceed-cpu:/cpu/self/mfgen/blocked; do
    bash mfgen/baselines/run_throughput.sh "$N" "$OUT/throughput_$(echo "$d" | tr ':/' '__')_N${N}.csv" -- \
      "$BIN" --device "$d" --op both --target "$TARGET_PER_RANK" --reps 11
  done
  if [ -x build_shakti/bench_op_gcc ]; then
    bash mfgen/baselines/run_throughput.sh "$N" "$OUT/throughput_bench_op_N${N}.csv" -- \
      build_shakti/bench_op_gcc --variant fx_t4q2k4,fx_eo4q2k2,mfgen_auto --no-check --target "$TARGET_PER_RANK" --reps 11
  fi
done
echo "done -> $OUT"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
