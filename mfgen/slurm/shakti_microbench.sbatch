#!/bin/bash
# shakti_microbench.sbatch - machine-parameter microbenchmarks, run once per campaign before anything else:
#   clock (scalar / AVX2 / AVX-512 licence levels), port pressure (FMA vs shuffle), store throughput,
#   DSB capacity, and the L1<->L2 bandwidth (l2bw) that decides the frozen layout prediction.
# The asm is literal, so the compiler does not matter; gcc is used. Output feeds update_machine_file.py.
#SBATCH -J mfgen-microbench
# partition: given on the command line by run_all_shakti.sh (-p from shakti.conf)
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=40
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"; source "$ROOT/mfgen/slurm/shakti.conf"
module purge; module load $SHAKTI_GCC_MODULE
cd "$ROOT"
OUT="${MFG_OUTROOT:-mfgen/results/shakti}/microbench_${SLURM_JOB_ID:-local}"
BUILD="build_shakti/job_${SLURM_JOB_ID:-local}"; mkdir -p "$OUT" "$BUILD" logs
{ date; hostname; lscpu; numactl -H; g++ --version; cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null; } > "$OUT/env.txt" 2>&1

python3 mfgen/microbench/gen_microbench.py > "$BUILD/microbench_gen.cpp"
g++ -O2 -march=skylake-avx512 -std=c++17 "$BUILD/microbench_gen.cpp" -o "$BUILD/microbench"
taskset -c 0 "$BUILD/microbench" --smoke
# 3 independent passes on core 0 and one on core 20 (other socket): the spread is part of the result
for pass in 1 2 3; do taskset -c 0  "$BUILD/microbench" --reps 11 --csv "$OUT/microbench_core0_pass$pass.csv" > "$OUT/microbench_core0_pass$pass.txt"; done
taskset -c 20 "$BUILD/microbench" --reps 11 --csv "$OUT/microbench_core20.csv" > "$OUT/microbench_core20.txt"
cp "$OUT/microbench_core0_pass1.csv" "$OUT/microbench.csv"
if command -v perf >/dev/null; then   # clock cross-check with real core cycles
  perf stat -e cycles,ref-cycles,instructions -x, -o "$OUT/perf_microbench.txt" \
    taskset -c 0 "$BUILD/microbench" --reps 3 > /dev/null || true
fi
echo "done -> $OUT"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
