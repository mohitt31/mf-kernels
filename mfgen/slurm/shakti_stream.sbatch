#!/bin/bash
# shakti_stream.sbatch - STREAM triad bandwidth for 1..40 threads (roofline ceiling, ECM b_S).
#SBATCH -J mfgen-stream
#SBATCH -p CHANGE_ME_cpu_partition
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --cpus-per-task=40
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
module purge; module load CHANGE_ME_gcc_module
ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT"; mkdir -p build_shakti mfgen/results/shakti logs
[ -f build_shakti/stream.c ] || curl -fsSL https://www.cs.virginia.edu/stream/FTP/Code/stream.c -o build_shakti/stream.c
# array size >> L3 (27.5 MB x 2 sockets): 80M doubles x 3 arrays = 1.9 GB
gcc -O3 -march=skylake-avx512 -fopenmp -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 build_shakti/stream.c -o build_shakti/stream
OUT="mfgen/results/shakti/stream_${SLURM_JOB_ID:-local}.csv"
echo "threads,places,triad_MBps" > "$OUT"
for t in 1 2 4 8 10 16 20 30 40; do
  export OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=spread
  bw=$(build_shakti/stream | awk '/^Triad/{print $2}')
  echo "$t,cores_spread,$bw" | tee -a "$OUT"
done
