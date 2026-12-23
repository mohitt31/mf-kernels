#!/usr/bin/env bash
# shakti_env.sh - P1 day-one environment discovery on PARAM Shakti (login node).
# Run once, keep the output: it decides compilers, counters and partitions.
#   bash mfgen/slurm/shakti_env.sh | tee mfgen/results/shakti_env.txt
set -u
echo "== date / host";       date; hostname
echo "== partitions";        sinfo -o "%P %a %l %D %c %m %G" 2>/dev/null || echo "sinfo not available"
echo "== cpu";               lscpu | sed -n '1,30p'
echo "== numa";              numactl -H 2>/dev/null || echo "numactl missing"
echo "== avx512 flag";       grep -o -m1 'avx512f' /proc/cpuinfo || echo "NO avx512f"
echo "== perf_event_paranoid (<=1 needed for user counters)"; cat /proc/sys/kernel/perf_event_paranoid
echo "== perf";              command -v perf || echo "perf not on PATH"
echo "== modules (compilers, mpi, likwid, intel, cmake, python)"
module -t avail 2>&1 | grep -iE 'gcc|intel|oneapi|icx|clang|llvm|openmpi|mpich|impi|likwid|cmake|python|petsc|advisor|vtune' | sort -u
echo "== git / python";      git --version; python3 --version
echo "== python packages (analysis job needs numpy, pandas, yaml)"; python3 -c "import numpy, pandas, yaml; print(\"ok\")" 2>&1 | tail -1
echo "== done. Next: copy the partition + gcc + intel module names into mfgen/slurm/shakti.conf (see SHAKTI_DAY1.md)"
