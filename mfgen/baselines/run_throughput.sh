#!/bin/bash
# run_throughput.sh N CSV -- cmd...   : run N copies of cmd at once, copy i pinned to core i,
# each appending to its own CSV (CSV.rank<i>), then concatenate. "Throughput mode" for node-level
# scaling: N independent single-core problems sharing the node's caches and memory bandwidth, which is
# what MPI-per-core runs measure for the operator apply minus the (small) halo exchange.
set -euo pipefail
N="$1"; CSV="$2"; shift 3
pids=()
for ((i = 0; i < N; i++)); do
  MFG_NRANKS="$N" MFG_BINDING="throughput_core${i}_of_${N}" taskset -c "$i" "$@" --csv "${CSV}.rank${i}" > "${CSV}.rank${i}.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
head -1 "${CSV}.rank0" > "$CSV"
for ((i = 0; i < N; i++)); do tail -n +2 "${CSV}.rank${i}" >> "$CSV"; done
rm -f "${CSV}".rank*[0-9]
exit $fail
