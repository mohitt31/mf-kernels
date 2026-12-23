#!/usr/bin/env bash
# mock_perf.sh - stand-in for `perf stat -x, -o FILE -e EVENTS -- cmd` in dry runs.
# Runs the command, writes synthetic counters proportional to its wall time:
# cycles = 2.0 GHz, ref-cycles = 2.4 GHz (so eff_ghz must come out as 2.0 * nominal/2.4),
# lvl0/1/2 licenses = 50/30/20 % of cycles. Accepts `stat -x, -e EV -- true` probes.
set -euo pipefail
[ "$1" = stat ] || { echo "mock perf: only 'stat' supported" >&2; exit 1; }
shift; out=/dev/stderr; ev=""
while [ $# -gt 0 ]; do
  case "$1" in -x,) shift ;; -x) shift 2 ;; -o) out=$2; shift 2 ;; -e) ev=$2; shift 2 ;; --) shift; break ;; *) break ;; esac
done
t0=$(date +%s%N); "$@"; t1=$(date +%s%N); ns=$((t1 - t0))
{
  IFS=, read -ra E <<< "$ev"
  for e in "${E[@]}"; do
    case "$e" in
      cycles) v=$((ns * 2)) ;; ref-cycles) v=$((ns * 12 / 5)) ;; instructions) v=$((ns * 3)) ;;
      *lvl0*) v=$((ns)) ;; *lvl1*) v=$((ns * 3 / 5)) ;; *lvl2*) v=$((ns * 2 / 5)) ;; *) v=0 ;;
    esac
    echo "$v,,$e:u,$ns,100.00,,"
  done
} > "$out"
