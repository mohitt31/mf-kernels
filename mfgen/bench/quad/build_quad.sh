#!/usr/bin/env bash
# build_quad.sh - build one bench_quad binary per (width, quadrature rule).
#   bash mfgen/bench/quad/build_quad.sh <cxx> <outdir> [extra flags...]
# W=4 tables build with the given flags; W=8 tables are skipped unless the flags
# enable AVX-512 (e.g. -march=skylake-avx512). A table that fails to compile is
# reported and skipped (the others still build), see the log in <outdir>/build_*.log.
# Environment: QUAD_RULES (default "1 2 3"), QUAD_WIDTHS (default "4 8"),
#              MFGQ_KERNEL_INC (default mfgen/kernels; the dry run points it at the stub).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
CXX=${1:?usage: build_quad.sh <cxx> <outdir> [flags]}
OUT=${2:?usage: build_quad.sh <cxx> <outdir> [flags]}
shift 2
FLAGS=("$@")
[ ${#FLAGS[@]} -eq 0 ] && FLAGS=(-march=native)
INC=${MFGQ_KERNEL_INC:-$ROOT/mfgen/kernels}
mkdir -p "$OUT"
python3 "$HERE/gen_quad_bench.py" >/dev/null || { echo "table generation failed"; exit 1; }
has_avx512=0
grep -q __AVX512F__ <<< "$(echo | "$CXX" "${FLAGS[@]}" -dM -E -x c++ - 2>/dev/null)" && has_avx512=1
built=0 failed=0
for W in ${QUAD_WIDTHS:-4 8}; do
  for k in ${QUAD_RULES:-1 2 3}; do
    if [ "$W" = 8 ] && [ $has_avx512 = 0 ]; then echo "skip W=8 q$k (flags have no AVX-512)"; continue; fi
    bin="$OUT/bench_quad_W${W}_q${k}"
    if "$CXX" -O3 -std=c++17 "${FLAGS[@]}" -DQUAD_TABLE="\"gen/quad_W${W}_q${k}.hpp\"" \
         -I"$INC" -I"$ROOT/benchmarks/mfem-comparison/include" -I"$ROOT/include/mfk" \
         "$HERE/bench_quad.cpp" -o "$bin" > "$OUT/build_W${W}_q${k}.log" 2>&1; then
      echo "built $(basename "$bin")"; built=$((built + 1))
    else
      echo "FAILED W=$W q$k, see $OUT/build_W${W}_q${k}.log"; failed=$((failed + 1))
    fi
  done
done
echo "$built built, $failed failed"
[ $built -gt 0 ]
