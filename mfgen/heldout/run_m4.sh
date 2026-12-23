#!/usr/bin/env bash
# run_m4.sh - held-out run on an Apple M-series Mac (built and tested for the M4 MacBook Air).
# Run from the repository root:   bash mfgen/heldout/run_m4.sh
#
# What it does: checks the frozen predictions were not edited, records the machine,
# builds the NEON microbenchmark, the NEON full-operator benchmark and the NEON within-element /
# layout benchmarks (within_bench_neon, layout_bench_neon) with Apple clang,
# checks correctness, then runs them and writes everything to results_m4/<timestamp>/.
#
# For clean numbers: plug in the charger, turn Low Power Mode off (System Settings >
# Battery), close other apps, and leave the lid open. macOS cannot pin a process to one
# core; a foreground process at default priority runs on the performance cores.
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$(pwd)
[ -f mfgen/heldout/bench_op_neon.cpp ] || { echo "run this from the mf-kernels repository"; exit 1; }
[ "$(uname -s)" = "Darwin" ] || { echo "this script is for macOS on Apple silicon"; exit 1; }
[ "$(uname -m)" = "arm64" ] || { echo "not an arm64 Mac (uname -m = $(uname -m))"; exit 1; }
if ! xcode-select -p >/dev/null 2>&1; then
  echo "Xcode Command Line Tools are missing: run  xcode-select --install  and try again"; exit 1
fi
command -v clang++ >/dev/null || { echo "clang++ not found"; exit 1; }

OUT="$ROOT/results_m4/$(date +%Y%m%d_%H%M%S)"
BUILD="$ROOT/build_m4"
mkdir -p "$OUT" "$BUILD"

# 0) frozen predictions must be unchanged (they were committed before any held-out run)
if [ -f mfgen/results/frozen_pred_m4_v1.sha256 ]; then
  (cd mfgen && shasum -a 256 -c results/frozen_pred_m4_v1.sha256) > "$OUT/frozen_check.txt" 2>&1 \
    || echo "WARNING: a file changed since the predictions were frozen; results/frozen_pred_m4_v1.txt stays the reference"
  cat "$OUT/frozen_check.txt"
fi
for f in frozen_pred_m4_v1n frozen_pred_m4_v1n_1; do   # model v1n (track I) and v1n.1 (track T) freezes
  if [ -f "mfgen/results/$f.sha256" ]; then
    (cd mfgen && shasum -a 256 -c "results/$f.sha256") >> "$OUT/frozen_check.txt" 2>&1 \
      || echo "WARNING: a file of $f changed since it was frozen; the committed prediction file stays the reference"
  fi
done

# 1) machine record
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  sw_vers
  echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
  for k in hw.ncpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.memsize \
           hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize hw.l1dcachesize hw.l2cachesize \
           hw.cachelinesize hw.optional.arm.FEAT_SME hw.optional.arm.FEAT_BF16; do
    printf '%s: %s\n' "$k" "$(sysctl -n "$k" 2>/dev/null || echo n/a)"
  done
  echo "power: $(pmset -g batt 2>/dev/null | head -2 | tr '\n' ' ')"
  echo "lowpowermode: $(pmset -g 2>/dev/null | awk '/lowpowermode/{print $2}')"
  clang++ --version
} > "$OUT/machine.txt"
cat "$OUT/machine.txt"

# Apple clang 16+ knows apple-m4; older ones fall back to apple-m1 (same NEON ISA for doubles)
MCPU=apple-m4
echo 'int main(){}' | clang++ -x c++ -mcpu=$MCPU - -o "$BUILD/cpucheck" 2>/dev/null || MCPU=apple-m1
FLAGS="-O3 -mcpu=$MCPU -std=c++17 -DNDEBUG"
INC="-Ibenchmarks/mfem-comparison/include -Iinclude/mfk -Imfgen/kernels"
echo "flags: $FLAGS" >> "$OUT/machine.txt"
export MFG_COMPILER="apple-clang" MFG_FLAGS="$FLAGS" MFG_ARCH="$(sysctl -n machdep.cpu.brand_string | tr ' ,' '__')" \
       MFG_NODE="$(hostname -s)" MFG_BINDING="macos_default_qos" MFG_GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# 2) builds
clang++ -O2 -std=c++17 mfgen/microbench/neon_microbench.cpp -o "$BUILD/neon_mb"
clang++ $FLAGS $INC mfgen/heldout/bench_op_neon.cpp -o "$BUILD/bench_op_neon"
# within-element x pass in four lane-broadcast forms, and the BP1 cross vs within layouts (W=2)
clang++ $FLAGS -Imfgen/kernels -Imfgen/heldout mfgen/heldout/within_bench_neon.cpp -o "$BUILD/within_bench_neon"
clang++ $FLAGS -Imfgen/kernels -Imfgen/heldout mfgen/heldout/layout_bench_neon.cpp -o "$BUILD/layout_bench_neon"

# 3) correctness first (small mesh, one rep): stop if any variant disagrees with naive
"$BUILD/bench_op_neon" --target 30000 --reps 1 | tee "$OUT/correctness.txt"
grep -q "all variants match naive" "$OUT/correctness.txt" || { echo "correctness check FAILED: not running benchmarks"; exit 1; }
for b in within_bench_neon layout_bench_neon; do
  "$BUILD/$b" --check-only | tee "$OUT/correctness_$b.txt"
  grep -q "correctness: all pass" "$OUT/correctness_$b.txt" || { echo "$b correctness check FAILED: not running benchmarks"; exit 1; }
done

# 4) FMA latency / throughput (fills machines/apple_m4.yaml), then the full operator
"$BUILD/neon_mb" --csv "$OUT/m4_fma.csv" | tee "$OUT/m4_fma.txt"
"$BUILD/bench_op_neon" --target 2000000 --reps 31 --csv "$OUT/bench_op_neon.csv" | tee "$OUT/bench_op_neon.txt"
"$BUILD/within_bench_neon" --csv "$OUT/within_bench_neon.csv" | tee "$OUT/within_bench_neon.txt"
"$BUILD/layout_bench_neon" --csv "$OUT/layout_bench_neon.csv" | tee "$OUT/layout_bench_neon.txt"

# frozen-prediction check for the NEON within/layout benches (model v1n, results/frozen_pred_m4_v1n.*);
# needs python3 with PyYAML, otherwise it is skipped here and run later from the zipped folder
if python3 -c "import yaml" 2>/dev/null; then
  python3 mfgen/heldout/compare_m4_v1n.py "$OUT" --csv "$OUT/verdict_m4_v1n.csv" | tee "$OUT/verdict_m4_v1n.txt"
  # model v1.1 / v1n.1 freeze (PREREG_v2 rules, two-sided) and the model v1 file (v1-era rules), trivial predictors beside
  python3 mfgen/analysis/score_frozen_v1_1.py --machine m4 --results "$OUT" --v1 --csv "$OUT/verdict_m4_v1_1.csv" \
      | tee "$OUT/verdict_m4_v1_1.txt" || true
else
  echo "PyYAML not found: frozen-prediction check skipped (run later: python3 mfgen/heldout/compare_m4_v1n.py $OUT;"
  echo "  python3 mfgen/analysis/score_frozen_v1_1.py --machine m4 --results $OUT --v1)"
fi

echo
echo "done. Results in $OUT"
echo "Send that folder (zip it: cd results_m4 && zip -r m4.zip $(basename "$OUT"))."
