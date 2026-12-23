#!/usr/bin/env bash
# run_zen3.sh - held-out run on an AMD Zen 3 (EPYC "Milan") cloud VM, AVX2 only.
# Intended VMs: Azure Dasv5 / Dadsv5 (AMD EPYC 7763), AWS c6a / m6a (EPYC 7R13),
# GCP c2d / t2d (EPYC 7B13). All three are Zen 3 Milan parts.
#
# On a fresh Ubuntu 22.04/24.04 VM:
#   git clone <the repo> && cd mf-kernels && git checkout <branch>
#   bash mfgen/heldout/run_zen3.sh            # add FORCE=1 to run on another CPU anyway
#
# It installs build tools, refuses to run on a CPU that is not Zen 3 (unless FORCE=1),
# checks the frozen predictions, and runs the same steps and repetition counts as
# slurm/shakti_bench.sbatch, built for -march=znver3, pinned to one core.
# Results go to results_zen3/<timestamp>/.
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$(pwd)
[ -f mfgen/bench/bench_op.cpp ] || { echo "run this from the mf-kernels repository"; exit 1; }

# 1) tools (Ubuntu). perf is optional.
if command -v apt-get >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq --no-install-recommends build-essential g++ clang llvm python3 python3-yaml \
       util-linux git >/dev/null
  sudo apt-get install -y -qq "linux-tools-$(uname -r)" linux-tools-common >/dev/null 2>&1 || echo "(perf not installed: optional)"
fi

# 2) CPU check: Zen 3 Milan only
MODEL=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
echo "CPU: $MODEL"
if ! echo "$MODEL" | grep -Eq '7763|7R13|7B13|Milan'; then
  echo "This is not a Zen 3 EPYC (7763 / 7R13 / 7B13 / Milan)."
  [ "${FORCE:-0}" = "1" ] || { echo "Refusing to run (set FORCE=1 to override, results will be labelled)."; exit 1; }
  echo "FORCE=1: running anyway; results are NOT a Zen 3 held-out measurement."
fi
grep -q avx512f /proc/cpuinfo && echo "note: this CPU reports AVX-512, so it is not Zen 3" || true

OUT="$ROOT/results_zen3/$(date +%Y%m%d_%H%M%S)"
BUILD="$ROOT/build_zen3"
mkdir -p "$OUT" "$BUILD"

# 3) frozen predictions must be unchanged
(cd mfgen && sha256sum -c results/frozen_pred_zen3_v1.sha256) > "$OUT/frozen_check.txt" 2>&1 \
  || echo "WARNING: a file changed since the predictions were frozen; results/frozen_pred_zen3_v1.txt stays the reference (see mfgen/heldout/README.md)"
(cd mfgen && sha256sum -c results/frozen_pred_zen3_v1_1.sha256) >> "$OUT/frozen_check.txt" 2>&1 \
  || echo "WARNING: a file changed since the model v1.1 predictions were frozen; results/frozen_pred_zen3_v1_1.txt stays the reference"
cat "$OUT/frozen_check.txt"

# 4) machine record
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  lscpu
  echo; uname -a
  echo; g++ --version | head -1; clang++ --version | head -1
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
  echo "vm: $(cat /sys/class/dmi/id/product_name 2>/dev/null || echo n/a) / $(cat /sys/class/dmi/id/sys_vendor 2>/dev/null || echo n/a)"
} > "$OUT/machine.txt"

# Pin to the last core so the first one (which takes most VM housekeeping) stays free.
CORE=$(( $(nproc) - 1 ))
CXX=${CXX:-g++}
FLAGS="-O3 -march=znver3 -std=c++17 -DNDEBUG"
INC="-Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels"
export MFG_COMPILER="$CXX" MFG_FLAGS="$FLAGS" MFG_ARCH="zen3" MFG_NODE="$(hostname)" \
       MFG_BINDING="core${CORE}_taskset" MFG_GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
RUN="taskset -c $CORE"

# 5) audit (instruction counts + llvm-mca for znver3), as on Shakti
python3 mfgen/audit/audit.py --out "$OUT/audit.csv" --keep-asm "$OUT/asm" || true

# 6) microbenchmarks (the AVX-512 rows are skipped by their own guards)
python3 mfgen/microbench/gen_microbench.py > "$BUILD/microbench_gen.cpp"
$CXX -O2 -march=znver3 -std=c++17 "$BUILD/microbench_gen.cpp" -o "$BUILD/microbench"
$RUN "$BUILD/microbench" --reps 11 --csv "$OUT/microbench.csv"
if command -v perf >/dev/null; then
  perf stat -e cycles,instructions -x, -o "$OUT/perf_microbench.txt" $RUN "$BUILD/microbench" --reps 3 >/dev/null || true
fi

# 7) kernels, layout and full operator: same repetition counts as slurm/shakti_bench.sbatch
$CXX $FLAGS $INC mfgen/kernels/test_tiled.cpp -o "$BUILD/test_tiled"
$RUN "$BUILD/test_tiled" --reps 31 --csv "$OUT/tiled.csv"
$CXX $FLAGS -Imfgen/kernels mfgen/kernels/within_bench.cpp -o "$BUILD/within"
$RUN "$BUILD/within" --reps 31 --csv "$OUT/within.csv"
$CXX $FLAGS -Imfgen/kernels mfgen/kernels/layout_bench.cpp -o "$BUILD/layout"
$RUN "$BUILD/layout" --reps 31 --csv "$OUT/layout.csv"
$CXX $FLAGS $INC mfgen/bench/bench_op.cpp -o "$BUILD/bench_op"
$RUN "$BUILD/bench_op" --target 2000000 --reps 31 --csv "$OUT/bench_op.csv"

# 8) frozen-prediction verdicts (no timing): model v1.1 (PREREG_v2 rules) and model v1 (v1-era rules),
#    trivial predictors beside; the raw CSVs above stay the record
python3 mfgen/analysis/score_frozen_v1_1.py --machine zen3 --results "$OUT" --v1 --csv "$OUT/verdict_zen3.csv" \
    | tee "$OUT/verdict_zen3.txt" || true

echo
echo "done. Results in $OUT  (tar czf zen3.tgz -C results_zen3 $(basename "$OUT"))"
echo "Remember to stop or delete the VM so it stops billing."
