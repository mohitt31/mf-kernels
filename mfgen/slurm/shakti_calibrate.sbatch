#!/bin/bash
# shakti_calibrate.sbatch - compile-only audit on the Shakti toolchain (no timing).
# Model v2 replaces model v1's body cost by the audited cost of the compiled loop; its calibration
# must come from the compilers that build the measured kernels. This job loads every compiler in
# COMPILERS at once, then:
#   - model_v2.py calibrate --march skylake-avx512 --with-gen  -> audit_v2_skylake-avx512.csv
#     (one row set per compiler found on PATH: g++, clang++, icpx)
#   - audit.py (FMA / load / spill counts and llvm-mca of the hot loops) -> audit_skylake.csv
#   - audit/tile_trace.py (per-tile dynamic counts) and analysis/freeze_v2.py (model v2 picks, hashed)
# All are written into the run folder. Runs first in run_all_shakti.sh; every timing job waits for it.
#SBATCH -J mfgen-calibrate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
source "${MFG_CONF:-$ROOT/mfgen/slurm/shakti.conf}"
cd "$ROOT"
RUN="${MFG_OUTROOT:-mfgen/results/shakti/calibrate_local}"
mkdir -p "$RUN"
# frozen-prediction gate: every timing job waits afterok on this job, so a mismatch stops the whole chain.
# frozen_pred_skylake_v1.sha256 also hashes model_v1.py, which changed after that freeze; its prediction file is
# checked here and the model line is verified against git by compare_frozen.py in the analysis job.
( cd mfgen && for h in results/frozen_pred_*.sha256; do
    if [ "$(basename "$h")" = frozen_pred_skylake_v1.sha256 ]; then grep ' results/frozen_pred_skylake_v1.txt$' "$h" | sha256sum -c --quiet -
    else sha256sum -c --quiet "$h"; fi || { echo "FROZEN PREDICTION HASH MISMATCH: $h" >&2; exit 1; }
  done ) | tee "$RUN/frozen_hash_check.txt" || exit 1
echo "frozen predictions: all hashes OK" | tee -a "$RUN/frozen_hash_check.txt"
module purge 2>/dev/null || true
for c in $COMPILERS; do
  case "$c" in
    gcc)   m="$SHAKTI_GCC_MODULE" ;;
    icx)   m="$SHAKTI_ICX_MODULE" ;;
    clang) m="$SHAKTI_GCC_MODULE $SHAKTI_CLANG_MODULE" ;;
    *) echo "unknown compiler $c" >&2; exit 2 ;;
  esac
  # shellcheck disable=SC2086
  module load $m 2>/dev/null || echo "WARNING: module load $m failed; $c will be missing from the calibration"
done
if [ -n "${SHAKTI_PYTHON_MODULE:-}" ]; then module load $SHAKTI_PYTHON_MODULE; fi
{ date; hostname; module list 2>&1; for x in g++ clang++ icpx llvm-mca; do command -v $x && $x --version | head -1; done; } \
  > "$RUN/calibrate_env.txt" 2>&1
python3 mfgen/model/model_v2.py calibrate --march skylake-avx512 --with-gen 2>&1 | tee "$RUN/calibrate.log"
# square (n_q, n_q) collocation-derivative passes of BP3 (track S), own translation unit, merged into the CSV
python3 mfgen/model/model_v2.py calibrate --march skylake-avx512 --square 2>&1 | tee -a "$RUN/calibrate.log"
cp mfgen/results/audit_v2_skylake-avx512.csv "$RUN/"
python3 mfgen/audit/audit.py --no-neon --out "$RUN/audit_skylake.csv" --keep-asm "$RUN/asm_audit" \
  2>&1 | tee "$RUN/audit.log" || echo "WARNING: audit.py failed (calibration above is still usable)"
# per-tile dynamic counts for model v2 (track M): ptrace single-step, no timing; needs ptrace allowed on the node
python3 mfgen/audit/tile_trace.py --compilers "$(command -v clang++ >/dev/null && echo g++,clang++ || echo g++)" --out "$RUN/tile_trace_shakti.csv" \
  2>&1 | tee "$RUN/tile_trace.log" || echo "WARNING: tile_trace.py failed (ptrace blocked?); model v2 then uses the loop audit only"
# pre-register model v2 on this node (track N): its picks, hashed, before any timing job can start
# (run_all_shakti.sh makes microbench, and so every timing job, depend afterok on this job)
python3 mfgen/analysis/freeze_v2.py --run "$RUN" 2>&1 | tee "$RUN/freeze_v2.log"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
