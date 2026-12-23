#!/bin/bash
# shakti_analysis.sbatch - last job of run_all_shakti.sh: measured machine file + frozen-prediction verdict.
# Runs afterany, so a verdict is produced even if one allocation failed (missing data shows as NO DATA).
#SBATCH -J mfgen-analysis
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
ROOT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"; source "$ROOT/mfgen/slurm/shakti.conf"
module purge 2>/dev/null || true
if [ -n "${SHAKTI_PYTHON_MODULE:-}" ]; then module load $SHAKTI_PYTHON_MODULE; fi
cd "$ROOT"
RUN="${MFG_OUTROOT:?MFG_OUTROOT not set}"
python3 mfgen/analysis/update_machine_file.py --results "$RUN" \
    --out mfgen/machines/skylake_gold6148_measured.yaml 2>&1 | tee "$RUN/machine_update.txt"
cp mfgen/machines/skylake_gold6148_measured.yaml "$RUN/" 2>/dev/null || true
python3 mfgen/analysis/compare_frozen.py --machine shakti --results "$RUN" \
    --csv "$RUN/verdict.csv" 2>&1 | tee "$RUN/VERDICT.txt"
( cd "$RUN" && tar czf "../shakti_$(basename "$RUN")_sendback.tgz" --exclude='asm' . )
echo "send back: $(dirname "$RUN")/shakti_$(basename "$RUN")_sendback.tgz"
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
