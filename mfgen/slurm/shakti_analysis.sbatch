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
# model v1.1 freeze (commit recorded in results/FROZEN_README.md), its own PREREG_v2 rules, per compiler,
# trivial predictors beside; never changes the v1 verdict above
python3 mfgen/analysis/score_frozen_v1_1.py --machine shakti --results "$RUN" \
    --csv "$RUN/verdict_v1_1.csv" 2>&1 | tee "$RUN/VERDICT_v1_1.txt" || true
# Track J tables (each one is skipped when its data is missing; the verdict above never depends on them)
TJ="$RUN/trackj"
if [ -d "$TJ" ]; then
  {
    echo "== min/median/max (pooled and per-allocation medians)"
    python3 mfgen/bench/stats_mmm.py "$TJ/bench/*.csv" "$TJ/dealii/*.csv" "$RUN/*/bench_op*.csv" --out "$RUN/trackj_mmm.csv" || true
    echo "== quadrature rules: regret of the frozen model v1 picks (clang), FLOP rule, fixed tile"
    for qc in g++ clang++; do   # scored per compiler (track R)
      python3 mfgen/bench/quad/quad_regret.py "$TJ/bench/bench_quad_*.csv" --compiler "$qc" \
          --frozen mfgen/results/frozen_pred_quad_skylake_gold6148_v1.csv --out "$RUN/trackj_quad_regret_${qc%%+*}.csv" || true
    done
    echo "== quadrature rules: regret of the frozen model v1.1 picks, per compiler"
    for qc in g++ clang++; do
      python3 mfgen/bench/quad/quad_regret.py "$TJ/bench/bench_quad_*.csv" --compiler "$qc" \
          --frozen mfgen/results/frozen_pred_quad_skylake_gold6148_v1_1.csv --out "$RUN/trackj_quad_regret_v1_1_${qc%%+*}.csv" || true
    done
    echo "== node scaling (rate mode)"
    python3 mfgen/bench/scale_summary.py "$TJ/scale" --out "$RUN/trackj_scale.csv" || true
  } 2>&1 | tee "$RUN/TRACKJ_SUMMARY.txt"
fi
# autotuning baseline (track X), bootstrap CIs on the Shakti fair-comparison runs, CG solve (track M)
{
  echo "== autotuning: oracle, top-k hybrids, tuning cost"
  python3 mfgen/analysis/autotune_report.py "$RUN" --out "$RUN/autotune_report.csv" || true
  # Skylake timings are scored with Skylake picks: the Skylake machine file, the skylake-avx512 calibration
  # and the tile traces from the compile-only calibrate job, one compiler at a time (track R)
  SKY=(--machine skylake_gold6148 --march skylake-avx512 --cal "$RUN/audit_v2_skylake-avx512.csv" --tile-trace "$RUN/tile_trace_shakti.csv")
  echo "== per-compiler selection: own-compiler model v2, threshold baselines, run ranges, paired differences"
  python3 mfgen/analysis/score_percomp.py --results "$RUN" --fair-glob '**/tiled.csv' "${SKY[@]}" --tag shakti \
      --margin "$(sed -n 's/^TIE_MARGIN = //p' mfgen/results/PREREG_v2.md)" || true
  echo "== run-level bootstrap per compiler: crossover, ablation, autotuning proxy"
  for bc in g++ clang++; do
    python3 mfgen/analysis/boot_select.py --results "$RUN" --fair-glob '**/tiled.csv' --layout-glob '**/layout*.csv' \
        "${SKY[@]}" --compiler "$bc" --tag "shakti_${bc%%+*}" || true
  done
  echo "== frozen model v2 picks (calibrate job) vs measured best"
  python3 mfgen/analysis/freeze_v2.py --run "$RUN" --check || true
  echo "== full candidate space (track Q): fullspace_<cc>_<job>/ (packed below with everything in \$RUN)"
  ls -l "$RUN"/fullspace_*/fullspace*.csv 2>/dev/null || echo "no fullspace output"
  cat "$RUN"/fullspace_*/check*.txt 2>/dev/null | grep -i -E "wrong|correct" || true
  echo "== BP3 CG"
  cat "$RUN"/cg_*/cg_check.txt 2>/dev/null || echo "no CG output"
} 2>&1 | tee "$RUN/EXTRA_SUMMARY.txt"
( cd "$RUN" && tar czf "../shakti_$(basename "$RUN")_sendback.tgz" --exclude='asm' --exclude='asm_audit' . )
echo "send back: $(dirname "$RUN")/shakti_$(basename "$RUN")_sendback.tgz"
# paper_numbers.py reads kernel runs as <results>/fair_<cc>_r<k>.csv; bench jobs write <cc>_<job>/tiled.csv
for c in gcc icx clang; do
  k=0; for t in $(ls -d "$RUN"/${c}_*/tiled.csv 2>/dev/null | sort); do k=$((k+1)); cp "$t" "$RUN/fair_${c}_r${k}.csv"; done
  echo "fair_${c}_r*.csv: $k runs"
done
if [ -n "${MFG_MARKER:-}" ]; then touch "$MFG_MARKER"; fi
