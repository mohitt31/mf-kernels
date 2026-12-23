# Track X: review rows 13, 12, 5, 14 without Shakti (23 Dec 2026)

Nothing was timed on the dev VM. All numbers come from the committed fair (6 runs) and layout (6 runs)
CSVs. Model v1 and every frozen file are untouched: `analysis/compare_frozen.py --machine dev` prints
"model_v1.py predict (current) reproduces the frozen file", and the ablation patches module attributes
in its own process only.

## Files
- `analysis/boot_select.py`: rows 13 (crossover, both definitions, paired + unpaired), 12 (ablation),
  5 (offline autotuning proxy); writes `results/boot_{eo_ratio,crossover,ablation,ablation_layout,autotune}_dev.csv`.
  `--results DIR --fair-glob '**/tiled.csv' --layout-glob '**/layout*.csv' --tag shakti` for Shakti data.
- `bench/autotune.cpp`: the real exhaustive autotuner (row 5); `--check` = correctness only.
- `slurm/shakti_autotune.sbatch`: builds and runs it (31-rep and 5-rep tuners), one core, 45 min.
- `analysis/autotune_report.py`: model pick vs autotuner pick time ratio + tuning wall time from its CSVs.
- `audit/audit.py --uica DIR`: uiCA cycles next to llvm-mca (row 14).
- `paper/paper_numbers.py`: new macros (section 9), all meant to be wrapped in `\prelim{}` in the text.

## Reproduction of the earlier review (row 13)
The handoff's `boot_fair.py` run on this tree's CSVs gives byte-identical output (AVX2 regret 1.161
[1.080, 1.477], AVX-512 1.026 [1.012, 1.066]; always-wins crossover 5 [3, 8] and 7 [3, 7]). Its
estimator is the *unpaired* one here. Pairing (per-run ratio first) is the better design on a machine
whose clock swings between runs, and moves the point estimates to p = 3 for both widths and both
definitions, with intervals that are still wide (README finding 60).

## Macro names (numbers.tex)
- Crossover: `\crossFirstPairedTwo`, `\crossFirstPairedWide`, `\crossAlwaysPairedTwo`, `\crossAlwaysPairedWide`,
  same with `Unpaired`; each also `...CI` (95% CI, e.g. 3--7) and `...AtThree` (share of replicates at p = 3).
- Per degree (paired): `\pEoTwoOne` .. `\pEoTwoEight`, `\pEoWideOne` .. `\pEoWideEight` (P even-odd faster);
  `\eoRatioTwoOneCI` .. `\eoRatioWideEightCI` (95% CI of the ratio).
- Table: `\crossoverTable` (booktabs tabular, entries already wrapped in `\prelim`): per p, paired ratio [CI]
  and P(eo faster) for both widths.
- Ablation (loss %): `\abl{Vone|VtwoClang|VtwoGcc}{None|NoLat|NoSpill|NoTie}{Two|Wide}` and `...CI`
  (NoTie only for v2).
- Layout ECM ablation: `\layoutHits{None|NoEcm}{Two|Wide}` (e.g. 7/8).
- Autotuning proxy (held-out loss %): `\tune{ModelVone|ModelVtwoClang|VoneTopTwo|VoneTopThree|VtwoClangTopTwo|VtwoClangTopThree|All}{Two|Wide}`.

## For the Shakti chain (another track owns run_all_shakti.sh)
Add one step after the first gcc bench job (needs results/compare_selection_dev.csv, which is committed):
```
# run_all_shakti.sh, next to the baselines submission:
for c in $COMPILERS; do
  submit autotune_$c "--dependency=afterok:${BENCH1[$c]}" --export=ALL,MFG_CC=$c mfgen/slurm/shakti_autotune.sbatch
done
# shakti_analysis.sbatch, after the existing analysis:
python3 mfgen/analysis/autotune_report.py "$RUNDIR" --out "$RUNDIR/autotune_report.csv"
python3 mfgen/analysis/boot_select.py --results "$RUNDIR" --fair-glob '**/tiled.csv' --layout-glob '**/layout*.csv' --tag shakti
```
`shakti_autotune.sbatch` reads `SHAKTI_CLANG_MODULE` from shakti.conf for MFG_CC=clang (CHANGE_ME until set).
`paper_numbers.py` reads the `boot_*_dev.csv` names; for the final build point it at the Shakti copies
(rename `--tag shakti` outputs or add a `--tag` read there; left for the merge).

## Left
- uiCA install (blocked here: uops.info not reachable); run `setup.sh` on the laptop/Shakti, then `audit.py --uica`.
- Real autotuning numbers (Shakti job above).
- The ablation is kernel-level on 8 degrees x 2 widths of one noisy machine; repeat on Shakti with `--tag shakti`.
