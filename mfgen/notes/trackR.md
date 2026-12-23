# Track R: per-compiler scoring, threshold baselines, statistics (24 Dec 2026)

Spec: the strict review of the 11-page draft (scoring pooled compilers; missing threshold baselines;
invalid intervals with 3-5 runs; latency term; one-sided R3). No timing runs; no frozen file edited.

## Changed / added
- analysis/score_percomp.py (new): per-compiler scoring with own-compiler model v2; rules v1, v2 own,
  v2 other, Kempf, FLOP, FLOP any-tile, FLOP + register-fit, thresholds (p>=2 deal.II, p>=3, p>=9 libCEED,
  always even-odd, always direct; tile by the model or uniform), best threshold (oracle, LODO, LORO);
  run ranges, bootstrap (CI flagged valid only with >= 10 runs), LODO geo-mean range, paired differences
  (rule minus v2 own), crossover per compiler (paired/unpaired, both definitions), three-way winner hits.
  Refuses the dev machine file on a non-dev tag. Outputs results/percomp_*_<tag>.csv.
- analysis/boot_select.py: --compiler (own v2 only), --cal, --tile-trace, dev-machine guard; layout runs
  filtered per compiler. Pooled outputs byte-identical to before (ablation, crossover).
- gen/compare_selection.py: --compiler; pooled file unchanged.
- analysis/compare_frozen.py: B = 10000 (CI reporting only, R-rules unchanged), reference hit rates of
  trivial predictors (not counted in the verdict).
- slurm/shakti_analysis.sbatch: score_percomp + boot_select per compiler with the Skylake machine file,
  march, calibration and tile traces; quad_regret per compiler; tie margin read from PREREG_v2.md.
- slurm/shakti.conf N_ALLOC 5 -> 10; trackj defaults follow.
- model/model_v1_1.py (new, candidate, not frozen): overlap-aware latency term; SCHED = 0 == v1.
- analysis/latency_overlap.py (new): llvm-mca multi-tile check + v1/v1.1 pairwise check.
- results/PREREG_v2.md (new): tie margin 0.03, per-compiler units, two-sided winner rule, baselines,
  crossover-moves condition.
- paper/paper_numbers.py: macros pc*/pd*/pcCross*/pcHits*/pcBestT*/tune*Gcc|Clang*/lat*. No existing
  macro value changed (1094 new).

## Reproduced review numbers (dev, 3 runs per compiler)
v2 own total regret: clang 16.0 / 12.1, g++ 4.9 / 0.0 (AVX2 / AVX-512). FLOP + register-fit: clang
2.7 / 14.7, g++ 49.8 / 10.3. Crossover first-win (paired): g++ 4 / 5, clang 3 / 2.

## Open
- Shakti: 10 allocations per compiler give the first valid run-level CIs.
- v1.1 is not adopted (no pairwise gain on dev); re-test on Skylake data.
