# Pre-registration v2: scoring rules for the next freeze

Written 24 Dec 2026, before any PARAM Shakti, Apple M4 or AMD Zen 3 measurement of the current kernels.
This file adds rules for predictions frozen from now on (repaired kernels, model v2 from the calibrate
job, new held-out freezes). It does not change any existing frozen file or its rules: the v1 Skylake
rules R0-R6 in `analysis/compare_frozen.py`, the M4 v1n rules in `results/frozen_pred_m4_v1n.txt` and
the quadrature freeze stay as written and are scored as written. Commit this file before the freeze it
governs, and record that commit in `results/FROZEN_README.md`.

## Tie margin

TIE_MARGIN = 0.03

A ratio r of two speeds (even-odd over direct, a pick over the measured best) is a tie when
|r - 1| <= TIE_MARGIN. Chosen before the data: dedicated Skylake-SP node, pinned core, 10 allocations,
each the median of 15-31 repetitions. A secondary analysis at 0.05 is reported next to every
primary result; the primary verdict uses 0.03 only.

## Unit of analysis and statistics

1. Each compiler (g++, clang++, icpx) is its own data set. The model scored on a compiler's runs is
   the model v2 calibrated from that compiler's code ("v2 own"); model v1 is compiler-independent and
   is scored on each compiler separately. Pooled scores over compilers are an extra, never a verdict.
2. One allocation (one SLURM job) = one run. Point estimate = median over a compiler's runs.
3. Intervals: run-level percentile bootstrap within the compiler, B = 10000, seed 1. Reported as a
   95% CI only with >= 10 runs; with fewer runs the min-max range over single runs is reported instead.
4. Comparisons between rules use paired differences (rule minus "v2 own") in percentage points of
   regret, computed on the same resample each time. A rule is better than another only if the 95%
   interval of the paired difference excludes zero.
5. Geometric means only over p = 1..8; every per-degree value is reported. Leave-one-degree-out
   geometric means are reported as a sensitivity range.

## Winner calls (two-sided R3)

For each (machine, compiler, W, p): measured winner = EVEN-ODD if best-even-odd / best-direct
> 1 + TIE_MARGIN, DIRECT if < 1 - TIE_MARGIN, else NO CLEAR WINNER. A prediction is a call among the
same three classes (a model predicts NO CLEAR WINNER when its predicted ratio is within the margin).

- HIT: predicted class equals measured class. A NO CLEAR WINNER prediction is a hit only against a
  measured NO CLEAR WINNER, and a winner prediction is never a hit against the other winner.
- Headline claim per (machine, compiler, W): the share of degrees with a HIT, reported next to the
  same share for the reference predictors below. The model's claim holds only if its share exceeds
  every reference predictor's share at that (machine, compiler, W).

Reference predictors (scored with the same rule, never predicting a tie): always even-odd, always
direct, even-odd from p >= 2 (deal.II 9.7.1 for n_q = p+2), even-odd from p >= 9 (libCEED 6be5a17),
even-odd from p >= 3, and the best single threshold fitted on the data (oracle best case; reported
also leave-one-degree-out and leave-one-run-out).

## Selection regret

Regret = measured best / measured speed of the pick, split into algorithm x tile. Baselines: the
threshold rules above with (a) the model's tile and (b) a uniformly drawn tile; FLOP count with a
uniformly drawn tile; FLOP + register-fit tile; Kempf et al.'s cost; exhaustive timing of every
candidate (with its tuning cost). The model's selection claim holds at a (machine, compiler, W) only if
the paired difference against the best single threshold (fitted leave-one-run-out) is above zero with
its 95% interval excluding zero.

## Crossover

Both definitions are reported per compiler: first-win (smallest p with ratio >= 1) and always-wins
(smallest p from which ratio > 1 at every higher p; 9 = never), with the paired estimator (each run's
own ratio, median over runs) as primary. "The crossover moves" is claimed only between two
(machine or W, compiler) settings whose first-win 95% intervals do not overlap.

## Scripts

`analysis/score_percomp.py` implements every rule above (`--margin` reads TIE_MARGIN from this file in
`slurm/shakti_analysis.sbatch`); `analysis/boot_select.py --compiler` gives the per-compiler crossover,
ablation and autotuning proxy.
