# Track G: one command for every number and figure

Goal: when the PARAM Shakti CSVs arrive, one command regenerates every figure and every number of the
paper and the poster. No number is copied by hand.

```
bash mfgen/paper/make_all.sh                                   # dev CSVs, numbers print orange
bash mfgen/paper/make_all.sh --results mfgen/results/shakti \
     --machine skylake_gold6148 --tag "PARAM Shakti" --final    # paper machine, numbers print black
```

It runs four steps:

1. `paper_numbers.py` writes `numbers.tex` (macros) and `numbers.json` (for the poster).
2. `figs.py` writes the paper PDFs and the `--poster` PNGs.
3. A LaTeX build runs in a temporary copy, through cs-bridge, or latexmk/pdflatex if cs-bridge is absent. The step fails on any `!` error or undefined control sequence.
4. A diff lists every poster number that changed against the previous `numbers.json`.

Tested on the dev CSVs:
- The paper builds to 8 pages with 0 errors and 0 warnings.
- 82 numbers are generated and none are missing.
- Change detection was tested by editing one value.
- `--final` switches `\devdatafalse`.

## Files
- **`mfgen/paper/paper_numbers.py`**
  - The directive called this `numbers.py`. It was renamed because a file called `numbers.py` next to `figs.py` shadows the stdlib `numbers` module, and that breaks `statistics` and `decimal`.
  - Every macro in `numbers.tex` carries a `% name: CSV + statistic` comment.
  - A value that cannot be computed becomes a red `[missing: why]` and is listed in the JSON. It does not stop the build.
- **`mfgen/paper/main.tex`**
  - Every `\prelim{...}` now holds macros only, with no literal digits.
  - `\prelim` prints orange when `\devdatatrue` and black when `\devdatafalse`. The switch is set by `numbers.tex`.
- **`mfgen/paper/figs.py`**
  - New `fig_roofline`, `fig_scaling` and `fig_scaling_size`.
  - A figure whose data are absent prints a clear message and is skipped.
- **`mfgen/paper/make_all.sh`**: the single command above.

## Statistics
- **Even-odd / direct ratio.** For each run file `fair_*_r*.csv`, best even-odd GFLOP/s divided by best direct, with the same pairing as `fig_crossover`. The macro reports the median over runs.
  - A range "a--b" is the min and max of those medians over the stated degrees.
  - The crossover is the first p with median > 1.
- **fx vs blocked.** `bench_op.csv`, falling back to `bench_op_dev_fx.csv`. Ratio = max(fx_t4q2k4, fx_t4q4k2) / blocked, using medians over reps, over BP1/BP3 and p = 1..8. Reported as median, IQR and minimum.
- **Layout and permute.** Per `layout*.csv` run, the median over runs.
- **Regret.** Read as given by `*_regret_dev.csv`: geometric mean, worst case, and the number of perfect picks.
- **Model agreement.** Read from `model_v1_validation.csv` and `model_v1_counts.csv`.
- **Frozen ranges.** Parsed from section 1 of `frozen_pred_skylake_v1.txt`, which is read only.
- **Static numbers.** These are flagged in `numbers.json["static"]` and printed by `make_all.sh`. They need a CSV before the final paper:
  - `gsShareRange`: needs the gsline/nogs CSVs.
  - `tplUnrollSpills` (229, README finding 14).
  - `gccUnrollSpills` (228, notes/trackA.md).

## Roofline (fig_roofline)
- **FMA peak.** From the microbenchmark `port` rows with zero permutes: peak = 2 k W / t, with k independent FMA chains of W doubles in t seconds, taking the maximum over k.
  - Dev result: 64 GFLOP/s for AVX2 and 124 GFLOP/s for AVX-512, per core.
- **Memory roof.** The 1-thread STREAM triad from any `stream*.csv`, which is the output of `slurm/shakti_stream.sbatch`. The dev VM has no STREAM CSV, so the plot draws no memory roof and says so. No timing run was made here.
- **Intensity.** FLOP per DoF is gflops·1e9/dofs_per_s, the standard sum-factorisation count. Bytes per DoF is 24: u read, plus v read and write. This makes the intensity an upper bound. The count excludes:
  - element-map index traffic, about 4(p+1)³/p³ B/DoF with the index gather;
  - quadrature data. bench_op uses affine geometry and one cached qdata block, so it adds no memory traffic. A general mesh would add 8 n_q³/p³ B/DoF for BP1 and 48 n_q³/p³ B/DoF for BP3.
- **Dev points.** Every point sits at 7–70 FLOP/B, which is far right of any plausible single-core ridge (60–124 GFLOP/s over roughly 10–15 GB/s). So the single-core operator is in-core bound, which supports the in-core model. Shakti STREAM data will confirm or refute this.

## Scaling (fig_scaling, fig_scaling_size)
- **fig_scaling** reads `throughput_<device>_N<N>.csv`, written by `baselines/shakti_baselines.sbatch` through `run_throughput.sh`.
  - Node DoF/s is the sum over ranks of each rank's median over reps, then the median over job files.
  - The series are MFEM PA, libCEED xsmm and libCEED+mf-gen, plus the bench_op variants fx_t4q2k4, fx_eo4q2k2 and mf-gen.
  - The dashed line is the STREAM triad at N threads divided by 24 B/DoF. The default case is BP3, p = 4.
- **fig_scaling_size** needs at least 2 problem sizes per series at one core. The current sbatch uses a single `--target`, so it will be skipped until the single-core part is rerun with several targets.
- Both figures were exercised on synthetic CSVs in /tmp, which were not committed. Both pass the width and overlap checks in paper and poster mode.

## Discrepancies found by computing from the CSVs
These are now corrected in the text.

- **Even-odd/direct at p ≤ 2.** The old text said 0.70–0.82, which came from `fair_eo_vs_direct_summary.csv` with a different kernel pairing. The fair CSVs, paired as in the figure, give **0.77–0.90**.
  - At p ≥ 4 the range is **1.06–1.44**, with **no** degree where a width loses. The old text claimed an exception near p = 6.
- **fx vs blocked.** The old text said "1.5–2× at every p", which is false: BP3 at p = 4 is **0.74×**. The data give a median of 1.7× and an IQR of 1.5–1.8×, and the text now says that.
- **Rounding.** The FLOP-rule AVX2 regret is 12.2 (the text had 12.1), and the v2 clang AVX-512 regret is 1.4 (the text had 1.5).
- **Typesetting.** A range inside math mode printed as "13 − −14". Range macros are now placed outside `$...$`.
