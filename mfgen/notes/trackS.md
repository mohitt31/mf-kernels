# Track S: BP3 with the collocation gradient

Goal (strict review, Sec. 3): deal.II computes the BP3 gradient for n_q = p+2 (p >= 2) by
interpolating to the Gauss points once and differentiating there with the square collocation
matrix, so the 8 + 8 rectangular-pass scheme of operator_fused.hpp does more work than the
baseline it is compared with. Nothing in this track was timed.

## What was added
- `kernels/colloc.hpp`: `build_colloc_D` (barycentric, exact parity enforced), `bp3c_elem_f<W>`
  (3 B passes, 3 square D passes, metric, 3 D^T passes summed, 3 B^T passes), `bp3c_flops_per_cell`.
- `kernels/fixed.hpp`: square shapes (3,3)..(10,10) in `MFG_SHAPES` (fx_for / eo_for / fx_any / eo_any).
- `bench/bench_op.cpp`: variants `col_t4q2k4`, `col_t4q4k2`, `col_eo4q2k2`, `col_eo4q1k4`,
  `col_mfgen_gen` (BP3 only; layout column gets `+colloc_grad`; nominal FLOPs from bp3c_flops_per_cell).
- `bench/cg_bp3.cpp`: the same scheme, `col_t4q2k4,col_eo4q2k2,col_mfgen_gen` in the default list.
- `bench/bp3_fma_count.cpp` + `analysis/bp3_fma_counts.py` -> `results/bp3_fma_counts.csv`; macros
  `colGradExtraPct{One..Eight}`, `colGradCallsRect`, `colGradCallsColloc`, `colGradFromP`, `colGradExtraRange`.
- `kernels/test_colloc.cpp`: D exact on monomials; every FAIR template on every square shape.
- `model/model_v2.py`: `SQUARE_SHAPES`, `calibrate --square` (own TU, merged; old rows unchanged).
- `gen/mfgen2.py`: square derivative passes in the selection (template candidates only).
- `kernels/gen/mfgen_auto2_W{4,8}.hpp`: regenerated, additions only; `test_auto2.cpp` checks them.
- `gen/freeze_colloc.py`: model v1 freeze of the square passes (FAIR set and v1's full set).
- `slurm/shakti_calibrate.sbatch`: `calibrate --square` after the main calibration (before freeze_v2).
- Corrected: operator_fused.hpp, README and paper said the gradient takes 7 contractions; it takes 8.

## Multiply-adds per element and lane (direct kernels; even-odd in the CSV)
| p | 8+8 scheme | collocation | extra of 8+8 |
|---|---|---|---|
| 1 | 636 | 714 | -11% |
| 2 | 2448 | 2424 | +1% |
| 3 | 6680 | 6190 | +8% |
| 4 | 14880 | 13236 | +12% |
| 5 | 28980 | 25074 | +16% |
| 6 | 51296 | 43504 | +18% |
| 7 | 84528 | 70614 | +20% |
| 8 | 131760 | 108780 | +21% |
The reviewer's 12% (p = 4) and 21% (p = 8) are confirmed.

## Correctness
- bench_op, all variants, --target 30000 --reps 1: 0 WRONG with g++ and clang (native), col_* also
  with -march=haswell; max relative difference to naive 1.8e-15.
- cg_bp3 --n 4 / --n 3: iterations and errors equal to naive for every col_* variant, p = 1..8.
- test_colloc: 360 cases (AVX-512 build), 240 (haswell), 0 failures; D exact to 6e-15.
- test_auto2 W = 4 and 8, g++ and clang (and haswell W = 4): 40 entries, 0 failures.
- test_gen (1776 / 864 cases), test_gen_trackK (5328 / 2592), test_tiled: 0 failures.

## Not done
- libCEED backend: not changed (its basis interface is per pass; a collocated-gradient path needs
  libCEED's own collocated-grad hooks). The libCEED baselines keep libCEED's own policy.
- The fair kernel benchmark (single x passes) was not extended to square shapes; square passes are
  measured inside the BP3 operator (bench_op col_*) and selected by the model.
- No emitted (gen_kernels.hpp) kernels for square shapes: emit.py is being changed by another track.
- No committed v1 freeze for the square passes: run `python3 mfgen/gen/freeze_colloc.py --machine
  skylake_gold6148` (and zen3/m4 machines if wanted) in the re-freeze step after the kernel fixes,
  commit the CSV + sha256 alone, before any Shakti run.
- After merging with the kernel-fix track: re-run `model_v2.py calibrate --with-gen` then
  `--square`, regenerate both dispatch tables with mfgen2.py, rerun test_auto2 and bench_op.
