# Track T: model v1.1 and its freeze (24 Dec 2026)

Branch trackT, base 1697ecd. No timing runs (compile, static audits, ptrace traces, Python only).

## Commits

| commit | content |
| --- | --- |
| 63216e9 | model v1.1, v1n.1, predictors, freeze scripts, count checks |
| **08eae8f** | **FREEZE**: the v1.1 prediction files and their .sha256, nothing else |
| 0533a62, 388694d | FROZEN_README (freeze commit, disclosure), scorer, wiring into Shakti analysis / run_m4 / run_zen3 |
| 40960e5 | run_all_shakti.sh: full candidate space job |
| (this one) | README findings 69-72, this note |

## 1. Model v1.1 (`model/model_v1_1.py`)

The five count changes of notes/trackQ.md section 7, in `contract_fx` / `contract_eo_fx`:

1. even-odd recombine: add = 2 nqb KB, store = 2 nqb KB, no multiplies;
2. even-odd q-block (main and row-pair remainder): chains 2 nqb KB NA, NA = nsplit(2 nqb KB, NI); recombine
   add and zeroing += 2 nqb KB (NA - 1);
3. even-odd middle row: chains KB NAm, NAm = nsplit(KB, nt); add and zeroing += KB (NAm - 1);
4. direct q-blocks (main and row remainder): chains nqb KB NA, NA = nsplit(nqb KB, ND); add and zeroing
   += nqb KB (NA - 1);
5. direct spectator tail: chains NQ NAt, NAt = nsplit(NQ, ND); add and zeroing += NQ (NAt - 1).

`nsplit` is tiled.hpp's `mfg_nsplit` line for line (MIN_CHAINS = 8, the kernels' default, also on NEON).
Everything else is model v1's code: every function of model_v1 is re-bound (same code object, new globals)
so that it calls the v1.1 kernels; `view(module, attr)` does the same for modules that import v1
(mfgen.py, predict_heldout.py, model_v1n.py). Nothing hashed is edited. Checks: with MIN_CHAINS = 1 the v1.1
direct kernel reproduces v1 exactly on every (W = 4, NQ, ND, QB, KB, pass) tried; `model_v1.py predict`
still reproduces frozen_pred_skylake_v1.txt; the overlap-aware latency candidate (`overlap_aware`) is kept,
OFF by default, and still reproduces v1 with SCHED = 0 (latency_overlap.py).

Decision recorded: v1's register (spill) term keeps v1's accumulator count (nqb KB), as the task's
"everything else is v1" requires. `REG_SPLIT = True` (counting chains x NA there) is a sensitivity
variant, not frozen: Skylake AVX2 p = 4, 5, 8: 0.90 / 1.03 / 0.86 -> 0.82 / 0.95 / 0.83; Zen 3:
0.78 / 0.90 / 0.67 -> 0.69 / 0.80 / 0.64; AVX-512 unchanged (`check_counts_v1_1.py --reg-split`).

`model/model_v1n_1.py` = `view(model_v1n, "v1")`: the cross-element layout and the y/z passes of the within
layouts change, the NEON within x pass does not (no contract_fx in it).

## 2. Count check against the new kernels

- `analysis/check_counts_v1_1.py` -> `results/model_v1_1_counts.csv`: every innermost FMA loop of the FAIR
  template kernels in `results/audit_v2_native.csv` (528 compiled kernels: 7 tiles x 24 shapes x value/deriv,
  g++ and clang, 1512 loops) against the blocks the model charges (Acc.blocks). Exact = same N_FMA and N_ADD
  (add + sub + mul).

  | | direct exact | even-odd exact | even-odd FMA only | unmatched |
  | --- | --- | --- | --- | --- |
  | v1.1 g++ | 142/142 | 244/569 | 19 | 306 |
  | v1.1 clang++ | 163/163 | 142/638 | 92 | 404 |
  | v1 g++ | 77/142 | 62/569 | | |
  | v1 clang++ | 79/163 | 44/638 | | |

  The even-odd "loops" without a match are textual ranges (label .. backward branch): pieces of a
  straight-line spectator group, or a rolled main-block loop whose range also covers the next group's
  pre-combine (clang). Direct tails unrolled by the compiler (x2, x4) are matched as u copies of the tail.
- `analysis/trace_counts_v1_1.py` -> `results/model_v1_1_trace_counts.csv`: audit_eo.py's ptrace tracer
  (unchanged), executed FMA and add per spectator group, 48 even-odd template kernels (W = 4 q2k2/q1k4,
  W = 8 q2k4/q4k2, p = 3..8, g++ and clang): **v1.1 48/48 exact, v1 0/48** (v1's adds include the two
  multiplies and miss the split adds; FMA counts agree for both).

## 3. Freeze (08eae8f)

Generated with `heldout/predict_v1_1.py {skylake,zen3,m4} --write`, `gen/freeze_quad_v1_1.py`,
`gen/freeze_colloc.py --model v1_1`. Tie margin read from PREREG_v2.md (0.03; secondary 0.05).

| | v1: first-win / always-wins, calls | v1.1 |
| --- | --- | --- |
| Skylake W=4 x pass | 1 / never, T D E D D D D D | 3 / never, D D E D E D T D |
| Skylake W=8 x pass | 1 / 1, E E E E E E E E | 2 / 2, T E E E E E E E |
| Zen 3 W=4 x pass | 1 / never, E D T D D D D D | 1 / never, T D T D D D D D |
| Zen 3 operator BP1, BP3 | 1 / never, E D D D D D D D | none / never, D at every p |
| M4 operator BP1, BP3 | 1 / 4, E D T E E T E T | 4 / 4, D D D E E E E E |
| M4 x pass (not measured) | 1 / 6 | 3 / 3 |
| mf-gen picks, even-odd share, W = 4 (Skylake, Zen 3) | 4/32 | 28/32 |
| mf-gen picks, even-odd share, W = 8 (Skylake) | 30/32 | 30/32 |

Layout (Skylake W=4): v1.1 moves p = 5 from C to W (W=4 predicted winner C C C C W W C C), calls with
ties C C C C T W T T; W = 8 unchanged.

## 4. Scoring and wiring

- `analysis/score_frozen_v1_1.py` (no pandas; runs on the Mac): verifies hashes and that predict_v1_1.py
  reproduces the files; rules E/X/P/L(/O) for Skylake and Zen 3, O/X/W1-W3/L1-L2 for the M4, per compiler,
  references beside; `--v1` scores frozen_pred_zen3_v1 / frozen_pred_m4_v1 (no rules of their own) with
  compare_frozen.py's R1/R2/R4/R5 imported unchanged and always-eo / always-direct / p >= 3 beside.
  Skylake v1 stays with compare_frozen.py (unchanged).
- shakti_analysis.sbatch: VERDICT_v1_1.txt / verdict_v1_1.csv, quad regret of the v1.1 picks per compiler,
  fullspace listing. run_m4.sh: hash checks of v1n and v1n.1, scorer with --v1. run_zen3.sh: v1.1 hash check,
  scorer with --v1 as step 8.
- run_all_shakti.sh: fullspace_<cc> after calibrate + microbench + stream (afterok). Dry run checked
  (calibrate 900001 -> microbench 900002 -> stream 900003 -> fullspace_* afterok:900001:900002:900003),
  `--status` lists the three jobs, bash -n on all changed scripts.
- Pipeline tests: dev CSVs (Skylake v1.1 file), a fake Zen 3 directory made of dev CSVs, a synthetic M4
  directory (random numbers, only to exercise the code). Not results.

## 5. Verification at the end

- `sha256sum -c` from mfgen/ on all ten frozen .sha256 files: all OK except the known model/model_v1.py line
  of frozen_pred_skylake_v1.sha256; `compare_frozen.py --machine dev` verifies that file through
  `git show 7341445:` and the predict path: all OK.
- `bash mfgen/paper/make_all.sh`: 11 pages, 0 errors, 0 undefined, 0 numbers changed (the regenerated figure
  PDFs differed only in metadata and were not committed).

## 6. Open

- The AVX2 FAIR even-odd prediction (Skylake, Zen 3) still has even-odd behind at most degrees, which the
  review flags as against the literature; v1.1 does not touch the E/O register term that drives it.
- No scorer for the collocation freeze yet (frozen_pred_colloc_*_v1_1.csv): the bench_op col_* rows need a
  per-pass timing or the operator-level comparison to be defined before the Shakti run.
- Timestamped external archive of the freeze (review: a Git branch can be rewritten): not done here
  (outward-facing; needs the author).
- `paper/REVIEW_2026-12-24.md` is still untracked (left as found).
