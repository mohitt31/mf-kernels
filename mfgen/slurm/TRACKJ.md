# Track J: PARAM Shakti benchmark scripts (written, not run)

Everything here is **new files only**. No existing file is edited, so the patch applies on top of
any later tree (part8, Track I, Track K) without conflicts. Nothing timing-related was run as a
result; the dev VM was used only for syntax checks and a dry run with stand-ins.

## What it adds

| Scope item | Files | What it does |
| --- | --- | --- |
| clang on Shakti | `slurm/shakti_trackj_bench.sbatch`, `slurm/add_clang_hint.sh` | Builds and runs bench_op and bench_quad with `COMPILERS` (default `clang`), optional static audit with clang (`RUN_AUDIT=1`, model v2's best calibration is clang). `add_clang_hint.sh` prints where the existing scripts list `gcc icx` so clang can be added there too (read-only). |
| per-kernel effective clock | `bench/perf_counters.hpp`, `bench/quad/bench_quad.cpp`, `slurm/perf_clock.sh`, `slurm/shakti_trackj_clock.sbatch` | Kernel level: bench_quad reads cycles, ref-cycles, instructions and the Skylake-SP AVX license counters around each kernel's own timed loop. Operator level: `perf_clock.sh` uses a difference method (bench_op always also times naive) for every variant, AVX-512 and AVX2-only builds. |
| 20-core and 40-core runs | `slurm/shakti_trackj_scale.sbatch`, `bench/scale_summary.py` | Rate mode: 1, 10, 20, 40 pinned copies of the single-core operator (compact or spread over sockets), node throughput and parallel efficiency. |
| gather/scatter counters | `bench/bench_gs.cpp`, `slurm/shakti_trackj_gs.sbatch` | Gather and scatter alone (idx and line modes) with L1D/LLC/dTLB misses and Skylake MEM_LOAD_RETIRED / DTLB walk / L3-miss stall counters, plus in-situ perf on bench_op with and without `MFG_SKIP_GS=1`. |
| min / median / max | `bench/stats_mmm.py` | Pooled min/median/max and min/median/max of the per-allocation medians, for bench_op, deal.II and bench_quad CSVs. Complements the bootstrap CIs in stats.py. |
| two new quadrature rules | `bench/quad/gen_quad_bench.py`, `bench/quad/build_quad.sh`, `bench/quad/bench_quad.cpp`, `bench/quad/quad_regret.py`, `gen/freeze_quad.py` | Kernel-level data for n_q = p+1 (square shapes) and n_q = p+3 next to p+2. 3 rules x 8 degrees x value/derivative = 48 points per width on the interpolation orientation (the integration orientation adds more for p+2 and p+3). Same fair kernel set and geometry as `mfgen.py regret`. |
| deal.II baseline | `baselines/dealii/build_dealii.sh`, `CMakeLists.txt`, `dealii_bp.cc`, `slurm/shakti_trackj_dealii.sbatch` | Pinned minimal deal.II (v9.7.1, no MPI/TBB) and a MatrixFree BP1/BP3 driver in bench_op's CSV schema, n_q offsets 1, 2, 3. |
| 10 allocations | `slurm/trackj.conf.example`, `slurm/submit_trackj.sh` | `NALLOC=10` (from shakti.conf N_ALLOC); each experiment is a job array of NALLOC allocations. |
| dry run | `tests/trackj/` | Stand-ins (mock bench_op, mock perf, stub kernels) and `run_dryrun.sh`. Never results. |

## Status in the repo (merged, track J2)

- Merged into the main tree; site values (partition, account, QOS, modules, N_ALLOC, nominal clock) come from
  `shakti.conf`. `trackj.conf` is optional (walltimes, CXX names, CLOCK_BUILDS, overrides).
- `run_all_shakti.sh` submits every experiment below as N_ALLOC separate jobs (`tj_<exp>_<r>`, ALLOC=r, results
  under `mfgen/results/shakti/<RUN_TAG>/trackj/<exp>/`), with the same resume / `--status` / `--dry-run` as the
  rest; the analysis job writes `TRACKJ_SUMMARY.txt`, `trackj_quad_regret.csv`, `trackj_mmm.csv`,
  `trackj_scale.csv`, which `paper/paper_numbers.py --results <run>` turns into macros.
- `submit_trackj.sh` (job arrays) still works for running Track J alone.
- Frozen before Shakti: `results/frozen_pred_quad_skylake_gold6148_v1.{csv,sha256}` (model v1, commit of its own,
  see `results/FROZEN_README.md`). `quad_regret.py` checks it before scoring.
- Checked on the dev VM (no timing): bench_quad against the real `fixed.hpp` kernels, all 6 tables, g++ and
  clang++ (-march=native, AVX-512) and g++ -march=haswell (W=4): 440 / 440 / 240 entries, 0 wrong
  (`bench_quad --check-only`); dry run with stand-ins passes; fake-sbatch test of the whole chain (45 jobs,
  dependencies, resume, status).

After Shakti, by hand if needed:

```bash
python3 mfgen/bench/stats_mmm.py "<run>/trackj/bench/*.csv" "<run>/trackj/dealii/*.csv" --out mmm.csv
python3 mfgen/bench/quad/quad_regret.py "<run>/trackj/bench/bench_quad_*.csv" --compiler clang++ \
        --frozen mfgen/results/frozen_pred_quad_skylake_gold6148_v1.csv --out quad_regret.csv
python3 mfgen/bench/scale_summary.py <run>/trackj/scale --out scale.csv
```

## Things to check on Shakti (cannot be checked here)

- `perf_event_paranoid` must be 2 or lower, else every counter column stays empty (timings are unaffected). The env file in each results folder records it.
- Raw event encodings in `perf_counters.hpp` (license levels 0x0728 / 0x1828 / 0x2028, MEM_LOAD_RETIRED 0x08d1 / 0x10d1 / 0x20d1, DTLB walks 0x0e08, L3-miss stalls 0x06a3 cmask 6) come from the Skylake-SP event list. Check them once with `perf list --details | grep -A3 -i turbo_license` before trusting them.
- `perf_clock.sh` subtracts naive. Pick `RHI` so that `RHI - RLO` applies of a variant take a few seconds; rows with a difference below 2% of naive's are left empty on purpose.

## Interfaces, checked against the real tree (track J2)

- bench_op CLI `--op --pmin --pmax --variant --reps --target --csv --no-check`, `MFG_*` row variables,
  `MFG_SKIP_GS`, naive always kept, `--variant` matched by substring: as assumed.
- `mfg::fx_entry<W,QB,KB,NQ,ND>` / `mfg::eo_entry<W,QB,KB,DERIV,NQ,ND>` (MidFn signature) in `fixed.hpp`: as
  assumed; the square q1 shapes compile and pass.
- `mfgen.cost`, `model_v0.load_machine`, `model_v2.cost_v2 / load_calibration / FAIR`: present. Fixed in
  `freeze_quad.py`: v2 calibration rows are keyed by `model_v2.tmpl_name` (was `<fair>_p<p>`), output goes to
  `results/frozen_pred_quad_*` with a multi-file `.sha256` like the other freezes.
- Fixed elsewhere: two config files -> site values only in `shakti.conf`; `COMPILERS` clash (shakti.conf's list
  vs Track J's) -> Track J uses `TRACKJ_COMPILERS`; shared `build_trackj/<comp>_*` dirs raced between parallel
  allocations -> one build dir per job; `quad_regret.py`'s FLOP rule was "always even-odd" -> the paper's FLOP
  count (`gen/baseline_kempf.flops`), same as `gen/compare_selection.py`; `shakti_bench.sbatch` treated any
  compiler other than icx as gcc -> explicit clang branch.
