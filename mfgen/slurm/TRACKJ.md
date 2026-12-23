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
| 5 allocations | `slurm/trackj.conf.example`, `slurm/submit_trackj.sh` | `NALLOC=5`; each experiment is a job array of NALLOC allocations. |
| dry run | `tests/trackj/` | Stand-ins (mock bench_op, mock perf, stub kernels) and `run_dryrun.sh`. Never results. |

## Apply order (laptop)

1. Your tree with part8 and the Track I zip merged, as you have it.
2. `git apply mfgen_trackJ.patch` (new files only).
3. Track K's patch, in either order: Track J does not touch `mfgen/gen/emit.py`, `mfgen/kernels/` or any kernel.
4. `bash mfgen/tests/trackj/run_dryrun.sh` must print `DRY RUN PASSED`. Then delete `results_trackj_dryrun/` and `build_trackj/`.
5. **Before Shakti:** `python3 mfgen/gen/freeze_quad.py --machine skylake_gold6148` (and `--model v2 --compiler clang++` if you want v2 too), then commit the two files in `mfgen/frozen/` in a commit of their own. The script refuses to overwrite a freeze.

## On Shakti

```bash
cp mfgen/slurm/trackj.conf.example mfgen/slurm/trackj.conf   # fill partition and module names (same as shakti.conf)
module avail 2>&1 | grep -i -E 'llvm|clang'                    # pick MODULE_CLANG
bash mfgen/slurm/submit_trackj.sh --dry-run                    # prints the sbatch lines
bash mfgen/slurm/submit_trackj.sh                              # or --only "bench gs" to submit a subset
```

Afterwards:

```bash
python3 mfgen/bench/stats_mmm.py "results_trackj/bench/*.csv" results_trackj/dealii/*.csv --out mmm.csv
python3 mfgen/bench/quad/quad_regret.py "results_trackj/bench/bench_quad_*clang*.csv" --compiler clang++ \
        --frozen mfgen/frozen/quad_rules_skylake_gold6148_v1.csv --out quad_regret.csv
python3 mfgen/bench/scale_summary.py results_trackj/scale --out scale.csv
```

If Shakti has no clang module: build clang once with spack (`spack install llvm`) or use the
clang inside the oneAPI module (`icpx` is clang-based but is not the same calibration; keep it as icx).

## Things to check on Shakti (cannot be checked here)

- `perf_event_paranoid` must be 2 or lower, else every counter column stays empty (timings are unaffected). The env file in each results folder records it.
- Raw event encodings in `perf_counters.hpp` (license levels 0x0728 / 0x1828 / 0x2028, MEM_LOAD_RETIRED 0x08d1 / 0x10d1 / 0x20d1, DTLB walks 0x0e08, L3-miss stalls 0x06a3 cmask 6) come from the Skylake-SP event list. Check them once with `perf list --details | grep -A3 -i turbo_license` before trusting them.
- `perf_clock.sh` subtracts naive. Pick `RHI` so that `RHI - RLO` applies of a variant take a few seconds; rows with a difference below 2% of naive's are left empty on purpose.

## Assumptions about files I could not read

The newest tree (part8 after its first megabyte, and the Track I zip) could not be opened here, so
the scripts rely only on interfaces visible in the earlier patches. If Track I changed one, adapt the
named file:

- bench_op CLI `--op --pmin --pmax --variant --reps --target --csv --no-check`, `MFG_*` row variables, `MFG_SKIP_GS`, naive always kept, `--variant` matched by substring (a comma list works).
- `mfg::fx_entry<W,QB,KB,R,C>` and `mfg::eo_entry<W,QB,KB,DERIV,R,C>` with the MidFn signature in `fixed.hpp` (bench_quad). If a template rejects square shapes (n_q == n_d), only the `q1` tables fail to build; `build_quad.sh` reports and skips them.
- `mfgen.cost`, `model_v0.load_machine`, `model_v2.cost_v2 / load_calibration / FAIR` (freeze_quad.py).
- The `3 -> 5` allocation change in `shakti.conf` is part of the Track I zip; Track J has its own `NALLOC=5`.
