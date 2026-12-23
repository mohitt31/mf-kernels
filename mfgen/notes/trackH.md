# Track H — one-command Shakti campaign + frozen-prediction verdict (2026-12-23)

No timing runs were made on the dev VM. Only build/crash checks, parsing tests and a fake-sbatch dry run.

## What exists now
- `slurm/shakti.conf` — the only file with site values (partition, gcc/icx modules, optional account/qos/python,
  N_ALLOC=3, N_ALLOC_BASELINES=1, COMPILERS, RUN_BASELINES). All sbatch scripts source it; the partition is
  passed with `-p` by the driver (an `#SBATCH -p` line cannot read variables).
- `slurm/run_all_shakti.sh` — chain: microbench → stream → bench {gcc,icx} × N_ALLOC (separate allocations)
  → baselines (after the first gcc bench, which publishes `build_shakti/bench_op_gcc`) → analysis (afterany).
  Markers `.done_<step>`, job ids in `jobs.tsv`, logs in `results/shakti/<RUN_TAG>/`. Modes: `--dry-run`, `--status`.
  Resume rule: done → skip; queued/running → reuse id as dependency; otherwise resubmit; analysis always reruns.
- `slurm/shakti_microbench.sbatch` (new), `slurm/shakti_analysis.sbatch` (new).
- `shakti_bench.sbatch`: per-job build dir (`build_shakti/job_<id>`; N allocations may run at once on a shared
  home), `MFG_SKIP_MICROBENCH`, `MFG_OUTROOT`, `MFG_MARKER`, atomic publish of `bench_op_<cc>`.
- `microbench/gen_microbench.py`: new `l2bw` family — literal-asm streaming loads (8 independent aligned
  vmovapd per chunk) and a load+store copy, buffers 16 KiB … 4 MiB, AVX2 and AVX-512, bytes/cycle from the
  same-run clock. `--smoke` runs each l2bw kernel once (no timing). Compiled with g++ -march=native here and
  smoke-ran clean.
- `analysis/compare_frozen.py` — rules R0–R6 in the header (stated before data). Verifies the frozen hashes via
  `git show 7341445:mfgen/<path>`, the working copies, and that `model_v1.py predict` still reproduces the file.
  Hierarchical bootstrap CI over allocations via `bench/stats.boot_median`. gcc decides; icx shown alongside.
- `analysis/update_machine_file.py` — writes `machines/skylake_gold6148_measured.yaml` (line-based, comments kept,
  each change tagged `# MEASURED <date> (was …)`); refuses the original path and checks its hash before/after.
- `slurm/SHAKTI_DAY1.md` — Mohit's checklist.

## Tests done
- `bash -n` on every script in slurm/ and baselines/.
- Fake `sbatch`/`squeue` shim: 10 jobs, dependencies as intended (bench afterok microbench+stream, baselines
  afterok first gcc bench, analysis afterany all). Resume run: done steps skipped, alive jobs reused, dead ones
  resubmitted, dependencies dropped for done steps. `--status` and `--dry-run` checked.
- `compare_frozen.py --machine dev` on the dev CSVs: runs, output marked DEV everywhere, hashes all OK.
  Shakti-mode globbing tested on a /tmp tree built from dev CSVs (gcc_*/icx_* dirs) plus a SYNTHETIC
  l2bw/STREAM fixture (made-up numbers, not committed) to exercise the secondary-row selection.
- `shakti_analysis.sbatch` run locally on that tree: exit 0, VERDICT.txt + verdict.csv + measured yaml + tgz.

## Caveats / decisions
- N_ALLOC=3 → bootstrap CI over 3 allocation values is coarse; the verdict uses point estimates (R0), the CI
  column only says firm vs straddling. More allocations = set N_ALLOC higher, nothing else changes.
- W=8 within kernels exist only for k4/k8; frozen row "W=8 k2" is reported NO DATA (never counted).
- R2 crossover is defined as "≥1 from this p through p=8"; with that definition the frozen W=4 row has no
  crossover (p=8 is 0.83) and W=8 crosses at p=1.
- R6 needs the microbench clock; without it R6 is NO DATA, the clock-free rules R1–R5 still decide.
- The dev-VM verdict numbers are meaningless for Skylake (different core); they only prove the pipeline.
- stream.c is fetched on the login node by the driver (compute nodes may lack internet).
