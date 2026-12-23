# Track J / J2: Shakti benchmark scripts (23 Dec 2026)

Track J was written in a separate session that could not see the current tree (only the public repo and
the first megabyte of the part-8 patch). Track J2 merged it into the tree with Track I and checked every
interface. Nothing was timed on the dev VM.

## What was merged
`git apply` of the 27-file patch (new files only, applied cleanly). See `slurm/TRACKJ.md` for what each file
does.

## Interface check and fixes
| assumed | real tree | action |
|---|---|---|
| bench_op flags, `MFG_*` row env, `MFG_SKIP_GS`, substring `--variant` | same | none |
| `fx_entry` / `eo_entry` MidFn templates in fixed.hpp | same; square shapes compile | none |
| `mfgen.cost`, `model_v0.load_machine`, `model_v2.cost_v2/load_calibration/FAIR` | present | v2 calibration key fixed (`tmpl_name`) |
| own `trackj.conf` with PARTITION / MODULE_* / NALLOC | site values live in `shakti.conf` | Track J reads `shakti.conf`; `trackj.conf` optional overrides |
| `COMPILERS` (Track J: clang) | `shakti.conf` sets `COMPILERS` for the main benchmark | Track J uses `TRACKJ_COMPILERS`; command-line `COMPILERS` still wins |
| `build_trackj/<comp>_*` | allocations run in parallel on shared home | one build dir per job (`tj_build_dir`) |
| results under `results_trackj/` | campaign results under `results/shakti/<RUN_TAG>/` | `TJ_OUTROOT` set by run_all_shakti.sh |
| FLOP rule in quad_regret = always even-odd | paper's FLOP rule = fewest FLOPs (`baseline_kempf.flops`) | aligned |
| freeze into `mfgen/frozen/`, CSV-only hash | `results/frozen_pred_*`, multi-file `.sha256` | aligned |
| clang only in Track J | `shakti_bench.sbatch` built any non-icx compiler as gcc | clang branch; `COMPILERS="gcc icx clang"` |
| no model v2 audit on Shakti | v2 needs the Shakti toolchain's audit | new `shakti_calibrate.sbatch` (compile only) |

## Verified (dev VM, no timing)
- bench_quad with the real kernels, `--check-only`: g++ and clang++ `-march=native` (AVX-512): 6 tables,
  440 entries, 0 wrong each; g++ `-march=haswell`: 3 W=4 tables, 240 entries, 0 wrong.
- `tests/trackj/run_dryrun.sh` (stand-ins for bench_op and perf, stub kernels): DRY RUN PASSED; its freeze
  step now uses the real model v1 into a temp folder.
- Fake `sbatch`/`squeue` shim on `run_all_shakti.sh`: `--dry-run` 45 commands; submit 45 jobs with the
  intended dependencies (Track J after microbench+stream, deal.II jobs chained, analysis afterany all);
  resume: done steps skipped, alive jobs reused, dependency on an alive deal.II job kept; `--status` lists
  the new steps.
- `stats_mmm.py` on the dev operator CSVs; `paper_numbers.py` on a synthetic run folder (all new macros
  produced) and on the dev tree (new macros reported missing; paper builds, 8 pages, 0 errors).
- `bash -n` on every script, `py_compile` on every Python file (shellcheck / pyflakes not installed here).

## Freeze
`results/frozen_pred_quad_skylake_gold6148_v1.{csv,sha256}`, commit `a340906`, model v1 only (see
`results/FROZEN_README.md` for why there is no v2 freeze yet).

## Left / caveats
- Hardware-counter paths only ran in their "unavailable" branch (no counters on this VM); raw Skylake event
  encodings must be checked once with `perf list --details` on Shakti (SHAKTI_DAY1.md step 2).
- deal.II driver was built and checked at p = 1-2 in the other session, not here.
- `compare_frozen.py` itself does not print min/median/max; `stats_mmm.py` in the analysis job does.
- The quadrature rules p+1 / p+3 were Track J's own choice (square and over-integration shapes).
