# PARAM Shakti, day 1 — checklist

Goal: one command submits the whole campaign; the last job prints the frozen-prediction verdict and the
Track J tables.

Jobs and wall-time limits (N_ALLOC = 5; allocations of one step run in parallel if the queue allows):

| step | jobs | limit each | what |
|---|---|---|---|
| calibrate | 1 | 1 h | compile-only audit for model v2 on the Shakti compilers, tile traces, then `freeze_v2.py` hashes v2's picks; every timing job waits for this job (no timing) |
| microbench, stream | 1 + 1 | 0.75 h, 0.5 h | ports/latencies, L1-L2 bandwidth, STREAM |
| bench_<c>_r (c = gcc icx clang) | 15 | 2 h | kernel + operator benchmarks per compiler, incl. G/G^T on/off pair |
| baselines | 1 | 4 h | libCEED / MFEM / LIBXSMM (pinned commits) |
| tj_bench_r | 5 | 6 h | bench_quad: 3 quadrature rules x 8 degrees x 2 widths, per-kernel clock + AVX licences; bench_op with clang |
| tj_clock_r | 5 | 6 h | effective GHz of every operator variant, AVX-512 vs AVX2-only build |
| tj_scale_r | 5 | 2 h | 1 / 10 / 20 / 40 pinned copies (node throughput, parallel efficiency) |
| tj_gs_r | 5 | 2 h | gather/scatter alone and in situ, cache / TLB / L3-miss counters |
| tj_dealii_r | 5, one after another | 6 h | deal.II v9.7.1 MatrixFree BP1/BP3 (the first one builds deal.II) |
| analysis | 1 | 20 min | measured machine file, VERDICT.txt, TRACKJ_SUMMARY.txt, send-back tgz |

## 0. Before Shakti (already done in the repo — check, do not redo)
- [ ] Frozen predictions present and committed alone:
      `cd mfgen && sha256sum -c results/frozen_pred_quad_skylake_gold6148_v1.sha256` (quadrature rules, Track J)
      and `results/FROZEN_README.md` for the others. `run_all_shakti.sh` refuses to run Track J bench without the
      quadrature freeze. Never re-run `freeze_quad.py` for this machine/model (it refuses to overwrite anyway).

## 1. Log in and get the code (login node)
- [ ] `ssh <user>@<shakti login host>` (VPN first if IIT KGP requires it)
- [ ] Full clone, **not shallow** (the verdict checks the frozen hashes in commit `7341445`):
      `git clone <repo url> mf-kernels && cd mf-kernels && git log --oneline | grep 7341445`
- [ ] Commit nothing on Shakti; every job records `git rev-parse HEAD`.

## 2. Discover the environment
- [ ] `bash mfgen/slurm/shakti_env.sh | tee mfgen/results/shakti_env.txt`
- [ ] Check: `avx512f` present, CPU = Xeon Gold 6148, last line of the python check says `ok`
      (if not: find a python module with numpy/pandas/PyYAML, or `pip install --user numpy pandas pyyaml`).
- [ ] `module avail 2>&1 | grep -i -E 'llvm|clang'` (clang for the clang leg; none: see step 3)
- [ ] `cat /proc/sys/kernel/perf_event_paranoid` (must be ≤ 2 for the counter columns; timings do not need it)
- [ ] `perf list --details 2>/dev/null | grep -A3 -i -E 'turbo_license|mem_load_retired.l1_miss|dtlb_load_misses.walk'`:
      the raw encodings in `mfgen/bench/perf_counters.hpp` (licences 0x0728 / 0x1828 / 0x2028,
      MEM_LOAD_RETIRED 0x08d1 / 0x10d1 / 0x20d1, DTLB walks 0x0e08, L3-miss stalls 0x06a3 cmask 6) must match.

## 3. Fill ONE file: `mfgen/slurm/shakti.conf`
- [ ] `SHAKTI_PARTITION` — the CPU partition from `sinfo` (40-core nodes)
- [ ] `SHAKTI_GCC_MODULE` — a gcc ≥ 9 module
- [ ] `SHAKTI_ICX_MODULE` — the Intel oneAPI module that provides `icpx`
- [ ] `SHAKTI_CLANG_MODULE` — an LLVM/clang module. None on Shakti: `spack install llvm` once, or remove `clang`
      from `COMPILERS` and set `TRACKJ_COMPILERS="gcc"` (model v2's best calibration is clang, so try first)
- [ ] optional: `SHAKTI_ACCOUNT`, `SHAKTI_QOS`, `SHAKTI_PYTHON_MODULE`, `SHAKTI_ANALYSIS_PARTITION`,
      `SHAKTI_CMAKE_MODULE` (cmake ≥ 3.13 for deal.II), `SHAKTI_PERF_MODULE`
- [ ] Nothing else needs editing. All sbatch scripts (Track J too) source this file; `trackj.conf` is optional.

## 4. Build the baselines once (login node, ~30–60 min)
- [ ] `bash mfgen/baselines/shakti_build_baselines.sh` (gcc; LIBXSMM + libCEED + MFEM at pinned commits)
- [ ] If it fails and there is no time: set `RUN_BASELINES=0` in `shakti.conf`; the kernel verdict does not need it.
- [ ] deal.II is cloned by its first job; if compute nodes have no internet, clone it once on the login node:
      `bash mfgen/baselines/dealii/build_dealii.sh` (or drop `dealii` from `TRACKJ_STEPS`).

## 5. The one command
```
bash mfgen/slurm/run_all_shakti.sh --dry-run   # optional: prints the 45 sbatch commands
bash mfgen/slurm/run_all_shakti.sh
```
- [ ] Watch: `bash mfgen/slurm/run_all_shakti.sh --status`
- [ ] A job failed / timed out? Fix the cause, then run the same command again (same day) or
      `RUN_TAG=<first day's date> bash mfgen/slurm/run_all_shakti.sh` (another day). Finished steps are
      skipped, queued ones reused, failed ones resubmitted, and the verdict is recomputed.
- [ ] Queue limits too tight for 45 jobs? Start with `TRACKJ_STEPS=""` (the verdict needs none of them), then
      add Track J steps on a later run with the same `RUN_TAG`.

## 6. Read the verdict
- [ ] `cat mfgen/results/shakti/<date>/VERDICT.txt`
      Section 0 must say `verified`; the header must list only Gold 6148 nodes.
      Rules are in the header of `mfgen/analysis/compare_frozen.py` (fixed before any Shakti data).
- [ ] `cat mfgen/results/shakti/<date>/TRACKJ_SUMMARY.txt` (quadrature-rule regret vs the frozen picks,
      min/median/max tables, scaling)

## 7. Send back
- [ ] `mfgen/results/shakti/shakti_<date>_sendback.tgz` (all CSVs, env, logs, verdict, Track J tables, measured
      machine file, model v2 calibration `audit_v2_skylake-avx512.csv`; asm dumps excluded)
- [ ] `mfgen/results/shakti_env.txt`
- [ ] the filled `mfgen/slurm/shakti.conf`
- [ ] anything odd: queue limits hit, module warnings, `perf_event_paranoid` value, `perf list` mismatches

Do not edit `machines/skylake_gold6148.yaml`, `results/frozen_*` or `model_v1.py` on Shakti — the measured
values go to `machines/skylake_gold6148_measured.yaml` automatically (model v2 input).
