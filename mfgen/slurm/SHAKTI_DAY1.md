# PARAM Shakti, day 1 — checklist

Goal: one command submits the whole campaign; the last job prints the frozen-prediction verdict.
Total queue time ≈ 0.75 h (microbench) + 0.5 h (STREAM) + 6 × 2 h (kernel benchmarks, run in parallel
if the queue allows) + 4 h (baselines) + 20 min (analysis).

## 1. Log in and get the code (login node)
- [ ] `ssh <user>@<shakti login host>` (VPN first if IIT KGP requires it)
- [ ] Full clone, **not shallow** (the verdict checks the frozen hashes in commit `7341445`):
      `git clone <repo url> mf-kernels && cd mf-kernels && git log --oneline | grep 7341445`
- [ ] Commit nothing on Shakti; every job records `git rev-parse HEAD`.

## 2. Discover the environment
- [ ] `bash mfgen/slurm/shakti_env.sh | tee mfgen/results/shakti_env.txt`
- [ ] Check: `avx512f` present, CPU = Xeon Gold 6148, last line of the python check says `ok`
      (if not: find a python module with numpy/pandas/PyYAML, or `pip install --user numpy pandas pyyaml`).

## 3. Fill ONE file: `mfgen/slurm/shakti.conf`
- [ ] `SHAKTI_PARTITION` — the CPU partition from `sinfo` (40-core nodes)
- [ ] `SHAKTI_GCC_MODULE` — a gcc ≥ 9 module
- [ ] `SHAKTI_ICX_MODULE` — the Intel oneAPI module that provides `icpx`
- [ ] optional: `SHAKTI_ACCOUNT`, `SHAKTI_QOS`, `SHAKTI_PYTHON_MODULE`, `SHAKTI_ANALYSIS_PARTITION`
- [ ] Nothing else needs editing. All sbatch scripts source this file.

## 4. Build the baselines once (login node, ~30–60 min)
- [ ] `bash mfgen/baselines/shakti_build_baselines.sh` (gcc; LIBXSMM + libCEED + MFEM at pinned commits)
- [ ] If it fails and there is no time: set `RUN_BASELINES=0` in `shakti.conf`; the kernel verdict does not need it.

## 5. The one command
```
bash mfgen/slurm/run_all_shakti.sh --dry-run   # optional: prints the 11 sbatch commands
bash mfgen/slurm/run_all_shakti.sh
```
- [ ] Watch: `bash mfgen/slurm/run_all_shakti.sh --status`
- [ ] A job failed / timed out? Fix the cause, then run the same command again (same day) or
      `RUN_TAG=<first day's date> bash mfgen/slurm/run_all_shakti.sh` (another day). Finished steps are
      skipped, queued ones reused, failed ones resubmitted, and the verdict is recomputed.

## 6. Read the verdict
- [ ] `cat mfgen/results/shakti/<date>/VERDICT.txt`
      Section 0 must say `verified`; the header must list only Gold 6148 nodes.
      Rules are in the header of `mfgen/analysis/compare_frozen.py` (fixed before any Shakti data).

## 7. Send back
- [ ] `mfgen/results/shakti/shakti_<date>_sendback.tgz` (all CSVs, env, logs, verdict, measured machine file;
      asm dumps excluded)
- [ ] `mfgen/results/shakti_env.txt`
- [ ] the filled `mfgen/slurm/shakti.conf`
- [ ] anything odd: queue limits hit, module warnings, `perf_event_paranoid` value

Do not edit `machines/skylake_gold6148.yaml`, `results/frozen_*` or `model_v1.py` on Shakti — the measured
values go to `machines/skylake_gold6148_measured.yaml` automatically (model v2 input).
