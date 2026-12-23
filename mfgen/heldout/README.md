# Held-out machines (phase P6)

The model's parameters come only from machine files. To show it was not tuned to Skylake-SP,
it must predict machines it was never fitted on, and the predictions must exist **before**
those machines are measured. This folder holds everything for two such machines.

| Machine | ISA | One command | Frozen predictions |
| --- | --- | --- | --- |
| Apple M4 P-core (Mohit's MacBook Air) | NEON, W = 2, 32 regs | `bash mfgen/heldout/run_m4.sh` | `results/frozen_pred_m4_v1.txt`; within/layout benches: `results/frozen_pred_m4_v1n.txt` (model v1n, commit a501161) |
| AMD EPYC 7763 / 7R13 / 7B13 (Zen 3 Milan, cloud VM) | AVX2, W = 4, 16 regs | `bash mfgen/heldout/run_zen3.sh` | `results/frozen_pred_zen3_v1.txt` |

## Frozen before any run

`frozen_pred_zen3_v1.txt` and `frozen_pred_m4_v1.txt` were generated with
`heldout/predict_heldout.py` and committed on branch `trackB` **before any kernel was run on
either machine**. The `.sha256` files next to them hash the prediction file, `predict_heldout.py`,
`model_v1.py`, `model_v0.py`, the machine file and (Zen 3) `gen/mfgen.py`, as of that commit.
Both run scripts check these hashes first and print a warning if a file has changed since; the
committed prediction file stays the reference either way. If the model changes after held-out
data is seen, the new predictions are reported as v2, next to v1.

`model_v1.py predict` cannot run on these machines (it needs an AVX-512 mode), so
`predict_heldout.py` imports model v1's functions **without modifying them** and evaluates the
quantities these runs measure. For the M4 the NEON port map is handed to model v1 under the
`avx2` key in memory only (model v1 chooses the mode from W).

What the predictions say, in one line each (details in the files):

- **Zen 3:** even-odd does NOT beat direct with AVX2 (strided pass 0.65 to 1.11, mostly below 1;
  full operator 0.70 to 1.04). An in-register permute costs throughput even with AVX2 (k4 tiles
  0.71 to 0.91), unlike Skylake-SP, because Zen 3 runs the lane-crossing permute's first uop on the
  FMA pipes (uops.info). BP1 layout: cross-element wins except p = 6 at any L1-L2 bandwidth >= 24 B/cycle.
- **M4:** even-odd roughly level with or slightly ahead of direct (full operator 0.91 to 1.11), and
  the 16-chain direct tile (q4k4) beats q2k4 at every p, because the P-core has 4 FP pipes. Most M4
  parameters are M1 measurements carried over (marked assumed in `machines/apple_m4.yaml`).

## Apple M4: `run_m4.sh`

Needs Xcode Command Line Tools (`xcode-select --install`). Checks it is an arm64 Mac, records the
machine (`sysctl`, macOS and clang versions, power state), builds with Apple clang
(`-mcpu=apple-m4`, falling back to `apple-m1`), runs a correctness pass of `bench_op_neon`
first and stops if any variant disagrees with the scalar reference, then runs `neon_microbench`
(FMA latency and throughput, clock estimate) and the full BP1/BP3 operator (`--target 2000000
--reps 31`, as on Shakti). Results: `results_m4/<timestamp>/`. Plug in the charger, turn Low Power
Mode off, close other apps. macOS cannot pin to one core; foreground work runs on P-cores.

## Zen 3: `run_zen3.sh`

For a fresh Ubuntu VM: Azure Dasv5 (EPYC 7763), AWS c6a (EPYC 7R13) or GCP c2d (EPYC 7B13), all
Zen 3 Milan. It installs build tools, refuses any CPU whose model name is not 7763 / 7R13 / 7B13 /
Milan unless `FORCE=1`, checks the frozen hashes, records `lscpu`, then runs, pinned with
`taskset` to the last core: audit (llvm-mca znver3), microbench, `test_tiled`, `within_bench`,
`layout_bench`, `bench_op`, built with `-O3 -march=znver3`, with the same repetition counts as
`slurm/shakti_bench.sbatch`. The AVX-512 parts are skipped by their own `#ifdef`s. Results:
`results_zen3/<timestamp>/`.

**Cost notes (ESTIMATES, verify before starting a VM):** AWS lists c6a.large (2 vCPU = 1 core with
SMT) on demand at about $0.08/hour in us-east-1 (third-party price tracker, mid-2026); the whole
script should take 1 to 2 hours, so a few dollars. A 4 or 8 vCPU size gives a quieter core to pin to
for a little more. Azure for Students advertises free credit for verified students; check the current
offer and which VM sizes the student subscription allows. Stop or delete the VM afterwards.

## Not covered yet

- No NEON version of `within_bench` or `layout_bench` (the within-element permute question is an
  x86 port question); the M4 run covers the microbench and the full operator.
- The M4 can't be pinned, and its clock depends on power state: the machine record captures it.
- `run_zen3.sh` has been syntax-checked and every build in it compiles with `-march=znver3` here,
  but it has not run on a real Zen 3 yet.

## Model v1n for the M4 within/layout benches (track I)

`within_bench_neon` and `layout_bench_neon` were added after the v1 freeze, and model v1 knows only two
lane-broadcast forms. `model/model_v1n.py` (model v1 unchanged, plus per-form uops for `ld1r`,
`ldr` + FMLA by element, `dup` and FMLA by lane, from `machines/apple_m4_v1n.yaml`) predicts both benches.
`results/frozen_pred_m4_v1n.{txt,csv}` and its `.sha256` were committed alone in commit `a501161`, before
any M4 run, with hit/miss rules W1-W3 and L1-L2 written in the file. `run_m4.sh` ends with
`compare_m4_v1n.py`, which re-verifies the hashes and applies those rules.
