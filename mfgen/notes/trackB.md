# Track B: held-out machines (P6 prep)

Branch `trackB`. No timing runs on the dev VM (shared with tracks A and C): only builds,
correctness under emulation, the model and llvm-mca.

## Done

1. **`heldout/bench_op_neon.cpp`**: full BP1/BP3 operator at W = 2 (NEON `Vec<2>`), variants naive,
   `mid_n2q2k4`, `fx_n2q2k4`, `fx_n2q4k4`, `eo_n2q2k4`, `eo_n2q4k2`, same mesh, FLOP convention
   and CSV schema as `bench/bench_op.cpp`, self-contained (no AVX headers).
   Cross-compiles with `aarch64-linux-gnu-g++` (installed via apt) and with
   `clang++ --target=aarch64-linux-gnu -mcpu=apple-m1`. **Correctness under `qemu-aarch64`: all
   96 cases (BP1 + BP3, p = 1..8, 6 variants) match the scalar reference.**
2. **`heldout/run_m4.sh`**: one command on the M4 (Xcode CLT check, machine record, Apple clang
   `-mcpu=apple-m4` with fallback, correctness gate, `neon_microbench`, operator at 2M DoFs x 31 reps).
   `neon_microbench` builds for aarch64; under qemu its timing loops are too slow to finish (and
   would mean nothing), so it was not run.
3. **`heldout/run_zen3.sh`**: one command on an Ubuntu Zen 3 VM (CPU model gate, frozen-hash check,
   `taskset`, audit + microbench + test_tiled + within + layout + bench_op, same reps as Shakti).
   Every build in it compiles with `-march=znver3` here; not run on real Zen 3.
4. **Machine files**: `zen3_epyc7763.yaml` and `apple_m4.yaml` rewritten with sources. Key new
   fact: on Zen 3, `vpermpd ymm, imm` is 2 uops, **one on FP0/FP1 (the FMA pipes)** and one on
   FP1/FP2, latency 6 (uops.info). The old file had shuffles on fp1/fp2 only. M4 facts are M1
   (Firestorm) measurements by Dougall Johnson, marked assumed for M4.
5. **Frozen predictions** (`results/frozen_pred_{zen3,m4}_v1.txt` + `.sha256`) via
   `heldout/predict_heldout.py`, which imports model v1 unchanged.
   - Zen 3: even-odd does not win with AVX2 (strided 0.65-1.11, full op 0.70-1.04); permute costs
     throughput even with AVX2 (k4 0.71-0.91), unlike Skylake-SP; BP1 layout cross-element except p = 6.
   - M4: even-odd about level (full op 0.91-1.11); q4k4 direct beats q2k4 at every p (4 FP pipes).
   - The 2-uop permute addendum equals v1: the FP01 uop binds, which v1 already counts.
6. **Model vs llvm-mca, znver3** (`results/model_vs_mca_znver3.csv`): 32 audited loops, |error|
   median 1.4%, 90th percentile 17.1%, max 62.6% (clang `blocked`, chain count looks misread;
   g++ `pitfall`, front-end term). Same numbers with the old shuffle port map: audited loops have
   almost no shuffles.

## Open

- Note for merging: the Skylake `.sha256` already fails on `model_v1.py` (part 5 added `counts`);
  that is documented in `results/FROZEN_README.md`, not caused here. The new held-out hashes
  include `gen/mfgen.py`: if track A changes it, the Zen 3 check will warn (by design, non-fatal).
- No NEON within/layout benchmarks; Zen 3 L1-L2 bandwidth is assumed (32 B/cycle).
- Cost figures in `heldout/README.md` are estimates from a third-party tracker; verify first.
