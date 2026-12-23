# Track A: mf-gen emits kernels + model v2 (23 Dec 2026, dev VM, no timing runs)

## What was built
- `gen/emit.py` -> `kernels/gen/gen_kernels.hpp`: 208 straight-line kernels (96 AVX2, 112 AVX-512) for all 16 CEED shapes,
  direct (QBxKB tile, named accumulators) and even-odd (E/O in named registers, values + derivatives), plus a registry table.
  Options: q-block loop kept rolled (forced with an opaque trip count: `#pragma GCC unroll 1` alone was ignored for short
  constant trip counts, g++ then fully unrolled and spilled 228 vectors), and forced embedded `{1to8}` broadcast via inline asm
  (intrinsics are canonicalised by both compilers, so the option had no effect until forced).
- `kernels/gen/test_gen.cpp`: every emitted kernel vs a scalar reference, 3 pass geometries each.
- `audit/gen_tu.cpp` + optional `--tu/--targets/--no-neon` flags in `audit/audit.py` (defaults unchanged) -> `results/audit_gen.csv`.
- `model/model_v2.py`: v1 structure + audited main-body counts where the audited loop is the main body; tie-break by live registers.
  `calibrate [--with-gen]` -> `results/audit_v2_native.csv`; `regret` -> `results/model_v2_regret_dev.csv`. model_v1.py untouched.
- `gen/mfgen2.py` -> `kernels/gen/mfgen_auto2_W4.hpp`; bench_op variant `mfgen_gen`.

## Results
Correctness: 208 kernels x 3 geometries, g++ and clang (native), 96 x 3 AVX2-only build: all pass. bench_op `mfgen_gen`
(native and haswell builds, p = 1..8, BP1+BP3): 0 WRONG.

Static, Skylake target (llvm-mca cycles per hot-loop iteration, spills st/ld):
- direct AVX2: emitted = template (same code).
- direct AVX-512 q4k4 p8, clang: emitted 11/0 spills, 76.6 cycles vs template 38/41, 97.1. g++: about equal (110/42 vs 92/22, 86 vs 88).
- even-odd: emitted mostly WORSE than template (more spills; compilers re-roll the straight-line X/Y code differently).
- forced `{1to8}`: more loads (178 g++ / 201 clang vs 124/93), no gain: loads, not shuffles, are the limit here.
The audit's hot-loop pick still differs between kernels, so even-odd rows are not like-for-like (finding 17 caveat).

Selection regret on the fair_* measurements (geo-mean, worst, perfect picks):
| W | v1 | v2 (g++ calibration) | v2 (clang calibration) | FLOP rule (part 6) |
|---|---|---|---|---|
| 4 | 1.169, 1.62, 2/8 | 1.161, 1.29, 1/8 | 1.127, 1.29, 2/8 | 1.121 |
| 8 | 1.027, 1.12, 5/8 | 1.079, 1.64, 6/8 | 1.015, 1.12, 7/8 | 1.079 |
v2 fixes the worst v1 miss (AVX2 p = 2: 1.62 -> 1.00 with clang counts) but stays about level with the FLOP rule on AVX2,
and calibration from the wrong compiler can hurt (g++ counts at AVX-512 p = 2: 1.64). Main-body calibration covered 54 of 112
evaluations. The measured CSVs pool both compilers, so per-compiler calibration is an approximation. Dev data only: refit
nothing on Shakti before freezing v2 predictions there.

## Not done / open
- Emitted even-odd needs its own register schedule (spill-aware ordering) before it can beat the template.
- No timing of emitted kernels (by design while three tracks share the VM).
- Derivative even-odd kernels are not calibrated (v1 structure used).
