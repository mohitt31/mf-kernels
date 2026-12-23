# Track D: spill-aware schedules for the emitted even-odd kernels

Goal: make the emitted even-odd kernels at least as good as the template `contract_eo_fx`
in spills and llvm-mca throughput. No timing runs (shared 2-core VM).

## What was built (`gen/emit.py`)
Two new even-odd schedules for the tiles in `EO2_CONFIGS` (W=4: q2k2, q1k4, q1k2; W=8: q2k4, q4k2, q2k2),
p = 1..8, values and derivatives (192 + 192 new kernels):

- **"r" (budgeted residency):** the emitter counts live vectors (X/Y accumulators, coefficient
  broadcasts, temporaries) against the register file (16 ymm, or 32 when AVX-512VL is present,
  32 zmm for W=8), keeps only as many E/O inputs resident as fit, and stages the rest in an
  L1 scratch array that is re-read once per q-block through an opaque pointer, so the compiler
  can neither hoist the reloads (and spill) nor unroll the q-block loop.
- **"x" (X/Y split):** same residency, but the X and Y channels run as two passes over the same
  E/O values (half the accumulators live), the second pass read-modify-writing the outputs.
- W=4 kernels carry two bodies (`#if __AVX512VL__`: 32 registers, else 16), so the AVX2-only build
  gets the 16-register plan.
- A small port-count estimate in `eo_plan` documents the plan in each kernel's first comment.

## Correctness
`kernels/gen/test_gen.cpp` (registry-driven, so it covers every new kernel): g++ and clang
`-march=skylake-avx512`: 592 kernels x 3 pass shapes = 1776 cases, 0 failures; AVX2-only
(`-march=haswell`, 16-register bodies): 288 kernels, 864 cases, 0 failures.
`bench_op --variant mfgen_gen,mfgen_auto`: 48 rows, 0 WRONG.

## Audit (`audit/eo2_tu.cpp` -> `results/audit_gen_eo2.csv`)
Template vs emitted-old vs "r" vs "x", p = 4, 6, 8, values. Metric: llvm-mca FMA/cycle of the
hot loop (the spill column also counts the deliberate L1 staging of "r", so it overstates its spills).
Cases where the best emitted schedule is within 2% of the template's FMA/cycle or better:

| compiler | W=4, 16 regs (haswell) | W=4, 32 regs (skylake-avx512) | W=8 (AVX-512) |
|---|---|---|---|
| g++ | 6/6 ("x" in all 6) | 6/6 ("x" in all 6) | 1/6 |
| clang | 3/6 | 4/6 (mostly "r") | 2/6 |

Examples (FMA/cycle, template / old / r / x): g++ haswell 8x7 q2k2: 0.74 / 0.90 / 0.80 / 1.24;
g++ skylake 10x9 q1k4: 1.38 / 1.36 / 1.23 / 1.74; clang skylake 10x9 q1k4: 1.28 / 0.98 / 1.57 / 0.91.
"x" beats the old emitted kernel in 27 of 36 cases. **W=8 is still worse than the template** in most
cases (e.g. g++ 10x9 q2k4: 1.38 / 0.88 / 0.89 / 1.09): with 32 zmm the template's compiler allocation
already fits and the extra passes cost more than they save.
Caveat: hot-loop throughput only; "x" also pays a second pass (extra read-modify-write stores), and
pre-combination is outside the hot loop.

## Selection (`gen/mfgen2.py`, `model/model_v2.py calibrate --with-gen` extended)
Calibration now also audits the "r"/"x" W=4 kernels (1406 loop rows, 432 kernels). Selection with the
new candidates (dev machine file, both compilers) still picks **no "r"/"x" kernel**: clang keeps
"gen eo q2k2" for 2 shapes as before, g++ picks only templates. Reason: model v2 only replaces a
kernel's main body when an audited loop has exactly the expected FMA count; that match fails for most
emitted and template tiles (partial unrolling), so most candidates fall back to the same v1 estimate
and the tie-break prefers templates. Where it does match, "r" can win (g++ 10x9 q1k2: 16501 vs 18949
model cycles) and "x" usually loses (its second pass is charged). Regret on the fair CSVs is
therefore unchanged; emitted kernels were never timed, so a pick of one cannot be scored without
a timing run on Shakti.

## Not done / next
- Loop matching in model v2 must handle partially unrolled bodies (match by FMA multiples) before
  the new schedules can be selected reliably.
- W=8 even-odd needs a different idea (the template is already good at 32 registers).
- Derivative kernels are not audited.
