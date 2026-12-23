# Track K: why the emitted AVX-512 even-odd kernels trailed the template, and the fix

Static analysis only. No number here comes from timing; the dev VM's timings are in
`results/trackK_timing_INDICATIVE_w8.csv` and are labelled indicative.

## Method

`audit/audit_eo.py` compares, for the same shape and tile, the mf-gen emitted kernel
(`gen::gen_e<W>_*_v`) with the hand-written template (`contract_eo_fx`):

* 12 AVX-512 kernels per compiler: tiles q2k4 and q4k2, BP shape (NQ, ND) = (p+2, p+1),
  p = 3..8, values. Built with `-O3 -march=skylake-avx512`; llvm-mca `-mcpu=skylake-avx512`.
* 12 AVX2 kernels per compiler as a regression check: tiles q2k2 and q1k4, same shapes,
  `-march=skylake` (16 ymm registers), llvm-mca `-mcpu=skylake`.
* g++ 13.3 and clang 18.1.

The older innermost-loop audit cannot compare these kernels: after the fix the emitted
q-blocks are straight-line, and the template's hot code is split over several loops and
peeled copies. So the audit uses the **executed** instruction stream instead:
`audit/trace_driver.cpp` single-steps one call with ptrace (the VM has no PMU access and
valgrind has no AVX-512), the RIPs are mapped to `llvm-objdump` output, and the executed
sequence is replayed through llvm-mca. One spectator block = run with 3*KB spectators
minus run with 2*KB spectators (n_out = 1). Counts per block: instructions, FMAs, loads,
stores, vector spill stores / reloads / FMAs with a stack operand, broadcasts.
"At template level" = emitted block cost <= 1.01 x template block cost.

The base emitter reproduces the number in the paper: **clang AVX-512 3 of 12** at
template level, g++ 12 of 12.

## Cause (read from the assembly)

1. **The rolled, MFG_OPAQUE-bounded q-loop (main cause, clang).** emit.py hid the
   q-block trip count behind `MFG_OPAQUE(hfull)` so that compilers would not unroll it.
   That rule came from the DIRECT kernels (README finding 14: unrolling there let g++ keep
   every loaded `u` vector live). For even-odd it does not apply: all E/O inputs are loaded
   and combined before the q-loop, so unrolling the q-blocks adds no loads. What the opaque
   bound did do: the loop runs 1-2 times for p <= 8 on these tiles, but the compiler must
   treat it as a general loop, so every store address `vp_b + q*is` / `vp_b + (NQ-1-q)*is`
   and every coefficient address `&CX[q0+a][i]` is a function of a runtime q0. clang's loop
   strength reduction gives each (row, spectator, mirror) store stream its own pointer
   induction variable: 2*QB*KB of them plus coefficient pointers, far more than 16 GPRs.
   They live on the stack and are updated with read-modify-write `add/sub qword ptr
   [rsp+..], rax` every block. In the p = 3 q2k4 block this shows up as 307 `mov`,
   183 `add`, 73 `imul`, 51 `lea` executed vs 200 / 67 / 25 / 8 in the template, for the
   same 40 FMAs and 20 stores. The template's q-loop has a compile-time bound (HQ), so clang
   peels it and uses constant displacements with 2 index registers per row.
2. **Accumulators start as FMA onto a zero register (both compilers, minor).** `X = 0;
   X = fma(c, E, X)` forces a zero register and, because FMA overwrites one source, an
   extra `vmovapd` copy per accumulator. With 32 zmm in use by E/O, coefficients and
   accumulators, clang's allocator then rotates coefficient registers through chains of
   `vmovapd zmmA, zmmB` (visible in the p = 3 q2k4 trace). The template has the same
   pattern, so this mostly explains why the emitted kernel can beat it once (1) is fixed.

## Fix (mfgen/gen/emit.py, emit_eo only; direct kernels untouched)

1. q-blocks are emitted straight-line with constant row indices when there are at most
   `EO_UNROLL_MAX_BLOCKS` (= 4) of them, which covers every even-odd tile for p <= 8.
   Stores and coefficient broadcasts get constant offsets; no opaque loop.
2. The first term of every X / Y accumulator is a multiply (`X = cx * E`), later terms are
   FMAs. Bit-identical: fma(c, e, 0) and c*e round the same.

Both are on by default. `MFG_EO_UNROLL_MAX=0` and `MFG_FIRST_MUL=0` restore the old
behaviour, for the ablation only.

## Result (llvm-mca cycles per spectator block; full tables in results/trackK_table.md)

Kernels at template level or better, out of 12:

| change | AVX-512 g++ | AVX-512 clang | AVX2 g++ | AVX2 clang |
|---|---|---|---|---|
| before (Track A emitter) | 12 | **3** | 7 | 4 |
| first-term multiply only | 12 | 4 | 11 | 3 |
| straight-line q-blocks only | 12 | 10 | 10 | 12 |
| **both (this patch)** | **12** | **12** | **11** | **12** |

AVX-512 emitted / template, after: g++ 0.80-0.93, clang 0.75-0.94 except clang p = 6 q2k4
at 1.01 (inside the 1% tie band). Geometric-mean block cost over the 12 AVX-512 kernels
went from 1.17x the template to 0.88x under clang, and from 0.95x to 0.88x under g++
(AVX2: clang 1.11x to 0.89x, g++ 1.01x to 0.93x).
AVX2: the one kernel left above the template is g++ p = 3 q2k2 (1.14, 33 vs 29 cycles;
it was 1.07 before). It has fewer instructions than the template (135 vs 159) and the
difference is a short dependency chain in a tiny block.

## What did not work / limits (report these)

* **Spills.** Where the tile itself is over the register budget (E/O + X/Y > 32 zmm:
  q2k4 at p >= 4, q4k2 at p = 8), clang's straight-line code reloads spilled E/O into
  registers instead of folding them into FMA memory operands. Spill traffic per block is
  then higher than the template's (clang q2k4 p = 8: 251 vs 162; p = 6: 113 vs 113). The
  llvm-mca cost is still lower, but llvm-mca treats a reload as a free load slot, and the
  indicative VM timings for exactly these kernels (clang q2k4, p >= 6) lean the other way
  in 2 of 3 runs. **Shakti timing has to settle these 3-4 kernels.** The real fix is
  selection: mf-gen should not pick an even-odd tile whose E/O + accumulators exceed R.
* A rolled q-loop with explicit running pointers (2*KB store pointers + 2 coefficient
  pointers) was tried as the alternative to unrolling. It reduced spill traffic a little
  (clang AVX-512 746 vs 785) but cost far more cycles (clang AVX-512 3 of 12, AVX2 3 of 12).
  Dropped.
* Not reproduced here: the real tiled.hpp (a shim with the part-1 Vec<4>/Vec<8> traits
  was used), Track D's spill-aware emit.py changes, Track I, `bench_op` (needs files that
  could not be read from the patches). See the Track K README for what to re-run on the
  laptop.


## Merge into the full tree (track K2, 23 Dec)
- `emit_py_only.diff` applied cleanly to the current `emit.py`: track D's schedules live in a separate `emit_eo2`, so `emit_eo` was unchanged since track A. `emit_eo2` ("r"/"x") still uses the rolled `MFG_OPAQUE` q-loop; porting the two ideas there is open.
- New files added as in the patch; CSVs converted to LF. `eo512_tu.cpp` includes the real `fixed.hpp` / `gen_kernels.hpp` (no shim needed).
- Static audit re-run on the merged tree: AVX-512 g++ 12/12, clang 12/12; AVX2 g++ 11/12, clang 12/12 (same as this note's numbers).
- Model v2 recalibrated, dispatch tables regenerated, all tests pass: see README findings 43-44.
- Nothing was timed. `bench_eo_trackK.cpp` is a timing harness: run it only on Shakti.
