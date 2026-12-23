# Track Q: kernel-side "equal standard" fixes (strict review, 24 Dec)

Base ab94d58, branch trackQ. No timing runs on the dev VM (one accidental 1-rep timing loop of
test_tiled during the session, numbers discarded; `--check` added so it cannot recur).

## 1. Even-odd: 1/2 folded into the tables, tables built once

- `kernels/tiled.hpp`: `eo_off`, `eo_hstride`, `eo_ext_size`, `eo_tables` (halved P = (S_i + S_j)/2,
  M = (S_i - S_j)/2; the middle entry keeps S[h][HD]). `kernels/eo_basis.hpp`: `eo_extend(S, rows, cols)`
  appends the tables behind S at offset round_up(rows*cols, 8), once per matrix at setup.
- Recombination is `X + Y`, `X - Y`: no multiply by 1/2 anywhere (fixed.hpp `contract_eo_fx`,
  tiled.hpp `contract_mid_eo`, emitter `emit_eo` / `emit_eo2` via `eo_table_view`). Direct kernels
  ignore the tail, so one buffer serves both.
- Every caller extends its matrices once: test_tiled, test_gen, test_gen_trackK, test_auto2, autotune,
  bench_op, bench_op_neon, cg_bp3, bench_quad, layout_bench, audit drivers, libCEED backend
  (per-matrix `Prepared` cache in `ceed-mfgen-tensor.cpp`).
- Static effect (results/trackQ_static.md): vmulpd per spectator group 11-22 -> 0 for every even-odd
  kernel; once-per-call instructions (the old table build) e.g. g++ eofx4_q1k4 99 -> 51, eofx8_q4k2
  109 -> 44, clang eofx8_q4k2 96 -> 36 (geomean over 16 shapes).

## 2. Leftover blocks keep >= 8 chains where the terms allow

Rule (`mfg_nsplit` in tiled.hpp, `nsplit` in emit.py, `MFG_MIN_CHAINS` default 8 = FMA latency 4 x 2
ports): a block with c < 8 chains splits its sum over the contracted index into
NA = min(ceil(8/c), terms) partial accumulators, summed at the store. Applies to direct row
remainders (NQ % QB), the direct spectator tail, even-odd row-pair remainders (HQ % QB) and the
even-odd middle row (KB chains), in fixed.hpp and in the emitter (emit_direct, emit_eo, emit_eo2).
tiled.hpp's runtime-shape kernels (generic fallback) got the table fix but not the split.

Per-block chain table for the fair kernels, all 16 shapes: `results/chain_table_trackQ.md`
(`audit/chain_table.py`). Shapes with a block below 8 chains, before -> after:

| kernel | before | after | what stays below 8 |
|---|---|---|---|
| fx4_q2k4 | 11 | 2 | spectator tail at 3x2 / 2x3 (2-3 rows x 2 terms: 6 chains) |
| fx4_q4k2 | 12 | 0 | |
| eofx4_q1k4 | 16 | 2 | middle row at 3x2 (1 term: 4 chains) |
| eofx4_q2k2 | 24 | 10 | middle row 1x2 at n_d <= 6 (2-3 terms: 4-6 chains), 3x2 remainder (1 term) |
| fx8_q4k4 | 9 | 2 | spectator tail at 3x2 / 2x3 |
| eofx8_q2k4 | 16 | 2 | middle row at 3x2 |
| eofx8_q4k2 | 20 | 10 | as eofx4_q2k2 |

The static audit does NOT predict a gain from the split: llvm-mca over the executed trace overlaps the
leftover block with the next spectator group's independent full blocks, so the split only adds the
partial-sum adds. Split vs no split (`-DMFG_MIN_CHAINS=1`), block cycles geomean over 16 shapes:
1.00-1.08 (worst single shape 1.46, clang fx4_q4k2). Kept as the review asked; the Shakti full-space
job times both builds (`fullspace_nosplit.csv`) so the decision rests on a measurement.

## 3. Unit-stride path and rolled q-block loop (found while auditing)

- g++ -O3 versions some kernels for n_in == 1 on its own (`-fversion-loops-for-strides`): the base
  fx4_q2k4 3x2 kernel had a hidden unit-stride copy, the restructured one did not, which made the
  fair-geometry trace 2-3x longer for no algorithmic reason. Now explicit and identical for every
  kernel: `contract_fx` / `contract_eo_fx` dispatch to `*_s<..., UNIT>`; emitted kernels are
  `name_s<bool UNIT>` + a dispatching `name` (emit.py `unit_wrapper`).
- Full q-blocks: straight-line below `MFG_FX_LOOP_MIN` (default 2) full blocks, else a rolled loop
  with the trip count hidden (`MFG_OPAQUE`, as the emitter already did). LOOP_MIN 3 or "never roll"
  change the static geomeans by <= 3%.
- Audits that compile one function per kernel (model_v2 calibrate, unroll_spills) now call the
  `_s<true>` body so each function holds one copy of the code.

## 4. Comments

- operator_fused.hpp: gradient = 8 contractions (KD,KV,KV, KV,KD,KV, KV,KD), not 7; grad^T 8.
  Same in README.md table and paper/OUTLINE.md.
- "middle pass" for the fair benchmark corrected to "x pass (n_out = n_q n_d, n_in = 1, contracted
  index contiguous)" in test_tiled.cpp, autotune.cpp, paper/figs.py (fig_crossover caption).
- NOT changed because the files are hashed/frozen: gen/mfgen.py docstring ("middle pass" at
  line 140), model/model_v0.py comment (line 157), model/model_v1.py and heldout/predict_heldout.py
  print strings ("strided middle pass"). The parent should fix them only together with a new freeze.

## 5. Provenance

`kernels/provenance.hpp`: git (env MFG_GIT_SHA, then -DMFG_GIT_SHA_BUILD, then `git rev-parse`),
compiler (env, else compiler macros), flags (env, else -DMFG_BUILD_FLAGS, else "unrecorded (ISA)"),
node (env, else hostname), cpu (env MFG_ARCH, else /proc/cpuinfo or sysctl). Columns
`git_sha,compiler,flags,node,cpu` in test_tiled (fair), bench_op, bench_op_neon, bench_quad,
autotune, cg_bp3, layout_bench, fullspace. shakti_autotune / shakti_cg export the env values like
shakti_bench already did; build_fullspace.sh bakes flags and commit in.

## 6. Full candidate space benchmark

- `gen/gen_fullspace.py` writes `bench/fullspace/fullspace_w{4,8}.cpp` from `mfgen.candidates()` with
  `machines/skylake_gold6148.yaml`: 25 AVX2 and 37 AVX-512 tiles x 16 shapes x (values, derivatives)
  = 800 + 1184 entries. `bench/fullspace/fullspace.cpp`: geometries `x` (fair pass) and `op` (the
  three BP passes with their real n_out/n_in, per-pass medians in the row), round-robin timing per
  point, one CSV row per (geometry, W, shape, kind, tile), provenance columns.
- Correctness here: 7936 cases (every entry x 4 pass geometries) 0 WRONG with g++ and clang
  (-march=native), 3200 cases with g++ -march=haswell, 7936 with `-DMFG_MIN_CHAINS=1`.
- `slurm/shakti_fullspace.sbatch` (new): build, `--check`, `--geom both --reps 15`, plus the no-split
  x-geometry leg. Wall time estimate ~1.5 h per compiler; limit 3:30.

run_all_shakti.sh lines (not edited here, other tracks touch that file). Status list, next to
`RUN_CG`:

```
  [ "${RUN_FULLSPACE:-1}" = 1 ] && for c in $COMPILERS; do steps+=("fullspace_$c"); done
```

Submission, after the CG block:

```
# Full candidate space (track Q): every mf-gen tile, 32 points per width, one job per compiler
if [ "${RUN_FULLSPACE:-1}" = 1 ]; then
  for c in $COMPILERS; do
    submit "fullspace_$c" "$(dep_ok "$MB" "$ST")" mfgen/slurm/shakti_fullspace.sbatch "MFG_CC=$c"
    ALL+=("$ID")
  done
fi
```

and in `shakti_analysis.sbatch` copy `$RUN/fullspace_*/fullspace*.csv` into the send-back archive.

## 7. Model counts (v1 is frozen; what a v1.1 would change)

model_v1.py no longer describes the repaired kernels exactly in these places:

1. `contract_eo_fx` recombine: `rc = body(add=2*nqb*KB, fma=2*nqb*KB, store=2*nqb*KB)` ->
   `body(add=2*nqb*KB, store=2*nqb*KB)` (the two multiplies by 1/2 per (a, b) are gone).
2. `contract_eo_fx` main block: chains `2*nqb*KB` -> `2*nqb*KB*NA`, NA = nsplit(2*nqb*KB, NI); recombine
   gets `add += 2*nqb*KB*(NA-1)` and `other += 2*nqb*KB*(NA-1)` (zeroing). Differs from v1 only for
   blocks with 2*nqb*KB < 8 (row-pair remainders; full blocks of small tiles such as q1k1..q1k3 in the
   full candidate list).
3. `contract_eo_fx` middle row: chains `KB` -> `KB*NAm`, NAm = nsplit(KB, nt); `add += KB*(NAm-1)`.
4. `contract_fx` q-blocks: chains `nqb*KB` -> `nqb*KB*NA`, NA = nsplit(nqb*KB, ND); the zero/store
   block gets `add += nqb*KB*(NA-1)`. Differs for the row remainder and for every block of tiles with
   QB*KB < 8 (q1k1..q1k6, q2k1..q2k3, q3k1, q3k2, q4k1).
5. `contract_fx` spectator tail: chains `NQ` -> `NQ*NAt`, NAt = nsplit(NQ, ND); `add += NQ*(NAt-1)`.
6. No change needed for the per-call table build (v1 never charged it) or the n_in == 1 dispatch
   (v1 does not model the spectator walk). v2's tile traces (`results/tile_trace_native.csv`) and loop
   audit (`results/audit_v2_native.csv`) were regenerated on the new kernels.

## 8. Recalibration and downstream (dev VM, no timing)

- `model_v2.py calibrate --with-gen` (3787 -> 3040 loop rows: one code copy per function, leftover
  blocks now straight-line), `audit/tile_trace.py`, `mfgen2.py --tmpl fair --compiler clang++` W = 4
  (emitted picks 6/32 -> 0/32) and W = 8 (12/32 -> 6/32), `compare_selection.py`, `boot_select.py`,
  `unroll_spills.py`, `paper/make_all.sh` (11 pages, 0 errors; 64 numbers changed).
- compare_selection still scores against the dev fair runs measured on the OLD kernels, so its
  regrets (v2 g++ W4 1.058 -> 1.068, W8 1.032 -> 1.109; v2 clang W4 1.060 -> 1.031, W8 1.060 -> 1.046;
  v1, FLOP, Kempf unchanged) are indicative until the kernels are re-measured.
- README finding 14 (unrolled template spills 229) no longer holds for the restructured template:
  unroll_spills now gives g++ 70/0 for both rolled and unrolled template bodies (emitted: opaque 136/78,
  pragma-only 217/180; clang 73/3, 70/0, 0/0, 31/31).
- Track K audit (emitted vs template, `results/trackQ_audit_eo_w{4,8}_{before,after}.csv`):
  emitted at template level, before -> after: W8 g++ 12 -> 12, clang 12 -> 11; W4 g++ 11 -> 6,
  clang 12 -> 11 of 12. The templates got faster (both widths); g++ W4 emitted even-odd at p >= 6 got
  slower (e.g. 10x9 q2k2 94 -> 108 cycles per block at n_in = 2KB).

## 9. Tests (all here, no timing)

test_gen (592 kernels / 1776 cases native, 288 / 864 haswell), test_gen_trackK (5328 / 2592),
test_auto2 W = 4 and 8, test_tiled --check, autotune --check, cg_bp3 (all converged, all variants =
naive), layout_bench build: g++ and clang, 0 failures. bench_op --variant mfgen_gen,mfgen_auto
--target 30000 --reps 1: 48 rows each compiler, max rel err 1.0e-15 / 8.7e-16. bench_quad
--check-only: 440 entries 0 wrong. bench_op_neon under qemu-aarch64: 48 rows, max err 1.0e-15.
fullspace --check: see 6. libCEED /cpu/self/mfgen/blocked t3*/t5*: 112/112 at W = 8 and W = 4.
Frozen hashes: all OK except the known model/model_v1.py line (fails identically on ab94d58).

## 10. Files

New: kernels/eo_basis.hpp, kernels/provenance.hpp, gen/gen_fullspace.py, bench/fullspace/{fullspace.hpp,
fullspace.cpp, fullspace_w4.cpp, fullspace_w8.cpp, build_fullspace.sh}, slurm/shakti_fullspace.sbatch,
audit/chain_table.py, audit/trackQ_static.py, results/{chain_table_trackQ.md, trackQ_static.md,
trackQ_static_{before,after,nosplit}.csv, trackQ_audit_eo_w{4,8}_{before,after}.csv}.
External: /home/claude/ext/libCEED commit 59e4161 (amended from 029da0e), patch regenerated
(integration/libceed-mfgen.patch, 3 commits).
