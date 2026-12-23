# mfgen: P0 foundation (branch `mfgen-p0`)

This folder is the start of `mf-gen`, the model-guided sum-factorization generator from the research blueprint. P0 builds the instruments (audit, microbenchmarks, model v0, harness, stats, Shakti scripts) and the first seed kernels, so P1 on PARAM Shakti can produce data from day one.

**Read the numbers below as development checks.** They were measured on a 2-core Intel AVX-512 cloud VM (`lscpu`: model 207, newer than Skylake, noisy clock) and estimated with llvm-mca. Paper numbers come only from Shakti, with frozen predictions.

## Layout

| Path | What it is |
| --- | --- |
| `audit/kernels_tu.cpp`, `audit/audit.py` | Compiles every kernel with each compiler for skylake-avx512 / znver3 / haswell, finds the hot inner loop, counts N_FMA, N_LD, N_ST, N_SH, N_ADD, uops, **true FMA dependency chains**, vector spills, and runs llvm-mca (resource bound + latency-aware cycles). Output: `results/audit.csv` (the model's count sheet). |
| `kernels/tiled.hpp` | First mf-gen seed: register-tiled contraction `contract_tiled<W, QB, KB, BCAST>` for AVX2 (W=4) and AVX-512 (W=8). QB x KB independent accumulators, shared loads and broadcasts, optional embedded-broadcast FMAs. Same data layout as `mfk::apply_1d_*`. |
| `kernels/tiled.hpp` (part 2) | `contract_mid<W,QB,KB>`: strided "middle-index" contraction that covers all three passes **without memory transposes** (old 1D kernels = special case `n_in = 1`). `contract_mid_eo<W,QB,KB,DERIV>`: tiled even-odd (values and derivatives, odd/even n_q and n_d) with `2*QB*KB` chains, for the fair equal-ILP comparison. NEON `Vec<2>` traits. |
| `kernels/fixed.hpp` | Compile-time-specialised strided kernels, one per (NQ, ND) shape: `contract_fx` (direct) and `contract_eo_fx` (even-odd with E/O in registers and fused pre-combine), plus runtime dispatch `fx_any` / `eo_any`. Spectators walked incrementally (no division). This is the form mf-gen will emit, written by hand for both algorithms so the comparison is fair. |
| `kernels/within.hpp`, `kernels/within_bench.cpp` | Within-element layout, contraction along the contiguous axis: broadcast-from-memory (load port) vs in-register lane broadcast with `vpermpd` (shuffle port, forced via inline asm). The direct kernel-level test of Claim C1. |
| `kernels/layout.hpp`, `kernels/layout_bench.cpp` | Full BP1 mass operator in CROSS-element (W elements in lanes) and WITHIN-element (x contiguous, padded) layout, WITHIN in broadcast and forced-permute form, checked against a scalar reference. `-DMFG_LAYOUT_EXT` adds p = 9..15. The end-to-end test of Claim C1. |
| `kernels/gather.hpp` | Element restriction G / G^T for the cross-element layout: `idx` (per-batch index map, AVX2 gather) and `line` (contiguous x-lines detected at setup, register transpose, ordered scatter-add), optional prefetch. Used by `bench_op --gs`. |
| `kernels/operator_fused.hpp` | Transpose-free BP1/BP3 element operators. Gradient in 7 contractions (instead of 9) and its transpose in 8 (instead of 9), by sharing passes. |
| `kernels/test_tiled.cpp` | Correctness of all kernels vs a scalar reference (p = 1..8, three pass shapes) + in-cache 1D throughput. |
| `audit/neon_tu.cpp` | NEON instantiations, cross-compiled to aarch64 and analysed with llvm-mca (`apple-m1` model: an old-core estimate, see finding 11). |
| `microbench/neon_microbench.cpp` | Run on the M4: FMA latency and throughput from 1..24 independent `fmla` chains, plus a clock estimate. Fills `machines/apple_m4.yaml`. |
| `microbench/gen_microbench.py` | Generates literal-asm microbenchmarks: clock per ISA license, **port test for Claim C1** (k FMA + m vpermpd), simple vs indexed stores, DSB loop-size sweep. |
| `model/model_v0.py` | Section 2 model: exact port-scheduling bound, latency/accumulator bound, front-end bound, tiled-kernel composition with tails. Parameters only from `machines/*.yaml`. |
| `model/model_v1.py` | Kernel- and operator-level model built from the kernel source structure: `contract_fx` (tiles, q-tails, spectator tail), `contract_eo_fx` (pre-combine, X/Y channels, recombine, odd middle row, E/O register pressure), `passx_within` (BCAST vs PERM), and BP1 in both layouts with an ECM-style L1-L2 term. `predict` (frozen-style table + L2-bandwidth sensitivity) and `validate` (clock-free ratios vs dev CSVs). |
| `gen/mfgen.py` | First cut of the generator: enumerate direct / even-odd tiles per shape, score with model v1, emit a dispatch header (`kernels/mfgen_auto_W4.hpp`); `regret` scores the selection against measurements. |
| `machines/*.yaml` | Skylake Gold 6148 (Shakti), Zen 3 EPYC 7763 (held-out), Apple M4, and `dev_goldencove` (the dev VM, shape checks only). Every field marked verified or assumed. |
| `bench/bench_op.cpp` | Full CEED BP1/BP3 operator (gather, sum factorization, Q-function, scatter) with old and tiled kernels, correctness vs naive, one CSV row per repetition in the section 6.6 schema. |
| `bench/stats.py` | Hierarchical bootstrap (allocations, then reps): medians with 95% CIs, and paired ratio-of-medians comparisons. |
| `slurm/` | `shakti_env.sh` (day-one discovery), `shakti_bench.sbatch` (audit + microbench + kernels + operator per compiler), `shakti_stream.sbatch` (STREAM 1..40 threads). Edit the `CHANGE_ME` partition and module names after running `shakti_env.sh`. |
| `results/` | Dev outputs from this P0 run (see findings). |

## P0 findings (dev machine + llvm-mca)

1. **Every existing mf-kernels variant is latency-bound in its inner loop.** The audit finds 1 FMA dependency chain in `avx2` and 2 in `blocked` / even-odd. With FMA latency 4 and 2 FMA ports a loop needs about 8. llvm-mca on Skylake and Zen 3 gives about 0.25 FMA/cycle (1 chain) and 0.5 FMA/cycle (2 chains), against a peak of 2. **So the current poster's "register blocking beats even-odd" result compares two latency-bound kernels.** It mostly reflects 2 chains vs 1 chain plus even-odd's extra scalar work, not the port-level trade-off the paper is about. This has to be fixed before the comparison means anything.
2. **Tiled seed kernels reach about 1.97 FMA/cycle in llvm-mca** (Skylake AVX2 and AVX-512, Zen 3 AVX2). On the dev machine the 1D contraction ran about 2x faster than `blocked` for AVX2 and about 3x for AVX-512, with g++ and clang both.
3. **Tails matter.** When n_q is not a multiple of the tile height (p = 3, 5 with QB = 4), the leftover rows run with one chain and throughput dips. The model reproduces the dips. The generator must pick tile sizes per (n_q, n_spec) or tile the tails.
4. **C1 port behaviour shows up on silicon.** On the dev CPU the AVX-512 port microbenchmark matches the Skylake model to within a few percent (for example k = 16 FMAs + m = 8 permutes: 11.79 measured vs 12.0 model cycles). In AVX2 mode, up to 4 permutes per 8 FMAs cost no FMA slots. This CPU uses the same 512-bit port design as Skylake-SP, which is why it matches. The real test is still Shakti.
5. **Model v0 vs llvm-mca:** median |error| 1.2%, 90th percentile 11.7% over 48 audited loops. That is after fixing chain counting to follow real dependencies, not register names. Shape agreement with the dev-machine tiled timings: Pearson r = 0.80. Both are checks of model consistency, not paper validation.
6. **Full-operator gains are much smaller than kernel gains.** In BP1/BP3, tiled is about 6-23% faster than `blocked` (p >= 2) and slightly slower at p = 1. Most of the operator time is in the transposes between passes, gather/scatter and the Q-function. **The fused operator (section 3) is therefore core work, not an option.** Kill-shot #4 (kernel speedup that does not reach the solver) is already visible in our own data.
8. **Fair C1 comparison, first result: at equal independent chains, tiled even-odd is slower than tiled direct.** On the dev CPU (AVX2) it runs about 20 vs 35 GFLOP/s, and for AVX-512 about 30 vs 50. Both use the standard FLOP count, so even-odd's halved FLOPs are already credited. With p <= 8 the even-odd inner loop has only n_d/2 <= 4 iterations, and the E/O pre-combination through L1 scratch costs extra loads and stores. Treat this as preliminary: E/O can still be kept in registers and the pre-combine fused, and that must be tried before the poster claims it.
9. **Removing transposes moves the full operator.** The transpose-free operator (`fused_t4q2k4`) runs about 1.3-1.45x faster than the original best (`blocked`) at p >= 4 on BP1 and BP3, for example BP3 p = 6: 26.7 vs 18.5 GFLOP/s. It is slower at p = 1-2, where per-tile index arithmetic (a division per spectator) dominates tiny tensors. Fix next: precompute spectator offsets or specialise passes.
10. **Next bottleneck: gather/scatter.** With the element operator alone (`MFG_SKIP_GS=1`), fused BP3 at high p loses roughly 30-37% of its full-operator time. That share is the global gather/scatter. Fusing it into the element loop (with E-vector layout or vectorized gather) is the next operator-level step.
11. **NEON seed works.** The tiled NEON kernels cross-compile, and llvm-mca shows them leaving the latency-bound regime (4x4 tile, 16 chains). llvm-mca's `apple-m1` scheduling model is based on a much older Apple core: it assumes 2 FMA/cycle and FMA latency 5, while M1 has 4 FP/SIMD units. So the M4 numbers must come from `neon_microbench.cpp` on the Mac.
12. **Fair C1 comparison, corrected: crossover around p = 3-4, not "register blocking always wins".** With both algorithms compile-time specialised (`fixed.hpp`), the median over 6 runs (g++ and clang, 3 each) of best even-odd / best direct is: p = 1-2: 0.70-0.82 (direct wins); p = 3: 0.95 (AVX2), 1.15 (AVX-512); p >= 4: mostly 1.06-1.34 (even-odd wins), with p = 6 near 0.93. The old kernels (evenodd/blocked) gave 0.48-1.04. **So finding 8 and the poster's headline claim came mostly from unoptimised even-odd** (scalar coefficient adds in the hot loop, E/O through memory, 1-2 chains). The summary is in `results/fair_eo_vs_direct_summary.csv`. The dev VM swings by up to ±50% between runs, so the crossover point itself needs Shakti.
13. **Full operator with specialised kernels:** direct `fx_t4*` is about 1.5-2x faster than the original `blocked` at every p, including p = 1. Even-odd `fx_eo4*` is best at high p (BP3 p = 8: 41.0 vs 16.3 GFLOP/s), consistent with the kernel-level crossover. Correctness was checked against naive on every case (0 wrong).
14. **Compiler register allocation is a first-order effect (C2 / section 2.11 confirmed early).** Unrolling the q-block loop in the specialised AVX-512 direct kernel let g++ keep all loaded vectors live: 229 vector spill stores. With the q-block loop kept rolled it drops to 92 (clang: 38). The generator must control tile size and unrolling against the register budget per compiler.
15. **Compilers silently remove the permute/load trade-off.** Written with intrinsics, a "load the line, then lane-broadcast with permute" kernel was turned back into broadcast-loads by clang (identical code to the broadcast variant) and into stack round-trips by g++. Zero `vpermpd` was emitted either way. The permutes had to be forced with inline asm. mf-gen therefore needs control over instruction selection, not only over loop structure.
16. **C1 static result on Skylake (llvm-mca, clang, p = 6):** with forced permutes, AVX2 costs 30.6 vs 28.1 cycles (about 9%, port 5 hot but FMAs unaffected), while AVX-512 costs 28.1 vs 17.7 cycles (about 1.6x, port 5 hot, FMA throughput drops from 1.59 to 1.00 per cycle). That is the predicted effect: on Skylake-SP 512-bit permutes take the second FMA unit's port, 256-bit ones do not. On the dev CPU, AVX-512 broadcast beats permute by about 20-40% at p >= 4; AVX2 is mixed (this core's 256-bit ports differ from Skylake's). The real test is `within_bench` on Shakti, which the sbatch now runs.
17. Audit/model limits found: for fully unrolled specialised kernels the audit's innermost-loop heuristic sometimes picks a tail or setup loop, and the model has no even-odd or permute-specific terms yet. Model vs llvm-mca over all 80 loops is therefore median 1.4% but 90th percentile 19.4%. A function-level audit mode and model v1 terms are on the list.
18. Dev-VM caveats found and handled: `add reg, imm` chains are eliminated at rename on this CPU (fixed: the scalar clock now uses an `imul` chain), and the FMA-latency clock estimate is noisy on a shared VM (on Shakti, cross-check with `perf stat` cycles, which the sbatch does).

### Part 4: layout end to end + model v1

19. **Within-element layout does NOT beat cross-element on the dev CPU up to p = 8** (full BP1 operator, best config per layout, median of 6 runs, `results/layout_dev_summary.csv`). WITHIN / CROSS speed: AVX-512 0.31 (p=1) rising to 0.94 (p=6), then 0.62-0.68 at p = 7-8; AVX2 0.65-0.99, one tie at p = 2. In the p = 9..15 extension (2 runs) the two layouts are roughly level: WITHIN wins slightly only at p = 13-14 on AVX-512 (1.03-1.08) and p = 9, 14 on AVX2.
20. **WITHIN performance is governed by lane padding, not by L1.** It peaks exactly where n_q is a multiple of W (p = 6 for W = 8: n_q = 8; p = 14: n_q = 16) and drops right after (p = 7: n_q = 9 padded to 16). The CROSS layout's scratch leaves L1 already at p = 4 (W = 8: 63 KiB) and reaches 1.4 MiB at p = 14, yet CROSS barely slows down: its scratch is streamed in order, and the L2 keeps up on this CPU. **The C1 causal chain as written ("switch layout beyond the L1 working-set limit q*") is not supported here.** The switch, if it exists, is an L2-bandwidth effect (finding 22).
21. **Port-5 tax inside the WITHIN layout is visible at operator level, in the predicted direction.** Forced permute vs broadcast, full BP1, median: AVX-512 PERM is 6-18% slower at p = 1-7 (ratio 0.82-0.94); AVX2 PERM is within noise of broadcast (0.92-1.02). Consistent with finding 16, smaller than the kernel-level effect because the y/z passes do not permute.
22. **Model v1 (`model/model_v1.py validate`, clock-free ratios vs dev data).** Even-odd vs direct: crossover predicted at p = 3 for AVX-512 and measured at p = 3, winner right 8/8 (AVX2: predicted p = 2, measured p = 3, 6/8). BP1 layout winner right 7/8 for both widths (Spearman 0.67 / 0.79). The miss is AVX-512 p = 6, where the model's L2 term (assumed 48 B/cycle) makes CROSS too slow. PERM/BCAST direction right, magnitude off by 0.08-0.21 on average (the model over-penalises AVX-512 k8 permutes: 0.55 predicted vs about 0.8 measured).
23. **Frozen Skylake predictions recorded** (`results/frozen_pred_skylake_v1.txt`, sha256 in `.sha256`, committed before any Shakti run). Headline: even-odd beats direct at all p on AVX-512 (1.15-1.35) but not on AVX2 (0.83-1.04), because E/O register pressure spills with only 16 ymm registers. The BP1 layout winner depends on one unmeasured number, the sustained L1-L2 bandwidth: with 64 B/cycle CROSS wins everywhere except p = 6; at 32 B/cycle WITHIN wins for p >= 5 on AVX-512; with infinite bandwidth CROSS always wins. P1 must measure that bandwidth (microbench, not kernel timings) before the comparison. That turns C1 into a falsifiable, one-parameter prediction.
24. Caveats: dev VM (Emerald Rapids class, not Skylake), gather/scatter excluded in both layouts (it favours WITHIN, whose element data is contiguous), and only 6 runs (2 for p > 8).

### Part 5: gather/scatter + count check

25. **G / G^T is now about 18-24% of BP3 time at p >= 4** (best kernels, `MFG_SKIP_GS=1` vs full, 2 runs; finding 10's 30-37% was with slower element kernels). Three general replacements were built in `kernels/gather.hpp` and wired into `bench_op --gs idx|line` (correctness checked against the plain G on every case): `idx` (map re-laid per batch, AVX2 `vgatherdpd`), `line` (x-lines detected contiguous at setup, read as runs + 4x4 register transpose; G^T as ordered read-modify-write), and software prefetch of the next batch (`MFG_GS_PF`). **None helps much on the dev VM:** `line` is up to ~7% faster at p = 7-8, nothing at low p; `idx` and prefetch are within noise. So the remaining G / G^T cost is not instruction overhead. Effective traffic is about 9 GB/s against about 28 GB/s single-core triad, so it is a memory-access-pattern effect (nd^2 rows per batch: 81 at p = 8, more streams than the prefetcher tracks), to be diagnosed with counters on Shakti (`bench_op_gsline.csv`, `bench_op_nogs.csv` in the sbatch).
26. **Roofline note for reviewer R2 (single core):** best BP3 at p = 8 runs at about 16 ns/DOF. Even with per-element stored geometric factors (6 x nq^3 / nd^3 x 8 B, about 66 B/DOF, which this Cartesian benchmark does not store) plus input and output vectors, the single-core operator sits well below the ~28 GB/s triad line, so it is compute/latency bound on one core. With 20 cores sharing a socket's bandwidth it will not be: that is the P3 multicore experiment, and the place where the memory argument goes.
27. **Model counts vs compiled code (`model_v1.py counts`).** For every audited specialised loop the model enumerates the loop bodies the source can produce (main tile, q tail, spectator tail, fully unrolled). FMA counts match exactly for 18 of 20 audited loops, and the check names which body the audit picked: 14 main bodies, 4 tails or unrolled variants (the finding-17 problem, now detected automatically instead of needing a function-level audit), 2 unmatched (clang even-odd, partially re-rolled). **Load counts do not match the source**: up to 3x off, because compilers fold AVX-512 broadcasts into FMA memory operands, hoist or re-load S values, and spill. So FMA counts can come from the source, while load, store and spill counts must come from the audit of the compiled code (or mf-gen must emit them under its own control). That is C2's point in one table.

### Part 6: mf-gen generator, first cut

28. **`gen/mfgen.py`: selection by model, no timing runs (Claim C3 seed).** For every shape (p = 1..8, both orientations, values and derivatives) it enumerates direct and even-odd register tiles that fit the register file (25 candidates for AVX2), scores each with model v1 on the operator's real pass geometries, and emits `kernels/mfgen_auto_W4.hpp`, a dispatch table used by `bench_op --variant mfgen_auto`. The committed header was generated from the Skylake machine file (it picks mostly direct tiles there, consistent with the frozen prediction that AVX2 even-odd spills on Skylake); the dev test regenerates it from `dev_goldencove.yaml` (mostly even-odd).
29. **End to end on the dev VM** (BP1 + BP3, p = 1..8, median of 3 runs, `results/mfgen_auto_dev_r*.csv`): the model-selected operator is within **2.1% (geo-mean)** of the better of the two hand-picked variants (direct q2k4, even-odd q2k2), faster than both in 6 of 16 cases (up to 9%), worst case 15% slower (BP1 p = 2, where the model picks even-odd and direct wins). Note the comparison is generous to the baseline: "better of two" already needs a measurement per p, the generator needs none. Correctness: 0 wrong.
30. **Selection regret at kernel level** (`mfgen.py regret`, against the fair-comparison measurements): AVX-512 model picks are best (geo-mean regret 1.027, 5/8 perfect) vs a FLOP-count rule (1.079) and a fixed default (1.132). **On AVX2 the model is worse than the FLOP rule** (1.169 vs 1.121): it mis-ranks even-odd tiles (q1k4 vs q2k2) and picks even-odd at p = 2. Same root cause as finding 27: AVX2 register pressure and load counts are not modelled well from the source. Many candidates also tie in the model (0% margin), so a tie-break is needed. These are the concrete targets for model v2.

## Reproduce (any x86-64 with AVX2; AVX-512 parts need AVX-512)

```bash
python3 mfgen/audit/audit.py                       # count sheet + spills + llvm-mca
python3 mfgen/model/model_v0.py audit              # model vs llvm-mca
g++ -O3 -march=native -std=c++17 -Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels \
    mfgen/kernels/test_tiled.cpp -o test_tiled && ./test_tiled --csv tiled.csv
python3 mfgen/model/model_v0.py tiled --measured tiled.csv
python3 mfgen/microbench/gen_microbench.py > mb.cpp && g++ -O2 -march=native mb.cpp -o mb && taskset -c 0 ./mb
g++ -O3 -march=native -std=c++17 -Iinclude/mfk -Ibenchmarks/mfem-comparison/include -Imfgen/kernels \
    mfgen/bench/bench_op.cpp -o bench_op && taskset -c 0 ./bench_op --csv op.csv
python3 mfgen/bench/stats.py compare op.csv --a t4_q2k4 --b blocked
g++ -O3 -march=native -std=c++17 -Imfgen/kernels mfgen/kernels/layout_bench.cpp -o layout && ./layout --csv layout.csv
python3 mfgen/model/model_v1.py predict --machine skylake_gold6148
python3 mfgen/model/model_v1.py validate --machine dev_goldencove
python3 mfgen/gen/mfgen.py emit --machine skylake_gold6148 --W 4     # regenerates kernels/mfgen_auto_W4.hpp
python3 mfgen/gen/mfgen.py regret --machine dev_goldencove
```

## P0 checklist status

- [x] Instruction-count sheet + spill parser (audit)
- [x] Microbench suite (clock, port/C1, stores, DSB), x86
- [x] Model v0 + machine descriptors
- [x] Harness (section 6.6 CSV) + correctness checks + bootstrap stats
- [x] SLURM templates (need partition and module names from `shakti_env.sh`)
- [x] First seed kernels (tiled AVX2 / AVX-512)
- [ ] Positioning note (Chang et al. 2026, Kempf et al., Sun et al.)
- [ ] Google Scholar gap check
- [ ] NEON port + NEON microbench on the M4 (needs the Mac)
- [x] Even-odd rebuilt on top of the tiled kernels (fair C1 comparison at equal A): done, first result in finding 8
- [x] Transpose-free strided operator with shared gradient passes: done, finding 9
- [x] NEON traits + aarch64 audit + M4 microbench source (needs the Mac to run)
- [x] Even-odd with E/O kept in registers + fused pre-combine (finding 12: crossover)
- [x] Low-p fix for the strided operator (incremental spectator walk in fixed.hpp; finding 13)
- [x] Within-element layout, contiguous-axis pass, broadcast vs forced permute (findings 15-16)
- [x] Gather/scatter: idx / line / prefetch variants built and measured (finding 25: <= 7%, the rest needs counters on Shakti)
- [x] Within-element full BP1 operator vs cross-element, p = 1..15 (findings 19-21). Hybrid layout not built: the data says it is only worth it where WITHIN wins (p = 13-14 here, model-dependent on Skylake)
- [x] Audit loop identification: `model_v1.py counts` matches each audited loop to its source body (finding 27); a function-level audit is no longer needed
- [x] Model v1: even-odd, permute and strided-tile counts, register/spill term, ECM-style L1-L2 term (findings 22-23)
- [x] mf-gen first cut: model-based selection + emitted dispatch header, used end to end (findings 28-30)
- [ ] Model v1: measured L1-L2 bandwidth and DRAM terms (needs P1 microbench + STREAM)
