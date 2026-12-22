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
| `kernels/operator_fused.hpp` | Transpose-free BP1/BP3 element operators. Gradient in 7 contractions (instead of 9) and its transpose in 8 (instead of 9), by sharing passes. |
| `kernels/test_tiled.cpp` | Correctness of all kernels vs a scalar reference (p = 1..8, three pass shapes) + in-cache 1D throughput. |
| `audit/neon_tu.cpp` | NEON instantiations, cross-compiled to aarch64 and analysed with llvm-mca (`apple-m1` model: an old-core estimate, see finding 11). |
| `microbench/neon_microbench.cpp` | Run on the M4: FMA latency and throughput from 1..24 independent `fmla` chains, plus a clock estimate. Fills `machines/apple_m4.yaml`. |
| `microbench/gen_microbench.py` | Generates literal-asm microbenchmarks: clock per ISA license, **port test for Claim C1** (k FMA + m vpermpd), simple vs indexed stores, DSB loop-size sweep. |
| `model/model_v0.py` | Section 2 model: exact port-scheduling bound, latency/accumulator bound, front-end bound, tiled-kernel composition with tails. Parameters only from `machines/*.yaml`. |
| `machines/*.yaml` | Skylake Gold 6148 (Shakti), Zen 3 EPYC 7763 (held-out), Apple M4. Every field marked verified or assumed. |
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
- [ ] Gather/scatter fused into the element loop
- [ ] Within-element full interpolation (passes y/z via contract_fx with x-blocks) and hybrid layout, to test the layout switch end to end
- [ ] Audit: function-level mode for fully unrolled kernels
- [ ] Model v1: even-odd, permute and strided-tile counts, register/spill term, ECM terms
- [ ] Model v1: ECM / memory terms (needs STREAM from P1)
