# mfgen: P0 foundation (branch `mfgen-p0`)

This folder is the start of `mf-gen`, the model-guided sum-factorization generator from the research blueprint. P0 builds the instruments (audit, microbenchmarks, model v0, harness, stats, Shakti scripts) and the first seed kernels, so P1 on PARAM Shakti can produce data from day one.

**Read the numbers below as development checks.** They were measured on a 2-core Intel AVX-512 cloud VM (`lscpu`: model 207, newer than Skylake, noisy clock) and estimated with llvm-mca. Paper numbers come only from Shakti, with frozen predictions.

## Layout

| Path | What it is |
| --- | --- |
| `audit/kernels_tu.cpp`, `audit/audit.py` | Compiles every kernel with each compiler for skylake-avx512 / znver3 / haswell, finds the hot inner loop, counts N_FMA, N_LD, N_ST, N_SH, N_ADD, uops, **true FMA dependency chains**, vector spills, and runs llvm-mca (resource bound + latency-aware cycles). Output: `results/audit.csv` (the model's count sheet). |
| `kernels/tiled.hpp` | First mf-gen seed: register-tiled contraction `contract_tiled<W, QB, KB, BCAST>` for AVX2 (W=4) and AVX-512 (W=8). QB x KB independent accumulators, shared loads and broadcasts, optional embedded-broadcast FMAs. Same data layout as `mfk::apply_1d_*`. |
| `kernels/test_tiled.cpp` | Correctness of all kernels vs a scalar reference (p = 1..8, three pass shapes) + in-cache 1D throughput. |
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
7. Dev-VM caveats found and handled: `add reg, imm` chains are eliminated at rename on this CPU (fixed: the scalar clock now uses an `imul` chain), and the FMA-latency clock estimate is noisy on a shared VM (on Shakti, cross-check with `perf stat` cycles, which the sbatch does).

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
- [ ] Even-odd variant rebuilt on top of the tiled kernels (fair C1 comparison: same A, different FLOPs and shuffles)
- [ ] Within-element and hybrid layouts (needed for the C1 layout switch)
- [ ] Model v1: ECM / memory terms (needs STREAM from P1)
