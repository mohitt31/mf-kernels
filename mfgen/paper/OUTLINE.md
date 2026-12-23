# Paper outline (structure and review notes only, no prose)

Mohit writes the text. This file says what each section must establish, which numbers
and figures carry it, and where the evidence stands. Numbers are macros from
`paper/numbers.tex` (made by `paper_numbers.py`); never type a number by hand.

Working title: "Selecting Sum-Factorization Kernels Without Timing Them" (draft v2; was "Zero-tuning,
first-principles selection of sum-factorization kernels for
high-order FEM"). Venue plan: Euro-Par 2027 (14 pp, LNCS) only if Shakti
data is in by mid-February; otherwise HiPC 2027 (10 pp). Euro-Par forbids AI-written text:
prose by Mohit, AI for grammar only.

## The one question

Does a model with no kernel timings pick the right sum-factorization kernel (even-odd or
direct, and the register tile) as the machine and compiler change, and does it predict
where the crossover moves?

## Contributions (what is new after related work)

| # | Claim | Status of evidence |
|---|---|---|
| C1 | Timing-free joint selection of algorithm and tile, with regret against an exhaustive-timing oracle on at least two ISAs | dev only; needs Shakti + autotuning oracle (Track X) |
| C2 | The crossover is a property of machine and compiler, and the frozen predictions hit on machines the model never saw | needs Shakti (AVX2 and AVX-512 on one chip) and M4 / Zen 3 runs |
| C3 (optional) | Cost of even-odd under within-element SIMD per ISA (permute vs broadcast) | dev AVX2/AVX-512 only; NEON needs the M4 run; goes to an appendix |

Not claims (credit others): that a crossover exists and even-odd wins at high degree
(Kronbichler & Kormann 2019); that even-odd trades FLOPs for data movement (Panigrahi et al. 2022).

## Positioning rules (checked against the code and the sources)

1. **Setting.** The crossover and selection kernels (`kernels/fixed.hpp`) are cross-element: W elements in
   the lanes, no lane permutes. This is the same SIMD setting as Kronbichler & Kormann, so the comparison with
   them is like for like; the differences are CG with n_q = p+2 Gauss points vs their DG setting, kernel speed
   vs DoF/s, and the machines (Skylake-SP, AVX-512). Within-element SIMD appears only in the layout/permute
   appendix.
2. **Library policies, from source** (`paper/SOURCES_CHECK.md`): deal.II 9.7.1 uses even-odd when
   p + n_q > 4, i.e. from p = 2 for n_q = p+2; libCEED (6be5a17) uses it only from p >= 9 in every CPU
   backend, a threshold its source comments say was set from Apple M4 measurements. Our M4 held-out run tests
   that threshold directly.
3. **Microarchitectural regimes, where they apply.** The port-contention regime law (a 512-bit lane permute
   occupies the second FMA port on Skylake-SP; Zen 3 runs vpermpd on an FMA pipe; a 256-bit permute on Intel
   does not contend) governs the within-element layout. The cross-element selection results contain no
   permutes; there the regimes are set by register count, chain latency and SIMD width.
4. **Equal standard is a principle, stated once in Sec. 3:** latency-bound even-odd schedules (1-2
   accumulator chains, coefficients recomputed in the loop) invert the comparison; register-saturated
   scheduling exposes the hardware crossover.
5. **Baselines are strong, not strawmen:** FLOP count for the algorithm plus the largest register-fitting
   tile; FLOP with a uniformly drawn tile; Kempf et al.'s cost; exhaustive autotuning with its tuning cost.
6. **Predictions count only when frozen before the measurement** (Skylake-SP v1 and quad shapes, Zen 3, M4
   v1/v1n, and Skylake-SP v2 from the compile-only calibration job). Development-machine numbers are reported
   as development estimates.
7. **One "Scope and threats to validity" subsection** at the end holds the empirical bounds; no caveats
   elsewhere.

## Sections (14 pp budget; HiPC: drop to 10 by moving 8 and 9 to one page)

| Sec | Must establish | Carried by | Status |
|---|---|---|---|
| Abstract | Write last, from Shakti numbers only. v1 (machine file) and v2 (plus compiled-code audit) named separately | final macros | blocked on Shakti |
| 1 Intro (1.25) | Problem; credit K&K; gap: nobody predicts per machine which algorithm and tile to run without timing; C1-C2 with one headline number each | - | outline ready |
| 2 Related work (1.5) | Six parts, in this order: vectorisation of sum factorization; even-odd in practice (K&K, Panigrahi x2, deal.II and libCEED policies with file and line); selection by timing (Cantwell 2011, Moxey 2016, Kempf 2020); performance models (Ren 2026, Kerncraft/ECM, HyTeG, llvm-mca, uiCA); analytical tile choice (Yotov 2005, Low 2016, Waypoint 2026); kernel vs operator gains (Wang 2026, Panigrahi 2025, Still 2025). End on one gap sentence | refs.bib (all to be Crossref-checked) | bib needs ~12 new entries |
| 3 Kernels (1) | "Equal standard" checklist table (compile-time shapes, chains >= L*A, coefficients and E/O in registers, same layout); the principle that latency-bound schedules invert the comparison | test_gen, audit CSVs | ready |
| 4 Model (1.5) | v1 terms from the machine file; the throughput bound with a proof sketch or citation for "exact"; v2 = audited loop replaces the body (and the fused even-odd work, finding 39); what is not modelled (g++ spills, per-tile direct cost, frequency) | model_v1.py, model_v2.py | proof sketch missing |
| 5 Setup (1) | Shakti node, compilers g++/clang/icx with versions and flags, pinning, effective clock per kernel, 5 allocations, run-level bootstrap; held-out machines; frozen predictions with a public timestamp | SHAKTI_DAY1.md, FROZEN_README.md | public timestamp missing (Zenodo or signed tag before the first Shakti run) |
| 6 Result: the crossover moves (1.5) | Speed ratio vs p, AVX2 and AVX-512 on one chip, both crossover definitions with CIs, model overlay, effective clocks; then n_q = p+1 and p+3 shapes | fig_crossover, Track X macros, Track J quad runs | blocked on Shakti |
| 7 Result: frozen predictions (1) | Hit/miss per degree per machine, misses reported in full | compare_frozen.py, compare_m4_v1n.py | blocked on Shakti, M4, Zen 3 |
| 8 Result: selection (1.5) | Regret split algorithm x tile; rules: v1, v2 (both compilers), FLOP (algorithm + any tile), Kempf, fixed tile, autotuning oracle with tuning cost, top-2/3 hybrid; ablation (each model term earns its place) | compare_selection, Track X | dev numbers in place, \prelim |
| 9 Result: node level (1.5) | DoF/s vs size at 1, 20, 40 cores; roofline; gather/scatter counters; deal.II and libCEED/MFEM baselines; BP3 CG time if done. If the gap vanishes at full node, say so | Track J scripts | blocked on Shakti |
| 10 Discussion (0.75) | The regime map (which machine properties move the crossover and the best tile) and one design rule practitioners can use | - | after results |
| 11 Scope and threats to validity (0.25), conclusion + artifact (0.5) | Repo, frozen files' DOI, one-command reproduction | make_all.sh | ready |
| Appendix | Element layout and permute vs broadcast (one-element SIMD, C3) | fig_layout, fig_permute | dev only |

## Reviewer questions to answer inside the paper

- Why BP1 and BP3 and not BP5 (GLL collocation)? The n_q = p+1 shapes partly answer it.
- Which loop set is "18 of 20" (FMA counts) vs "80 audited loops" (llvm-mca)? Name both.
- Why the gradient and its transpose each take 8 contractions instead of 9 (one shared B x pass).
- Every libCEED backend compared: which algorithm it runs at p <= 8 (checked per backend, not only ref).
- Compiler versions and flags next to every compiler-behaviour claim (spill counts, ignored unroll pragma, rewritten broadcasts).
- Figure captions: number of runs and allocations; CIs, not min-max.
