# Rules for mf-gen v3, written 29 Dec 2026 before any Skylake-SP full-space timing was opened

**v3.** For each kernel shape, compile every candidate tile (25 for AVX2, 37 for AVX-512), run each once under single-step to record the executed instructions, score that list with llvm-mca for the target CPU, and pick the tile with the smallest cycles x uops per spectator. No kernel is timed.

**How it was chosen.** On a development VM (Golden Cove class, GCC 13.3 and Clang 18, 1 run of 5 repetitions). Five static scores were compared there: cycles with the VM's CPU model, cycles with the Skylake model, uops, and the product of uops with each of the two. The product with the machine's own CPU model was best, so development results are training results.

**Test.** Xeon Gold 6148, compilers GCC, icpx and Clang, W = 4 and 8: six settings, 32 points each (16 shapes, values and derivatives). llvm-mca CPU model: skylake-avx512 for both widths. Flags as in shakti_fullspace.sbatch.

**Metric.** Loss = best measured speed over the speed of the pick, minus 1; geometric mean over the 32 points of a setting, on the median over allocations. Worst point and the range over single allocations are always reported.

**Primary claim.** v3 has a smaller mean loss than every other zero-timing rule, on the average of the six settings: model v1.1 picks (already frozen), uops alone, cycles alone, instructions alone, and the best fixed pair of tiles (even-odd from p >= 3) fitted on another compiler's timings.
**Secondary.** (a) v3 top 1 against the best fixed pair fitted on the same setting's timings, which is a bound and not a rival. (b) loss after timing only the top 3. (c) the same six numbers per setting, all reported.

**No changes after freezing.** Picks are hashed and committed before any fullspace*.csv from Shakti is opened. A failed claim is reported as failed.

## Amendment 1, 29 Dec 2026, 23:55 IST, before freezing and before any Skylake-SP full-space timing was opened

Reason: an audit on the development VM found that the first timing method was too noisy to judge v3. A single run of one tile differed from its 5-run median by 6.6 to 12.1% (median over tiles, by setting). The paired method below reduced this to 0.8 to 1.5%. The rule v3 itself is unchanged.

1. **Primary measurement** is now `code/paired.cpp`: each tile block is timed between two blocks of a fixed reference tile, tiles are reshuffled every repetition, 21 repetitions of at least 150 microseconds. 10 allocations per compiler, one process each, one pinned core, exclusive node. Truth is the median over allocations.
2. `fullspace*.csv` from the running campaign is a secondary measurement and is reported beside it.
3. The oracle noise floor is reported in every table. Differences between rules smaller than the floor are called ties.
4. Top-3 results are only reported with selection on one allocation and scoring on the others.
5. Development numbers under this method (new timings, but the same VM on which v3 was chosen, so still training results): v3 1.94%, best fixed pair fitted on the same setting 3.03%, uops 5.22%, cycles 7.45%, instructions 8.14%, fixed pair from the other compiler 8.54%, v1.1 20.87%.
6. v3 executes each kernel once to record its instructions. It is called timing-free, not static.
