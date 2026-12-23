**fig_crossover**: One 1D pass with contiguous contracted index (x pass, n_out = n_q n_d, n_in = 1, in cache), best tile per algorithm, one panel per compiler. Line: median, band: min-max over the compiler's 3 runs (dev VM); above 1 even-odd is faster. Open markers: model v1 (dev_goldencove), machine file only.

**fig_layout**: Full BP1 mass operator, best configuration per layout, L2-resident pool of elements, gather/scatter excluded (dev VM). Line: median, band: min-max (6 runs for p <= 8, 2 for p > 8). Ringed points: n_q a multiple of W (no lane padding).

**fig_permute**: Within-element BP1 operator with the contiguous-axis pass done by in-register lane broadcast (vpermpd, forced via inline asm) vs broadcast from memory, best tile each. Median and min-max over 6 runs (dev VM).

**fig_mfgen**: Full operator with every pass's kernel chosen by mf-gen from model v1 alone, relative to the faster of direct q2k4 and even-odd q2k2 (which itself needs a measurement per p). Open markers: runs; bar: median (dev VM). Geo-mean 1.021.

**fig_roofline**: Single-core roofline. Horizontal roofs: FMA peak measured by the microbenchmark (microbench_dev_workspace.csv: 2 k W / t for k independent FMA chains). No STREAM measurement on this machine, so no memory roof. Points: best bench_op variant per p (median over reps), FLOP from the standard sum-factorisation count; intensity uses the compulsory 24 B per unique DoF (u read, v read+write), an upper bound that excludes index and quadrature-data traffic (dev VM).

