# Track C: baselines (P3) and libCEED integration (P7) - development-VM notes

No timing numbers here: the VM is shared by parallel jobs. Correctness and builds only.

## External code (pinned)
- libCEED `6be5a1737d4557ce05a0e8338d5d5895bf42a8a6` (CEED/libCEED main, 2026-12-22)
- MFEM `a0b02000930f3567c87d584d8fd1ea3a3b20f21a` (mfem/mfem master, 2026-12-21)
- LIBXSMM `4b2b2de0a88bdafeeafeda55ad08e7fb76ff9064` (libxsmm main, 2026-12-22), built STATIC=1

## Findings
1. **`/cpu/self/mfgen/blocked` works inside libCEED** (`mfgen/integration/`): libCEED's t3* (45) and t5*
   (67) tests pass, `check_basis.c` matches `/cpu/self/ref/serial` to 8.6e-16 for p = 1..8 with every
   contraction on a specialised mf-gen kernel, and ex1-volume / ex2-surface agree with ref to ~1e-13.
   The mapping is exact: libCEED's contraction `v[a][j][c] (+)= sum_b T[j][b] u[a][b][c]` with 8 elements
   innermost is mf-gen's strided middle-index contraction with n_in = C/4.
2. **Upstream libCEED now has its own even-odd path** (`CeedTensorContractApplyEvenOdd`,
   `interface/ceed-tensor.c`), used by default only when both 1D matrix sizes are >= 10
   (`CEED_EVEN_ODD_MIN_DIM`, `backends/ref/ceed-ref.h`), i.e. p >= 9; env `CEED_CONTRACT_USE_EVEN_ODD`
   overrides it. So at p = 1..8 all libCEED baselines run the direct contraction. Our crossover (p ~ 3 on
   the dev VM, specialised kernels) says a fixed threshold of 10 is machine- and kernel-dependent: a
   concrete, citable place for the model (related work + P7 story). The paper's related-work section
   should mention it.
3. **R1's question answered from source** (`mfgen/baselines/BACKENDS.md`): `/cpu/self/xsmm/blocked` is
   libCEED's opt operator with 8 interleaved elements per block, where each 1D contraction is a
   LIBXSMM JIT small GEMM for that exact shape; avx/blocked uses a hand-written 4x8 AVX register tile;
   opt/blocked leaves the contraction to the auto-vectoriser.
4. **Node scaling without an MPI build**: `run_throughput.sh` runs N pinned single-core copies at once
   (operator apply under shared bandwidth, minus halo exchange). An MPI MFEM build (hypre + METIS) can
   replace it later for true MPI-per-core CEED runs.

5. **End to end through MFEM, all five baselines agree** (`bp_baseline`, MFEM built serial with
   `MFEM_USE_CEED=YES` against the patched libCEED + LIBXSMM): devices `cpu` (MFEM PA),
   `ceed-cpu:/cpu/self/{opt,avx,xsmm,mfgen}/blocked`, BP1 and BP3, p = 1..8, ~30k DoFs: x^T A x with the
   same x agrees across all five to 1.8e-14 relative; invariants |1^T M 1 - 1| <= 4e-13 (BP1) and
   ||A 1|| / ||A x|| <= 2.2e-15 (BP3). Through MFEM the mf-gen backend ran 214k contractions on mf-gen
   value-table kernels. So the P7 path (mf-gen kernels inside a production library, driven by MFEM) works.
6. Build cost on the 2-core VM: MFEM library ~40 min with -j2 (shared CPU), libCEED ~3 min, LIBXSMM ~5 min.
   On a Shakti login node use JOBS=8.

## Files
- `mfgen/baselines/bp_baseline.cpp`: MFEM PA / libCEED driver, per-rep rows in bench_op's schema,
  same n as bench_op's pick_n, device-independent invariant (BP1: 1^T M 1 = 1; BP3: ||A 1|| ~ 0)
- `mfgen/baselines/shakti_build_baselines.sh`, `shakti_baselines.sbatch`, `run_throughput.sh`
- `mfgen/baselines/BACKENDS.md`
- `mfgen/integration/libceed-mfgen.patch`, `README.md`, `check_basis.c`
