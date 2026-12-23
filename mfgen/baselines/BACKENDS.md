# What the baselines are (for the poster's "Baselines" box and reviewer R1)

Source read: libCEED `6be5a1737d4557ce05a0e8338d5d5895bf42a8a6` (CEED/libCEED main, 2026-12-22) and
MFEM `a0b02000930f3567c87d584d8fd1ea3a3b20f21a` (mfem/mfem master, 2026-12-21). File references are
relative to those trees.

## libCEED CPU backends: one structure, different tensor-contraction kernels

All of libCEED's blocked CPU backends share the same operator code and differ only in the
function that performs the 1D tensor contraction

    v[a][j][c] (+)= sum_b T[j][b] * u[a][b][c]

which every sum-factorization pass calls (`interface/ceed-tensor.c`, `CeedTensorContractApply`).
For a 3D tensor basis the reference basis code (`backends/ref/ceed-ref-basis.c`) calls it once per
dimension with `A = num_comp * P^(dim-1-d)` (outer), `B = P` or `Q` (contracted), `J = Q` or `P`
(output rows) and `C = num_elem * Q^d` (inner). Elements are the innermost index.

| Backend | Delegation chain | Tensor contraction | What "blocked" means |
| --- | --- | --- | --- |
| `/cpu/self/ref/serial` | none | triple loop | one element at a time |
| `/cpu/self/opt/blocked` | operator: own (`backends/opt/ceed-opt-operator.c`); basis, restriction, QFunction: `/cpu/self/ref/serial` | `backends/opt/ceed-opt-tensor.c`: plain loops, innermost loop over `c` marked `CeedPragmaSIMD` (`#pragma GCC ivdep` with gcc), left to the compiler's auto-vectoriser | `data->block_size = 8` (`backends/opt/ceed-opt-blocked.c`): the operator applies basis and QFunction to 8 elements at once; the element restriction is permuted and padded to `[num_block][elem_size][8]` (`CeedPermutePadOffsets`, `interface/ceed-elemrestriction.c`), so the 8 elements are interleaved innermost and `C` is a multiple of 8 |
| `/cpu/self/avx/blocked` | everything delegated to `/cpu/self/opt/blocked` except the contraction (`backends/avx/ceed-avx-blocked.c`) | `backends/avx/ceed-avx-tensor.c`: hand-written AVX intrinsics (`__m256d`, unaligned loads, FMA if `__FMA__`). Main kernel holds a 4 x 8 output tile in registers (`JJ = 4` rows of `T`, `CC = 8` columns of `c` = 2 vectors), so 8 accumulators; separate remainder and `C == 1` kernels | same 8-element blocks as opt |
| `/cpu/self/xsmm/blocked` | everything delegated to `/cpu/self/opt/blocked` except the contraction (`backends/xsmm/ceed-xsmm-blocked.c`) | `backends/xsmm/ceed-xsmm-tensor.c`: each contraction is a small dense GEMM `V_a (C x J) = U_a (C x B) * T^T` dispatched through LIBXSMM (`libxsmm_dispatch_gemm`, JIT-generated machine code for that exact shape and ISA, cached), looped over `a`; `C == 1` is one GEMM | same 8-element blocks as opt |
| `/cpu/self/mfgen/blocked` (ours, prototype) | everything delegated to `/cpu/self/opt/blocked` except the contraction | mf-gen's compile-time-specialised strided kernels (`mfgen/integration/libceed-mfgen.patch`), chosen per shape by the mf-gen model | same 8-element blocks as opt |

One-line definition for the poster box:
**libCEED `/cpu/self/xsmm/blocked`: libCEED's operator with 8 elements interleaved per block; every
1D tensor contraction is a small GEMM JIT-compiled by LIBXSMM for its exact shape.**

### Even-odd inside libCEED itself (relevant to Claim C1)

At this commit the reference basis applies libCEED's own even-odd decomposition
(`CeedTensorContractApplyEvenOdd`, `interface/ceed-tensor.c`): it folds the input into even and odd
halves, calls the backend's contraction twice with the half-size matrices, and unfolds. It is used
only for centro-symmetric or anti-symmetric 1D matrices and, by default, only when both matrix
dimensions are at least `CEED_EVEN_ODD_MIN_DIM = 10` (`backends/ref/ceed-ref.h`,
`CeedBasisUseEvenOdd_Ref` in `backends/ref/ceed-ref-basis.c`), i.e. from p = 9 for P = p+1 nodes.
The environment flag `CEED_CONTRACT_USE_EVEN_ODD` forces it on or off
(`include/ceed/ceed-env-list.h`). So for the CEED BPs at p = 1..8 every libCEED backend runs the
direct contraction by default. Our fair comparison puts the direct/even-odd crossover near p = 3
for specialised kernels (dev VM); libCEED's threshold of 10 is a natural place where a
model-predicted, per-machine crossover could replace a fixed constant.

## MFEM partial assembly (`cpu` device)

`BilinearForm::SetAssemblyLevel(AssemblyLevel::PARTIAL)` with `MassIntegrator` (BP1) or
`DiffusionIntegrator` (BP3) on an H1 Gauss-Lobatto space: quadrature data stored per element and
quadrature point, operator applied by sum factorization with MFEM's own kernels
(setup in `fem/integ/bilininteg_mass_pa.cpp` and `fem/integ/bilininteg_diffusion_pa.cpp`, apply
kernels in `fem/integ/bilininteg_mass_kernels.hpp` and `fem/integ/bilininteg_diffusion_kernels.hpp`).
The apply kernels are templated on (`T_D1D`, `T_Q1D`) for common sizes and loop over elements with
`mfem::forall(NE, ...)`, one element per iteration, i.e. a within-element layout (vectorisation, if
any, comes from the compiler inside one element). Element restriction: `ElementRestriction` with lexicographic ordering.

With `--device ceed-cpu:<resource>` the same `BilinearForm` is assembled and applied through
libCEED instead (MFEM's `fem/ceed` interface), so MFEM-PA and the libCEED backends run the same
problem, mesh and quadrature in one driver (`mfgen/baselines/bp_baseline.cpp`).
