# Library policies checked in source (23 Dec 2026)

What the paper says about deal.II and libCEED rests on these lines. Quote them, not memory.

## deal.II v9.7.1 (tag v9.7.1, commit dfff93f072b477d83183acbb4c0958b37930e157)

File `include/deal.II/matrix_free/evaluation_kernels.h`.

- Lines 46-57, `EvaluatorSelector`: for `tensor_symmetric` elements the variant is
  `evaluate_symmetric` when the template flag `is_long` is false and `evaluate_evenodd` when it
  is true. Lines 77-83: `tensor_symmetric_collocation` always uses `evaluate_evenodd`.
- Line 116, `FEEvaluationImpl`: `EvaluatorSelector<type, (fe_degree + n_q_points_1d > 4)>::variant`.
  So there is a degree condition: even-odd only when p + n_q > 4. With n_q = p+2 that is p >= 2;
  at p = 1 deal.II uses `evaluate_symmetric` (exploits symmetry, but is not the even-odd split).
- Lines 2140-2180, `FEEvaluationImplSelector`: for `tensor_symmetric` elements with
  `use_collocation_evaluation(p, n_q)` true, deal.II transforms to a collocation basis
  (`FEEvaluationImplTransformToCollocation`, line 1837; its basis change uses `evaluate_evenodd`,
  line 1858). `use_collocation_evaluation` (`tensor_product_kernels.h` lines 2431-2436):
  `n_q > p && n_q < 200 && n_q <= 3*p/2 + 1` (integer division). With n_q = p+2 this is true
  for p >= 2 and false for p = 1, so p = 1 falls to `FEEvaluationImpl` (line 2168), which by
  line 116 uses `evaluate_symmetric` (1 + 3 = 4, not > 4).
- Applies to compile-time degree (`fe_degree >= 0`); the runtime-degree path was not checked.

Summary for the paper: deal.II uses even-odd from p = 2 (n_q = p+2), and a symmetric
non-even-odd kernel at p = 1. "No degree threshold" was wrong.

## libCEED (commit 6be5a1737d4557ce05a0e8338d5d5895bf42a8a6, 22 Dec 2026)

- `backends/ref/ceed-ref.h` line 18: `#define CEED_EVEN_ODD_MIN_DIM 10`. Comment, lines 16-17:
  threshold set from measurements on Apple M4 for `/cpu/self/ref/*` and `/cpu/self/opt/*` (the
  decomposition loses up to 0.63x around order 4 and breaks even near order 8).
- `backends/ref/ceed-ref-basis.c` lines 19-31, `CeedBasisUseEvenOdd_Ref`: even-odd only for
  symmetric or antisymmetric 1D matrices; if the user set `ContractUseEvenOdd` (environment
  variable `CEED_CONTRACT_USE_EVEN_ODD`, `include/ceed/ceed-env-list.h` line 43, default false)
  that choice wins; otherwise `B >= CEED_EVEN_ODD_MIN_DIM && J >= CEED_EVEN_ODD_MIN_DIM`.
  Used for interp (line 103), grad (line 146) and collocated grad (lines 183-212).
  With P = p+1 and Q = p+2 this is p >= 9.
- Delegation (every CPU backend we compare gets its basis from `CeedBasisCreateTensorH1_Ref`,
  `backends/ref/ceed-ref.c` line 23; none overrides `BasisCreateTensorH1`):
  - `/cpu/self/ref/blocked` -> `/cpu/self/ref/serial` (`backends/blocked/ceed-blocked.c` line 26)
  - `/cpu/self/opt/serial`, `/cpu/self/opt/blocked` -> `/cpu/self/ref/serial` (`backends/opt/ceed-opt-serial.c` line 38, `ceed-opt-blocked.c` line 38); they replace only `TensorContractCreate` and `OperatorCreate`
  - `/cpu/self/avx/serial` -> `/cpu/self/opt/serial`; `/cpu/self/avx/blocked` -> `/cpu/self/opt/blocked` (`backends/avx/ceed-avx-*.c` line 26; replace `TensorContractCreate`)
  - `/cpu/self/xsmm/serial` -> `/cpu/self/opt/serial`; `/cpu/self/xsmm/blocked` -> `/cpu/self/opt/blocked` (`backends/xsmm/ceed-xsmm-*.c` line 26; replace `TensorContractCreate`)
- The even-odd application itself is the generic `CeedTensorContractApplyEvenOdd` in
  `interface/ceed-tensor.c` line 124 (fold into stack arrays, two half-size contractions,
  unfold); no backend overrides it.
- History: `git log -- backends/ref/ceed-ref.h`: a3bf52f2 (27 Sep 2026, "basis - update even/odd
  impl"), 92c494af (27 Sep 2026, "Even-odd decomposition for tensor contractions (#2010)").

Summary for the paper: every libCEED CPU baseline we run uses the direct contraction at p <= 8,
unless `CEED_CONTRACT_USE_EVEN_ODD` is set (our runs must not set it; record the environment).
