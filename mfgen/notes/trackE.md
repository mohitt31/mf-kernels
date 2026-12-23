# Track E: libCEED backend at AVX-512 width, NEON within-element and layout benches for the M4

Development VM only, builds and correctness only, no timing runs.

## A. `/cpu/self/mfgen/blocked` with W = 8 (AVX-512)

libCEED clone `/home/claude/ext/libCEED`: base `6be5a17` (pinned), commits `2c57cfc` (W = 4 prototype,
track C) and `a671bc0` (this track). `mfgen/integration/libceed-mfgen.patch` is now
`git format-patch 6be5a17..a671bc0` (2 commits); applied with `git am` to a fresh `6be5a17` checkout it
reproduces the clone's tree exactly (0-line diff).

What changed in the backend:
- `mfgen_auto_W8.hpp`: the W = 8 selection table, `mfgen.py emit --W 8 --machine skylake_gold6148`
  (byte-identical to a fresh run; `mfgen_auto_W4.hpp` untouched).
- `ceed-mfgen-tensor.cpp`: width-generic `Pick<W>` / `ApplyW<W>`; W = 8 when the library was compiled
  for AVX-512 and `C % 8 == 0` (always true in the 8-element blocked backends), else W = 4. Direct
  tiles per width as in the fair comparison (W = 4: q2k4, W = 8: q4k4). Run-time `CEED_MFGEN_W=4`,
  build-time `MFGEN_W=4` force W = 4. `CEED_MFGEN_STATS=1` now also counts contractions per width.
- `tiled.hpp`: `MFG_UNALIGNED` also covers the AVX-512 loads/stores (libCEED work arrays are only
  calloc-aligned).

Checks (both widths):
- libCEED `t3*` + `t5*` on `/cpu/self/mfgen/blocked`: 112/112 (W = 8), 112/112 (W = 4).
- `check_basis.c` vs `/cpu/self/ref/serial`, p = 1..8, interp/grad, both transposes, 1 and 3 components:
  worst 1.2e-15 (W = 8), 8.6e-16 (W = 4). Stats prove the W = 8 path runs: 294 contractions, W=8: 294,
  W=4: 0 (and the reverse with `CEED_MFGEN_W=4`). With libCEED's own even-odd on: 6.9e-16; the
  half-size matrices then go to the direct (432) and runtime-shape strided (48) kernels.
- MFEM BP1/BP3, p = 1..8, ~30k DoFs, x^T A x: MFEM PA, libCEED opt/blocked, xsmm/blocked, mfgen W = 8
  and mfgen W = 4 agree to 1.8e-14 relative; worst invariant 4.0e-13. Per width 266,970 contractions
  ran on mf-gen kernels (165,870 value-table, 97,080 direct, 4,020 strided-generic, 0 scalar).

Finding: the derivative table is never reached. libCEED's ref basis applies 3D gradients as
interpolation followed by a square Q x Q collocated derivative (`backends/ref/ceed-ref-basis.c`,
`CeedBasisGetCollocatedGrad1D`), and square shapes go to mf-gen's direct kernel. An even-odd entry for
the square collocated derivative is the open piece for gradients.
