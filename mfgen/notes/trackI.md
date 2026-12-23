# Track I (23 Dec 2026): model v2 g++ misses, CSV-backed numbers, NEON v1n freeze

No timing runs (2-core VM shared with two other tracks): audit, llvm-mca, compile and correctness only.
Model v1, every machine file in a `.sha256`, and every `frozen_pred_*_v1.*` file untouched.

## P0-2: why v2 with g++ calibration misses at AVX-512

Per-candidate dump of `cost_v2` at the missed degrees (audited body, v1 body, matched loop adds/stores):

- **Odd NQ, even-odd.** The compiled loop holds body + middle-row FMAs (p = 1, q2k4: 8 + 4 = 12; q4k2:
  4 + 2 = 6), so no audited loop matched and the kernel got v1's cost while the direct competitor was
  audited. Fix: retry the match with v1's `mid` block as its own body, then fused into the last q-block
  body; remove v1's `mid` charge when it is inside (`FIX_MID`). Coverage 75 -> 91/112.
- **Direct, accumulator stores.** The matched direct loop contains the q-block's stores (e.g. 12 at
  p = 1, 31 + 31 at p = 6); v1 charges them again as a separate block. Removing the double count
  (`direct_fused_v1`, `FIX_DIRECT`) is correct by construction, but a regret-free check gets worse:
  median pairwise speed-ratio error over all candidate pairs (8 p x 2 widths, `/tmp` script in this
  note's commit message history; reproduce with the snippet below) g++ 16.2 -> 20.8%, clang 14.5 -> 17.3%.
  Conclusion: the extra store block stands in for a real per-tile cost (one short iteration per tile,
  fixed overhead) that the steady-state loop bound misses. Off by default; next step is to model that cost,
  not to tune.
- **p = 1, g++.** llvm-mca (skylake-avx512) on the two loops: even-odd q2k4 24.3 cycles per block of 4
  spectators, direct q4k4 26.8 -- the model agrees with mca. Measured direct: 11.4-26.4 GFLOP/s over 6
  runs (eo q2k4 9.7-18.6). Not resolvable on the VM.

Validation metric (independent of the argmin): for every (W, p) and every pair of FAIR candidates,
|log(predicted speed ratio) - log(measured speed ratio)|, median, and the share of pairs ordered right:

| step | g++ error | clang error | g++ order | clang order |
|---|---|---|---|---|
| track F (double count) | 21.5% | 22.7% | 37/71 | 41/69 |
| finding 39 (eo pre/recombine) | 15.4% | 16.7% | 43/71 | 44/69 |
| + odd-NQ middle row (kept) | 16.2% | 14.5% | 41/70 | 48/70 |
| + direct stores (off) | 20.8% | 17.3% | 40/68 | 43/71 |

Regret (geo-mean) with the kept fixes: AVX2 v2 clang 1.101, v2 g++ 1.145; AVX-512 v2 clang 1.032,
v2 g++ 1.149 (was 1.122: p = 3 is now an exact tile tie between the two even-odd tiles, broken toward
q4k2, measured 1.21x slower than q2k4).

## P0-4

`audit/unroll_spills.py` -> `results/unroll_spills.csv` (g++: tpl rolled 92, tpl unrolled 229, gen opaque
110, gen pragma-only 228; clang 38 / 22 / 11 / 41). `paper_numbers.py` reads it. `gsShareRange` is missing
on dev (no saved CSV); Shakti's `shakti_bench.sbatch` writes the pair into `results/shakti/<cc>_<job>/`
and paper_numbers.py walks `--results` for every directory holding both.
`missing` markers are now LaTeX-escaped (an underscore in the reason broke the build).

## NEON v1n freeze (commit a501161)

Files: `model/model_v1n.py`, `machines/apple_m4_v1n.yaml`, `heldout/predict_m4_v1n.py`,
`results/frozen_pred_m4_v1n.{txt,csv,sha256}`. Comparison: `heldout/compare_m4_v1n.py <dir>` (also run at
the end of `run_m4.sh` when PyYAML is present). Tested on a synthetic directory equal to the
predictions: every rule 100% hits, hashes and render() verified. Mohit can now run `run_m4.sh`.

Open: per-tile fixed cost for direct (then FIX_DIRECT), within-pass spill term for NEON KB = 8,
clang direct p = 1-2 at W = 8 still un-audited (main tile not a loop in clang's code).
