# Track F: model v2 calibration so mf-gen can select emitted kernels

Branch trackF, base d0b9fd8 (Tracks A + D). No timing runs: audit, model, builds and correctness only.

## What changed
- `model/model_v2.py`
  - Calibration TU now covers, for all 16 shapes: FAIR template kernels (values; even-odd also
    derivatives), and with `--with-gen` every emitted W4/W8 kernel (direct; even-odd values and
    derivatives; "r" and "x" schedules). 1504 compiled kernels, 4416 loop rows
    (`results/audit_v2_native.csv`, about 2 minutes).
  - New matcher (`sweep_bodies`, `sweep_cycles`, `match_body`). It tries these in order:
    1. the whole spectator sweep as one loop;
    2. if that fails, body by body (per q-block, including q-tails; X and Y separately for "x").
    Each body is matched by one of these tiers:
    - exact;
    - multiple (k·n FMAs, 2 ≤ k ≤ 8, scaled by 1/k);
    - split (2 to 4 distinct loops summing to n);
    - per-FMA rate (crude; opt-in with `--rate`, off by default).
  - `cost_v2(..., deriv, sched)`. For "x" it charges the second pass's read-modify-write explicitly:
    2·QB·KB loads, 2·QB·KB adds and 2·QB·KB stores per q-block.
- `gen/mfgen2.py`
  - Takes `--W 4|8` and uses `tmpl_name` keys for both orientations and for derivatives.
  - `--tmpl fair` (default): only the audited FAIR template tiles. Picks are restricted to
    candidates whose 3 passes are all audited, when any exist; `--any-audit` lifts this.
  - Writes `kernels/gen/mfgen_auto2_W4.hpp` and the new `mfgen_auto2_W8.hpp` (guarded
    `__AVX512F__ && !MFG_GEN_W4_ONLY`), both from the clang calibration.
- New `gen/compare_selection.py` puts v1, v2 g++, v2 clang, Kempf and the FLOP rule side by side
  (`results/compare_selection_dev.csv`).
- New `kernels/gen/test_auto2.cpp` checks every dispatch-table entry against a scalar reference.

## Coverage (FAIR regret set, 112 candidate evaluations)
- Before (Track A, exact): 54/112.
- After (tiered): 75/112, made up of exact 43, sweep-exact 12, multiple 16, split 4.
- With `--rate`: 112/112, but worse regret.
- Note: per-q-block exact matching alone gives 44/112, so these numbers are not the same as Track A's whole-block exact match.

## Regret (geo-mean; measured template tiles only)
| | W4 | W8 |
|---|---|---|
| v1 | 1.169 | 1.027 |
| v2 clang | **1.110** | **1.013** |
| v2 g++ | 1.203 | 1.120 |
| Kempf | 1.255 | 1.167 |
| FLOP rule | **1.065** | 1.081 |

- v2 with clang calibration beats v1 at both widths. v2 with g++ calibration is worse than v1.
- The plain FLOP rule beats every model at W4. This must be said in the paper.
- Charging un-audited candidates v1 × (median audited/v1 ratio) has two effects:
  - g++ W4 improves to 1.143;
  - W8 gets worse (g++ 1.224, clang 1.083).
- Reason: even-odd audited/v1 is about 1.9 at W8. An audited even-odd loop seems to include pre-combine work that v1 also charges separately (double count, not fixed).
- This scaling is opt-in (`--scale`).

## Picks of emitted kernels (fully audited candidates, `--tmpl fair`)
- W4 clang: 6/32 (direct q2k4 for 2x3; direct q4k2 for 4x3 and 4x5; values and derivatives).
- W4 g++: 14/32 (the clang picks above, plus eo q2k2 for 8x7, 8x9, 9x8 and 9x10).
- W8 clang: 30/32 (mostly direct q2k4; "x" eo q2k2 for 9x10).
- W8 g++: 24/32.
- With `--tmpl all` (un-audited v1 tiles compete), almost none: W4 0 to 4, W8 0 to 3. v1's optimism wins by default.
- **None of these emitted picks has ever been timed.** Their regret is unknown, and no number is claimed for them. They are model picks to be validated by a timing track.

## Correctness
- `test_gen`: 592 kernels × 3 geometries pass with g++ and with clang (native). AVX2-only build: 288 × 3 pass.
- `test_auto2`: W4 and W8 tables pass, 32 entries × 3 geometries each, with g++ and clang. An AVX2-only build passes for W4 (W8 is skipped).
- `bench_op --variant mfgen_gen,mfgen_auto --target 30000 --reps 1`: 48 rows each with g++ and clang, native and haswell: 0 WRONG.
