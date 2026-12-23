# Track N (23 Dec 2026): strong baseline, one v2 accounting, v2 pre-registration

No timing on the dev VM. Model v1, v1n and every frozen file untouched.

## 1. FLOP + register-fit baseline
`gen/baseline_kempf.flopfit_pick` (stdlib only, so `bench/quad/quad_regret.py` uses the same rule). Live
registers = `model_v2.live_regs` (asserted equal in `compare_selection.py`).

| rule | AVX2 total | AVX2 alg | AVX2 tile | AVX-512 total | AVX-512 alg | AVX-512 tile |
|---|---|---|---|---|---|---|
| FLOP + register-fit | 1.192 | 1.063 | 1.122 | 1.107 | 1.023 | 1.082 |
| FLOP, random tile | 1.126 | | | 1.094 | | |
| model v2 g++ | 1.058 | 1.000 | 1.058 | 1.032 | 1.032 | 1.000 |
| model v2 clang | 1.060 | 1.008 | 1.052 | 1.060 | 1.002 | 1.058 |
| model v1 | 1.169 | 1.062 | 1.101 | 1.027 | 1.002 | 1.025 |

Macros: `regretFlopFit{Two,Wide}`, `regretAlgFlopFit*`, `regretTileFlopFit*`, `regretTileVtwoGcc*`,
`regretAlgVtwoGcc*`, `ablFlopFitNone*` (+CI), `tuneFlopFit*`, `regretQuadFlopFit*` (Shakti).

## 2. FIX_DIRECT removed
Superseded by the whole-tile dynamic counts (track M). Defaults byte-identical; see README finding 55.
Track I's numbers for the removed variant (pairwise error g++ 16.2 -> 20.8 %, clang 14.5 -> 17.3 %) stay in notes/trackI.md.

## 3. v2 tile mis-picks
Pairwise check (per compiler, own runs) before this track: g++ 15.7 % median error, 54/68 ordered right;
clang 26.4 %, 43/69. Unchanged after it (no model change kept). Evidence and the rejected try: README finding 56.

## 4. v2 pre-registration
`analysis/freeze_v2.py` (freeze at the end of `shakti_calibrate.sbatch`; `--check` in `shakti_analysis.sbatch`).
`run_all_shakti.sh`: microbench depends afterok on calibrate, so all timing waits for the freeze. If the
calibrate job fails, the timing chain does not start: fix the calibrate job, or set RUN_CALIBRATE=0 to run
without the v2 freeze (then the paper reports v2 as post hoc).
