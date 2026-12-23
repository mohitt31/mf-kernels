# Frozen predictions

`frozen_pred_skylake_v1.txt` was generated and committed in commit `7341445`
(P0 part 4), before any run on PARAM Shakti. `frozen_pred_skylake_v1.sha256`
holds the hashes of the prediction file, the model and the Skylake machine file
**as of that commit**.

Later commits added commands to `model_v1.py` (`counts`) without touching the
`predict` path. To verify:

    git show 7341445:mfgen/model/model_v1.py | sha256sum          # matches the .sha256 entry
    python3 mfgen/model/model_v1.py predict | diff - mfgen/results/frozen_pred_skylake_v1.txt   # no output

Rule: the Skylake comparison in P1 uses this file only. If the model changes
after Shakti data is seen, the new predictions are reported as v2, next to v1.

## Apple M4, model v1n (track I)

`frozen_pred_m4_v1n.txt` / `.csv` (NEON within-element forms and BP1 layout, model `model_v1n.py` +
`machines/apple_m4_v1n.yaml`) were generated and committed alone in commit `a501161`, before any run on
the M4. `frozen_pred_m4_v1n.sha256` hashes the two prediction files, the predictor
(`heldout/predict_m4_v1n.py`), `model_v1n.py`, `model_v1.py`, `model_v0.py` and the machine file.
Verify, and compare a run:

    cd mfgen && sha256sum -c results/frozen_pred_m4_v1n.sha256
    python3 mfgen/heldout/compare_m4_v1n.py <run_m4 output dir>     # re-checks hashes + render(), then W1-W3, L1-L2

The earlier `frozen_pred_m4_v1.*` (commit cfa924f) are unchanged and still cover the even-odd/direct
and full-operator predictions.

## Skylake-SP, three quadrature rules, model v1 (track J2)

`frozen_pred_quad_skylake_gold6148_v1.csv` holds model v1's kernel pick (fair kernel set of `mfgen.py`, fair
pass geometry) for every point of the Track J bench_quad run: W = 4 and 8; quadrature rules n_q = p+1, p+2, p+3;
p = 1..8; interpolation and integration orientation; value and derivative (160 picks). It was generated with
`python3 mfgen/gen/freeze_quad.py --machine skylake_gold6148` and committed alone in commit `a340906`, before
any Shakti run. The p+2 rows are new kernel-level picks for this benchmark and do not replace
`frozen_pred_skylake_v1.txt`. `frozen_pred_quad_skylake_gold6148_v1.sha256` hashes the CSV (first line, the one
`quad_regret.py` checks), `freeze_quad.py`, `bench/quad/gen_quad_bench.py`, `mfgen.py`, `model_v0.py`,
`model_v1.py` and `machines/skylake_gold6148.yaml`. Verify:

    cd mfgen && sha256sum -c results/frozen_pred_quad_skylake_gold6148_v1.sha256

No model v2 freeze for these shapes: v2's audited calibration exists only for the dev VM and the p+2
interpolation shapes, so before Shakti it would be mostly v1. The Shakti calibration
(`audit_v2_skylake-avx512.csv`, from the `calibrate` job) is reported as model v2, next to this v1 freeze.

## Model v1.1: Skylake-SP, Zen 3, Apple M4 (v1n.1), quadrature rules, BP3 collocation (track T)

Frozen in commit **`08eae8f`** (`08eae8f89ba6490be68ee06ad030cfaddac21f9b`), which contains nothing but
the prediction files and their hashes, generated from the code of commit `63216e9` before any measurement
of the repaired (track Q) kernels on any of these machines. The rules are those of `results/PREREG_v2.md`,
committed earlier in `1687fc9`; each v1.1 text file states them at its end.

| File | Generator | Model |
| --- | --- | --- |
| `frozen_pred_skylake_v1_1.{txt,csv}` | `heldout/predict_v1_1.py skylake --write` | `model_v1_1.py` |
| `frozen_pred_zen3_v1_1.{txt,csv}` | `heldout/predict_v1_1.py zen3 --write` | `model_v1_1.py` (+ `predict_heldout.py` re-bound) |
| `frozen_pred_m4_v1n_1.{txt,csv}` | `heldout/predict_v1_1.py m4 --write` | `model_v1n_1.py` (v1n on v1.1) |
| `frozen_pred_quad_skylake_gold6148_v1_1.csv` | `gen/freeze_quad_v1_1.py --machine skylake_gold6148` | `model_v1_1.py` via `mfgen.py` |
| `frozen_pred_colloc_skylake_gold6148_v1_1.csv` | `gen/freeze_colloc.py --machine skylake_gold6148 --model v1_1` | `model_v1_1.py` via `mfgen.py` |

Model v1.1 is model v1 with the five kernel-count changes listed in `notes/trackQ.md` section 7 (even-odd
recombination without the two multiplies per output; split accumulators NA / NAm / NAt for leftover blocks
with fewer than 8 chains, with their extra adds and zeroing). Everything else is model v1's code, imported and
re-bound (`model_v1.py`, `model_v1n.py`, `predict_heldout.py`, `mfgen.py` are not edited). Each `.sha256`
covers the prediction files, the model modules used (including `model_v1.py`, `model_v0.py` and for the M4
`model_v1n.py`), the generating scripts, `PREREG_v2.md` and the machine file. Verify:

    cd mfgen && for f in results/frozen_pred_*_v1_1.sha256 results/frozen_pred_m4_v1n_1.sha256; do sha256sum -c $f; done
    git show --stat 08eae8f        # the freeze commit holds only these files

Scoring, each file against its own rules, with trivial predictors beside (always even-odd, always direct,
threshold p >= 3; for v1.1 also p >= 2, p >= 9 and the best single threshold fitted on the data):

| Machine | v1 file(s), own rules | v1.1 file, PREREG_v2 rules |
| --- | --- | --- |
| Skylake-SP (Shakti) | `analysis/compare_frozen.py` (R0-R6; section 1b trivial predictors) | `analysis/score_frozen_v1_1.py --machine shakti` |
| Zen 3 | `score_frozen_v1_1.py --machine zen3 --v1` (the v1 file states no rules: compare_frozen's R1/R2/R4/R5 applied unchanged) | same call |
| Apple M4 | `heldout/compare_m4_v1n.py` (W1-W3, L1-L2); `score_frozen_v1_1.py --machine m4 --v1` (v1 file, R1 rule on the operator ratio) | same call |
| quadrature rules | `bench/quad/quad_regret.py --frozen ..._v1.csv --compiler <cc>` | `quad_regret.py --frozen ..._v1_1.csv --compiler <cc>` |

Wired into `slurm/shakti_analysis.sbatch`, `heldout/run_m4.sh` and `heldout/run_zen3.sh`. The v1 files keep
their rules and stay the reference for their own claims; v1.1 is reported next to them, never instead.

### Disclosure (relevant to every held-out claim)

- **Zen 3 is not an unseen machine.** The same AMD EPYC 7763 (Zen 3) was used in June 2026 for the BP1/BP3
  benchmarks of the earlier mf-kernels work (top-level `README.md`, "Setup"; `benchmarks/mfem-comparison/`),
  with the older direct and even-odd kernels. No run of the current kernels (track Q) has been made on it,
  and none of those June numbers enters model v1 or v1.1 (whose inputs are the machine file only), but the
  author had seen that machine's behaviour. Results on it are reported as "previously benchmarked machine,
  new kernels", not as a blind held-out test.
- **The author develops on Apple Silicon (an M4 MacBook Air).** Kernels and model were written on that machine;
  no timing of the current kernels on it has entered any frozen prediction (`machines/apple_m4*.yaml` values
  are M1 literature values marked assumed), but the M4 is the author's daily machine, not a remote unknown.
- **libCEED's even-odd threshold is not independent of this work.** libCEED's even-odd tensor-contraction
  implementation (PR #2010) is the author's; libCEED's maintainers set its p >= 9 threshold
  (`CEED_EVEN_ODD_MIN_DIM`) from Apple M4 measurements of that generic implementation. The "even-odd from
  p >= 9 (libCEED)" reference predictor in PREREG_v2 therefore comes from the author's own code measured on
  the author's development architecture, with a generic (non-fixed-shape) kernel.
