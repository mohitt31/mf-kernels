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
