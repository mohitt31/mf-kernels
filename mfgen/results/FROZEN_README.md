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
