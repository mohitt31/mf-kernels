#!/usr/bin/env python3
"""freeze_colloc.py - model v1 predictions for the square (n_q, n_q) passes of the BP3
collocation gradient (kernels/colloc.hpp), to be frozen BEFORE any Shakti run of the
collocation variants (bench_op col_*).

For each W in {4, 8} and p = 1..8 it scores, on the three square pass geometries of an
n_q^3 tensor ((n_q, n_q, n_q^2, 1), (n_q, n_q, n_q, n_q), (n_q, n_q, 1, n_q^2)), derivative
parity, with mf-gen's model v1 (mfgen.cost on explicit passes; model_v1.py unchanged):
  set=fair  the FAIR tiles of the fair comparison (model_v2.FAIR, as gen/compare_selection.py)
  set=all   every tile mf-gen's v1 candidate list allows (mfgen.candidates)
and writes, next to the other freezes,
  mfgen/results/frozen_pred_colloc_<machine>_v1.csv     one row per (set, W, p): pick, cycles, ranking
  mfgen/results/frozen_pred_colloc_<machine>_v1.sha256  hashes: the CSV, this script, mfgen.py,
        model_v0.py, model_v1.py, model_v2.py (FAIR list), the machine file
It refuses to overwrite an existing frozen file. Commit both files on their own, then run Shakti:
    python3 mfgen/gen/freeze_colloc.py --machine skylake_gold6148
    cd mfgen && sha256sum -c results/frozen_pred_colloc_skylake_gold6148_v1.sha256
--out DIR writes elsewhere (dry runs and tests).
--model v1_1 scores with model v1.1 (model/model_v1_1.py: model v1 + the track-Q count changes, mf-gen's
cost re-bound with model_v1_1.view) and writes frozen_pred_colloc_<machine>_v1_1.{csv,sha256}; its hashes
add model_v1_1.py and results/PREREG_v2.md (the rules the v1.1 freezes are scored by).
"""
import argparse, csv, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MF, "model"))
import mfgen  # noqa: E402
import model_v2 as v2  # noqa: E402
from model_v0 import load_machine  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def square_passes(n):
    return [(n, n, n * n, 1), (n, n, n, n), (n, n, 1, n * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="skylake_gold6148")
    ap.add_argument("--out", default=os.path.join(MF, "results"))
    ap.add_argument("--model", choices=("v1", "v1_1"), default="v1")
    a = ap.parse_args()
    mach = load_machine(a.machine)
    mg = mfgen
    if a.model == "v1_1":
        import model_v1_1  # noqa: E402
        mg = model_v1_1.view(mfgen)
    base = os.path.join(a.out, f"frozen_pred_colloc_{a.machine}_{a.model}")
    if os.path.exists(base + ".csv"):
        sys.exit(f"{base}.csv exists: frozen files are never overwritten")
    rows = []
    for W in (4, 8):
        sets = {"fair": [cfg for cfg in v2.FAIR[W].values()], "all": mg.candidates(W, mach)}
        for sname, cands in sets.items():
            for p in range(1, 9):
                n = p + 2
                scored = sorted((mg.cost(c, W, n, n, mach, True, square_passes(n)), c) for c in cands)
                (c0, (alg, QB, KB)) = scored[0]
                rank = " ".join(f"{c[0]}:q{c[1]}k{c[2]}={t:.0f}" for t, c in scored)
                rows.append([sname, W, p, n, f"{alg}:q{QB}k{KB}", f"{c0:.1f}", rank])
    os.makedirs(a.out, exist_ok=True)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "W", "p", "nq", "pick", "predicted_cycles", "ranking"])
        w.writerows(rows)
    srcs = [base + ".csv", os.path.abspath(__file__), os.path.join(HERE, "mfgen.py"),
            os.path.join(MF, "model", "model_v0.py"), os.path.join(MF, "model", "model_v1.py"),
            os.path.join(MF, "model", "model_v2.py"), os.path.join(MF, "machines", f"{a.machine}.yaml")]
    if a.model == "v1_1":
        srcs[5:5] = [os.path.join(MF, "model", "model_v1_1.py"), os.path.join(MF, "results", "PREREG_v2.md")]
    with open(base + ".sha256", "w") as f:
        for s in srcs:
            rel = os.path.relpath(s, MF) if os.path.abspath(a.out).startswith(os.path.abspath(MF)) else s
            f.write(f"{sha(s)}  {rel}\n")
    print(f"wrote {base}.csv ({len(rows)} rows) and {base}.sha256")
    for r in rows:
        if r[0] == "fair":
            print(f"  W={r[1]} p={r[2]}: {r[4]}")


if __name__ == "__main__":
    main()
