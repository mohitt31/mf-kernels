#!/usr/bin/env python3
"""autotune_report.py - summarise bench/autotune.cpp output (review row 5) from Shakti.

For every autotune_*.csv under the given folder: per width, the geo-mean over p of
  time(model pick) / time(autotuner pick)   (eval phase, interleaved timings, > 1 = model slower)
and the tuning wall time the autotuner spent (tune phase, all candidates, calibration included).

  python3 mfgen/analysis/autotune_report.py mfgen/results/shakti/<date> [--out FILE]
"""
import argparse, csv, glob, math, os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--out", default=None)
a = ap.parse_args()
rows_out = []
for path in sorted(glob.glob(os.path.join(a.folder, "**", "autotune_*.csv"), recursive=True)):
    ev = defaultdict(dict)
    wall = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        W, p = int(r["W"]), int(r["p"])
        if r["phase"] == "eval":
            ev[(W, p)][r["role"]] = float(r["median_s"])
        elif r["tune_wall_s"]:
            wall[W][p] = float(r["tune_wall_s"])
    roles = sorted({k for d in ev.values() for k in d} - {"autotuner"})
    for W in sorted({w for w, _ in ev}):
        ps = sorted(p for w, p in ev if w == W)
        for role in roles:
            v = [ev[(W, p)][role] / ev[(W, p)]["autotuner"] for p in ps if role in ev[(W, p)]]
            if not v:
                continue
            g = math.exp(sum(map(math.log, v)) / len(v))
            rows_out.append([os.path.relpath(path, a.folder), W, role, len(v), f"{g:.4f}", f"{max(v):.4f}",
                             sum(x <= 1.0 for x in v), f"{sum(wall[W].values()):.2f}"])
            print(f"{rows_out[-1][0]:40} W={W} {role:14} model/autotuner time: geo {g:.3f}, worst {max(v):.2f}, "
                  f"model as fast or faster at {rows_out[-1][6]}/{len(v)}; autotuner tuning wall {rows_out[-1][7]} s")
if a.out:
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "W", "rule", "n_degrees", "model_over_autotuner_geo", "worst", "model_not_slower", "tuning_wall_s"])
        w.writerows(rows_out)
