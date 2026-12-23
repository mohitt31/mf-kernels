#!/usr/bin/env python3
"""scale_summary.py - aggregate throughput of the rate-mode multicore runs (Track J).

    python3 mfgen/bench/scale_summary.py results_trackj/scale [--out scale_summary.csv]

Directory layout written by shakti_trackj_scale.sbatch:
    scale/ncopies_<N>/<placement>_a<alloc>/copy_<k>.csv
For every (N, placement, allocation, bp, p, variant): median dofs/s of each copy, summed
over the N copies = node throughput; efficiency = throughput / (N x single-copy median).
Then min / median / max of the throughput over allocations. stdlib only.
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    per = defaultdict(list)   # (n, placement, alloc, bp, p, variant) -> [copy medians]
    for path in glob.glob(os.path.join(a.root, "ncopies_*", "*", "copy_*.csv")):
        m = re.search(r"ncopies_(\d+)/([a-z]+)_a([^/]+)/copy_(\d+)\.csv$", path)
        if not m:
            continue
        n, place, alloc = int(m.group(1)), m.group(2), m.group(3)
        vals = defaultdict(list)
        for r in csv.DictReader(open(path)):
            if r["variant"] == "naive":
                continue
            vals[(r["bp"], int(r["p"]), r["variant"])].append(float(r["dofs_per_s"]))
        for k, v in vals.items():
            per[(n, place, alloc) + k].append(statistics.median(v))
    if not per:
        sys.exit("no copy_*.csv files under " + a.root)
    single = defaultdict(list)
    for (n, place, alloc, bp, p, var), meds in per.items():
        if n == 1:
            single[(bp, p, var)].append(meds[0])
    agg = defaultdict(list)
    for (n, place, alloc, bp, p, var), meds in per.items():
        if len(meds) != n:
            print(f"warning: {n} copies expected, {len(meds)} found ({place} a{alloc} {bp} p={p} {var})")
        agg[(n, place, bp, p, var)].append(sum(meds))
    rows = []
    for k in sorted(agg):
        n, place, bp, p, var = k
        t = agg[k]
        s1 = statistics.median(single[(bp, p, var)]) if single[(bp, p, var)] else float("nan")
        med = statistics.median(t)
        rows.append([n, place, bp, p, var, len(t), min(t), med, max(t), med / (n * s1) if s1 == s1 else ""])
    hdr = ["ncopies", "placement", "bp", "p", "variant", "n_alloc", "node_dofs_per_s_min",
           "node_dofs_per_s_median", "node_dofs_per_s_max", "parallel_efficiency"]
    for r in rows:
        eff = f"{r[9]:.3f}" if r[9] != "" else "-"
        print(f"N={r[0]:>2} {r[1]:7} {r[2]} p={r[3]} {r[4]:12} median {r[7]:.4g} DOF/s  [{r[6]:.4g}, {r[8]:.4g}]  eff {eff}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
