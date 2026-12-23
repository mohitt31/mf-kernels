#!/usr/bin/env python3
"""stats_mmm.py - min / median / max summaries for Track J outputs (stdlib only).

Complements stats.py (hierarchical bootstrap CIs): reviewers asked for the spread, so
every table also gets min, median and max, over all repetitions and over the
per-allocation medians.

Reads any mix of:
  * bench_op / dealii_bp CSVs (section 6.6 schema: variant, bp, p, q, time_s, dofs_per_s)
  * bench_quad CSVs (kernel, W, rule, p, orient, deriv, gflops, eff_ghz)
  * scale runs: a path component "ncopies_<N>" adds an ncopies column (rate mode)

    python3 mfgen/bench/stats_mmm.py results/*.csv --out summary.csv
    python3 mfgen/bench/stats_mmm.py results_scale/ncopies_*/*.csv --metric dofs_per_s

Output columns: the group keys, n_alloc, n_reps, then for the metric
  min, median, max              (all repetitions pooled)
  alloc_med_min, alloc_med_median, alloc_med_max   (one median per allocation first)
and, for bench_quad files, eff_ghz_median when counters were recorded.
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

OP_KEYS = ["compiler", "isa", "bp", "p", "q", "variant", "ncopies"]
QUAD_KEYS = ["compiler", "W", "rule", "p", "orient", "kernel", "deriv"]


def rows_of(path):
    with open(path, newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    rd = csv.DictReader(lines)
    m = re.search(r"ncopies_(\d+)", path)
    for r in rd:
        r["ncopies"] = m.group(1) if m else r.get("ncopies", "1")
        r["_file"] = path
        yield r


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summarize(rows, keys, metric):
    groups = defaultdict(lambda: defaultdict(list))
    ghz = defaultdict(list)
    for r in rows:
        v = fnum(r.get(metric))
        if v is None:
            continue
        k = tuple(r.get(x, "") for x in keys)
        alloc = (r.get("job_id", ""), r.get("alloc_id", ""), r.get("node", ""), r["_file"] if r.get("job_id") in ("", "local") else "")
        groups[k][alloc].append(v)
        g = fnum(r.get("eff_ghz"))
        if g is not None:
            ghz[k].append(g)
    out = []
    for k in sorted(groups, key=lambda t: tuple((0, float(x)) if re.fullmatch(r"-?\d+(\.\d+)?", x or "") else (1, x) for x in t)):
        allv = [v for vs in groups[k].values() for v in vs]
        meds = [statistics.median(vs) for vs in groups[k].values()]
        row = dict(zip(keys, k))
        row.update(n_alloc=len(meds), n_reps=len(allv), min=min(allv), median=statistics.median(allv), max=max(allv),
                   alloc_med_min=min(meds), alloc_med_median=statistics.median(meds), alloc_med_max=max(meds))
        if ghz[k]:
            row["eff_ghz_median"] = statistics.median(ghz[k])
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="CSV files or globs")
    ap.add_argument("--metric", default=None, help="default: time_s for operator files, gflops for bench_quad files")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = sorted({p for x in a.inputs for p in (glob.glob(x) or [x]) if os.path.isfile(p)})
    if not paths:
        sys.exit("no input files")
    op_rows, quad_rows = [], []
    for p in paths:
        for r in rows_of(p):
            (quad_rows if "kernel" in r and "rule" in r else op_rows).append(r)
    results = []
    if op_rows:
        results.append(("operator", OP_KEYS, summarize(op_rows, OP_KEYS, a.metric or "time_s")))
    if quad_rows:
        results.append(("kernel", QUAD_KEYS, summarize(quad_rows, QUAD_KEYS, a.metric or "gflops")))
    fields = []
    for _, keys, res in results:
        for r in res:
            for k in r:
                if k not in fields:
                    fields.append(k)
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["table"] + fields)
            w.writeheader()
            for name, _, res in results:
                for r in res:
                    w.writerow({"table": name, **r})
        print(f"wrote {a.out} ({sum(len(r) for _, _, r in results)} groups from {len(paths)} files)")
    for name, keys, res in results:
        print(f"== {name} table ({len(res)} groups)")
        for r in res[:40]:
            print("  " + " ".join(f"{k}={r[k]}" for k in keys if r[k] not in ("", None)) +
                  f"  n={r['n_alloc']}x{r['n_reps']}  min={r['min']:.4g} med={r['median']:.4g} max={r['max']:.4g}"
                  f"  alloc-med [{r['alloc_med_min']:.4g}, {r['alloc_med_median']:.4g}, {r['alloc_med_max']:.4g}]")
        if len(res) > 40:
            print(f"  ... {len(res) - 40} more (use --out)")


if __name__ == "__main__":
    sys.exit(main())
