#!/usr/bin/env python3
"""stats.py - hierarchical bootstrap summaries for mf-gen benchmark CSVs.

Input: one or more CSVs in the blueprint section 6.6 schema (one row per timed
repetition; columns include alloc_id, rep, time_s, dofs_per_s, plus config columns).

Method (Kalibera & Jones style, two levels):
  for each bootstrap replicate:
    resample job allocations (alloc_id) with replacement,
    inside each chosen allocation resample its repetitions with replacement,
    compute the median DoF/s of the pooled sample.
  95% CI = 2.5th / 97.5th percentiles over B replicates.

Comparisons: ratio of medians A/B with a paired-by-allocation bootstrap CI,
reported as "A is X% faster than B (95% CI [lo, hi])".

Usage:
  python3 stats.py summarize results/*.csv [--by bp,p,variant] [--B 10000]
  python3 stats.py compare results/*.csv --a t4_q2k4 --b blocked [--by bp,p]
"""
import argparse, sys
import numpy as np
import pandas as pd


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "alloc_id" not in df.columns:
        df["alloc_id"] = 0
    df["alloc_id"] = df["alloc_id"].astype(str)
    return df


def boot_median(groups, B, rng):
    """groups: list of 1D arrays (one per allocation). Returns B bootstrap medians."""
    k = len(groups)
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, k, size=k)
        sample = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in (groups[i] for i in pick)])
        out[b] = np.median(sample)
    return out


def summarize(df, by, B, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(by):
        groups = [x["dofs_per_s"].to_numpy() for _, x in g.groupby("alloc_id")]
        bm = boot_median(groups, B, rng)
        med = np.median(np.concatenate(groups))
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)),
                         n_alloc=len(groups), n_reps=sum(len(x) for x in groups),
                         median_dofs_per_s=med, ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5),
                         ci_halfwidth_pct=100 * (np.percentile(bm, 97.5) - np.percentile(bm, 2.5)) / 2 / med))
    return pd.DataFrame(rows)


def compare(df, by, a, b, B, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(by):
        ga, gb = g[g.variant == a], g[g.variant == b]
        if ga.empty or gb.empty:
            continue
        allocs = sorted(set(ga.alloc_id) & set(gb.alloc_id))
        A = {k: ga[ga.alloc_id == k]["dofs_per_s"].to_numpy() for k in allocs}
        Bv = {k: gb[gb.alloc_id == k]["dofs_per_s"].to_numpy() for k in allocs}
        ratios = np.empty(B)
        for i in range(B):
            pick = [allocs[j] for j in rng.integers(0, len(allocs), size=len(allocs))]
            sa = np.concatenate([A[k][rng.integers(0, len(A[k]), size=len(A[k]))] for k in pick])
            sb = np.concatenate([Bv[k][rng.integers(0, len(Bv[k]), size=len(Bv[k]))] for k in pick])
            ratios[i] = np.median(sa) / np.median(sb)
        r = np.median(np.concatenate(list(A.values()))) / np.median(np.concatenate(list(Bv.values())))
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), a=a, b=b, n_alloc=len(allocs),
                         speedup=r, ci_lo=lo, ci_hi=hi,
                         statement=f"{a} is {100*(r-1):+.1f}% vs {b} (95% CI [{100*(lo-1):+.1f}%, {100*(hi-1):+.1f}%])"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("summarize", "compare"):
        p = sub.add_parser(name)
        p.add_argument("csv", nargs="+")
        p.add_argument("--by", default="bp,p,variant" if name == "summarize" else "bp,p")
        p.add_argument("--B", type=int, default=10000)
        p.add_argument("--seed", type=int, default=12345)
        p.add_argument("--out")
        if name == "compare":
            p.add_argument("--a", required=True)
            p.add_argument("--b", required=True)
    args = ap.parse_args()
    df = load(args.csv)
    by = args.by.split(",")
    res = summarize(df, by, args.B, args.seed) if args.cmd == "summarize" else compare(df, by, args.a, args.b, args.B, args.seed)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    if args.out:
        res.to_csv(args.out, index=False)


if __name__ == "__main__":
    sys.exit(main())
