#!/usr/bin/env python3
"""update_machine_file.py - write the measured Skylake parameters into a COPY of the machine file.

    python3 mfgen/analysis/update_machine_file.py --results mfgen/results/shakti/<RUN_TAG>
    python3 mfgen/analysis/update_machine_file.py --microbench a.csv [b.csv ...] [--stream s.csv ...] --out x.yaml

Input : microbench CSVs (gen_microbench.py schema: family,isa,param1,param2,value,unit,cycles_per_unit)
        and STREAM CSVs (threads,places,triad_MBps), found under --results or given explicitly.
Output: machines/skylake_gold6148_measured.yaml (default). The original machines/skylake_gold6148.yaml
        is the frozen model-v1 input (sha256 in results/frozen_pred_skylake_v1.sha256) and is NEVER
        written: the script refuses that path and checks the original's hash before and after.
        Model v2 runs use the copy:  model_v1.py predict --machine mfgen/machines/skylake_gold6148_measured.yaml

Edits are line-based so every comment of the original survives; each edited line gets a
"# MEASURED ..." note with the old value. Keys that were not measured stay as they were.

Pre-stated selectors (fixed 2026-12-23, before Shakti data; same as compare_frozen.py):
  f_<isa>_hz             median of all `clock` rows of that ISA (all passes, all cores)
  L1_L2_bytes_per_cycle  l2bw rows, mode copy, largest buffer <= 3/4 of L2; median per ISA, then the
                         max over ISAs (the wider ISA shows the real port/bus limit)
  dsb_uops               first dsb body size whose cycles/FMA exceeds 1.15 x the median of the three
                         smallest bodies, minus one step; left unchanged if no knee is seen
  stream_triad_*_Bps     STREAM triad MB/s x 1e6: 1 thread -> 1core, max over thread counts -> node
"""
import argparse, datetime, glob, hashlib, os, re, subprocess, sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
MFG = os.path.dirname(HERE)
ROOT = os.path.dirname(MFG)
ORIG = os.path.join(MFG, "machines", "skylake_gold6148.yaml")
DEFAULT_OUT = os.path.join(MFG, "machines", "skylake_gold6148_measured.yaml")
FROZEN_SHA = os.path.join(MFG, "results", "frozen_pred_skylake_v1.sha256")


def frozen_hash_of_orig():
    for ln in open(FROZEN_SHA):
        h, p = ln.split()
        if p == "machines/skylake_gold6148.yaml":
            return h
    raise SystemExit("no machine-file entry in the frozen .sha256")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def find_inputs(results):
    mb = sorted(glob.glob(os.path.join(results, "microbench_*", "microbench_core*.csv")))
    if not mb:   # fall back: microbench.csv written by bench jobs run without MFG_SKIP_MICROBENCH
        mb = sorted(glob.glob(os.path.join(results, "*", "microbench.csv")))
    st = sorted(glob.glob(os.path.join(results, "stream_*.csv")))
    return mb, st


def derive(mb_paths, st_paths, l2_bytes):
    got, notes = {}, []
    if mb_paths:
        mb = pd.concat([pd.read_csv(p, dtype={"param1": str, "param2": str}) for p in mb_paths], ignore_index=True)
        for isa in ("scalar", "avx2", "avx512"):
            v = mb[(mb.family == "clock") & (mb.isa == isa)]["value"]
            if len(v):
                got[f"f_{isa}_hz"] = float(v.median())
                notes.append(f"f_{isa}_hz = {v.median():.4g} Hz (median of {len(v)} clock rows, spread {v.min():.4g}..{v.max():.4g})")
        d = mb[(mb.family == "l2bw") & (mb.param2 == "copy")].copy()
        if not d.empty:
            d["kib"] = d.param1.astype(int)
            sel = d[d.kib <= 0.75 * l2_bytes / 1024]
            sel = sel[sel.kib == sel.kib.max()]
            per_isa = sel.groupby("isa")["cycles_per_unit"].median()
            got["L1_L2_bytes_per_cycle"] = round(float(per_isa.max()), 2)
            notes.append(f"L1_L2_bytes_per_cycle = {per_isa.max():.2f} (copy, {int(sel.kib.max())} KiB; per ISA "
                         + ", ".join(f"{k} {v:.2f}" for k, v in per_isa.items()) + ")")
            curve = (mb[mb.family == "l2bw"].assign(kib=lambda x: x.param1.astype(int))
                     .groupby(["isa", "param2", "kib"])["cycles_per_unit"].median())
            got["l2bw_curve"] = {f"{i}_{m}": {int(k): round(float(v), 2) for (ii, mm, k), v in curve.items() if ii == i and mm == m}
                                 for i, m in sorted({(a, b) for a, b, _ in curve.index})}
        else:
            notes.append("no l2bw rows: L1_L2_bytes_per_cycle stays assumed")
        ds = mb[mb.family == "dsb"].copy()
        if not ds.empty:
            for isa, g in ds.groupby("isa"):
                g = g.assign(n=g.param1.astype(int)).groupby("n")["cycles_per_unit"].median().sort_index()
                base = g.iloc[:3].median()
                knee = [n for n, c in g.items() if c > 1.15 * base]
                if knee:
                    prev = [n for n in g.index if n < knee[0]]
                    got.setdefault("dsb_uops", prev[-1] if prev else knee[0])
                    notes.append(f"dsb knee ({isa}): cycles/FMA jumps at {knee[0]} uops -> dsb_uops {got['dsb_uops']}")
                else:
                    notes.append(f"dsb ({isa}): no knee up to {g.index.max()} uops, dsb_uops unchanged")
    else:
        notes.append("no microbench CSVs found")
    if st_paths:
        st = pd.concat([pd.read_csv(p) for p in st_paths], ignore_index=True).dropna(subset=["triad_MBps"])
        one = st[st.threads == 1]["triad_MBps"]
        if len(one):
            got["stream_triad_1core_Bps"] = float(one.median()) * 1e6
        node = st.groupby("threads")["triad_MBps"].median()
        if len(node):
            got["stream_triad_node_Bps"] = float(node.max()) * 1e6
            notes.append(f"STREAM: 1 core {one.median():.0f} MB/s, node max {node.max():.0f} MB/s at {int(node.idxmax())} threads")
    else:
        notes.append("no STREAM CSVs found")
    return got, notes


def rewrite(text, got, stamp):
    out, n_edit = [], 0
    for ln in text.splitlines():
        m = re.match(r"^(\s*)(L1_L2_bytes_per_cycle|dsb_uops|f_scalar_hz|f_avx2_hz|f_avx512_hz|"
                     r"stream_triad_1core_Bps|stream_triad_node_Bps):\s*([^#\s]+)\s*(#.*)?$", ln)
        if m and m.group(2) in got:
            ind, key, old = m.group(1), m.group(2), m.group(3)
            v = got[key]
            vs = f"{v:.6g}" if isinstance(v, float) else str(v)
            ln = f"{ind}{key}: {vs}   # MEASURED {stamp} (was {old})"
            n_edit += 1
        if ln.startswith("name: "):
            ln = "name: skylake_gold6148_measured   # copy of skylake_gold6148 with measured fields (model v2 input)"
        out.append(ln)
    return "\n".join(out) + "\n", n_edit


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", help="results/shakti/<RUN_TAG>: finds microbench_*/ and stream_*.csv")
    ap.add_argument("--microbench", nargs="*", default=[])
    ap.add_argument("--stream", nargs="*", default=[])
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    if os.path.abspath(a.out) == os.path.abspath(ORIG):
        raise SystemExit("refusing to write the frozen machine file; use a copy (default: *_measured.yaml)")
    h0 = sha(ORIG)
    if h0 != frozen_hash_of_orig():
        print("WARNING: the original machine file no longer matches its frozen hash", file=sys.stderr)

    mb, st = list(a.microbench), list(a.stream)
    if a.results:
        fm, fs = find_inputs(a.results)
        mb += fm; st += fs
    text = open(ORIG).read()
    orig = yaml.safe_load(text)
    got, notes = derive(mb, st, orig["caches"]["L2_bytes"])

    sha_git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = datetime.date.today().isoformat()
    new, n_edit = rewrite(text, got, stamp)
    hdr = [f"# GENERATED by mfgen/analysis/update_machine_file.py on {stamp} (git {sha_git or '?'}). Do not hand-edit.",
           f"# source: machines/skylake_gold6148.yaml (sha256 {h0[:16]}…, the frozen v1 input) + measured fields:",
           *[f"#   {p}" for p in mb + st], "#"]
    extra = {}
    if "l2bw_curve" in got:
        extra["l2bw_curve_bytes_per_cycle"] = got["l2bw_curve"]
    if extra:
        new += "measured_extra:\n" + "".join("  " + ln + "\n" for ln in yaml.safe_dump(extra, sort_keys=True).splitlines())
    new = "\n".join(hdr) + "\n" + new

    # consistency: parses, only the intended keys changed
    a_ = yaml.safe_load(new)
    for k in orig:
        if k in ("name", "caches", "measured", "dsb_uops"):
            continue
        assert a_[k] == orig[k], f"unexpected change in {k}"
    with open(a.out, "w") as f:
        f.write(new)
    assert sha(ORIG) == h0, "original machine file changed during the run"
    print(f"wrote {os.path.relpath(a.out, ROOT)}: {n_edit} field(s) measured, original untouched ({h0[:12]}…)")
    for n in notes:
        print("  " + n)


if __name__ == "__main__":
    main()
