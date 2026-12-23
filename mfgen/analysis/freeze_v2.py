#!/usr/bin/env python3
"""freeze_v2.py - pre-register model v2's picks on the Shakti node before any timing (track N).

Model v2 takes its loop and tile costs from the compiled code (an audit, no timing). On Shakti that
audit comes from the compile-only calibrate job (shakti_calibrate.sbatch). This script runs at the end
of that job, before any timing job starts (run_all_shakti.sh makes every timing job depend on it):

  freeze:  python3 mfgen/analysis/freeze_v2.py --run RUN
           reads  RUN/audit_v2_skylake-avx512.csv   (model_v2.py calibrate --march skylake-avx512 --with-gen)
                  RUN/tile_trace_shakti.csv         (audit/tile_trace.py; optional: without it v2 uses the loop audit)
           writes RUN/frozen_pred_v2_skylake.csv    one row per pick:
                    kind=fair      the FAIR tiles of the fair comparison, W = 4 and 8, p = 1..8 (as gen/compare_selection.py)
                    kind=dispatch  the mfgen2 dispatch table, W = 4 and 8, every shape and value/derivative (as gen/mfgen2.py)
                  RUN/frozen_pred_v2_skylake.meta.txt   date (UTC), git commit, host, inputs
                  RUN/frozen_pred_v2_skylake.sha256     sha256sum of the CSV, the meta file, both inputs, and every
                                                        source the picks depend on (model v0/v1/v2, mfgen, mfgen2,
                                                        this script, the machine file)
  check:   python3 mfgen/analysis/freeze_v2.py --run RUN --check
           verifies the hashes, then scores the frozen kind=fair picks against the measured best of each
           compiler's own tiled.csv runs in RUN (median over allocations) -> RUN/v2_frozen_check.csv

Machine file: machines/skylake_gold6148.yaml (the same file the v1 freeze used). No timing enters.
"""
import argparse, csv, datetime, glob, hashlib, os, socket, statistics, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MF, ".."))
sys.path.insert(0, os.path.join(MF, "model"))
sys.path.insert(0, os.path.join(MF, "gen"))
import model_v2 as v2  # noqa: E402
from model_v0 import load_machine  # noqa: E402

SOURCES = ["mfgen/model/model_v0.py", "mfgen/model/model_v1.py", "mfgen/model/model_v2.py", "mfgen/gen/mfgen.py",
           "mfgen/gen/mfgen2.py", "mfgen/analysis/freeze_v2.py", "mfgen/machines/skylake_gold6148.yaml"]
COMP = {"g++": "gcc", "clang++": "clang", "icpx": "icx"}   # calibration compiler -> run folder prefix


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fair_picks(mach, cal, comp, tile_path):
    v2.load_tile_counts(comp, tile_path) if tile_path and os.path.exists(tile_path) else v2.TILE_ROWS.clear()
    out = []
    for W in (4, 8):
        names = v2.FAIR[W]
        inv = {cfg: nm for nm, cfg in names.items()}
        for p in range(1, 9):
            nq, nd = p + 2, p + 1
            c2 = {nm: v2.cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, cal.get(v2.tmpl_name(nm, nq, nd, False)))
                  for nm, (a, q, k) in names.items()}
            pick = inv[v2.pick(list(names.values()), {names[nm]: c for nm, (c, _) in c2.items()}, nd)]
            out.append(["fair", comp, W, f"p{p}", pick, f"{c2[pick][0]:.1f}", int(c2[pick][1])])
    return out


def dispatch_picks(mach, cal, comp):
    import mfgen2
    v2.TILE_ROWS.clear()   # mfgen2 compares emitted and template kernels on the loop audit only
    out = []
    for W in (4, 8):
        table, _ = mfgen2.select(W, mach, cal, "fair")
        for (R_out, C, deriv), ((src, alg, QB, KB), cyc, ncal) in sorted(table.items()):
            out.append(["dispatch", comp, W, f"{R_out}x{C}{'d' if deriv else 'v'}", f"{src}:{alg}:q{QB}k{KB}", f"{cyc:.1f}", ncal])
    return out


def freeze(a):
    cal_path = a.cal or os.path.join(a.run, "audit_v2_skylake-avx512.csv")
    tile_path = a.tile or os.path.join(a.run, "tile_trace_shakti.csv")
    if not os.path.exists(cal_path):
        sys.exit(f"freeze_v2: no calibration {cal_path}; run shakti_calibrate.sbatch first")
    comps = sorted({r["compiler"] for r in csv.DictReader(open(cal_path))})
    mach = load_machine(a.machine)
    rows = []
    for comp in comps:
        cal = v2.load_calibration("skylake-avx512", comp, cal_path)
        rows += fair_picks(mach, cal, comp, tile_path)
        rows += dispatch_picks(mach, cal, comp)
    out = os.path.join(a.run, "frozen_pred_v2_skylake.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "compiler", "W", "case", "pick", "predicted_cycles", "calibrated"])
        w.writerows(rows)
    try:
        git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        git = "unknown"
    meta = os.path.join(a.run, "frozen_pred_v2_skylake.meta.txt")
    with open(meta, "w") as f:
        f.write(f"frozen_utc={datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}\n"
                f"git={git}\nhost={socket.gethostname()}\nmachine_file={a.machine}\ncompilers={','.join(comps)}\n"
                f"calibration={os.path.relpath(cal_path, ROOT)}\ntile_trace={os.path.relpath(tile_path, ROOT) if os.path.exists(tile_path) else 'absent'}\n")
    files = [out, meta, cal_path] + ([tile_path] if os.path.exists(tile_path) else []) + [os.path.join(ROOT, s) for s in SOURCES]
    with open(os.path.join(a.run, "frozen_pred_v2_skylake.sha256"), "w") as f:
        for p in files:
            f.write(f"{sha(p)}  {os.path.relpath(p, ROOT)}\n")
    print(f"freeze_v2: {len(rows)} picks for {', '.join(comps)} -> {out} (+ .sha256, .meta.txt)")


def check(a):
    hfile = os.path.join(a.run, "frozen_pred_v2_skylake.sha256")
    if not os.path.exists(hfile):
        sys.exit(f"check: no {hfile} (the calibrate job did not freeze v2)")
    bad = [ln.split()[1] for ln in open(hfile) if sha(os.path.join(ROOT, ln.split()[1])) != ln.split()[0]]
    print("hashes: " + ("all OK" if not bad else "CHANGED since the freeze: " + ", ".join(bad)))
    meas = defaultdict(lambda: defaultdict(list))   # (compiler, W, p) -> kernel -> gflops (one per allocation)
    for path in glob.glob(os.path.join(a.run, "**", "tiled.csv"), recursive=True):
        folder = os.path.basename(os.path.dirname(path))
        comp = next((c for c, pre in COMP.items() if folder.startswith(pre + "_")), None)
        if comp is None:
            continue
        for r in csv.DictReader(open(path)):
            meas[(comp, int(r["W"]), int(r["p"]))][r["kernel"]].append(float(r["gflops"]))
    out, per = [], defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.run, "frozen_pred_v2_skylake.csv"))):
        if r["kind"] != "fair":
            continue
        W, p = int(r["W"]), int(r["case"][1:])
        m = {k: statistics.median(v) for k, v in meas[(r["compiler"], W, p)].items() if k in v2.FAIR[W]}
        if len(m) < len(v2.FAIR[W]):
            continue
        best = max(m, key=m.get)
        reg = m[best] / m[r["pick"]]
        out.append([r["compiler"], W, p, r["pick"], best, f"{reg:.4f}"])
        per[(r["compiler"], W)].append(reg)
    with open(os.path.join(a.run, "v2_frozen_check.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["compiler", "W", "p", "frozen_v2_pick", "measured_best", "regret"])
        w.writerows(out)
    for (comp, W), v in sorted(per.items()):
        print(f"frozen v2 {comp:8} W={W}: right {sum(x < 1.0001 for x in v)}/{len(v)}, geo-mean regret {statistics.geometric_mean(v):.3f}, worst {max(v):.3f}")
    if not per:
        print("no tiled.csv runs matched the frozen picks yet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.environ.get("MFG_OUTROOT", "mfgen/results/shakti/calibrate_local"))
    ap.add_argument("--cal", default=None)
    ap.add_argument("--tile", default=None)
    ap.add_argument("--machine", default="skylake_gold6148")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    a.run = os.path.abspath(a.run)
    (check if a.check else freeze)(a)


if __name__ == "__main__":
    main()
