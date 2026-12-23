#!/usr/bin/env python3
"""freeze_quad.py - frozen model predictions for the two extra quadrature rules (Track J).

Run this ONCE, on the laptop, after Track I is merged and BEFORE any Shakti run of
bench_quad. It scores the same fair kernel set as gen_quad_bench.py with mf-gen's model
(mfgen.cost, model v1 by default; --model v2 uses model_v2.cost_v2 if its signature
matches) on the fair pass geometry, and writes

    mfgen/results/frozen_pred_quad_<machine>_<model>.csv      one pick per point
    mfgen/results/frozen_pred_quad_<machine>_<model>.sha256   hashes (first line = the CSV;
        then this script, gen_quad_bench.py, mfgen.py, model_v0/v1(/v2).py, the machine file),
        paths relative to mfgen/ as in the other frozen_pred_*.sha256 files

The script refuses to overwrite an existing frozen file: commit both files on their
own, then run Shakti. quad_regret.py checks the CSV hash before scoring; verify the rest
with  cd mfgen && sha256sum -c results/frozen_pred_quad_<...>.sha256

Model v2 here: its audited calibration exists only for the dev VM (audit_v2_native.csv) and
only for the q2 interpolation shapes, so a v2 freeze made before Shakti is mostly model v1
with v2's sweep accounting. The pre-registered prediction is the v1 freeze.

    python3 mfgen/gen/freeze_quad.py --machine skylake_gold6148
    python3 mfgen/gen/freeze_quad.py --machine skylake_gold6148 --model v2 --compiler clang++

Points: rules q1 (n_q = p+1), q2 (p+2, already frozen elsewhere; included so the table is
complete, it does not replace the earlier freeze) and q3 (p+3); p = 1..8; W = 4 and 8;
interpolation and integration orientation; value and derivative.
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "bench", "quad"))

import gen_quad_bench as gq  # noqa: E402  (FAIR set and shapes, single source of truth)


def git_sha():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="skylake_gold6148")
    ap.add_argument("--model", choices=("v1", "v2"), default="v1")
    ap.add_argument("--compiler", default="clang++", help="v2 calibration compiler")
    ap.add_argument("--march", default="skylake-avx512", help="v2 calibration -march")
    ap.add_argument("--rules", default="1,2,3")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "mfgen", "results"))
    ap.add_argument("--force", action="store_true", help="overwrite (only for dry runs, never for the real freeze)")
    a = ap.parse_args()

    import mfgen  # noqa: E402  (model v1 costs; imported here so --help works without the model)
    from model_v0 import load_machine  # noqa: E402
    mach = load_machine(a.machine)

    if a.model == "v2":
        import model_v2 as v2  # noqa: E402
        cal = v2.load_calibration(a.march, a.compiler)

        def score(alg, W, R, C, QB, KB, no, ni, deriv):
            # audited rows exist only for the q2 interpolation shapes (R == C + 1), named as in
            # mfgen2.py; every other shape uses v2's source-derived counts, which is the honest
            # prediction for kernels nobody has compiled-and-audited yet
            rows = None
            if R == C + 1:   # q2 interpolation shape: audited under mfgen2.py / model_v2 names
                for fair, cfg in v2.FAIR[W].items():
                    if tuple(cfg) == (alg, QB, KB):
                        rows = cal.get(v2.tmpl_name(fair, R, C, deriv))
            cyc, ok = v2.cost_v2(alg, W, R, C, QB, KB, no, ni, mach, rows)
            if alg == "eo" and deriv and not ok:   # same fallback as mfgen2.py for derivative kernels
                cyc = v2.v1.contract_eo_fx(W, R, C, QB, KB, no, ni, True, mach).cyc
            return cyc
    else:
        def score(alg, W, R, C, QB, KB, no, ni, deriv):
            return mfgen.cost((alg, QB, KB), W, R, C, mach, deriv, [(R, C, no, ni)])

    os.makedirs(a.outdir, exist_ok=True)
    tag = f"frozen_pred_quad_{a.machine}_{a.model}" + (f"_{a.compiler.replace('+', 'x')}" if a.model == "v2" else "")
    path = os.path.join(a.outdir, tag + ".csv")
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists: a frozen prediction is never overwritten (use a new machine/model tag)")

    rows = []
    for W in (4, 8):
        for rule in (int(x) for x in a.rules.split(",")):
            for (p, nq, nd, orient, R, C) in gq.shapes(rule):
                no, ni = R * C, 1
                for deriv in (False, True):
                    scored = []
                    for (name, alg, QB, KB) in gq.FAIR[W]:
                        scored.append((score(alg, W, R, C, QB, KB, no, ni, deriv), name, alg))
                    scored.sort()
                    best = scored[0]
                    second = scored[1] if len(scored) > 1 else best
                    rows.append([W, rule, nq, nd, p, orient, int(deriv), best[1], best[2], round(best[0], 1),
                                 second[1], round(second[0] / best[0] - 1, 4) if best[0] else 0])
    hdr = ["W", "rule", "nq", "nd", "p", "orient", "deriv", "model_pick", "model_alg", "model_cycles",
           "runner_up", "margin"]
    with open(path, "w", newline="") as f:
        f.write(f"# frozen by freeze_quad.py, machine={a.machine}, model={a.model}, git={git_sha()}\n")
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    mf = os.path.join(ROOT, "mfgen")
    rel = lambda f: os.path.relpath(f, mf)
    deps = [os.path.abspath(__file__), os.path.join(mf, "bench", "quad", "gen_quad_bench.py"),
            os.path.join(mf, "gen", "mfgen.py"), os.path.join(mf, "model", "model_v0.py"),
            os.path.join(mf, "model", "model_v1.py"), os.path.join(mf, "machines", a.machine + ".yaml")]
    if a.model == "v2":
        deps += [os.path.join(mf, "model", "model_v2.py"), v2.calib_path(a.march)]
    lines = [f"{digest}  {rel(path)}"]
    for d in deps:
        if os.path.exists(d):
            lines.append(f"{hashlib.sha256(open(d, 'rb').read()).hexdigest()}  {rel(d)}")
    open(os.path.join(a.outdir, tag + ".sha256"), "w").write("\n".join(lines) + "\n")
    print(f"wrote {path} ({len(rows)} picks), sha256 {digest[:16]}...")
    print("commit both files now, in a commit of their own, before any Shakti bench_quad run")


if __name__ == "__main__":
    sys.exit(main())
