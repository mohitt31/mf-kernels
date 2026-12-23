#!/usr/bin/env python3
"""freeze_quad_v1_1.py - freeze_quad.py's quadrature-rule picks with model v1.1 (model/model_v1_1.py).

freeze_quad.py is listed in the hashes of the v1 quadrature freeze (frozen_pred_quad_skylake_gold6148_v1.sha256),
so it is not edited; this script produces the same table (same points, same FAIR kernel set of
bench/quad/gen_quad_bench.py, same columns, same pass geometry) with mf-gen's cost re-bound to the v1.1
kernel counts (model_v1_1.view(mfgen)), and writes

    mfgen/results/frozen_pred_quad_<machine>_v1_1.csv     one pick per point (first line: provenance + rules)
    mfgen/results/frozen_pred_quad_<machine>_v1_1.sha256  the CSV first (quad_regret.py checks it), then this
        script, freeze_quad.py (format reference), gen_quad_bench.py, mfgen.py, model_v0.py, model_v1.py,
        model_v1_1.py, results/PREREG_v2.md and the machine file

Scoring: bench/quad/quad_regret.py --frozen <csv> --compiler <cc> (per compiler, PREREG_v2 "Unit of
analysis"). Refuses to overwrite an existing frozen file.

    python3 mfgen/gen/freeze_quad_v1_1.py --machine skylake_gold6148
"""
import argparse, csv, hashlib, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MF = os.path.join(ROOT, "mfgen")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MF, "model"))
sys.path.insert(0, os.path.join(MF, "bench", "quad"))
import gen_quad_bench as gq  # noqa: E402


def git_sha():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="skylake_gold6148")
    ap.add_argument("--rules", default="1,2,3")
    ap.add_argument("--outdir", default=os.path.join(MF, "results"))
    a = ap.parse_args()
    import mfgen  # noqa: E402
    import model_v1_1 as m11  # noqa: E402
    from model_v0 import load_machine  # noqa: E402
    MG = m11.view(mfgen)
    mach = load_machine(a.machine)
    tag = f"frozen_pred_quad_{a.machine}_v1_1"
    path = os.path.join(a.outdir, tag + ".csv")
    if os.path.exists(path):
        sys.exit(f"{path} exists: a frozen prediction is never overwritten")
    rows = []
    for W in (4, 8):
        for rule in (int(x) for x in a.rules.split(",")):
            for (p, nq, nd, orient, R, C) in gq.shapes(rule):
                no, ni = R * C, 1
                for deriv in (False, True):
                    scored = sorted((MG.cost((alg, QB, KB), W, R, C, mach, deriv, [(R, C, no, ni)]), name, alg)
                                    for (name, alg, QB, KB) in gq.FAIR[W])
                    best = scored[0]
                    second = scored[1] if len(scored) > 1 else best
                    rows.append([W, rule, nq, nd, p, orient, int(deriv), best[1], best[2], round(best[0], 1),
                                 second[1], round(second[0] / best[0] - 1, 4) if best[0] else 0])
    hdr = ["W", "rule", "nq", "nd", "p", "orient", "deriv", "model_pick", "model_alg", "model_cycles", "runner_up", "margin"]
    with open(path, "w", newline="") as f:
        f.write(f"# frozen by freeze_quad_v1_1.py, machine={a.machine}, model=v1_1, git={git_sha()}, "
                f"rules=results/PREREG_v2.md (per-compiler regret, tie margin 0.03)\n")
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    rel = lambda x: os.path.relpath(x, MF)
    deps = [path, os.path.abspath(__file__), os.path.join(HERE, "freeze_quad.py"),
            os.path.join(MF, "bench", "quad", "gen_quad_bench.py"), os.path.join(HERE, "mfgen.py"),
            os.path.join(MF, "model", "model_v0.py"), os.path.join(MF, "model", "model_v1.py"),
            os.path.join(MF, "model", "model_v1_1.py"), os.path.join(MF, "results", "PREREG_v2.md"),
            os.path.join(MF, "machines", a.machine + ".yaml")]
    lines = [f"{hashlib.sha256(open(d, 'rb').read()).hexdigest()}  {rel(d)}" for d in deps]
    open(os.path.join(a.outdir, tag + ".sha256"), "w").write("\n".join(lines) + "\n")
    print(f"wrote {path} ({len(rows)} picks) and {tag}.sha256")


if __name__ == "__main__":
    sys.exit(main())
