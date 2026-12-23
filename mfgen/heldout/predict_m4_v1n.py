#!/usr/bin/env python3
"""predict_m4_v1n.py - frozen Apple M4 predictions of model v1n (model/model_v1n.py, apple_m4_v1n.yaml)
for the two NEON benchmarks that the v1 freeze (results/frozen_pred_m4_v1.*) does not cover:
heldout/within_bench_neon.cpp and heldout/layout_bench_neon.cpp (both run by heldout/run_m4.sh).

Writes results/frozen_pred_m4_v1n.txt (readable, with the hit/miss rules) and .csv (one row per measured
case, read by heldout/compare_m4_v1n.py). Ratios and winners are clock-free. No timing is used.

    python3 mfgen/heldout/predict_m4_v1n.py [--write]
"""
import csv, io, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import model_v1n as n1  # noqa: E402

PS = range(1, 9)
RES = os.path.join(HERE, "..", "results")

# hit/miss rules, fixed before any M4 run (compare_m4_v1n.py applies exactly these)
TIE = 0.05        # a predicted winner whose measured speed is within 5% of the measured best counts as a hit
EQ_TOL = 0.10     # "equal" predictions: measured ratio within +-10%
RULES = f"""hit/miss rules (fixed now, before any M4 run; heldout/compare_m4_v1n.py applies them):
  W1 within_bench, per (KB, p): HIT if the form predicted fastest is measured within {TIE:.0%} of the
     measured fastest form (same KB, p).
  W2 within_bench, per (KB, p): the prediction is lane >= perm (DUP shares the FMA pipes, FMLA by element
     does not need it). HIT if measured lane/perm >= {1 - TIE:.2f}.
  W3 within_bench, per (KB, p): the prediction is bcast == scalar (both one load per line and node).
     HIT if measured bcast/scalar is within 1 +- {EQ_TOL:.2f}.
  L1 layout_bench, per p: HIT if the layout predicted faster (best cross variant vs best within variant)
     is measured within {TIE:.0%} of the measured faster layout.
  L2 layout_bench, per p: HIT if the within form predicted best (over k2/k4) is measured within {TIE:.0%}
     of the measured best within form.
  Summary counts are reported per rule; no rule is dropped or changed after the data are seen."""


def render(machine="apple_m4_v1n"):
    mach = n1.load_neon_machine(machine)
    rows = []
    out = [f"held-out predictions, model v1n (model/model_v1n.py = model v1 + NEON within-element forms), machine = {mach['name']}",
           "(cycles from the machine file only; ratios are clock-free; NEON, W = 2; useful FLOP per cycle)",
           "NOTE: almost every M4 parameter is carried over from M1 measurements and marked assumed in the YAML.",
           "NOTE: v1's within pass has no register-spill term; KB = 8 at large p needs more than 32 registers",
           "      (KB * NQB accumulators), so those cases are predicted optimistically.", ""]
    out.append("1) within_bench_neon: within-element x pass, useful FLOP/cycle, n_lines = 2048")
    for KB in n1.WITHIN_BENCH_KB:
        out.append(f"   KB = {KB}" + " " * 14 + "".join(f"{'p' + str(p):>7}" for p in PS))
        sp = {f: [n1.within_bench(p, KB, f, mach) for p in PS] for f in n1.FORMS}
        for f in n1.FORMS:
            out.append(f"   {('neon_' + f + '_k' + str(KB)):<22}" + "".join(f"{x:7.2f}" for x in sp[f]))
            for p, x in zip(PS, sp[f]):
                rows.append(dict(bench="within", variant=f"neon_{f}_k{KB}", form=f, KB=KB, p=p, pred_flop_per_cycle=round(x, 4)))
        best = [max(n1.FORMS, key=lambda f: sp[f][i]) for i in range(8)]
        out.append("   predicted fastest      " + "".join(f"{b:>7}" for b in best))
        out.append("   lane/perm              " + "".join(f"{sp['lane'][i] / sp['perm'][i]:7.2f}" for i in range(8)))
        out.append("   bcast/scalar           " + "".join(f"{sp['bcast'][i] / sp['scalar'][i]:7.2f}" for i in range(8)))
        out.append("")
    out.append("2) layout_bench_neon: BP1 mass operator, useful FLOP/cycle per element (gather/scatter excluded)")
    out.append("   variant" + " " * 15 + "".join(f"{'p' + str(p):>7}" for p in PS))
    lay = {p: n1.layout_bench(p, mach) for p in PS}
    for key in lay[1]:
        out.append(f"   {key[0][0]}:{key[1]:<20}" + "".join(f"{lay[p][key]:7.2f}" for p in PS))
        for p in PS:
            rows.append(dict(bench="layout", variant=key[1], form=key[0], KB="", p=p, pred_flop_per_cycle=round(lay[p][key], 4)))
    win = []
    for p in PS:
        c = max(v for k, v in lay[p].items() if k[0] == "cross")
        w = max(v for k, v in lay[p].items() if k[0] == "within")
        win.append("cross" if c >= w else "within")
    out.append("   predicted layout       " + "".join(f"{w:>7}" for w in win))
    out.append("   predicted within form  " + "".join(
        f"{max((k for k in lay[p] if k[0] == 'within'), key=lambda k: lay[p][k])[1].split('_')[1]:>7}" for p in PS))
    base = mach["caches"]["L1_L2_bytes_per_cycle"]
    out.append("   sensitivity of the layout winner to L1<->L2 B/cycle (assumed 64 in the machine file):")
    for bw in (16, 32, 48, 64, 128, 1e9):
        mach["caches"]["L1_L2_bytes_per_cycle"] = bw
        ws = []
        for p in PS:
            l = n1.layout_bench(p, mach)
            c = max(v for k, v in l.items() if k[0] == "cross"); w = max(v for k, v in l.items() if k[0] == "within")
            ws.append("C" if c >= w else "W")
        out.append(f"   bw={'inf' if bw > 1e6 else f'{bw:g}':>4}                 " + "".join(f"{x:>7}" for x in ws))
    mach["caches"]["L1_L2_bytes_per_cycle"] = base
    out.append("")
    out.append(RULES)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["bench", "variant", "form", "KB", "p", "pred_flop_per_cycle"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    return "\n".join(out) + "\n", buf.getvalue()


def main():
    txt, csv_text = render()
    if "--write" in sys.argv:
        for ext, s in (("txt", txt), ("csv", csv_text)):
            path = os.path.join(RES, f"frozen_pred_m4_v1n.{ext}")
            if os.path.exists(path) and open(path).read() != s:
                sys.exit(f"{path} exists and differs: a frozen file is never overwritten (make a v1n2)")
            open(path, "w").write(s)
            print(f"wrote {path}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
