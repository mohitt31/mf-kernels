#!/usr/bin/env python3
"""Exact multiply-add counts of the two BP3 schemes, per element and SIMD lane, p = 1..8.

rect_grad  : the gradient by 8 rectangular contractions each way (operator_fused.hpp, grad3d_f /
             grad3d_T_f), the scheme the kernel study uses
colloc_grad: interpolate to the Gauss points with B (3 passes), differentiate there with the square
             collocation matrix D (3 passes), and back (colloc.hpp); deal.II's scheme for p >= 2

The counts come from bench/bp3_fma_count.cpp, which runs both element operators with counting
kernels (the calls the code makes), and are checked against the closed forms
  rect   : 2 (2 q d^3 + 3 q^2 d^2 + 3 q^3 d)
  colloc : 2 (q d^3 + q^2 d^2 + q^3 d + 3 q^4)          (q = n_q = p+2, d = n_d = p+1)
Writes results/bp3_fma_counts.csv. Usage: python3 analysis/bp3_fma_counts.py [--cxx g++]
"""
import argparse, csv, io, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MF = os.path.dirname(HERE)
ROOT = os.path.dirname(MF)


def closed_form(p):
    q, d = p + 2, p + 1
    return {"rect_grad": 2 * (2 * q * d**3 + 3 * q * q * d * d + 3 * q**3 * d),
            "colloc_grad": 2 * (q * d**3 + q * q * d * d + q**3 * d + 3 * q**4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxx", default="g++")
    ap.add_argument("--out", default=os.path.join(MF, "results", "bp3_fma_counts.csv"))
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="bp3fma-")
    exe = os.path.join(tmp, "bp3_fma_count")
    inc = [f"-I{os.path.join(MF, 'kernels')}", f"-I{os.path.join(ROOT, 'include', 'mfk')}",
           f"-I{os.path.join(ROOT, 'benchmarks', 'mfem-comparison', 'include')}"]
    subprocess.run([a.cxx, "-O1", "-std=c++17", "-march=native", *inc,
                    os.path.join(MF, "bench", "bp3_fma_count.cpp"), "-o", exe], check=True)
    rows = list(csv.DictReader(io.StringIO(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)))
    by = {(int(r["p"]), r["scheme"]): r for r in rows}
    out = []
    for p in range(1, 9):
        cf = closed_form(p)
        for sch in ("rect_grad", "colloc_grad"):
            got = int(float(by[(p, sch)]["direct_fma"]))
            if got != cf[sch]:
                sys.exit(f"p={p} {sch}: code makes {got} multiply-adds, closed form {cf[sch]}")
        r, c = by[(p, "rect_grad")], by[(p, "colloc_grad")]
        dr, dc = float(r["direct_fma"]), float(c["direct_fma"])
        er, ec = float(r["eo_fma"]) + float(r["eo_mul"]), float(c["eo_fma"]) + float(c["eo_mul"])
        out.append({"p": p, "nq": p + 2, "nd": p + 1,
                    "rect_calls": r["calls"], "colloc_calls": c["calls"],
                    "rect_direct_fma": int(dr), "colloc_direct_fma": int(dc),
                    "direct_rect_over_colloc": round(dr / dc, 4),
                    "rect_eo_fma": int(float(r["eo_fma"])), "rect_eo_mul": int(float(r["eo_mul"])),
                    "colloc_eo_fma": int(float(c["eo_fma"])), "colloc_eo_mul": int(float(c["eo_mul"])),
                    "eo_rect_over_colloc": round(er / ec, 4)})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"p={r['p']}: direct rect {r['rect_direct_fma']} vs colloc {r['colloc_direct_fma']} "
              f"(rect/colloc {r['direct_rect_over_colloc']:.3f}); even-odd (FMA+mul) rect/colloc {r['eo_rect_over_colloc']:.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
