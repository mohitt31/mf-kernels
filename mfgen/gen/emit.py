#!/usr/bin/env python3
"""emit.py - mf-gen code emitter: writes the contraction loop bodies itself.

Where fixed.hpp gets its kernels from C++ templates (and leaves unrolling and
register allocation to the compiler), this emitter writes every kernel as
straight-line code with named accumulators:

  direct   gen_d<W>_<NQ>x<ND>_q<QB>k<KB>[_m]   QB x KB register tile; the q-block
           loop stays ROLLED (one straight-line body per block) because unrolling
           it let g++ keep every loaded vector live (README finding 14); the q tail
           and the spectator tail are emitted as their own straight-line blocks.
           "_m" (AVX-512 only): coefficients broadcast inside each FMA (embedded
           {1to8} memory operand) instead of once into a register.
  even-odd gen_e<W>_<NQ>x<ND>_q<QB>k<KB>_<v|d>  E/O of KB spectators in named
           registers, X/Y channels per q-block, recombine fused into the stores,
           odd middle node / middle row emitted separately.

Layout (same as contract_fx): v[((o*NQ+q)*n_in+j)*W+l] = sum_i S[q*ND+i] u[((o*ND+i)*n_in+j)*W+l]
Signature: void f(const double* S, const double* u, double* v, int n_out, int n_in)

Output: mfgen/kernels/gen/gen_kernels.hpp (all kernels + a registry table).

    python3 mfgen/gen/emit.py            # default configuration set
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "kernels", "gen")

SHAPES = [(p + 2, p + 1) for p in range(1, 9)] + [(p + 1, p + 2) for p in range(1, 9)]
R = {4: 16, 8: 32}

# (alg, W, QB, KB, bmem)
CONFIGS = [
    ("d", 4, 2, 4, False), ("d", 4, 4, 2, False),
    ("e", 4, 2, 2, False), ("e", 4, 1, 4, False),
    ("d", 8, 4, 4, False), ("d", 8, 2, 4, False), ("d", 8, 4, 4, True),
    ("e", 8, 2, 4, False), ("e", 8, 4, 2, False),
]


def dname(W, NQ, ND, QB, KB, bmem):
    return f"gen_d{W}_{NQ}x{ND}_q{QB}k{KB}" + ("_m" if bmem else "")


def ename(W, NQ, ND, QB, KB, deriv):
    return f"gen_e{W}_{NQ}x{ND}_q{QB}k{KB}_" + ("d" if deriv else "v")


HEAD = """MFG_INLINE void {name}(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u, double* MFG_RESTRICT v, int n_out, int n_in) {{
  using V = Vec<{W}>;
  using T = typename V::T;
  (void)sizeof(T);
  const size_t is = (size_t)n_in * {W};
  const int n_spec = n_out * n_in;
  SpecWalk w(n_in);
"""


def emit_direct(W, NQ, ND, QB, KB, bmem):
    L = [HEAD.format(name=dname(W, NQ, ND, QB, KB, bmem), W=W)]
    QFULL = (NQ // QB) * QB
    L.append("  int s = 0;")
    L.append(f"  for (; s + {KB} <= n_spec; s += {KB}) {{")
    L.append("    SpecWalk t = w;")
    for b in range(KB):
        L.append(f"    const double* up{b} = u + ((size_t)t.o * {ND} * n_in + t.j) * {W};")
        L.append(f"    double* vp{b} = v + ((size_t)t.o * {NQ} * n_in + t.j) * {W};")
        L.append("    t.advance(1);")
    L.append("    w = t;")

    def block(rows, q0expr, indent):
        ind = " " * indent
        out = []
        for a in range(rows):
            out.append(ind + "T " + ", ".join(f"a{a}_{b} = V::zero()" for b in range(KB)) + ";")
        for i in range(ND):
            out.append(ind + "{")
            for b in range(KB):
                out.append(ind + f"  const T x{b} = V::load(up{b} + {i} * is);")
            for a in range(rows):
                sidx = f"({q0expr} + {a}) * {ND} + {i}"
                if bmem:
                    for b in range(KB):
                        out.append(ind + f"  a{a}_{b} = fma_b1to8(S + {sidx}, x{b}, a{a}_{b});")
                else:
                    out.append(ind + f"  const T s{a} = V::bcast(S + {sidx});")
                    for b in range(KB):
                        out.append(ind + f"  a{a}_{b} = V::fma(s{a}, x{b}, a{a}_{b});")
            out.append(ind + "}")
        for a in range(rows):
            for b in range(KB):
                out.append(ind + f"V::store(vp{b} + (size_t)({q0expr} + {a}) * is, a{a}_{b});")
        return out

    if QFULL:
        L.append(f"    int qfull = {QFULL}; MFG_OPAQUE(qfull);   // compilers ignore '#pragma unroll 1' for short constant trip counts")
        L.append("#pragma GCC unroll 1")
        L.append(f"    for (int q0 = 0; q0 < qfull; q0 += {QB}) {{   // rolled on purpose (spills)")
        L += block(QB, "q0", 6)
        L.append("    }")
    if NQ - QFULL:
        L.append(f"    {{   // q tail: {NQ - QFULL} row(s)")
        L += block(NQ - QFULL, str(QFULL), 6)
        L.append("    }")
    L.append("  }")
    # spectator tail: one spectator, rows in chunks that fit the register file
    CH = max(1, min(NQ, R[W] - 3))
    L.append("  for (; s < n_spec; ++s) {")
    L.append(f"    const double* up0 = u + ((size_t)w.o * {ND} * n_in + w.j) * {W};")
    L.append(f"    double* vp0 = v + ((size_t)w.o * {NQ} * n_in + w.j) * {W};")
    L.append("    w.advance(1);")
    for c0 in range(0, NQ, CH):
        rows = min(CH, NQ - c0)
        L.append("    {")
        L.append("      T " + ", ".join(f"c{a} = V::zero()" for a in range(rows)) + ";")
        for i in range(ND):
            L.append(f"      {{ const T x = V::load(up0 + {i} * is);")
            for a in range(rows):
                L.append(f"        c{a} = V::fma(V::bcast(S + {(c0 + a) * ND + i}), x, c{a});")
            L.append("      }")
        for a in range(rows):
            L.append(f"      V::store(vp0 + (size_t){c0 + a} * is, c{a});")
        L.append("    }")
    L.append("  }")
    L.append("}")
    return "\n".join(L)


def emit_eo(W, NQ, ND, QB, KB, deriv):
    HQ, HD = NQ // 2, ND // 2
    ODDD, ODDQ = ND % 2, NQ % 2
    NI = HD + ODDD
    name = ename(W, NQ, ND, QB, KB, deriv)
    L = [HEAD.format(name=name, W=W)]
    hq1 = max(HQ, 1)
    L.append(f"  alignas(64) double CX[{hq1}][{HD + 1}], CY[{hq1}][{HD + 1}];")
    L.append(f"  for (int q = 0; q < {HQ}; ++q) {{")
    L.append(f"    for (int i = 0; i < {HD}; ++i) {{")
    L.append(f"      const double p = S[q * {ND} + i] + S[q * {ND} + {ND - 1} - i];")
    L.append(f"      const double m = S[q * {ND} + i] - S[q * {ND} + {ND - 1} - i];")
    L.append(f"      CX[q][i] = {'m' if deriv else 'p'}; CY[q][i] = {'p' if deriv else 'm'};")
    L.append("    }")
    mid = f"2.0 * S[q * {ND} + {HD}]" if ODDD else "0.0"
    L.append(f"    CX[q][{HD}] = {'0.0' if deriv else mid}; CY[q][{HD}] = {mid if deriv else '0.0'};")
    L.append("  }")
    L.append("  const T half = V::bcast_val(0.5);")
    L.append(f"  for (int s = 0; s < n_spec; s += {KB}) {{")
    L.append(f"    const int nkb = (s + {KB} <= n_spec) ? {KB} : n_spec - s;")
    for b in range(KB):
        L.append(f"    const double* up{b}; double* vp{b};")
        L.append(f"    {{ SpecWalk t = w; t.advance({b} < nkb ? {b} : nkb - 1);"
                 f" up{b} = u + ((size_t)t.o * {ND} * n_in + t.j) * {W};"
                 f" vp{b} = v + ((size_t)t.o * {NQ} * n_in + t.j) * {W}; }}")
    L.append("    w.advance(nkb);")
    # pre-combine into named registers
    for b in range(KB):
        for i in range(HD):
            L.append(f"    const T ua{i}_{b} = V::load(up{b} + {i} * is), uc{i}_{b} = V::load(up{b} + {ND - 1 - i} * is);")
            L.append(f"    const T E{i}_{b} = ua{i}_{b} + uc{i}_{b}, O{i}_{b} = ua{i}_{b} - uc{i}_{b};")
        if ODDD:
            L.append(f"    const T E{HD}_{b} = V::load(up{b} + {HD} * is);")
    # which input feeds X / Y for term i
    def xin(i, b):
        if ODDD and i == HD:
            return f"E{HD}_{b}"
        return f"O{i}_{b}" if deriv else f"E{i}_{b}"

    def yin(i, b):
        if ODDD and i == HD:
            return f"E{HD}_{b}"
        return f"E{i}_{b}" if deriv else f"O{i}_{b}"

    def block(rows, q0expr, indent):
        ind = " " * indent
        out = []
        for a in range(rows):
            out.append(ind + "T " + ", ".join(f"X{a}_{b} = V::zero(), Y{a}_{b} = V::zero()" for b in range(KB)) + ";")
        for i in range(NI):
            midterm = ODDD and i == HD
            for a in range(rows):
                if not midterm or not deriv:
                    out.append(ind + f"{{ const T cx = V::bcast(&CX[{q0expr} + {a}][{i}]);")
                    for b in range(KB):
                        out.append(ind + f"  X{a}_{b} = V::fma(cx, {xin(i, b)}, X{a}_{b});")
                    out.append(ind + "}")
                if not midterm or deriv:
                    out.append(ind + f"{{ const T cy = V::bcast(&CY[{q0expr} + {a}][{i}]);")
                    for b in range(KB):
                        out.append(ind + f"  Y{a}_{b} = V::fma(cy, {yin(i, b)}, Y{a}_{b});")
                    out.append(ind + "}")
        for a in range(rows):
            for b in range(KB):
                guard = f"if ({b} < nkb) " if b > 0 else ""
                out.append(ind + f"{guard}{{ const int q = {q0expr} + {a};"
                           f" V::store(vp{b} + (size_t)q * is, (X{a}_{b} + Y{a}_{b}) * half);"
                           f" V::store(vp{b} + (size_t)({NQ - 1} - q) * is, (X{a}_{b} - Y{a}_{b}) * half); }}")
        return out

    HFULL = (HQ // QB) * QB
    if HFULL:
        L.append(f"    int hfull = {HFULL}; MFG_OPAQUE(hfull);")
        L.append("#pragma GCC unroll 1")
        L.append(f"    for (int q0 = 0; q0 < hfull; q0 += {QB}) {{   // rolled on purpose")
        L += block(QB, "q0", 6)
        L.append("    }")
    if HQ - HFULL:
        L.append(f"    {{   // q tail: {HQ - HFULL} row pair(s)")
        L += block(HQ - HFULL, str(HFULL), 6)
        L.append("    }")
    if ODDQ:
        L.append("    {   // middle row")
        for b in range(KB):
            terms = []
            for i in range(HD):
                terms.append((f"S + {HQ * ND + i}", f"O{i}_{b}" if deriv else f"E{i}_{b}"))
            if ODDD and not deriv:
                terms.append((f"S + {HQ * ND + HD}", f"E{HD}_{b}"))
            guard = f"if ({b} < nkb) " if b > 0 else ""
            body = "T m = V::zero(); " + " ".join(f"m = V::fma(V::bcast({sp}), {x}, m);" for sp, x in terms)
            L.append(f"      {guard}{{ {body} V::store(vp{b} + (size_t){HQ} * is, m); }}")
        L.append("    }")
    L.append("  }")
    L.append("}")
    return "\n".join(L)


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = {4: [], 8: []}
    reg = {4: [], 8: []}
    for alg, W, QB, KB, bmem in CONFIGS:
        for NQ, ND in SHAPES:
            if alg == "d":
                n = dname(W, NQ, ND, QB, KB, bmem)
                parts[W].append(emit_direct(W, NQ, ND, QB, KB, bmem))
                reg[W].append(f'  {{"{n}", {W}, {NQ}, {ND}, {QB}, {KB}, \'d\', false, {"true" if bmem else "false"}, &{n}}},')
            else:
                for deriv in (False, True):
                    n = ename(W, NQ, ND, QB, KB, deriv)
                    parts[W].append(emit_eo(W, NQ, ND, QB, KB, deriv))
                    reg[W].append(f'  {{"{n}", {W}, {NQ}, {ND}, {QB}, {KB}, \'e\', {"true" if deriv else "false"}, false, &{n}}},')
    H = ["// GENERATED by mfgen/gen/emit.py - do not edit by hand.",
         "// Straight-line strided contractions (see emit.py for the layout and the naming).",
         "#pragma once",
         '#include "../fixed.hpp"',
         "namespace mfg { namespace gen {",
         "using GenFn = void (*)(const double*, const double*, double*, int, int);",
         "// keep a value opaque to the optimiser (stops complete unrolling of short loops)",
         "#define MFG_OPAQUE(x) asm(\"\" : \"+r\"(x))",
         "#if defined(__AVX512F__)",
         "// FMA with an embedded {1to8} broadcast operand, forced (intrinsics get canonicalised)",
         "MFG_INLINE __m512d fma_b1to8(const double* s, __m512d x, __m512d acc) {",
         "  asm(\"vfmadd231pd {%[s]%{1to8%}, %[x], %[a]|%[a], %[x], %[s]%{1to8%}}\" : [a] \"+v\"(acc) : [x] \"v\"(x), [s] \"m\"(*s));",
         "  return acc;",
         "}",
         "#endif",
         "struct GenKernel { const char* name; int W, nq, nd, qb, kb; char alg; bool deriv; bool bmem; GenFn fn; };",
         "// MidFn adaptor (S, u, v, n_rows, n_contract, n_out, n_in)",
         "template <GenFn F> void as_mid(const double* S, const double* u, double* v, int, int, int no, int ni) { F(S, u, v, no, ni); }",
         "#if defined(__AVX2__)"]
    H += parts[4]
    H.append("inline const GenKernel registry4[] = {")
    H += reg[4]
    H.append("};")
    H.append("#endif")
    H.append("#if defined(__AVX512F__) && !defined(MFG_GEN_W4_ONLY)")
    H += parts[8]
    H.append("inline const GenKernel registry8[] = {")
    H += reg[8]
    H.append("};")
    H.append("#endif")
    H.append("}} // namespace mfg::gen")
    path = os.path.join(OUT, "gen_kernels.hpp")
    open(path, "w").write("\n".join(H) + "\n")
    n4, n8 = len(reg[4]), len(reg[8])
    print(f"wrote {path}: {n4} AVX2 + {n8} AVX-512 kernels, {sum(len(p) for p in parts[4] + parts[8]) // 1024} KiB")


if __name__ == "__main__":
    sys.exit(main())
