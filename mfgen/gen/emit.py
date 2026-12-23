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
           odd middle node / middle row emitted separately. Track K: the q-blocks
           are straight-line with constant row indices (no MFG_OPAQUE loop; the
           E/O inputs are already live, so unrolling adds no loads) and each X/Y
           accumulator starts with a multiply instead of an FMA onto zero.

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
# Track K (see mfgen/notes/trackK.md): even-odd q-blocks are emitted straight-line
# (constant row index) when there are at most this many; 0 restores the old rolled,
# MFG_OPAQUE-bounded loop. The env overrides exist only for the ablation in the notes.
EO_UNROLL_MAX_BLOCKS = int(os.environ.get("MFG_EO_UNROLL_MAX", "4"))
EO2_UNROLL_MAX_BLOCKS = int(os.environ.get("MFG_EO2_UNROLL_MAX", str(EO_UNROLL_MAX_BLOCKS)))   # track M: same rule for Track D schedules
FIRST_MUL = os.environ.get("MFG_FIRST_MUL", "1") == "1"
# Equal standard (track Q): every block keeps >= MIN_CHAINS independent accumulator chains
# (FMA latency x FMA ports, 4 x 2 on Skylake-SP / Golden Cove / Zen 3). A block with fewer
# chains (row remainder, odd middle row) splits its sum over i into NA partial accumulators.
MIN_CHAINS = int(os.environ.get("MFG_MIN_CHAINS", "8"))


def nsplit(chains, terms):
    n = 1 if chains >= MIN_CHAINS else -(-MIN_CHAINS // max(chains, 1))
    return max(1, min(n, terms))


def eo_table_view(NQ, ND, deriv):
    """Even-odd kernels read the halved P / M tables that eo_extend (kernels/eo_basis.hpp)
    appends to the basis matrix at setup: no per-call table build, no 1/2 at recombination."""
    HQ, HD = NQ // 2, ND // 2
    HS = HD + 1
    off = (NQ * ND + 7) & ~7
    px, py = ("M", "P") if deriv else ("P", "M")
    return [f"  const double* MFG_RESTRICT PT = S + {off}; const double* MFG_RESTRICT MT = PT + {max(HQ, 1) * HS};"
            f"   // tables built once at setup (eo_extend)",
            f"  const double (*CX)[{HS}] = reinterpret_cast<const double (*)[{HS}]>({px}T);",
            f"  const double (*CY)[{HS}] = reinterpret_cast<const double (*)[{HS}]>({py}T);"]   # Track K: first term as multiply (env only for the ablation)

# (alg, W, QB, KB, bmem)
CONFIGS = [
    ("d", 4, 2, 4, False), ("d", 4, 4, 2, False),
    ("e", 4, 2, 2, False), ("e", 4, 1, 4, False),
    ("d", 8, 4, 4, False), ("d", 8, 2, 4, False), ("d", 8, 4, 4, True),
    ("e", 8, 2, 4, False), ("e", 8, 4, 2, False),
]
# track D: explicit-residency even-odd schedules ("r", "x") for these tiles
EO2_CONFIGS = [(4, 2, 2), (4, 1, 4), (4, 1, 2), (8, 2, 4), (8, 4, 2), (8, 2, 2)]


def dname(W, NQ, ND, QB, KB, bmem):
    return f"gen_d{W}_{NQ}x{ND}_q{QB}k{KB}" + ("_m" if bmem else "")


def ename(W, NQ, ND, QB, KB, deriv, sched=""):
    """sched: "" = original (all E/O resident, compiler allocates), "r" = explicit residency
    (track D: register-budgeted resident subset, the rest staged in L1 and reloaded once per
    q-block through an opaque pointer), "x" = residency + X/Y channels in two passes."""
    return f"gen_e{W}_{NQ}x{ND}_q{QB}k{KB}_" + ("d" if deriv else "v") + (f"_{sched}" if sched else "")


# ------------------------------------------------------------------ track D
# Even-odd register planning. Live vectors in one q-block body of the "r" schedule:
#   accumulators 2*rows*KB (X and Y), coefficient broadcasts held for the current term
#   (cx, cy per row: 2*rows), 2 temporaries for a non-resident E/O pair, 1 spare,
#   plus the resident E/O vectors. "x": one channel at a time -> rows*KB + rows + 1 + 1.
RESERVE = 1


def eo_terms(ND, deriv):
    """[(channel, input key)] for i = 0..NI-1; keys ('E', i) / ('O', i); the odd middle
    node feeds X for values and Y for derivatives."""
    HD, ODDD = ND // 2, ND % 2
    t = []
    for i in range(HD + ODDD):
        mid = ODDD and i == HD
        if mid:
            t.append(("Y" if deriv else "X", ("E", HD)))
            continue
        t.append(("X", ("O", i) if deriv else ("E", i)))
        t.append(("Y", ("E", i) if deriv else ("O", i)))
    return t


def eo_keys(ND):
    HD, ODDD = ND // 2, ND % 2
    return [("E", i) for i in range(HD + ODDD)] + [("O", i) for i in range(HD)]


def eo_plan(W, NQ, ND, QB, KB, deriv, split, R):
    """Residents per pass and a Skylake-style port estimate of cycles per spectator block."""
    HQ, HD, ODDD, ODDQ = NQ // 2, ND // 2, ND % 2, NQ % 2
    terms = eo_terms(ND, deriv)
    budget = R - RESERVE
    rows = min(QB, max(HQ, 1))
    passes = [("X",), ("Y",)] if split else [("X", "Y")]
    plan = []
    for chans in passes:
        keys = []
        for ch, k in terms:
            if ch in chans and k not in keys:
                keys.append(k)
        nch = len(chans)
        fixed = nch * rows * KB + nch * rows + 2 + 1
        r_slots = max(0, budget - fixed)
        cand = [(b, k) for k in keys for b in range(KB)]
        plan.append({"chans": chans, "keys": keys, "resident": set(cand[:r_slots]), "all": cand, "fixed": fixed})
    nblk = HQ // QB + (1 if HQ % QB else 0)
    nterm = len(terms)
    fma = HQ * KB * nterm
    bcast = HQ * nterm
    nonres = sum(len(p["all"]) - len(p["resident"]) for p in plan)
    reload = nblk * nonres
    pre_ld = KB * (2 * HD + ODDD)
    pre_fp = KB * 2 * HD
    scratch_st = len({x for p in plan for x in p["all"] if x not in p["resident"]})
    rec_fp = HQ * KB * 4
    st = 2 * HQ * KB * (2 if split else 1) + scratch_st
    ld = bcast + reload + pre_ld + (2 * HQ * KB if split else 0)
    if ODDQ:
        nmid = HD + (1 if (ODDD and not deriv) else 0)
        fma += KB * nmid; ld += KB * nmid; st += KB
    fp = fma + pre_fp + rec_fp
    cyc = max(fp / 2.0, ld / 2.0, st / 1.0)
    return plan, cyc, {"fp": fp, "ld": ld, "st": st, "nonres": nonres}


def eo_choose(W, NQ, ND, QB, KB, deriv, R):
    """'r' or 'x', whichever the port estimate prefers (ties -> 'r', fewer memory ops)."""
    _, cr, _ = eo_plan(W, NQ, ND, QB, KB, deriv, False, R)
    _, cx, _ = eo_plan(W, NQ, ND, QB, KB, deriv, True, R)
    return ("x", cx) if cx < cr * 0.98 else ("r", cr)


def _eo2_body(W, NQ, ND, QB, KB, deriv, split, R, unroll_q=None, first_mul=None):
    HQ, HD, ODDD, ODDQ = NQ // 2, ND // 2, ND % 2, NQ % 2
    if unroll_q is None:
        unroll_q = (HQ // QB) <= EO2_UNROLL_MAX_BLOCKS
    if first_mul is None:
        first_mul = FIRST_MUL
    NI = HD + ODDD
    terms = eo_terms(ND, deriv)
    plan, cyc, stat = eo_plan(W, NQ, ND, QB, KB, deriv, split, R)
    keys = eo_keys(ND)
    slot = {(b, k): n for n, (b, k) in enumerate((b, k) for b in range(KB) for k in keys)}
    vn = lambda b, k: f"{k[0]}{k[1]}_{b}"
    any_res = set.union(*[p["resident"] for p in plan])
    staged = [x for x in slot if any(x in p["all"] and x not in p["resident"] for p in plan)]
    L = []
    L.append(f"    // plan (R={R}): est. {cyc:.0f} cycles/spectator block, {stat['nonres']} E/O reloads per block-pass, "
             f"{'X/Y split' if split else 'X+Y together'}")
    if staged:
        L.append(f"    alignas(64) double eob[{len(slot) * W}];")
    for b in range(KB):
        for i in range(HD):
            L.append(f"    {{ const T ua = V::load(up{b} + {i} * is), uc = V::load(up{b} + {ND - 1 - i} * is);")
            for k, expr in ((("E", i), "ua + uc"), (("O", i), "ua - uc")):
                x = (b, k)
                if x in any_res:
                    L.append(f"      {vn(b, k)} = {expr};")
                if x in staged:
                    L.append(f"      V::store(eob + {slot[x] * W}, {expr});")
            L.append("    }")
        if ODDD:
            x = (b, ("E", HD))
            L.append(f"    {{ const T um = V::load(up{b} + {HD} * is);")
            if x in any_res:
                L.append(f"      {vn(b, ('E', HD))} = um;")
            if x in staged:
                L.append(f"      V::store(eob + {slot[x] * W}, um);")
            L.append("    }")

    def opnd(p, b, k, tmp):
        return vn(b, k) if (b, k) in p["resident"] else tmp

    def qblock(p, rows, q0expr, ind, first_pass, last_pass):
        out = []
        chans = p["chans"]
        tl = [t for t in terms if t[0] in chans]
        byi = {}
        for ch, k in tl:
            byi.setdefault(k[1], []).append((ch, k))
        na = nsplit(len(chans) * rows * KB, len(byi))   # keep >= MIN_CHAINS chains (row remainder)
        sfx = lambda j: f"_{j}" if na > 1 else ""
        if staged:
            out.append(ind + "const double* eop = eob; MFG_OPAQUE(eop);   // reload, never hoist")
        if first_mul:
            # Track K idea, ported (track M): the first term of each channel initialises the
            # accumulator with a multiply instead of an FMA onto a zeroed register (bit-identical).
            for a in range(rows):
                out.append(ind + "T " + ", ".join(f"{c}{a}_{b}{sfx(j)}" for c in chans for b in range(KB) for j in range(na)) + ";")
        else:
            for a in range(rows):
                out.append(ind + "T " + ", ".join(f"{c}{a}_{b}{sfx(j)} = V::zero()" for c in chans for b in range(KB) for j in range(na)) + ";")
        started = set()
        for pos, (i, chs) in enumerate(byi.items()):
            j = pos % na
            out.append(ind + "{")
            for ch, k in chs:
                arr = "CX" if ch == "X" else "CY"
                for a in range(rows):
                    out.append(ind + f"  const T c{ch}{a} = V::bcast(&{arr}[{q0expr} + {a}][{i}]);")
            for b in range(KB):
                for ch, k in chs:
                    if (b, k) in p["resident"]:
                        src = vn(b, k)
                    else:
                        out.append(ind + f"  const T t{ch}{b} = V::load(eop + {slot[(b, k)] * W});")
                        src = f"t{ch}{b}"
                    first = first_mul and (ch, b, j) not in started
                    started.add((ch, b, j))
                    for a in range(rows):
                        nm = f"{ch}{a}_{b}{sfx(j)}"
                        if first:
                            out.append(ind + f"  {nm} = c{ch}{a} * {src};")
                        else:
                            out.append(ind + f"  {nm} = V::fma(c{ch}{a}, {src}, {nm});")
            out.append(ind + "}")
        if first_mul:
            for ch in chans:
                for b in range(KB):
                    for j in range(na):
                        if (ch, b, j) not in started:
                            for a in range(rows):
                                out.append(ind + f"{ch}{a}_{b}{sfx(j)} = V::zero();")
        tot = lambda ch, a, b: " + ".join(f"{ch}{a}_{b}{sfx(j)}" for j in range(na))
        for a in range(rows):
            for b in range(KB):
                guard = f"if ({b} < nkb) " if b > 0 else ""
                q = f"({q0expr} + {a})"
                if not split:
                    out.append(ind + f"{guard}{{ const T xs = {tot('X', a, b)}, ys = {tot('Y', a, b)};"
                               f" V::store(vp{b} + (size_t){q} * is, xs + ys);"
                               f" V::store(vp{b} + (size_t)({NQ - 1} - {q}) * is, xs - ys); }}")
                elif chans == ("X",):
                    out.append(ind + f"{guard}{{ const T h = {tot('X', a, b)}; V::store(vp{b} + (size_t){q} * is, h);"
                               f" V::store(vp{b} + (size_t)({NQ - 1} - {q}) * is, h); }}")
                else:
                    out.append(ind + f"{guard}{{ const T h = {tot('Y', a, b)}; double* p0 = vp{b} + (size_t){q} * is;"
                               f" double* p1 = vp{b} + (size_t)({NQ - 1} - {q}) * is;"
                               f" V::store(p0, V::load(p0) + h); V::store(p1, V::load(p1) - h); }}")
        return out

    HFULL = (HQ // QB) * QB
    for pi, p in enumerate(plan):
        L.append(f"    // pass {pi + 1}/{len(plan)}: channel(s) {'+'.join(p['chans'])}, {len(p['resident'])} of {len(p['all'])} inputs resident")
        if HFULL and unroll_q:
            # Track K idea, ported (track M): straight-line q-blocks with constant row indices
            for q0 in range(0, HFULL, QB):
                L.append(f"    {{   // q-block rows {q0}..{q0 + QB - 1} (straight line)")
                L += qblock(p, QB, str(q0), " " * 6, pi == 0, pi == len(plan) - 1)
                L.append("    }")
        elif HFULL:
            L.append(f"    {{ int hfull = {HFULL}; MFG_OPAQUE(hfull);")
            L.append("#pragma GCC unroll 1")
            L.append(f"    for (int q0 = 0; q0 < hfull; q0 += {QB}) {{")
            L += qblock(p, QB, "q0", " " * 6, pi == 0, pi == len(plan) - 1)
            L.append("    } }")
        if HQ - HFULL:
            L.append(f"    {{   // q tail: {HQ - HFULL} row pair(s)")
            L += qblock(p, HQ - HFULL, str(HFULL), " " * 6, pi == 0, pi == len(plan) - 1)
            L.append("    }")
    if ODDQ:
        L.append("    {   // middle row")
        if staged:
            L.append("      const double* eop = eob; MFG_OPAQUE(eop);")
        for b in range(KB):
            ins = [("O", i) if deriv else ("E", i) for i in range(HD)] + ([("E", HD)] if (ODDD and not deriv) else [])
            sidx = [HQ * ND + i for i in range(HD)] + ([HQ * ND + HD] if (ODDD and not deriv) else [])
            na = nsplit(KB, len(ins))   # KB chains: split the middle-row sum over i
            parts = []
            for t, (k, si) in enumerate(zip(ins, sidx)):
                src = vn(b, k) if (b, k) in any_res else f"V::load(eop + {slot[(b, k)] * W})"
                parts.append(f"m{t % na} = V::fma(V::bcast(S + {si}), {src}, m{t % na});")
            guard = f"if ({b} < nkb) " if b > 0 else ""
            init = " ".join(f"T m{j} = V::zero();" for j in range(na))
            tot = " + ".join(f"m{j}" for j in range(na))
            L.append(f"      {guard}{{ {init} {' '.join(parts)} V::store(vp{b} + (size_t){HQ} * is, {tot}); }}")
        L.append("    }")
    decl = sorted(any_res, key=lambda x: slot[x])
    return decl, L, vn


def emit_eo2(W, NQ, ND, QB, KB, deriv, sched):
    """Track D schedules. W = 4 kernels carry two bodies: 32 vector registers when the
    target has AVX-512VL (ymm16-31 usable), 16 otherwise; W = 8 always 32."""
    HQ, HD, ODDD = NQ // 2, ND // 2, ND % 2
    split = sched == "x"
    name = ename(W, NQ, ND, QB, KB, deriv, sched)
    L = [HEAD.format(name=name, W=W)]
    L += eo_table_view(NQ, ND, deriv)
    L.append(f"  for (int s = 0; s < n_spec; s += {KB}) {{")
    L.append(f"    const int nkb = (s + {KB} <= n_spec) ? {KB} : n_spec - s;")
    for b in range(KB):
        L.append(f"    const double* up{b}; double* vp{b};")
        L.append(f"    {{ SpecWalk t = w; t.advance({b} < nkb ? {b} : nkb - 1);"
                 f" up{b} = u + ((size_t)t.o * {ND} * n_in + t.j) * {W};"
                 f" vp{b} = v + ((size_t)t.o * {NQ} * n_in + t.j) * {W}; }}")
    L.append("    w.advance(nkb);")

    def body(R):
        decl, BL, vn = _eo2_body(W, NQ, ND, QB, KB, deriv, split, R)
        out = []
        if decl:
            out.append("    T " + ", ".join(vn(b, k) for b, k in decl) + ";")
        return out + BL

    if W == 4:
        L.append("#if defined(__AVX512VL__)")
        L += body(32)
        L.append("#else")
        L += body(16)
        L.append("#endif")
    else:
        L += body(32)
    L.append("  }")
    L.append("}")
    L.append(unit_wrapper(name))
    return "\n".join(L)


# Every kernel body is a template on UNIT (n_in == 1: contracted index contiguous, the spectator
# walk is a plain increment); the public function dispatches on n_in. Same as fixed.hpp: g++ -O3
# otherwise versions some kernels for a unit stride on its own and not others.
HEAD = """template <bool UNIT>
MFG_INLINE void {name}_s(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u, double* MFG_RESTRICT v, int n_out, int n_in_) {{
  const int n_in = UNIT ? 1 : n_in_;
  using V = Vec<{W}>;
  using T = typename V::T;
  (void)sizeof(T);
  const size_t is = (size_t)n_in * {W};
  const int n_spec = n_out * n_in;
  SpecWalk w(n_in);
"""


def unit_wrapper(name):
    return (f"MFG_INLINE void {name}(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u, double* MFG_RESTRICT v, int n_out, int n_in) {{\n"
            f"  if (n_in == 1) {name}_s<true>(S, u, v, n_out, 1); else {name}_s<false>(S, u, v, n_out, n_in);\n}}")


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
        na = nsplit(rows * KB, ND)          # partial accumulators so the block keeps >= MIN_CHAINS chains
        acc = lambda a, b, k: f"a{a}_{b}" + (f"_{k}" if na > 1 else "")
        for a in range(rows):
            out.append(ind + "T " + ", ".join(f"{acc(a, b, k)} = V::zero()" for b in range(KB) for k in range(na)) + ";")
        for i in range(ND):
            k = i % na
            out.append(ind + "{")
            for b in range(KB):
                out.append(ind + f"  const T x{b} = V::load(up{b} + {i} * is);")
            for a in range(rows):
                sidx = f"({q0expr} + {a}) * {ND} + {i}"
                if bmem:
                    for b in range(KB):
                        out.append(ind + f"  {acc(a, b, k)} = fma_b1to8(S + {sidx}, x{b}, {acc(a, b, k)});")
                else:
                    out.append(ind + f"  const T s{a} = V::bcast(S + {sidx});")
                    for b in range(KB):
                        out.append(ind + f"  {acc(a, b, k)} = V::fma(s{a}, x{b}, {acc(a, b, k)});")
            out.append(ind + "}")
        for a in range(rows):
            for b in range(KB):
                tot = " + ".join(acc(a, b, k) for k in range(na))
                out.append(ind + f"V::store(vp{b} + (size_t)({q0expr} + {a}) * is, {tot});")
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
    L.append(unit_wrapper(dname(W, NQ, ND, QB, KB, bmem)))
    return "\n".join(L)


def emit_eo(W, NQ, ND, QB, KB, deriv, unroll_q=None, first_mul=FIRST_MUL):
    HQ, HD = NQ // 2, ND // 2
    if unroll_q is None:
        unroll_q = (HQ // QB) <= EO_UNROLL_MAX_BLOCKS
    ODDD, ODDQ = ND % 2, NQ % 2
    NI = HD + ODDD
    name = ename(W, NQ, ND, QB, KB, deriv)
    L = [HEAD.format(name=name, W=W)]
    L += eo_table_view(NQ, ND, deriv)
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
        na = nsplit(2 * rows * KB, NI)      # X and Y: 2*rows*KB chains; split the sum over i if fewer than MIN_CHAINS
        sfx = lambda k: f"_{k}" if na > 1 else ""
        if first_mul:
            # Track K: the first term initialises each accumulator with a multiply
            # (3-operand, non-destructive) instead of an FMA onto a zero register.
            # Bit-identical: fma(c, e, 0) rounds c*e exactly like c*e.
            for a in range(rows):
                out.append(ind + "T " + ", ".join(f"X{a}_{b}{sfx(k)}, Y{a}_{b}{sfx(k)}" for b in range(KB) for k in range(na)) + ";")
        else:
            for a in range(rows):
                out.append(ind + "T " + ", ".join(f"X{a}_{b}{sfx(k)} = V::zero(), Y{a}_{b}{sfx(k)} = V::zero()" for b in range(KB) for k in range(na)) + ";")
        seen = set()
        for i in range(NI):
            k = i % na
            midterm = ODDD and i == HD
            for a in range(rows):
                if not midterm or not deriv:
                    out.append(ind + f"{{ const T cx = V::bcast(&CX[{q0expr} + {a}][{i}]);")
                    for b in range(KB):
                        nm = f"X{a}_{b}{sfx(k)}"
                        if first_mul and ("X", a, b, k) not in seen:
                            out.append(ind + f"  {nm} = cx * {xin(i, b)};")
                        else:
                            out.append(ind + f"  {nm} = V::fma(cx, {xin(i, b)}, {nm});")
                        seen.add(("X", a, b, k))
                    out.append(ind + "}")
                if not midterm or deriv:
                    out.append(ind + f"{{ const T cy = V::bcast(&CY[{q0expr} + {a}][{i}]);")
                    for b in range(KB):
                        nm = f"Y{a}_{b}{sfx(k)}"
                        if first_mul and ("Y", a, b, k) not in seen:
                            out.append(ind + f"  {nm} = cy * {yin(i, b)};")
                        else:
                            out.append(ind + f"  {nm} = V::fma(cy, {yin(i, b)}, {nm});")
                        seen.add(("Y", a, b, k))
                    out.append(ind + "}")
        # a partial accumulator that never received a term (first_mul) is zero
        for a in range(rows):
            for b in range(KB):
                for ch in "XY":
                    for k in range(na):
                        if first_mul and (ch, a, b, k) not in seen:
                            out.append(ind + f"{ch}{a}_{b}{sfx(k)} = V::zero();")
        for a in range(rows):
            for b in range(KB):
                guard = f"if ({b} < nkb) " if b > 0 else ""
                xs = " + ".join(f"X{a}_{b}{sfx(k)}" for k in range(na))
                ys = " + ".join(f"Y{a}_{b}{sfx(k)}" for k in range(na))
                if na > 1:
                    out.append(ind + f"{guard}{{ const int q = {q0expr} + {a}; const T xs = {xs}, ys = {ys};"
                               f" V::store(vp{b} + (size_t)q * is, xs + ys);"
                               f" V::store(vp{b} + (size_t)({NQ - 1} - q) * is, xs - ys); }}")
                else:
                    out.append(ind + f"{guard}{{ const int q = {q0expr} + {a};"
                               f" V::store(vp{b} + (size_t)q * is, X{a}_{b} + Y{a}_{b});"
                               f" V::store(vp{b} + (size_t)({NQ - 1} - q) * is, X{a}_{b} - Y{a}_{b}); }}")
        return out

    HFULL = (HQ // QB) * QB
    if HFULL and unroll_q:
        # Track K: straight-line q-blocks with constant row indices (see TRACK K note above)
        for q0 in range(0, HFULL, QB):
            L.append(f"    {{   // q-block rows {q0}..{q0 + QB - 1} (straight line)")
            L += block(QB, str(q0), 6)
            L.append("    }")
    elif HFULL:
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
            na = nsplit(KB, len(terms))     # the middle row has KB chains: split its sum over i
            body = " ".join(f"T m{k} = V::zero();" for k in range(na)) + " " + \
                " ".join(f"m{t % na} = V::fma(V::bcast({sp}), {x}, m{t % na});" for t, (sp, x) in enumerate(terms))
            tot = " + ".join(f"m{k}" for k in range(na))
            L.append(f"      {guard}{{ {body} V::store(vp{b} + (size_t){HQ} * is, {tot}); }}")
        L.append("    }")
    L.append("  }")
    L.append("}")
    L.append(unit_wrapper(name))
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
                reg[W].append(f'  {{"{n}", {W}, {NQ}, {ND}, {QB}, {KB}, \'d\', false, {"true" if bmem else "false"}, \'-\', &{n}}},')
            else:
                for deriv in (False, True):
                    n = ename(W, NQ, ND, QB, KB, deriv)
                    parts[W].append(emit_eo(W, NQ, ND, QB, KB, deriv))
                    reg[W].append(f'  {{"{n}", {W}, {NQ}, {ND}, {QB}, {KB}, \'e\', {"true" if deriv else "false"}, false, \'0\', &{n}}},')
    for W, QB, KB in EO2_CONFIGS:
        for NQ, ND in SHAPES:
            for deriv in (False, True):
                for sched in ("r", "x"):
                    n = ename(W, NQ, ND, QB, KB, deriv, sched)
                    parts[W].append(emit_eo2(W, NQ, ND, QB, KB, deriv, sched))
                    reg[W].append(f'  {{"{n}", {W}, {NQ}, {ND}, {QB}, {KB}, \'e\', {"true" if deriv else "false"}, false, \'{sched}\', &{n}}},')
    H = ["// GENERATED by mfgen/gen/emit.py - do not edit by hand.",
         "// Straight-line strided contractions (see emit.py for the layout and the naming).",
         "#pragma once",
         '#include "../fixed.hpp"',
         "namespace mfg { namespace gen {",
         "using GenFn = void (*)(const double*, const double*, double*, int, int);",
         "// keep a value opaque to the optimiser (stops complete unrolling of short loops)",
         "#ifndef MFG_OPAQUE",
         "#define MFG_OPAQUE(x) asm(\"\" : \"+r\"(x))",
         "#endif",
         "#if defined(__AVX512F__)",
         "// FMA with an embedded {1to8} broadcast operand, forced (intrinsics get canonicalised)",
         "MFG_INLINE __m512d fma_b1to8(const double* s, __m512d x, __m512d acc) {",
         "  asm(\"vfmadd231pd {%[s]%{1to8%}, %[x], %[a]|%[a], %[x], %[s]%{1to8%}}\" : [a] \"+v\"(acc) : [x] \"v\"(x), [s] \"m\"(*s));",
         "  return acc;",
         "}",
         "#endif",
         "struct GenKernel { const char* name; int W, nq, nd, qb, kb; char alg; bool deriv; bool bmem; char sched; GenFn fn; };",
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
