#!/usr/bin/env python3
"""model_v2.py - model v1 plus the compiled code's own counts (blueprint 2.11).

v1 (model_v1.py, frozen and hashed, NOT modified) derives every uop count from the
kernel's source structure. Finding 27 showed the FMA counts are right but load,
store and spill counts are not (folded broadcasts, re-loaded coefficients,
compiler spills). v2 keeps v1's structure and changes two things:

1. Calibration from the compiled code: for each kernel configuration that has been
   audited for the target, the main loop body's cycles come from the AUDITED uop
   counts (loads incl. spill reloads, stores incl. spill stores, shuffles, adds,
   true FMA chains) instead of the source-derived ones -- but only where the audited
   hot loop is the main body (its FMA count equals the main body's). Elsewhere v1.
2. A deterministic tie-break: among candidates within 1% of the cheapest, fewer live
   vector registers, then fewer instructions per FMA.

Track F: the audited loop is matched to the main body in tiers (exact FMA count; an integer
multiple = partially unrolled body, counts scaled per body; a set of loops whose FMA counts
add up to the body = a body the compiler split; else FMA-weighted per-FMA rates over all hot
loops), derivative kernels and W = 8 kernels are audited too, and MATCH_STATS counts which
tier every evaluation used.

Commands
  python3 model_v2.py calibrate [--march native]   # audit the fair-comparison configs, p = 1..8
  python3 model_v2.py regret    [--machine dev_goldencove]
"""
import argparse, csv, glob, os, statistics, subprocess, sys, tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from model_v0 import load_machine, core_cycles, ROOT  # noqa: E402
import model_v1 as v1  # noqa: E402

RES = os.path.join(ROOT, "mfgen", "results")
FAIR = {4: {"fx4_q2k4": ("direct", 2, 4), "fx4_q4k2": ("direct", 4, 2),
            "eofx4_q1k4": ("eo", 1, 4), "eofx4_q2k2": ("eo", 2, 2)},
        8: {"fx8_q4k4": ("direct", 4, 4), "eofx8_q2k4": ("eo", 2, 4), "eofx8_q4k2": ("eo", 4, 2)}}


# ------------------------------------------------------------- calibration
def calib_path(march):
    return os.path.join(RES, f"audit_v2_{march}.csv")


def tmpl_name(fair, NQ, ND, deriv):
    return f"t_{fair}_{NQ}x{ND}_{'d' if deriv else 'v'}"


# square (n_q, n_q) passes of the BP3 collocation gradient (kernels/colloc.hpp), p = 1..8; template kernels only
SQUARE_SHAPES = [(p + 2, p + 2) for p in range(1, 9)]


def cmd_calibrate(args):
    import audit as au
    sys.path.insert(0, os.path.join(HERE, "..", "gen"))
    import emit
    lines = ['#include "fixed.hpp"', "using namespace mfg;", '#define A extern "C" __attribute__((noinline))']
    sig = "(const double* S, const double* u, double* v, int no, int ni)"
    square = getattr(args, "square", False)
    for W, cfgs in FAIR.items():
        guard = "__AVX512F__" if W == 8 else "__AVX2__"
        lines.append(f"#if defined({guard})")
        for NQ, ND in (SQUARE_SHAPES if square else emit.SHAPES):
            for name, (alg, QB, KB) in cfgs.items():
                for deriv in ((False,) if alg == "direct" else (False, True)):
                    fn = tmpl_name(name, NQ, ND, deriv)
                    # Track Q: kernels dispatch on n_in == 1; audit the unit-stride body, the one the
                    # fair geometry (n_in = 1) runs, so each function holds one copy of the loops
                    body = (f"contract_fx_s<{W}, {NQ}, {ND}, {QB}, {KB}, true>(S, u, v, no, 1); (void)ni;" if alg == "direct" else
                            f"contract_eo_fx_s<{W}, {NQ}, {ND}, {QB}, {KB}, {'true' if deriv else 'false'}, true>(S, u, v, no, 1); (void)ni;")
                    lines.append(f"A void audit_v2_{fn}{sig} {{ {body} }}")
        lines.append("#endif")
    if args.with_gen and not square:   # mf-gen emitted kernels, all 16 shapes, W = 4 and (AVX-512) W = 8
        lines.insert(1, '#include "gen/gen_kernels.hpp"')
        for Wg, guard in ((4, "__AVX2__"), (8, "__AVX512F__")):
            if Wg == 8 and args.no_w8:
                continue
            lines.append(f"#if defined({guard})")
            names = []
            for alg, W, QB, KB, bmem in emit.CONFIGS:
                if W != Wg or bmem:
                    continue
                for NQ, ND in emit.SHAPES:
                    if alg == "d":
                        names.append(emit.dname(W, NQ, ND, QB, KB, bmem))
                    else:
                        names += [emit.ename(W, NQ, ND, QB, KB, dv) for dv in (False, True)]
            for W2, QB, KB in getattr(emit, "EO2_CONFIGS", []):
                if W2 != Wg:
                    continue
                for NQ, ND in emit.SHAPES:
                    for sched in ("r", "x"):
                        names += [emit.ename(W2, NQ, ND, QB, KB, dv, sched) for dv in (False, True)]
            for nm in names:
                lines.append(f"A void audit_v2_{nm}{sig} {{ gen::{nm}_s<true>(S, u, v, no, 1); (void)ni; }}")
            lines.append("#endif")
    build = next((os.path.join(ROOT, d) for d in ("build_F", "build_D", "build_A") if os.path.isdir(os.path.join(ROOT, d))), None)
    tmp = tempfile.mkdtemp(prefix="v2cal-", dir=build)
    tu = os.path.join(tmp, "v2_tu.cpp")
    open(tu, "w").write("\n".join(lines) + "\n")
    rows = []
    for cxx in au.COMPILERS:
        s_path = os.path.join(tmp, f"{os.path.basename(cxx)}.s")
        au.compile_asm(cxx, args.march, s_path, tu)
        for fname, body in sorted(au.split_functions(open(s_path).read().splitlines()).items()):
            if not fname.startswith("audit_v2_"):
                continue
            loops = au.find_loops(body)
            fma_loops = [(a, b) for a, b in loops if any(au.FMA_RE.match(au.mnemonic(l)) for l in body[a:b + 1] if au.is_insn(l))]
            sp_st, sp_ld = au.count_spills(body)
            row = dict(compiler=os.path.basename(cxx), march=args.march, kernel=fname[len("audit_v2_"):],
                       spill_st=sp_st, spill_ld=sp_ld)
            inner = [(a, b) for a, b in fma_loops if not any((a2, b2) != (a, b) and a <= a2 and b2 <= b for a2, b2 in loops)]
            # keep EVERY innermost FMA loop: v2 matches the main body by FMA count itself
            for k, (a, b) in enumerate(inner or fma_loops):
                c = au.classify([l for l in body[a + 1:b + 1] if au.is_insn(l)])
                r = dict(row, loop=k, **{key: c.get(key, 0) for key in ("N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "A_chains")})
                rows.append(r)
    out = calib_path(args.march)
    keys = ["compiler", "march", "kernel", "loop", "N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "A_chains", "spill_st", "spill_ld"]
    if square:
        # own translation unit, merged into the existing CSV: rows of the rectangular kernels stay byte-identical
        sq = {tmpl_name(n, NQ, ND, d) for NQ, ND in SQUARE_SHAPES for cfgs in FAIR.values() for n in cfgs for d in (False, True)}
        old = [r for r in csv.DictReader(open(out))] if os.path.exists(out) else []
        rows = [r for r in old if r["kernel"] not in sq] + rows
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"wrote {len(rows)} loop rows for {len({(r['compiler'], r['kernel']) for r in rows})} compiled kernels -> {out}")


def load_calibration(march, compiler, path=None):
    path = path or calib_path(march)
    cal = defaultdict(list)
    if not os.path.exists(path):
        return cal
    for r in csv.DictReader(open(path)):
        if r["compiler"] == compiler:
            cal[r["kernel"]].append(r)
    return cal


# ------------------------------------------------------------------ costs
def main_body(alg, W, NQ, ND, QB, KB):
    """FMA count of the main loop body (one q-block) and its repetitions per call."""
    if alg == "direct":
        return ND * QB * KB
    HD, od = ND // 2, ND % 2
    return (2 * HD + od) * QB * KB


MATCH_STATS = defaultdict(int)   # tier -> number of body evaluations (exact, multiple, split, rate, none)


def _loop_counts(r, scale=1.0):
    n_st = int(r["N_ST"]) * scale
    return {"fma": int(r["N_FMA"]) * scale, "load": int(r["N_LD"]) * scale, "add": int(r["N_ADD"]) * scale,
            "shuf": int(r["N_SH"]) * scale, "store_data": n_st, "store_addr_simple": n_st, "inst": int(r["N_INST"]) * scale}


def _unique_loops(rows):
    seen, out = set(), []
    for r in rows:
        key = tuple(r[k] for k in ("N_INST", "N_FMA", "N_LD", "N_ST", "N_SH", "N_ADD", "A_chains"))
        if int(r["N_FMA"]) > 0 and key not in seen:
            seen.add(key); out.append(r)
    return out


MATCHED = []   # (adds, stores) of the audited loops used by the current sweep match (rate tier: none)


def _note(r, sc=1.0):
    MATCHED.append((int(r["N_ADD"]) * sc, int(r["N_ST"]) * sc))


def match_body(rows, n_fma, mach, mode, max_k=8):
    """Cycles of one main body of n_fma FMAs from the audited loops, and the tier used.
    exact    : a loop with exactly n_fma FMAs
    multiple : a loop with k * n_fma FMAs (partially unrolled body): its time / k
    split    : 2-4 distinct loops whose FMA counts add up to n_fma (the compiler split the body)
    rate     : FMA-weighted per-FMA counts and chain density over all hot loops
    none     : no audited loop with FMAs"""
    loops = _unique_loops(rows or [])
    if not loops or n_fma <= 0:
        return None, "none"
    T = lambda r, sc=1.0: core_cycles(_loop_counts(r, sc), max(1e-9, int(r["A_chains"]) * sc) if int(r["A_chains"]) else 1, mach, mode)[0]
    for r in loops:
        if int(r["N_FMA"]) == n_fma:
            _note(r); return T(r), "exact"
    for r in loops:
        nf = int(r["N_FMA"])
        if nf % n_fma == 0 and 2 <= nf // n_fma <= max_k:
            _note(r, 1.0 / (nf // n_fma)); return T(r, 1.0 / (nf // n_fma)), "multiple"
    import itertools
    for size in (2, 3, 4):
        for combo in itertools.combinations(loops[:12], size):
            if sum(int(r["N_FMA"]) for r in combo) == n_fma:
                [_note(r) for r in combo]; return sum(T(r) for r in combo), "split"
    tot = sum(int(r["N_FMA"]) for r in loops)
    agg = {k: sum(_loop_counts(r)[k] for r in loops) * n_fma / tot for k in ("fma", "load", "add", "shuf", "store_data", "store_addr_simple", "inst")}
    A = max(1.0, sum(int(r["A_chains"]) for r in loops) * n_fma / tot)
    return core_cycles(agg, A, mach, mode)[0], "rate"


def audited_body_cycles(rows, n_fma, mach, mode, exact_only=False):
    """Back-compatible: cycles of the main body, or None. exact_only reproduces the pre-track-F matcher."""
    t, tier = match_body(rows, n_fma, mach, mode)
    if exact_only and tier != "exact":
        t, tier = None, "none"
    MATCH_STATS[tier] += 1
    return t


def sweep_bodies(alg, W, NQ, ND, QB, KB, mach, deriv=False, sched=""):
    """The FMA bodies of one spectator block (all q-blocks), as v1 models them:
    list of (n_fma, v1_cycles). sched "x": each q-block is two bodies (X, then Y)."""
    mode = v1.mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    out = []
    if alg == "direct":
        for q0 in range(0, NQ, QB):
            nqb = min(QB, NQ - q0)
            sp = v1.spill_extra(nqb * KB + KB + 1, R)
            it = v1.body(fma=nqb * KB, load=KB + nqb + sp, other=3)
            out.append((ND * nqb * KB, ND * core_cycles(it, nqb * KB, mach, mode)[0]))
        return out
    HQ, HD, od = NQ // 2, ND // 2, ND % 2
    NI = HD + od
    eo_live = 2 * NI * KB
    for q0 in range(0, HQ, QB):
        nqb = min(QB, HQ - q0)
        sp = v1.spill_extra(eo_live + 2 * nqb * KB + 3, R)
        frac = min(1.0, sp / eo_live) if eo_live else 0.0
        n_terms = (2 * HD + od) * nqb * KB
        blk = v1.body(fma=n_terms, load=(2 * HD + od) * nqb + frac * n_terms, other=3 * NI)
        T = core_cycles(blk, 2 * nqb * KB, mach, mode)[0]
        if sched == "x":
            nx = (HD if deriv else HD + od) * nqb * KB
            out += [(nx, T * nx / n_terms), (n_terms - nx, T * (n_terms - nx) / n_terms)]
        else:
            out.append((n_terms, T))
    return out


def sweep_cycles(rows, bodies, mach, mode, allow_rate=True, exact_only=False):
    """Audited cycles of one spectator block's FMA bodies, and the tier used.
    First the whole sweep as one loop (a fully unrolled q-loop), then body by body."""
    if not rows:
        MATCH_STATS["none"] += 1
        return None, "none"
    total = sum(nf for nf, _ in bodies)
    MATCHED.clear()
    if not exact_only and len(bodies) > 1:
        t, tier = match_body(rows, total, mach, mode)
        if tier not in ("exact", "multiple"):
            MATCHED.clear()
        if tier in ("exact", "multiple"):
            MATCH_STATS["sweep-" + tier] += 1
            return t, "sweep-" + tier
    acc, tiers = 0.0, []
    for nf, _ in bodies:
        t, tier = match_body(rows, nf, mach, mode)
        if exact_only and tier != "exact":
            tier = "none"
        if tier == "rate" and not allow_rate:
            tier = "none"
        if tier == "none":
            MATCH_STATS["none"] += 1
            return None, "none"
        acc += t
        tiers.append(tier)
    worst = max(tiers, key=["exact", "multiple", "split", "rate"].index)
    MATCH_STATS[worst] += 1
    return acc, worst


LAST_BODY = {}   # (T_audited, T_v1) of the sweep bodies of the last calibrated cost_v2 call


def cost_v2(alg, W, NQ, ND, QB, KB, n_out, n_in, mach, cal_rows, deriv=False, exact_only=False,
            allow_rate=False, sched="", uncal_scale=1.0):
    """returns (cycles, calibrated?). v1's per-block FMA-body time is replaced by the audited one;
    everything else (pre-combine, recombine, epilogues, tails outside the sweep) stays v1.
    sched "x": X and Y bodies separately, plus the second pass's read-modify-write of the outputs.
    uncal_scale: for a kernel with no audited body, v1's body time is multiplied by this (the median
    audited/v1 body ratio of the calibrated candidates), so audited and un-audited candidates are
    compared on the same footing instead of v1's optimism winning by default."""
    mode = v1.mode_of(W)
    if alg == "direct":
        base = v1.contract_fx(W, NQ, ND, QB, KB, n_out, n_in, mach).cyc
    else:
        base = v1.contract_eo_fx(W, NQ, ND, QB, KB, n_out, n_in, deriv, mach).cyc
    if TILE_COUNTS and not deriv and not sched and TILE_ROWS.get("_cxx"):
        t = tile_cost(alg, W, NQ, ND, QB, KB, mach)
        if t is not None:
            n_t = (n_out * n_in) // KB if alg == "direct" else -(-(n_out * n_in) // KB)
            LAST_BODY["t"] = t
            return base + n_t * (t[0] - t[1]), True
    n_spec = n_out * n_in
    n_blk = n_spec // KB if alg == "direct" else -(-n_spec // KB)
    bodies = sweep_bodies(alg, W, NQ, ND, QB, KB, mach, deriv, sched)
    extra = 0.0
    if sched == "x":   # second pass: load v, add/sub, store v, per output pair, per q-block
        for q0 in range(0, NQ // 2, QB):
            nqb = min(QB, NQ // 2 - q0)
            extra += core_cycles(v1.body(load=2 * nqb * KB, add=2 * nqb * KB, store=2 * nqb * KB), 1e9, mach, mode)[0]
    T_aud, tier = sweep_cycles(cal_rows, bodies, mach, mode, allow_rate, exact_only)
    mid_st = 0
    if T_aud is None and alg == "eo" and NQ % 2 and COUNT_FUSED and FIX_MID and not exact_only:
        # odd NQ: contract_eo_fx computes the middle output row in the same compiled loop, so that loop's
        # FMA count is body + middle row and the body-only match fails. Retry with the middle row (v1's
        # `mid` block) appended as its own body, then fused into the last q-block's body.
        HD, od = ND // 2, ND % 2
        nt = HD + (1 if (od and not deriv) else 0)
        mid = (nt * KB, core_cycles(v1.body(fma=nt * KB, load=nt * KB, store=KB), KB, mach, mode)[0])
        for alt in (bodies + [mid], bodies[:-1] + [(bodies[-1][0] + mid[0], bodies[-1][1] + mid[1])]):
            MATCH_STATS["none"] -= 1        # the failed try is replaced by this one in the coverage count
            T_aud, tier = sweep_cycles(cal_rows, alt, mach, mode, allow_rate, exact_only)
            if T_aud is not None:
                bodies, mid_st = alt, KB
                break
    T_v1 = sum(t for _, t in bodies)
    if T_aud is None:
        return base + n_blk * (extra + (uncal_scale - 1.0) * T_v1), False
    covered = 0.0
    if COUNT_FUSED and MATCHED:
        adds_in, st_in = sum(a for a, _ in MATCHED), sum(s for _, s in MATCHED)
        if alg == "eo":
            covered = eo_fused_v1(W, NQ, ND, QB, KB, mach, adds_in, st_in - mid_st)
        # direct tiles on this loop-audit path: the matched loop is the q-block body only. The work each tile
        # runs outside it (accumulator stores, q tail block, q-loop entry/exit, spectator walk) is costed by
        # v1's per-q-block store block here; where the tile's dynamic counts exist, tile_cost above costs all
        # of it from the compiled code instead (one accounting per path, no double count on either).
    LAST_BODY["t"] = (T_aud, T_v1 + covered)
    return base - n_blk * (T_v1 + covered) + n_blk * (T_aud + extra), True


TILE_COUNTS = os.environ.get("MFG_V2_TILE", "1") == "1"   # track M: cost each FAIR tile from its DYNAMIC instruction counts
                     # (audit/tile_trace.py, tile_cost). Active only after load_tile_counts(compiler); mfgen2 does not load
                     # them, so emitted and template candidates there stay on the same (loop-audit) footing.
TILE_ROWS = {}


def load_tile_counts(compiler, path=None):
    """track M: per-tile dynamic counts of the FAIR template kernels for one compiler (results/tile_trace_native.csv)."""
    path = path or os.path.join(RES, "tile_trace_native.csv")
    TILE_ROWS.clear()
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["compiler"] == compiler:
                TILE_ROWS[(r["kernel"], int(r["NQ"]), int(r["ND"]))] = r
    TILE_ROWS["_cxx"] = compiler
    return len(TILE_ROWS) - 1


def tile_cost(alg, W, NQ, ND, QB, KB, mach):
    """track M: (T_tile, v1 per-tile) for one register tile (direct) or spectator block (even-odd).
    T_tile = model_v0.core_cycles on the tile's dynamic counts from the compiled code: vector FMAs,
    adds, shuffles, loads, stores, and every other instruction (integer address arithmetic, q-loop
    control, the spectator walk, branches) in the instruction count, i.e. the front-end bound.
    This is the per-tile cost the loop audit cannot see: the matched innermost loop holds only the
    q-block body, while each direct tile also runs the q tail block, the q-loop entry and exit and
    the pointer set-up. v1 per-tile = v1's cost of 3 tiles minus 2 tiles (same difference as the trace),
    so v1's tails and epilogues outside the tiles stay as they are. No timing enters."""
    name = (f"fx{W}" if alg == "direct" else f"eofx{W}") + f"_q{QB}k{KB}"
    r = TILE_ROWS.get((name, NQ, ND))
    if r is None:
        return None
    mode = v1.mode_of(W)
    g = lambda k: int(r[k] or 0)
    st = g("store")
    counts = {"fma": g("fma"), "add": g("add"), "shuf": g("shuf"), "load": g("load"),
              "store_data": st, "store_addr_simple": st, "inst": g("inst") - g("branch")}   # Intel macro-fusion: each jcc issues fused with its cmp/test/add
    A = QB * KB * (2 if alg == "eo" else 1)
    T = core_cycles(counts, A, mach, mode)[0]
    if alg == "direct":
        v = v1.contract_fx(W, NQ, ND, QB, KB, 1, 3 * KB, mach).cyc - v1.contract_fx(W, NQ, ND, QB, KB, 1, 2 * KB, mach).cyc
    else:
        v = (v1.contract_eo_fx(W, NQ, ND, QB, KB, 1, 3 * KB, False, mach).cyc
             - v1.contract_eo_fx(W, NQ, ND, QB, KB, 1, 2 * KB, False, mach).cyc)
    return T, v


COUNT_FUSED = True   # False reproduces the track-F double count (audited loop + v1's own pre/recombine blocks)
FIX_MID = True       # track I: odd NQ, middle output row fused into the matched loop


def eo_fused_v1(W, NQ, ND, QB, KB, mach, adds_in, stores_in):
    """v1 cycles (per spectator block) of the even-odd work that the compiled hot loop already contains.
    contract_eo_fx fuses the pre-combine into the tile, and the recombine stores the outputs from the same
    loop, so the audited loop matched by its FMA count also carries that work. v1 charges it as separate
    blocks (pre, recombine, spill stores); leaving those in would count it twice. Which parts are inside
    is read from the audited loop itself: stores -> recombine (+ spill stores), the remaining adds -> pre-combine."""
    mode = v1.mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    HQ, HD, od = NQ // 2, ND // 2, ND % 2
    NI = HD + od
    eo_live = 2 * NI * KB
    rc_cyc = sp_cyc = 0.0
    rc_add = rc_st = sp_st = 0
    for q0 in range(0, HQ, QB):
        nqb = min(QB, HQ - q0)
        rc = v1.body(add=2 * nqb * KB, fma=2 * nqb * KB, store=2 * nqb * KB)
        rc_cyc += core_cycles(rc, 1e9, mach, mode)[0]
        rc_add += 2 * nqb * KB; rc_st += 2 * nqb * KB
        sp = v1.spill_extra(eo_live + 2 * nqb * KB + 3, R)
        if sp:
            sp_cyc += core_cycles(v1.body(store=sp), 1e9, mach, mode)[0]
            sp_st += sp
    pre_add = KB * 2 * HD
    pre_cyc = core_cycles(v1.body(load=KB * (2 * HD + od), add=pre_add, other=0), 1e9, mach, mode)[0]
    out = 0.0
    rc_in = stores_in >= 0.5 * rc_st
    if rc_in:
        out += rc_cyc
        # v1's E/O spill stores count as inside only for the share the audited stores show beyond the recombine
        if sp_st:
            out += sp_cyc * min(1.0, max(0.0, stores_in - rc_st) / sp_st)
    # recombine add/sub + scalings show up as adds/muls in the audit (2 * rc_add when it is inside)
    if adds_in - (2 * rc_add if rc_in else 0) >= 0.5 * pre_add:
        out += pre_cyc
    return out


def live_regs(alg, ND, QB, KB):
    if alg == "direct":
        return QB * KB + KB + 1
    NI = ND // 2 + ND % 2
    return 2 * NI * KB + 2 * QB * KB + 3


def pick(cands, costs, ND, eps=0.01):
    best = min(costs[c] for c in cands)
    near = [c for c in cands if costs[c] <= best * (1 + eps)]
    return min(near, key=lambda c: (live_regs(c[0], ND, c[1], c[2]), c[1] * c[2]))


# ------------------------------------------------------------------ regret
def cmd_regret(args):
    mach = load_machine(args.machine)
    meas = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RES, "fair_*_r*.csv")):
        comp = "clang++" if "clang" in os.path.basename(path) else "g++"
        for r in csv.DictReader(open(path)):
            meas[(int(r["W"]), int(r["p"]))][r["kernel"]].append(float(r["gflops"]))
    # median audited/v1 body ratio per (compiler, W, alg) over the FAIR tiles (model quantities only,
    # no timings): un-audited candidates are charged v1 x this ratio (opt-in, --scale; it hurts W = 8,
    # because an audited even-odd loop also carries pre-combine work that v1 charges separately)
    scales = {}
    if args.scale:
        for comp in ("g++", "clang++"):
            cal = load_calibration(args.march, comp)
            for W in (4, 8):
                rat = defaultdict(list)
                for p in range(1, 9):
                    for (nq, nd) in ((p + 2, p + 1), (p + 1, p + 2)):
                        for nm, (a, q, k) in FAIR[W].items():
                            _, ok = cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, cal.get(tmpl_name(nm, nq, nd, False)),
                                            exact_only=args.exact_only, allow_rate=args.rate)
                            if ok:
                                rat[a].append(LAST_BODY["t"][0] / LAST_BODY["t"][1])
                scales[(comp, W)] = {a: statistics.median(v) for a, v in rat.items()}
        MATCH_STATS.clear()
        print("un-audited body scale (median audited/v1):",
              "; ".join(f"{c} W{W}: " + ", ".join(f"{a} {x:.2f}" for a, x in d.items()) for (c, W), d in scales.items()))
    rows, summary, coverage = [], defaultdict(list), [0, 0]
    for W in (4, 8):
        names = FAIR[W]
        for p in range(1, 9):
            m = {k: statistics.median(v) for k, v in meas[(W, p)].items() if k in names}
            if len(m) < len(names):
                continue
            nq, nd = p + 2, p + 1
            best = max(m.values())
            c1 = {nm: (v1.contract_fx(W, nq, nd, q, k, nq * nd, 1, mach).cyc if a == "direct" else
                       v1.contract_eo_fx(W, nq, nd, q, k, nq * nd, 1, False, mach).cyc)
                  for nm, (a, q, k) in names.items()}
            pick_v1 = min(c1, key=c1.get)
            res = {"v1": best / m[pick_v1]}
            for comp in ("g++", "clang++"):
                cal = load_calibration(args.march, comp)
                sc = scales[(comp, W)] if (comp, W) in scales else {}
                c2 = {}
                for nm, (a, q, k) in names.items():
                    rows_k = cal.get(tmpl_name(nm, nq, nd, False)) or cal.get(f"{nm}_p{p}")
                    c2[nm], ok = cost_v2(a, W, nq, nd, q, k, nq * nd, 1, mach, rows_k, exact_only=args.exact_only,
                                         allow_rate=args.rate, uncal_scale=sc.get(a, 1.0))
                    coverage[0] += ok; coverage[1] += 1
                inv = {names[nm]: nm for nm in names}
                pk = pick(list(names.values()), {names[nm]: c for nm, c in c2.items()}, nd)
                res[f"v2_{comp}"] = best / m[inv[pk]]
            rows.append([W, p, pick_v1, max(m, key=m.get), *(round(res[k], 3) for k in ("v1", "v2_g++", "v2_clang++"))])
            for k, v in res.items():
                summary[(k, W)].append(v)
    print(f"selection regret (measured best / measured chosen), machine={mach['name']}, calibration march={args.march}")
    print(f"main-body calibration coverage: {coverage[0]}/{coverage[1]} candidate evaluations"
          f" ({'exact-match only' if args.exact_only else ('tiered + rate' if args.rate else 'tiered')}); tiers: {dict(MATCH_STATS)}")
    print(f"{'W':>2} {'p':>2} {'v1 pick':12} {'best':12} {'v1':>6} {'v2 g++':>7} {'v2 clang':>8}")
    for r in rows:
        print(f"{r[0]:>2} {r[1]:>2} {r[2]:12} {r[3]:12} {r[4]:6.2f} {r[5]:7.2f} {r[6]:8.2f}")
    for W in (4, 8):
        for k in ("v1", "v2_g++", "v2_clang++"):
            v = summary[(k, W)]
            if v:
                print(f"W={W} {k:10}: geo-mean {statistics.geometric_mean(v):.3f}, worst {max(v):.2f}, perfect {sum(x < 1.0001 for x in v)}/{len(v)}")
    tag = ("exact" if args.exact_only else "rate" if args.rate else "tiered") + ("_scaled" if args.scale else "")
    out = os.path.join(RES, f"model_v2f_{tag}_regret_dev.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["W", "p", "v1_pick", "measured_best", "regret_v1", "regret_v2_gcc_cal", "regret_v2_clang_cal"]); w.writerows(rows)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--march", default="native"); c.add_argument("--with-gen", action="store_true")
    c.add_argument("--no-w8", action="store_true", help="skip the W = 8 emitted kernels")
    c.add_argument("--square", action="store_true", help="audit only the square collocation-gradient shapes (template kernels), merge into the CSV")
    r = sub.add_parser("regret"); r.add_argument("--machine", default="dev_goldencove"); r.add_argument("--march", default="native")
    r.add_argument("--exact-only", action="store_true", help="pre-track-F matcher (exact FMA count only)")
    r.add_argument("--rate", action="store_true", help="also use the per-FMA-rate tier (crude; off by default)")
    r.add_argument("--scale", action="store_true", help="charge un-audited candidates v1 x median audited/v1 ratio")
    args = ap.parse_args()
    {"calibrate": cmd_calibrate, "regret": cmd_regret}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
