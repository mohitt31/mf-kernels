#!/usr/bin/env python3
"""model_v1_1.py - model v1.1: model v1 with the kernel counts of the repaired (track Q) kernels.

Model v1 (model_v1.py) is frozen and hashed and is NOT edited. Track Q changed the kernels in
kernels/fixed.hpp in two ways that change their instruction counts (notes/trackQ.md section 7):

  (a) the 1/2 of the even-odd recombination is folded into the coefficient tables at setup, so the
      recombination is X + Y, X - Y with no multiply;
  (b) a register block with fewer than MFG_MIN_CHAINS = 8 independent accumulator chains splits its
      sum over the contracted index into NA = mfg_nsplit(chains, terms) partial accumulators, summed
      before the store.

v1.1 changes exactly the counts these two repairs change (trackQ.md section 7, items 1-5):

  1. contract_eo_fx recombine: add = 2*nqb*KB, store = 2*nqb*KB; the 2*nqb*KB multiplies are gone.
  2. contract_eo_fx q-block (main and row-pair remainder): chains 2*nqb*KB*NA,
     NA = nsplit(2*nqb*KB, NI); recombine add += 2*nqb*KB*(NA-1), zeroing += 2*nqb*KB*(NA-1).
  3. contract_eo_fx middle row: chains KB*NAm, NAm = nsplit(KB, nt); add += KB*(NAm-1),
     zeroing += KB*(NAm-1).
  4. contract_fx q-blocks (main and row remainder): chains nqb*KB*NA, NA = nsplit(nqb*KB, ND);
     zero/store block add += nqb*KB*(NA-1), zeroing += nqb*KB*(NA-1).
  5. contract_fx spectator tail: chains NQ*NAt, NAt = nsplit(NQ, ND); add += NQ*(NAt-1),
     zeroing += NQ*(NAt-1).

Nothing else changes. In particular v1's register (spill) term keeps v1's accumulator count
nqb*KB (2*nqb*KB for even-odd), not chains * NA. REG_SPLIT = True would count chains * NA; it is
a sensitivity variant only, NOT part of the frozen v1.1 (it moves the AVX2 even-odd/direct ratio
at p = 4, 5, 8 on Skylake-SP and Zen 3; analysis/check_counts_v1_1.py --reg-split prints it).

nsplit is the kernels' own rule (tiled.hpp mfg_nsplit):
    n = 1 if chains >= 8 else ceil(8 / chains);  NA = min(n, terms)  (at least 1)

Everything else (port bound, latency bound, register term, ECM L2 term, the pass structure of the
BP1 operator, the within-element x pass) is model v1's own code: every function of model_v1 is
re-bound here to a namespace in which contract_fx / contract_eo_fx are the v1.1 versions, so
model_v1_1 is a drop-in replacement for model_v1 (same names: eo_vs_direct, bp1_cross, bp1_best,
perm_vs_bcast, ...). `view(module, name)` does the same for a module that imports model v1
(gen/mfgen.py, heldout/predict_heldout.py, model/model_v1n.py) without editing that module.

Overlap-aware latency candidate (OFF by default, not used by any v1.1 freeze): overlap_aware(mach)
replaces v1's per-tile latency bound N_FMA * L / A by an effective chain count
    A_eff = A * max(1, min(TILES_MAX, SCHED / uops_per_tile)),   uops_per_tile = ND * uops_per_step
(SCHED = scheduler entries). With SCHED = 0 it reproduces model v1 exactly
(analysis/latency_overlap.py, which labels this candidate "v1.1" in its own output; it is not the
v1.1 of the freeze).

    python3 mfgen/model/model_v1_1.py predict --machine skylake_gold6148
"""
import contextlib
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_v1 as v1  # noqa: E402
import model_v0  # noqa: E402

MIN_CHAINS = 8          # MFG_MIN_CHAINS default in kernels/tiled.hpp
REG_SPLIT = False       # frozen v1.1: v1's register term unchanged (True = sensitivity variant, see docstring)
VERSION = "v1.1"


def nsplit(chains, terms, min_chains=None):
    """kernels/tiled.hpp mfg_nsplit, line for line"""
    mc = MIN_CHAINS if min_chains is None else min_chains
    n = 1 if chains >= mc else (mc + chains - 1) // chains
    return (n if n > 0 else 1) if n < terms else (terms if terms > 0 else 1)


class Acc(v1.Acc):
    """v1's accumulator plus a record of the blocks (label, counts, chains, reps) for the count check."""
    def __init__(self):
        super().__init__()
        self.blocks = []

    def block(self, counts, A, reps, mach, mode, extra_cycles=0.0, label=""):
        if reps > 0:
            self.blocks.append((label, counts, A, reps))
        return super().block(counts, A, reps, mach, mode, extra_cycles)


body, spill_extra, mode_of = v1.body, v1.spill_extra, v1.mode_of


# --------------------------------------------------------------- contract_fx
def contract_fx(W, NQ, ND, QB, KB, n_out, n_in, mach):
    mode = mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    a = Acc()
    n_spec = n_out * n_in
    n_tiles = n_spec // KB
    for q0 in range(0, NQ, QB):
        nqb = min(QB, NQ - q0)
        c = nqb * KB
        NA = nsplit(c, ND)                                           # change 4
        live = c * (NA if REG_SPLIT else 1) + KB + 1
        sp = spill_extra(live, R)
        it = body(fma=c, load=KB + nqb + sp, store=0, other=3)
        lab = "q-block (main)" if nqb == QB else "q-block (row remainder)"
        a.block(it, c * NA, n_tiles * ND, mach, mode, label=lab + "/step")
        a.block(body(store=c, add=c * (NA - 1), other=c * NA), 1e9, n_tiles, mach, mode, label=lab + "/store")
    tail = n_spec - n_tiles * KB
    if tail:
        NAt = nsplit(NQ, ND)                                         # change 5
        it = body(fma=NQ, load=1 + NQ, other=2)
        a.block(it, NQ * NAt, tail * ND, mach, mode, label="spectator tail/step")
        a.block(body(store=NQ, add=NQ * (NAt - 1), other=NQ * NAt), 1e9, tail, mach, mode, label="spectator tail/store")
    s = spill_extra(QB * KB * (nsplit(QB * KB, ND) if REG_SPLIT else 1) + KB + 1, R)
    a.notes.add(f"spill+{s}" if s else "")
    return a


# ------------------------------------------------------------ contract_eo_fx
def contract_eo_fx(W, NQ, ND, QB, KB, n_out, n_in, deriv, mach):
    mode = mode_of(W)
    R = mach["isa_modes"][mode]["R"]
    a = Acc()
    HQ, HD = NQ // 2, ND // 2
    oddd, oddq = ND % 2, NQ % 2
    NI = HD + oddd
    n_spec = n_out * n_in
    n_blocks = math.ceil(n_spec / KB)
    pre = body(load=KB * (2 * HD + oddd), add=KB * 2 * HD, other=0)
    a.block(pre, 1e9, n_blocks, mach, mode, label="pre-combine")
    eo_live = 2 * NI * KB
    for q0 in range(0, HQ, QB):
        nqb = min(QB, HQ - q0)
        c2 = 2 * nqb * KB
        NA = nsplit(c2, NI)                                          # change 2
        live = eo_live + c2 * (NA if REG_SPLIT else 1) + 2 + 1
        sp = spill_extra(live, R)
        frac = min(1.0, sp / eo_live) if eo_live else 0.0
        n_terms_fma = (2 * HD + oddd) * nqb * KB
        n_bc = (2 * HD + oddd) * nqb
        fma_ld = frac * n_terms_fma
        lab = "q-block (main)" if nqb == QB else "q-block (row-pair remainder)"
        blk = body(fma=n_terms_fma, load=n_bc + fma_ld, other=3 * NI)
        a.block(blk, c2 * NA, n_blocks, mach, mode, label=lab)
        # recombine: x + y, x - y, 2 stores per (a, b); no multiply (change 1); split sums (change 2)
        rc = body(add=c2 + c2 * (NA - 1), store=c2, other=c2 * (NA - 1))
        a.block(rc, 1e9, n_blocks, mach, mode, label=lab + "/recombine")
        if sp:
            a.notes.add(f"eo-spill+{sp}")
            a.block(body(store=sp), 1e9, n_blocks, mach, mode, label=lab + "/spill")
    if oddq:
        nt = HD + (1 if (oddd and not deriv) else 0)
        NAm = nsplit(KB, nt)                                         # change 3
        mid = body(fma=nt * KB, load=nt * KB, store=KB, add=KB * (NAm - 1), other=KB * (NAm - 1))
        a.block(mid, KB * NAm, n_blocks, mach, mode, label="middle row")
    return a


# ----------------------------------------------- model v1's code, re-bound to the v1.1 kernels
_SKIP = {"main", "cmd_predict", "cmd_validate", "cmd_counts", "AUDIT_SHAPES", "loop_candidates",
         "contract_fx", "contract_eo_fx", "Acc", "body", "spill_extra", "mode_of"}


def _rebind(fn, g):
    nf = types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__, fn.__closure__)
    nf.__kwdefaults__ = fn.__kwdefaults__
    nf.__doc__ = fn.__doc__
    return nf


for _k, _v in list(vars(v1).items()):
    if _k.startswith("__") or _k in _SKIP or _k in globals():
        continue
    own = isinstance(_v, types.FunctionType) and _v.__module__ == v1.__name__
    globals()[_k] = _rebind(_v, globals()) if own else _v     # model_v0's functions stay as they are


def view(mod, model_attr=None):
    """A copy of module `mod` whose functions see model v1.1: names contract_fx / contract_eo_fx are
    replaced by v1.1's, and `model_attr` (the name under which `mod` imported model_v1, e.g. "m1" or
    "v1") by this module. `mod` itself is not modified."""
    me = sys.modules[__name__]
    g = dict(vars(mod))
    if "contract_fx" in g:
        g["contract_fx"] = contract_fx
    if "contract_eo_fx" in g:
        g["contract_eo_fx"] = contract_eo_fx
    if model_attr:
        g[model_attr] = me
    ns = types.ModuleType(mod.__name__ + "__v1_1")
    for k, v in list(g.items()):
        if isinstance(v, types.FunctionType) and v.__module__ == mod.__name__:
            g[k] = _rebind(v, g)
    ns.__dict__.update(g)
    return ns


# ------------------------------------------------------------------- predict
def crossover(vals, ps):
    """first-win (smallest p with ratio >= 1) and always-wins (smallest p from which ratio > 1 at
    every higher p; 9 = never), PREREG_v2 'Crossover'"""
    first = next((p for p, v in zip(ps, vals) if v >= 1.0), None)
    always = 9
    for i in range(len(ps) - 1, -1, -1):
        if vals[i] > 1.0:
            always = ps[i]
        else:
            break
    return first, always


def call(r, margin):
    """PREREG_v2 winner call: E (even-odd) if r > 1 + margin, D if r < 1 - margin, else T (no clear winner)"""
    return "E" if r > 1 + margin else ("D" if r < 1 - margin else "T")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict")
    a.add_argument("--machine", default="skylake_gold6148")
    args = ap.parse_args()
    if args.cmd == "predict":
        sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
        import predict_v1_1
        print(predict_v1_1.render_skylake(args.machine)[0], end="")



# ------------------------------------------- overlap-aware latency candidate (OFF by default)
# scheduler entries that can hold uops waiting on an FMA result (assumed until a microbenchmark measures them):
#   Skylake-SP: unified reservation station, 97 entries (Intel optimization manual, Skylake microarchitecture);
#   dev (Golden Cove class): 97 entries for the vector/FP side is the conservative assumption used here.
SCHED_DEFAULT = {"skylake": 97, "dev": 97, "zen3": 64, "m4": 96}
TILES_MAX = 8
_CUR = {"nd": None}


def sched_of(mach):
    if "scheduler_entries" in mach:
        return mach["scheduler_entries"]
    name = str(mach.get("name", "")).lower()
    for k, v in SCHED_DEFAULT.items():
        if k in name:
            return v
    return SCHED_DEFAULT["dev"]


def core_cycles_overlap(counts, A, mach, mode, sched=None):
    nd = _CUR["nd"]
    if not nd or A <= 0 or A >= 1e8 or not counts.get("fma"):
        return model_v0.core_cycles(counts, A, mach, mode)
    s = sched_of(mach) if sched is None else sched
    if s <= 0:
        return model_v0.core_cycles(counts, A, mach, mode)
    u_step = sum(v for k, v in counts.items() if k != "inst") + 0.0
    u_tile = nd * max(u_step, 1.0)
    k = max(1.0, min(TILES_MAX, s / u_tile))
    return model_v0.core_cycles(counts, A * k, mach, mode)


@contextlib.contextmanager
def overlap_aware(mach, sched=None):
    """patch model v1 in this process only: contract_fx / contract_eo_fx record ND, core_cycles overlaps tiles"""
    saved = (v1.core_cycles, v1.contract_fx, v1.contract_eo_fx)
    fx, eo = v1.contract_fx, v1.contract_eo_fx

    def contract_fx_(W, NQ, ND, *a, **k):
        _CUR["nd"] = ND
        try:
            return fx(W, NQ, ND, *a, **k)
        finally:
            _CUR["nd"] = None

    def contract_eo_fx_(W, NQ, ND, *a, **k):
        _CUR["nd"] = ND
        try:
            return eo(W, NQ, ND, *a, **k)
        finally:
            _CUR["nd"] = None

    v1.core_cycles = lambda counts, A, m, mode: core_cycles_overlap(counts, A, m, mode, sched)
    v1.contract_fx, v1.contract_eo_fx = contract_fx_, contract_eo_fx_
    try:
        yield
    finally:
        v1.core_cycles, v1.contract_fx, v1.contract_eo_fx = saved


if __name__ == "__main__":
    sys.exit(main())
