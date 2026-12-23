#!/usr/bin/env python3
"""model_v1_1.py - candidate for a future frozen model v1.1: overlap-aware accumulator-latency term.

Model v1 (model_v1.py, frozen and hashed; not edited) charges every register tile its own
latency bound N_FMA * L / A, as if the next tile could not start before this one finishes. Consecutive
tiles of a sweep work on different spectators and are independent, so an out-of-order core can overlap
them as far as its scheduler holds the waiting uops. v1.1 replaces A by an effective chain count

    A_eff = A * max(1, min(TILES_MAX, SCHED / uops_per_tile)),   uops_per_tile = ND * uops_per_step

where SCHED is the number of scheduler (reservation-station) entries that hold uops waiting for
operands, and uops_per_step the uops of one contraction step of the tile (FMAs, loads, loop control).
Nothing else changes; with SCHED = 0 the module reproduces model v1 exactly (checked by
analysis/latency_overlap.py). Machine parameters (scheduler entries) are taken from the machine file
key `scheduler_entries` when present, otherwise from SCHED_DEFAULT below (assumed; to be measured).

Usage: from model_v1_1 import overlap_aware; with overlap_aware(mach): v1.contract_fx(...)
"""
import contextlib
import model_v1 as v1
import model_v0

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

    def contract_fx(W, NQ, ND, *a, **k):
        _CUR["nd"] = ND
        try:
            return fx(W, NQ, ND, *a, **k)
        finally:
            _CUR["nd"] = None

    def contract_eo_fx(W, NQ, ND, *a, **k):
        _CUR["nd"] = ND
        try:
            return eo(W, NQ, ND, *a, **k)
        finally:
            _CUR["nd"] = None

    v1.core_cycles = lambda counts, A, m, mode: core_cycles_overlap(counts, A, m, mode, sched)
    v1.contract_fx, v1.contract_eo_fx = contract_fx, contract_eo_fx
    try:
        yield
    finally:
        v1.core_cycles, v1.contract_fx, v1.contract_eo_fx = saved
