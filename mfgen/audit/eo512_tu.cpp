// eo512_tu.cpp - Track K: even-odd kernels, mf-gen EMITTED vs the hand-written
// template (contract_eo_fx), same shape and tile, one translation unit.
// Shapes: BP interpolation shape (NQ, ND) = (p+2, p+1), p = 3..8. Values (DERIV = false).
//   AVX-512 (W = 8): tiles q2k4, q4k2 -> 12 kernels    (the "3 of 12" set)
//   AVX2    (W = 4): tiles q2k2, q1k4 -> 12 kernels    (regression check)
// Read by audit_eo.py through trace_driver.cpp; nothing here is executed on its own.
#include "fixed.hpp"
#include "gen/gen_kernels.hpp"
#define A extern "C" __attribute__((noinline))
using namespace mfg;
#define PAIR(W, NQ, ND, QB, KB) \
  A void audit_tmpl_e##W##_##NQ##x##ND##_q##QB##k##KB(const double* S, const double* u, double* v, int no, int ni) { contract_eo_fx<W, NQ, ND, QB, KB, false>(S, u, v, no, ni); } \
  A void audit_gen_e##W##_##NQ##x##ND##_q##QB##k##KB(const double* S, const double* u, double* v, int no, int ni) { gen::gen_e##W##_##NQ##x##ND##_q##QB##k##KB##_v(S, u, v, no, ni); }
#if defined(MFG_AUDIT_RX)
// Track M: also the Track D schedules ("r" = budgeted residency, "x" = X/Y split), same shapes
#define PAIR_RX(W, NQ, ND, QB, KB) \
  A void audit_r_e##W##_##NQ##x##ND##_q##QB##k##KB(const double* S, const double* u, double* v, int no, int ni) { gen::gen_e##W##_##NQ##x##ND##_q##QB##k##KB##_v_r(S, u, v, no, ni); } \
  A void audit_x_e##W##_##NQ##x##ND##_q##QB##k##KB(const double* S, const double* u, double* v, int no, int ni) { gen::gen_e##W##_##NQ##x##ND##_q##QB##k##KB##_v_x(S, u, v, no, ni); }
#else
#define PAIR_RX(W, NQ, ND, QB, KB)
#endif
#define SHP(W, QB, KB) PAIR_RX(W, 5, 4, QB, KB) PAIR_RX(W, 6, 5, QB, KB) PAIR_RX(W, 7, 6, QB, KB) PAIR_RX(W, 8, 7, QB, KB) PAIR_RX(W, 9, 8, QB, KB) PAIR_RX(W, 10, 9, QB, KB) \
  PAIR(W, 5, 4, QB, KB) PAIR(W, 6, 5, QB, KB) PAIR(W, 7, 6, QB, KB) PAIR(W, 8, 7, QB, KB) PAIR(W, 9, 8, QB, KB) PAIR(W, 10, 9, QB, KB)
#if defined(__AVX512F__)
SHP(8, 2, 4)
SHP(8, 4, 2)
#endif
#if defined(__AVX2__)
SHP(4, 2, 2)
SHP(4, 1, 4)
#endif
