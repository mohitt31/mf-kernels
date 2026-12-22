// kernels_tu.cpp - one translation unit that instantiates every existing 1D
// contraction kernel as an out-of-line function with RUNTIME sizes, exactly the
// way bench_bp.cpp calls them (through a function pointer). The audit script
// compiles this file to assembly and inspects the innermost loop of each
// function. Nothing here is executed.
#include "apply_1d.hpp"
#include "evenodd_rect.hpp"

using namespace mfk;

#define MFK_AUDIT extern "C" __attribute__((noinline))

MFK_AUDIT void audit_naive(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_naive(S, u, v, q, d, s); }

MFK_AUDIT void audit_pitfall(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_pitfall(S, u, v, q, d, s); }

MFK_AUDIT void audit_avx2(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_avx2(S, u, v, q, d, s); }

MFK_AUDIT void audit_blocked(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_avx2_blocked(S, u, v, q, d, s); }

MFK_AUDIT void audit_evenodd_sq(const double* Sp, const double* Sm, const double* u, double* v,
                                int q, int d, int s)
{ apply_1d_evenodd_avx2(Sp, Sm, u, v, q, d, s); }

MFK_AUDIT void audit_evenodd_rect(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_evenodd_rect(S, u, v, q, d, s); }

MFK_AUDIT void audit_evenodd_rect_deriv(const double* S, const double* u, double* v, int q, int d, int s)
{ apply_1d_evenodd_rect_deriv(S, u, v, q, d, s); }

// ---- mf-gen seed: register-tiled kernels (mfgen/kernels/tiled.hpp) ----
#include "tiled.hpp"
using namespace mfg;
#if defined(__AVX2__) && defined(__FMA__)
MFK_AUDIT void audit_t4_q2k4(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<4, 2, 4>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t4_q4k2(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<4, 4, 2>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t4_q4k3(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<4, 4, 3>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t4_q8k1(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<4, 8, 1>(S, u, v, q, d, s); }
#endif
#if defined(__AVX512F__)
MFK_AUDIT void audit_t8_q4k4_reg(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<8, 4, 4, BCAST_REG>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t8_q4k4_mem(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<8, 4, 4, BCAST_MEM>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t8_q4k6_reg(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<8, 4, 6, BCAST_REG>(S, u, v, q, d, s); }
MFK_AUDIT void audit_t8_q8k2_reg(const double* S, const double* u, double* v, int q, int d, int s)
{ contract_tiled<8, 8, 2, BCAST_REG>(S, u, v, q, d, s); }
#endif

// ---- compile-time-specialised kernels (fixed.hpp), BP shape p = 8: NQ = 10, ND = 9 ----
#include "fixed.hpp"
#if defined(__AVX2__) && defined(__FMA__)
MFK_AUDIT void audit_fx4_p8(const double* S, const double* u, double* v, int no, int ni)
{ contract_fx<4, 10, 9, 2, 4>(S, u, v, no, ni); }
MFK_AUDIT void audit_eofx4_p8(const double* S, const double* u, double* v, int no, int ni)
{ contract_eo_fx<4, 10, 9, 2, 2, false>(S, u, v, no, ni); }
MFK_AUDIT void audit_fx4_p4(const double* S, const double* u, double* v, int no, int ni)
{ contract_fx<4, 6, 5, 2, 4>(S, u, v, no, ni); }
MFK_AUDIT void audit_eofx4_p4(const double* S, const double* u, double* v, int no, int ni)
{ contract_eo_fx<4, 6, 5, 2, 2, false>(S, u, v, no, ni); }
#endif
#if defined(__AVX512F__)
MFK_AUDIT void audit_fx8_p8(const double* S, const double* u, double* v, int no, int ni)
{ contract_fx<8, 10, 9, 4, 4>(S, u, v, no, ni); }
MFK_AUDIT void audit_eofx8_p8(const double* S, const double* u, double* v, int no, int ni)
{ contract_eo_fx<8, 10, 9, 4, 2, false>(S, u, v, no, ni); }
#endif

// ---- within-element contiguous-axis contraction (within.hpp), p = 6: NQ = 8, ND = 7 ----
#include "within.hpp"
#if defined(__AVX2__) && defined(__FMA__)
MFK_AUDIT void audit_wx4_bcast_p6(const double* ST, const double* u, double* v, int n) { passx_within<4, 8, 7, 4, X_BCAST>(ST, u, v, n); }
MFK_AUDIT void audit_wx4_perm_p6(const double* ST, const double* u, double* v, int n)  { passx_within<4, 8, 7, 4, X_PERM>(ST, u, v, n); }
#endif
#if defined(__AVX512F__)
MFK_AUDIT void audit_wx8_bcast_p6(const double* ST, const double* u, double* v, int n) { passx_within<8, 8, 7, 4, X_BCAST>(ST, u, v, n); }
MFK_AUDIT void audit_wx8_perm_p6(const double* ST, const double* u, double* v, int n)  { passx_within<8, 8, 7, 4, X_PERM>(ST, u, v, n); }
#endif
