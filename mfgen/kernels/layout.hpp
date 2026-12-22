// SPDX-License-Identifier: MIT
// mfgen/kernels/layout.hpp - the full BP1 (mass) element operator in the two
// data layouts that Claim C1 is about, built only from kernels that are already
// tested (contract_fx in fixed.hpp, passx_within in within.hpp):
//
//   CROSS  : W elements interleaved in the lanes,   U[i3][i2][i1][W]
//            every pass is a strided contract_fx; the lanes are elements.
//            Per-batch scratch grows like W * nq^3 doubles -> leaves L1 at high p.
//   WITHIN : one element at a time, x contiguous and padded to a multiple of W,
//            U[i3][i2][NDP]. Pass x along the contiguous axis needs a lane
//            broadcast (BCAST from memory, or PERM in registers = port 5);
//            passes y and z are contract_fx over the x-vectors (n_in = NQP/W).
//            Scratch ~ nq^2 * NQP doubles, but padding wastes lanes at low p and
//            the per-element spectator count is small.
//
// The C1 causal chain predicts: CROSS wins at low p, WITHIN wins once CROSS's
// working set leaves L1, and inside WITHIN the PERM form pays a port-5 tax on
// AVX-512 that it does not pay on AVX2. layout_bench.cpp measures all of it.
#pragma once
#include "fixed.hpp"
#include "within.hpp"
#include <cstddef>

namespace mfg {

// ---------------------------------------------------------------- CROSS
// one batch of W elements; t1: ND*ND*NQ*W, t2: ND*NQ*NQ*W, Q: NQ^3*W
template <int W, int NQ, int ND, int QB, int KB>
MFG_INLINE void bp1_cross(const double* B, const double* Bt, const double* U, double* V,
                          const double* qd, double* t1, double* t2, double* Q) {
  contract_fx<W, NQ, ND, QB, KB>(B, U,  t1, ND * ND, 1);
  contract_fx<W, NQ, ND, QB, KB>(B, t1, t2, ND,      NQ);
  contract_fx<W, NQ, ND, QB, KB>(B, t2, Q,  1,       NQ * NQ);
  constexpr size_t n = (size_t)NQ * NQ * NQ * W;
  for (size_t i = 0; i < n; ++i) Q[i] *= qd[i];
  contract_fx<W, ND, NQ, QB, KB>(Bt, Q,  t2, 1,       NQ * NQ);
  contract_fx<W, ND, NQ, QB, KB>(Bt, t2, t1, ND,      NQ);
  contract_fx<W, ND, NQ, QB, KB>(Bt, t1, V,  ND * ND, 1);
}

// --------------------------------------------------------------- WITHIN
// one element; STB = make_ST<W,NQ,ND>(B) (ND x NQP), STBt = make_ST<W,ND,NQ>(Bt) (NQ x NDP)
// U: ND*ND*NDP, t1: ND*ND*NQP, t2: ND*NQ*NQP, Q / qd: NQ*NQ*NQP, V: ND*ND*NDP
template <int W, int NQ, int ND, int KBX, int MODE, int QB, int KB>
MFG_INLINE void bp1_within(const double* STB, const double* STBt, const double* B, const double* Bt,
                           const double* U, double* V, const double* qd,
                           double* t1, double* t2, double* Q) {
  constexpr int NDP = padw<ND, W>(), NQP = padw<NQ, W>();
  constexpr int NQB = NQP / W, NDB = NDP / W;
  passx_within<W, NQ, ND, KBX, MODE>(STB, U, t1, ND * ND);          // [i3][i2][NQP]
  contract_fx<W, NQ, ND, QB, KB>(B, t1, t2, ND, NQB);                // [i3][q2][NQP]
  contract_fx<W, NQ, ND, QB, KB>(B, t2, Q,  1,  NQ * NQB);           // [q3][q2][NQP]
  constexpr size_t n = (size_t)NQ * NQ * NQP;
  for (size_t i = 0; i < n; ++i) Q[i] *= qd[i];                      // padded lanes of Q are 0
  contract_fx<W, ND, NQ, QB, KB>(Bt, Q,  t2, 1,  NQ * NQB);          // [a3][q2][NQP]
  contract_fx<W, ND, NQ, QB, KB>(Bt, t2, t1, ND, NQB);               // [a3][a2][NQP]
  passx_within<W, ND, NQ, KBX, MODE>(STBt, t1, V, ND * ND);          // [a3][a2][NDP]
  (void)NDB;
}

// useful (unpadded) FLOPs of one BP1 element application
constexpr double bp1_flops(int nq, int nd) {
  const double c = (double)nq * nd * nd * nd + (double)nq * nq * nd * nd + (double)nq * nq * nq * nd;
  return 2.0 * 2.0 * c + (double)nq * nq * nq;
}
// scratch doubles touched per unit of work (for the working-set model)
constexpr double cross_ws_doubles(int W, int nq, int nd) {
  return (double)W * ((double)nd * nd * nd + (double)nd * nd * nq + (double)nd * nq * nq + 2.0 * nq * nq * nq + nd * nd * nd);
}
constexpr double within_ws_doubles(int W, int nq, int nd) {
  const double ndp = ((nd + W - 1) / W) * W, nqp = ((nq + W - 1) / W) * W;
  return (double)nd * nd * ndp + (double)nd * nd * nqp + (double)nd * nq * nqp + 2.0 * nq * nq * nqp + nd * nd * ndp;
}

} // namespace mfg
