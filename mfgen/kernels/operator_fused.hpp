// SPDX-License-Identifier: MIT
// mfgen/kernels/operator_fused.hpp - transpose-free BP1 / BP3 element operators.
//
// The original bp_operator.hpp moves data between the three sum-factorization
// passes with explicit memory transposes (bp_tr_swap / bp_tr_rot). The P0
// operator benchmark showed those transposes (plus gather/scatter) dominate the
// full operator, so faster contractions barely moved end-to-end time.
// Here every pass contracts the middle index of an x-fastest tensor directly
// (contract_mid in tiled.hpp), so there are NO transposes at all, and the
// gradient / its transpose share passes the way deal.II does:
//   grad   : 8 contractions instead of 9   (pass-x result shared by d/dy, d/dz)
//   grad^T : 8 contractions instead of 9   (d/dy, d/dz contributions summed before pass x)
// (bench/bp3_fma_count.cpp counts the calls; colloc.hpp has the collocation-gradient scheme, 6 + 6)
//
// Layouts (W cells interleaved in lanes):
//   nodal U  [i3][i2][i1][W]   (i1 fastest, same as bp_operator.hpp)
//   quad  Q  [q3][q2][q1][W]   (q1 fastest)
// The quadrature data must follow the quad layout. For the structured Cartesian
// benchmark mesh qd is a symmetric product of 1D weights, so either order is the
// same array; on a general mesh build qd in [q3][q2][q1] order.
//
// Policy: KV contracts with a VALUE matrix (B, B^T), KD with a DERIVATIVE matrix
// (dB, dB^T). Signature: (S, u, v, n_rows_out, n_contract, n_out, n_in).
#pragma once
#include "tiled.hpp"
#include <cstddef>

namespace mfg {

using MidFn = void (*)(const double*, const double*, double*, int, int, int, int);

template <int W>
inline void add_into(double* MFG_RESTRICT y, const double* MFG_RESTRICT x, size_t n) {
  for (size_t i = 0; i < n * W; ++i) y[i] += x[i];
}

// ---------------------------------------------------------------- BP1 (mass)
template <int W>
inline void interp3d_f(MidFn KV, const double* B, const double* U, double* Q,
                       double* t1, double* t2, int nq, int nd) {
  KV(B, U,  t1, nq, nd, nd * nd, 1);        // x: [i3][i2][q1]
  KV(B, t1, t2, nq, nd, nd,      nq);       // y: [i3][q2][q1]
  KV(B, t2, Q,  nq, nd, 1,       nq * nq);  // z: [q3][q2][q1]
}
template <int W>
inline void integ3d_f(MidFn KV, const double* Bt, const double* Q, double* U,
                      double* t1, double* t2, int nq, int nd) {
  KV(Bt, Q,  t1, nd, nq, 1,       nq * nq); // z: [a3][q2][q1]
  KV(Bt, t1, t2, nd, nq, nd,      nq);      // y: [a3][a2][q1]
  KV(Bt, t2, U,  nd, nq, nd * nd, 1);       // x: [a3][a2][a1]
}
template <int W>
inline void bp1_elem_f(MidFn KV, const double* B, const double* Bt, const double* ue, double* ve,
                       const double* qd, double* t1, double* t2, double* Q, int nq, int nd) {
  interp3d_f<W>(KV, B, ue, Q, t1, t2, nq, nd);
  const size_t n = (size_t)nq * nq * nq * W;
  for (size_t i = 0; i < n; ++i) Q[i] *= qd[i];
  integ3d_f<W>(KV, Bt, Q, ve, t1, t2, nq, nd);
}

// ------------------------------------------------------------- BP3 (Poisson)
// scratch: tx (pass-x of U with B, size nd*nd*nq), ta, tb (size nd*nq*nq) per lane
template <int W>
inline void grad3d_f(MidFn KV, MidFn KD, const double* B, const double* dB, const double* U,
                     double* Gx, double* Gy, double* Gz, double* tx, double* ta, int nq, int nd) {
  // Gx = B_z B_y dB_x U
  KD(dB, U,  ta, nq, nd, nd * nd, 1);
  KV(B,  ta, Gx, nq, nd, nd, nq);           // reuse Gx as [i3][q2][q1] temp
  KV(B,  Gx, Gz, nq, nd, 1, nq * nq);       // Gz temporarily holds Gx result
  // shared pass x with B
  KV(B,  U,  tx, nq, nd, nd * nd, 1);
  // Gy = B_z dB_y (B_x U)
  KD(dB, tx, ta, nq, nd, nd, nq);
  KV(B,  ta, Gy, nq, nd, 1, nq * nq);
  // move Gx result out of Gz before computing Gz
  const size_t nq3 = (size_t)nq * nq * nq * W;
  for (size_t i = 0; i < nq3; ++i) Gx[i] = Gz[i];
  // Gz = dB_z B_y (B_x U)
  KV(B,  tx, ta, nq, nd, nd, nq);
  KD(dB, ta, Gz, nq, nd, 1, nq * nq);
}
template <int W>
inline void grad3d_T_f(MidFn KV, MidFn KD, const double* Bt, const double* dBt,
                       const double* Gx, const double* Gy, const double* Gz, double* U,
                       double* ta, double* tb, double* tc, double* acc, int nq, int nd) {
  // y- and z-contributions share the final B^T pass along x:
  //   sum = Bt_y? no: Ry = Bt_x dBt_y Bt_z Gy,  Rz = Bt_x Bt_y dBt_z Gz
  //   -> S = dBt_y(Bt_z Gy) + Bt_y(dBt_z Gz), then Bt_x S
  KV(Bt,  Gy, ta, nd, nq, 1, nq * nq);      // [a3][q2][q1]
  KD(dBt, ta, tb, nd, nq, nd, nq);          // [a3][a2][q1]
  KD(dBt, Gz, ta, nd, nq, 1, nq * nq);
  KV(Bt,  ta, tc, nd, nq, nd, nq);
  add_into<W>(tb, tc, (size_t)nd * nd * nq);
  KV(Bt,  tb, U, nd, nq, nd * nd, 1);       // U = Bt_x S
  // x-contribution: Rx = dBt_x Bt_y Bt_z Gx
  KV(Bt,  Gx, ta, nd, nq, 1, nq * nq);
  KV(Bt,  ta, tb, nd, nq, nd, nq);
  KD(dBt, tb, acc, nd, nq, nd * nd, 1);
  add_into<W>(U, acc, (size_t)nd * nd * nd);
}
template <int W>
inline void bp3_elem_f(MidFn KV, MidFn KD, const double* B, const double* dB, const double* Bt,
                       const double* dBt, const double* ue, double* ve, const double* qd6,
                       double* Gx, double* Gy, double* Gz, double* tx, double* ta, double* tb,
                       double* tc, double* acc, int nq, int nd) {
  grad3d_f<W>(KV, KD, B, dB, ue, Gx, Gy, Gz, tx, ta, nq, nd);
  const int nq3 = nq * nq * nq;
  for (int q = 0; q < nq3; ++q) {
    const double* d = qd6 + (size_t)q * 6 * W;
#pragma GCC ivdep
    for (int l = 0; l < W; ++l) {
      const double gx = Gx[(size_t)q * W + l], gy = Gy[(size_t)q * W + l], gz = Gz[(size_t)q * W + l];
      Gx[(size_t)q * W + l] = d[0 * W + l] * gx + d[1 * W + l] * gy + d[2 * W + l] * gz;
      Gy[(size_t)q * W + l] = d[1 * W + l] * gx + d[3 * W + l] * gy + d[4 * W + l] * gz;
      Gz[(size_t)q * W + l] = d[2 * W + l] * gx + d[4 * W + l] * gy + d[5 * W + l] * gz;
    }
  }
  grad3d_T_f<W>(KV, KD, Bt, dBt, Gx, Gy, Gz, ve, ta, tb, tc, acc, nq, nd);
}

} // namespace mfg
