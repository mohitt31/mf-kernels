// SPDX-License-Identifier: MIT
// mfgen/kernels/colloc.hpp - BP3 with the collocation gradient (deal.II's scheme for
// n_q = p+2 Gauss points, p >= 2; see paper/SOURCES_CHECK.md).
//
// Instead of differentiating the nodal tensor directly (grad3d_f: 8 rectangular
// contractions, each derivative direction re-interpolating the other two), the
// collocation scheme
//   1. interpolates the nodal values to the n_q^3 Gauss points once (3 passes with B),
//   2. differentiates there with the square n_q x n_q collocation matrix D, D[q][j] = l_j'(x_q)
//      for the Lagrange basis l_j on the Gauss points (3 square passes, one per direction),
//   3. applies the geometric factors,
//   4. applies D^T per direction, sums, and integrates back with B^T (3 square + 3 passes).
// The nodal interpolant has degree p <= n_q - 1 per direction, so its values at the n_q
// points determine it exactly and D returns the exact derivative: the operator equals
// bp3_elem_f to round-off.
//
// D and D^T inherit the derivative parity of dB, D[n-1-q][n-1-j] = -D[q][j], so the
// even-odd kernels with DERIV = true apply to them unchanged; the square shapes (n_q, n_q)
// are in MFG_SHAPES (fixed.hpp).
//
// Per lane and element, the direct multiply-add count is
//   old (grad3d_f + grad3d_T_f): 2 * (2 n_q n_d^3 + 3 n_q^2 n_d^2 + 3 n_q^3 n_d)
//   new (collocation)          : 2 * (n_q n_d^3 + n_q^2 n_d^2 + n_q^3 n_d + 3 n_q^4)
// (analysis/bp3_fma_counts.py checks both against the calls the code makes).
#pragma once
#include "operator_fused.hpp"
#include <vector>

namespace mfg {

// D[q*nq + j] = l_j'(x_q) for the Lagrange basis on the points x (barycentric form, exact
// for the Gauss points used here), Dt = D^T.
inline void build_colloc_D(const std::vector<double>& x, std::vector<double>& D, std::vector<double>& Dt) {
  const int n = (int)x.size();
  std::vector<double> w(n, 1.0);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < n; ++k)
      if (k != j) w[j] /= (x[j] - x[k]);
  D.assign((size_t)n * n, 0.0);
  for (int q = 0; q < n; ++q) {
    double diag = 0.0;
    for (int j = 0; j < n; ++j) {
      if (j == q) continue;
      const double d = (w[j] / w[q]) / (x[q] - x[j]);
      D[(size_t)q * n + j] = d;
      diag -= d;
    }
    D[(size_t)q * n + q] = diag;   // rows sum to zero (derivative of a constant)
  }
  // enforce the exact parity D[n-1-q][n-1-j] = -D[q][j] that the even-odd kernels assume
  for (int q = 0; q < n; ++q)
    for (int j = 0; j < n; ++j) {
      const double a = D[(size_t)q * n + j], b = D[(size_t)(n - 1 - q) * n + (n - 1 - j)];
      const double s = 0.5 * (a - b);
      D[(size_t)q * n + j] = s;
      D[(size_t)(n - 1 - q) * n + (n - 1 - j)] = -s;
    }
  Dt.assign((size_t)n * n, 0.0);
  for (int q = 0; q < n; ++q)
    for (int j = 0; j < n; ++j) Dt[(size_t)j * n + q] = D[(size_t)q * n + j];
}

// Collocation BP3 element operator. KV contracts with B / B^T (shape (n_q, n_d) / (n_d, n_q)),
// KC with D / D^T (square (n_q, n_q), derivative parity). Scratch: Qv, Gx, Gy, Gz, t1, t2 of
// n_q^3 * W doubles each.
template <int W>
inline void bp3c_elem_f(MidFn KV, MidFn KC, const double* B, const double* Bt, const double* D,
                        const double* Dt, const double* ue, double* ve, const double* qd6, double* Qv,
                        double* Gx, double* Gy, double* Gz, double* t1, double* t2, int nq, int nd) {
  interp3d_f<W>(KV, B, ue, Qv, t1, t2, nq, nd);          // Qv: [q3][q2][q1]
  KC(D, Qv, Gx, nq, nq, nq * nq, 1);                     // d/dx
  KC(D, Qv, Gy, nq, nq, nq, nq);                         // d/dy
  KC(D, Qv, Gz, nq, nq, 1, nq * nq);                     // d/dz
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
  KC(Dt, Gx, Qv, nq, nq, nq * nq, 1);                    // D^T along x
  KC(Dt, Gy, t1, nq, nq, nq, nq);                        // D^T along y
  add_into<W>(Qv, t1, (size_t)nq3);
  KC(Dt, Gz, t1, nq, nq, 1, nq * nq);                    // D^T along z
  add_into<W>(Qv, t1, (size_t)nq3);
  integ3d_f<W>(KV, Bt, Qv, ve, t1, t2, nq, nd);
}

// nominal FLOPs per element (2 per multiply-add of the direct contractions + the 3x3 metric),
// the collocation counterpart of bp3_flops_per_cell
inline double bp3c_flops_per_cell(int nq, int nd) {
  const double q = nq, d = nd;
  const double contr = 2.0 * 2.0 * (q * d * d * d + q * q * d * d + q * q * q * d + 3.0 * q * q * q * q);
  return contr + 15.0 * q * q * q + 2.0 * q * q * q;   // metric + the two D^T sums
}

} // namespace mfg
