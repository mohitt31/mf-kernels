// SPDX-License-Identifier: MIT
// mfgen/kernels/fixed.hpp - compile-time-specialised strided contractions:
// the form mf-gen will emit (one kernel per (NQ, ND) shape), hand-written here
// for both algorithms so the C1 comparison is fair:
//
//   contract_fx   <W, NQ, ND, QB, KB>          direct, QB x KB register tile
//   contract_eo_fx<W, NQ, ND, QB, KB, DERIV>   even-odd, E/O kept in registers,
//                                              pre-combine fused into the tile
//
// Same layout as contract_mid (tiled.hpp):
//   v[((o*NQ + q)*n_in + j)*W + l] = sum_i S[q*ND + i] * u[((o*ND + i)*n_in + j)*W + l]
// Spectators s = o*n_in + j are walked incrementally (no division per tile),
// which removes the low-p overhead of contract_mid.
#pragma once
#include "tiled.hpp"

namespace mfg {

// incremental (o, j) walker for flattened spectators
struct SpecWalk {
  int o = 0, j = 0, n_in;
  explicit SpecWalk(int nin) : n_in(nin) {}
  MFG_INLINE void advance(int k) { j += k; while (j >= n_in) { j -= n_in; ++o; } }
};

// ----------------------------------------------------------------- direct
template <int W, int NQ, int ND, int QB, int KB>
MFG_INLINE void contract_fx(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                            double* MFG_RESTRICT v, int n_out, int n_in) {
  using V = Vec<W>;
  using T = typename V::T;
  const size_t is = (size_t)n_in * W;
  const int n_spec = n_out * n_in;
  SpecWalk w(n_in);
  int s = 0;
  for (; s + KB <= n_spec; s += KB) {
    const double* up[KB];
    double* vp[KB];
    SpecWalk t = w;
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) {
      up[b] = u + ((size_t)t.o * ND * n_in + t.j) * W;
      vp[b] = v + ((size_t)t.o * NQ * n_in + t.j) * W;
      t.advance(1);
    }
    w = t;
    // NOT unrolled on purpose: unrolling across q-blocks lets the compiler keep all
    // ND*KB loaded vectors live (load CSE) -> massive spills on AVX-512 (audit: 229).
#pragma GCC unroll 1
    for (int q0 = 0; q0 < NQ; q0 += QB) {
      constexpr int dummy = 0; (void)dummy;
      const int nqb = (q0 + QB <= NQ) ? QB : NQ - q0;   // constant-folded after unrolling
      T acc[QB][KB];
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) acc[a][b] = V::zero();
#pragma GCC unroll 16
      for (int i = 0; i < ND; ++i) {
        T x[KB];
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) x[b] = V::load(up[b] + i * is);
#pragma GCC unroll 16
        for (int a = 0; a < QB; ++a)
          if (a < nqb) {
            const T sv = V::bcast(S + (q0 + a) * ND + i);
#pragma GCC unroll 16
            for (int b = 0; b < KB; ++b) acc[a][b] = V::fma(sv, x[b], acc[a][b]);
          }
      }
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
        if (a < nqb)
#pragma GCC unroll 16
          for (int b = 0; b < KB; ++b) V::store(vp[b] + (size_t)(q0 + a) * is, acc[a][b]);
    }
  }
  for (; s < n_spec; ++s) {   // spectator tail, one at a time, all rows (A = NQ chains)
    const double* up = u + ((size_t)w.o * ND * n_in + w.j) * W;
    double* vp = v + ((size_t)w.o * NQ * n_in + w.j) * W;
    w.advance(1);
    T acc[NQ];
#pragma GCC unroll 16
    for (int q = 0; q < NQ; ++q) acc[q] = V::zero();
#pragma GCC unroll 16
    for (int i = 0; i < ND; ++i) {
      const T x = V::load(up + i * is);
#pragma GCC unroll 16
      for (int q = 0; q < NQ; ++q) acc[q] = V::fma(V::bcast(S + q * ND + i), x, acc[q]);
    }
#pragma GCC unroll 16
    for (int q = 0; q < NQ; ++q) V::store(vp + (size_t)q * is, acc[q]);
  }
}

// --------------------------------------------------------------- even-odd
// Values (DERIV=false): S centrosymmetric.  Derivs (DERIV=true): antisymmetric.
// Coefficients are taken from S on the fly as broadcasts of (S[q][i] +- S[q][ND-1-i]);
// to avoid scalar adds in the hot loop the caller passes S; we precompute the
// HQ x HD coefficient blocks once per call into a small aligned table.
template <int W, int NQ, int ND, int QB, int KB, bool DERIV>
MFG_INLINE void contract_eo_fx(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                               double* MFG_RESTRICT v, int n_out, int n_in) {
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int HQ = NQ / 2, HD = ND / 2, MD = HD;
  constexpr bool ODDD = ND & 1, ODDQ = NQ & 1;
  alignas(64) double CX[HQ > 0 ? HQ : 1][HD + 1], CY[HQ > 0 ? HQ : 1][HD + 1];
  for (int q = 0; q < HQ; ++q) {
    for (int i = 0; i < HD; ++i) {
      const double p = S[q * ND + i] + S[q * ND + ND - 1 - i];
      const double m = S[q * ND + i] - S[q * ND + ND - 1 - i];
      CX[q][i] = DERIV ? m : p;
      CY[q][i] = DERIV ? p : m;
    }
    const double mid = ODDD ? 2.0 * S[q * ND + MD] : 0.0;
    CX[q][HD] = DERIV ? 0.0 : mid;   // mid node joins X for values,
    CY[q][HD] = DERIV ? mid : 0.0;   // Y for derivatives
  }
  const T half = V::bcast_val(0.5);
  const size_t is = (size_t)n_in * W;
  const int n_spec = n_out * n_in;
  SpecWalk w(n_in);
  for (int s = 0; s < n_spec; s += KB) {
    const int nkb = (s + KB <= n_spec) ? KB : n_spec - s;
    const double* up[KB];
    double* vp[KB];
    for (int b = 0; b < KB; ++b) {
      const int bb = b < nkb ? b : nkb - 1;           // clamp: duplicate last spectator in a tail
      SpecWalk t = w; t.advance(bb);
      up[b] = u + ((size_t)t.o * ND * n_in + t.j) * W;
      vp[b] = v + ((size_t)t.o * NQ * n_in + t.j) * W;
    }
    w.advance(nkb);
    // pre-combine straight into registers
    T E[HD + 1][KB], O[HD + 1][KB];
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) {
#pragma GCC unroll 16
      for (int i = 0; i < HD; ++i) {
        const T a = V::load(up[b] + i * is), c = V::load(up[b] + (ND - 1 - i) * is);
        E[i][b] = a + c;
        O[i][b] = a - c;
      }
      if constexpr (ODDD) { E[HD][b] = V::load(up[b] + MD * is); O[HD][b] = E[HD][b]; }
    }
    constexpr int NI = HD + (ODDD ? 1 : 0);   // mid node as an extra term (zero coefficient in the other channel)
#pragma GCC unroll 1
    for (int q0 = 0; q0 < HQ; q0 += QB) {
      const int nqb = (q0 + QB <= HQ) ? QB : HQ - q0;
      T X[QB][KB], Y[QB][KB];
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) { X[a][b] = V::zero(); Y[a][b] = V::zero(); }
#pragma GCC unroll 16
      for (int i = 0; i < NI; ++i) {
        const bool midterm = ODDD && i == HD;
#pragma GCC unroll 16
        for (int a = 0; a < QB; ++a)
          if (a < nqb) {
            if (!midterm || !DERIV) {
              const T cx = V::bcast(&CX[q0 + a][i]);
#pragma GCC unroll 16
              for (int b = 0; b < KB; ++b) X[a][b] = V::fma(cx, DERIV ? O[i][b] : E[i][b], X[a][b]);
            }
            if (!midterm || DERIV) {
              const T cy = V::bcast(&CY[q0 + a][i]);
#pragma GCC unroll 16
              for (int b = 0; b < KB; ++b) Y[a][b] = V::fma(cy, DERIV ? E[i][b] : O[i][b], Y[a][b]);
            }
          }
      }
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
        if (a < nqb)
#pragma GCC unroll 16
          for (int b = 0; b < KB; ++b) {
            if (b >= nkb) continue;
            const int q = q0 + a;
            V::store(vp[b] + (size_t)q * is, (X[a][b] + Y[a][b]) * half);
            V::store(vp[b] + (size_t)(NQ - 1 - q) * is, (X[a][b] - Y[a][b]) * half);
          }
    }
    if constexpr (ODDQ) {   // middle row: values use E (+ mid), derivatives use O (mid coefficient is 0)
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) {
        if (b >= nkb) continue;
        T acc = V::zero();
#pragma GCC unroll 16
        for (int i = 0; i < HD; ++i) acc = V::fma(V::bcast(S + HQ * ND + i), DERIV ? O[i][b] : E[i][b], acc);
        if constexpr (ODDD && !DERIV) acc = V::fma(V::bcast(S + HQ * ND + MD), E[HD][b], acc);
        V::store(vp[b] + (size_t)HQ * is, acc);
      }
    }
  }
}

// ------------------------------------------------------------- dispatch
// MidFn-compatible wrappers: (S, u, v, n_rows_out, n_contract, n_out, n_in).
// Shapes covered: CEED BPs, p = 1..8 -> (NQ, ND) in {(p+2, p+1), (p+1, p+2)}, plus the square
// (p+2, p+2) collocation-derivative passes of BP3 (colloc.hpp).
template <int W, int QB, int KB, int NQ, int ND>
void fx_entry(const double* S, const double* u, double* v, int, int, int no, int ni) {
  contract_fx<W, NQ, ND, QB, KB>(S, u, v, no, ni);
}
template <int W, int QB, int KB, bool DERIV, int NQ, int ND>
void eo_entry(const double* S, const double* u, double* v, int, int, int no, int ni) {
  contract_eo_fx<W, NQ, ND, QB, KB, DERIV>(S, u, v, no, ni);
}

#define MFG_SHAPES(X)                                                                  \
  X(3, 2) X(2, 3) X(4, 3) X(3, 4) X(5, 4) X(4, 5) X(6, 5) X(5, 6) X(7, 6) X(6, 7)       \
  X(8, 7) X(7, 8) X(9, 8) X(8, 9) X(10, 9) X(9, 10)                                   \
  X(3, 3) X(4, 4) X(5, 5) X(6, 6) X(7, 7) X(8, 8) X(9, 9) X(10, 10)

template <int W, int QB, int KB>
inline MidFn fx_for(int nq, int nd) {
#define X(a, b) if (nq == a && nd == b) return &fx_entry<W, QB, KB, a, b>;
  MFG_SHAPES(X)
#undef X
  return nullptr;
}
template <int W, int QB, int KB, bool DERIV>
inline MidFn eo_for(int nq, int nd) {
#define X(a, b) if (nq == a && nd == b) return &eo_entry<W, QB, KB, DERIV, a, b>;
  MFG_SHAPES(X)
#undef X
  return nullptr;
}

// Runtime-shape front ends usable as MidFn: look up the specialised kernel each
// call (a handful of compares, negligible next to the contraction).
template <int W, int QB, int KB>
void fx_any(const double* S, const double* u, double* v, int nq, int nd, int no, int ni) {
  MidFn f = fx_for<W, QB, KB>(nq, nd);
  if (f) f(S, u, v, nq, nd, no, ni); else contract_mid<W, QB, KB>(S, u, v, nq, nd, no, ni);
}
template <int W, int QB, int KB, bool DERIV>
void eo_any(const double* S, const double* u, double* v, int nq, int nd, int no, int ni) {
  MidFn f = eo_for<W, QB, KB, DERIV>(nq, nd);
  if (f) f(S, u, v, nq, nd, no, ni); else contract_mid_eo<W, QB, KB, DERIV>(S, u, v, nq, nd, no, ni);
}

} // namespace mfg
