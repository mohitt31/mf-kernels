// SPDX-License-Identifier: MIT
// mfgen/kernels/fixed.hpp - compile-time-specialised strided contractions:
// the form mf-gen will emit (one kernel per (NQ, ND) shape), hand-written here
// for both algorithms so the C1 comparison is fair:
//
//   contract_fx   <W, NQ, ND, QB, KB>          direct, QB x KB register tile
//   contract_eo_fx<W, NQ, ND, QB, KB, DERIV>   even-odd, E/O kept in registers,
//                                              pre-combine fused into the tile
//
// Even-odd kernels read the halved coefficient tables that eo_extend (eo_basis.hpp)
// appends to the basis matrix at setup; direct kernels read only the matrix.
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
// One q-block of R rows x KB spectators. Every block keeps >= MFG_MIN_CHAINS
// independent accumulator chains: a block with R*KB fewer chains (the row remainder
// NQ % QB) splits its sum over i into NA partial accumulators.
#ifndef MFG_OPAQUE
#define MFG_OPAQUE(x) __asm__("" : "+r"(x))
#endif
#ifndef MFG_FX_LOOP_MIN
#define MFG_FX_LOOP_MIN 2   // full q-blocks from which the q-block loop stays rolled
#endif
template <int W, int ND, int R, int KB>
MFG_INLINE void fx_block(const double* MFG_RESTRICT S, const double* const* up, double* const* vp, int q0, size_t is) {
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int NA = mfg_nsplit(R * KB, ND);
  T acc[NA][R][KB];
#pragma GCC unroll 16
  for (int k = 0; k < NA; ++k)
#pragma GCC unroll 16
    for (int a = 0; a < R; ++a)
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) acc[k][a][b] = V::zero();
#pragma GCC unroll 16
  for (int i = 0; i < ND; ++i) {
    T x[KB];
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) x[b] = V::load(up[b] + i * is);
#pragma GCC unroll 16
    for (int a = 0; a < R; ++a) {
      const T sv = V::bcast(S + (q0 + a) * ND + i);
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) acc[i % NA][a][b] = V::fma(sv, x[b], acc[i % NA][a][b]);
    }
  }
#pragma GCC unroll 16
  for (int a = 0; a < R; ++a)
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) {
      T r = acc[0][a][b];
#pragma GCC unroll 16
      for (int k = 1; k < NA; ++k) r = r + acc[k][a][b];
      V::store(vp[b] + (size_t)(q0 + a) * is, r);
    }
}

// UNIT = true: n_in == 1 (contracted index contiguous, e.g. the x pass), the spectator walk
// is a plain increment. Made explicit because g++ -O3 otherwise versions some kernels for a
// unit stride on its own (-fversion-loops-for-strides) and others not, depending on code shape.
template <int W, int NQ, int ND, int QB, int KB, bool UNIT>
MFG_INLINE void contract_fx_s(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                              double* MFG_RESTRICT v, int n_out, int n_in_) {
  const int n_in = UNIT ? 1 : n_in_;
  constexpr int NFULL = NQ / QB, RT = NQ % QB;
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
    // Full q-blocks in a rolled loop: unrolling across q-blocks lets the compiler keep all
    // ND*KB loaded vectors live (load CSE) and spill on AVX-512; the trip count is hidden
    // because compilers ignore '#pragma unroll 1' for short constant trip counts.
    // Fewer than MFG_FX_LOOP_MIN full blocks: straight-line (a short loop only costs control
    // and GPRs).
    if constexpr (NFULL < MFG_FX_LOOP_MIN) {
#pragma GCC unroll 16
      for (int blk = 0; blk < NFULL; ++blk) fx_block<W, ND, QB, KB>(S, up, vp, blk * QB, is);
    } else {
      int nfull = NFULL; MFG_OPAQUE(nfull);
#pragma GCC unroll 1
      for (int blk = 0; blk < nfull; ++blk) fx_block<W, ND, QB, KB>(S, up, vp, blk * QB, is);
    }
    if constexpr (RT > 0) fx_block<W, ND, RT, KB>(S, up, vp, NFULL * QB, is);   // row remainder
  }
  for (; s < n_spec; ++s) {   // spectator tail: one spectator, all NQ rows
    const double* up[1] = {u + ((size_t)w.o * ND * n_in + w.j) * W};
    double* vp[1] = {v + ((size_t)w.o * NQ * n_in + w.j) * W};
    w.advance(1);
    fx_block<W, ND, NQ, 1>(S, up, vp, 0, is);
  }
}

// --------------------------------------------------------------- even-odd
// Values (DERIV=false): S centrosymmetric.  Derivs (DERIV=true): antisymmetric.
// S must carry the halved P / M tables behind it (tiled.hpp: eo_tables, built once
// at setup by eo_extend); the recombination is then a plain add / subtract.
// One q-block of R row pairs: X and Y channels, 2*R*KB chains; a block below
// MFG_MIN_CHAINS (row-pair remainder HQ % QB) splits its sum over i into NA parts.
template <int W, int NQ, int ND, int R, int KB, bool DERIV, int NI, int NIS>
MFG_INLINE void eo_block(const double* MFG_RESTRICT CX, const double* MFG_RESTRICT CY,
                         const typename Vec<W>::T (&E)[NIS][KB], const typename Vec<W>::T (&O)[NIS][KB],
                         double* const* vp, int nkb, int q0, size_t is) {
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int HD = ND / 2, HS = ND / 2 + 1;
  constexpr bool ODDD = ND & 1;
  constexpr int NA = mfg_nsplit(2 * R * KB, NI);
  T X[NA][R][KB], Y[NA][R][KB];
#pragma GCC unroll 16
  for (int k = 0; k < NA; ++k)
#pragma GCC unroll 16
    for (int a = 0; a < R; ++a)
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) { X[k][a][b] = V::zero(); Y[k][a][b] = V::zero(); }
#pragma GCC unroll 16
  for (int i = 0; i < NI; ++i) {
    const bool midterm = ODDD && i == HD;
#pragma GCC unroll 16
    for (int a = 0; a < R; ++a) {
      if (!midterm || !DERIV) {
        const T cx = V::bcast(CX + (q0 + a) * HS + i);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) X[i % NA][a][b] = V::fma(cx, DERIV ? O[i][b] : E[i][b], X[i % NA][a][b]);
      }
      if (!midterm || DERIV) {
        const T cy = V::bcast(CY + (q0 + a) * HS + i);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) Y[i % NA][a][b] = V::fma(cy, DERIV ? E[i][b] : O[i][b], Y[i % NA][a][b]);
      }
    }
  }
#pragma GCC unroll 16
  for (int a = 0; a < R; ++a)
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) {
      if (b >= nkb) continue;
      T x = X[0][a][b], y = Y[0][a][b];
#pragma GCC unroll 16
      for (int k = 1; k < NA; ++k) { x = x + X[k][a][b]; y = y + Y[k][a][b]; }
      const int q = q0 + a;
      V::store(vp[b] + (size_t)q * is, x + y);
      V::store(vp[b] + (size_t)(NQ - 1 - q) * is, x - y);
    }
}

template <int W, int NQ, int ND, int QB, int KB, bool DERIV, bool UNIT>
MFG_INLINE void contract_eo_fx_s(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                                 double* MFG_RESTRICT v, int n_out, int n_in_) {
  const int n_in = UNIT ? 1 : n_in_;
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int HQ = NQ / 2, HD = ND / 2, MD = HD, HS = ND / 2 + 1;
  constexpr bool ODDD = ND & 1, ODDQ = NQ & 1;
  constexpr int NI = HD + (ODDD ? 1 : 0);   // mid node as an extra term (zero coefficient in the other channel)
  constexpr int HFULL = HQ / QB, RT = HQ % QB;
  const double* P = S + eo_off(NQ, ND);
  const double* M = P + HQ * HS;
  const double* CX = DERIV ? M : P;
  const double* CY = DERIV ? P : M;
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
    if constexpr (HFULL < MFG_FX_LOOP_MIN) {
#pragma GCC unroll 16
      for (int blk = 0; blk < HFULL; ++blk)
        eo_block<W, NQ, ND, QB, KB, DERIV, NI, HD + 1>(CX, CY, E, O, vp, nkb, blk * QB, is);
    } else {
      int hfull = HFULL; MFG_OPAQUE(hfull);
#pragma GCC unroll 1
      for (int blk = 0; blk < hfull; ++blk)
        eo_block<W, NQ, ND, QB, KB, DERIV, NI, HD + 1>(CX, CY, E, O, vp, nkb, blk * QB, is);
    }
    if constexpr (RT > 0)   // row-pair remainder
      eo_block<W, NQ, ND, RT, KB, DERIV, NI, HD + 1>(CX, CY, E, O, vp, nkb, HFULL * QB, is);
    if constexpr (ODDQ) {   // middle row: values use E (+ mid), derivatives use O (mid coefficient is 0)
      constexpr int NT = HD + ((ODDD && !DERIV) ? 1 : 0);
      constexpr int NA = mfg_nsplit(KB, NT);   // KB chains: split the sum over i
      T m[NA][KB];
#pragma GCC unroll 16
      for (int k = 0; k < NA; ++k)
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) m[k][b] = V::zero();
#pragma GCC unroll 16
      for (int i = 0; i < NT; ++i) {
        const T c = V::bcast(S + HQ * ND + i);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) m[i % NA][b] = V::fma(c, (DERIV || i == HD) ? (i == HD ? E[HD][b] : O[i][b]) : E[i][b], m[i % NA][b]);
      }
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) {
        if (b >= nkb) continue;
        T r = m[0][b];
#pragma GCC unroll 16
        for (int k = 1; k < NA; ++k) r = r + m[k][b];
        V::store(vp[b] + (size_t)HQ * is, r);
      }
    }
  }
}

template <int W, int NQ, int ND, int QB, int KB>
MFG_INLINE void contract_fx(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                            double* MFG_RESTRICT v, int n_out, int n_in) {
  if (n_in == 1) contract_fx_s<W, NQ, ND, QB, KB, true>(S, u, v, n_out, 1);
  else contract_fx_s<W, NQ, ND, QB, KB, false>(S, u, v, n_out, n_in);
}
template <int W, int NQ, int ND, int QB, int KB, bool DERIV>
MFG_INLINE void contract_eo_fx(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                               double* MFG_RESTRICT v, int n_out, int n_in) {
  if (n_in == 1) contract_eo_fx_s<W, NQ, ND, QB, KB, DERIV, true>(S, u, v, n_out, 1);
  else contract_eo_fx_s<W, NQ, ND, QB, KB, DERIV, false>(S, u, v, n_out, n_in);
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
