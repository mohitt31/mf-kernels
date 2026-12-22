// SPDX-License-Identifier: MIT
// mfgen/kernels/tiled.hpp - register-tiled 1D sum-factorization contraction,
// the first hand-written seed of the mf-gen schedule space.
//
// Same contraction as mfk::apply_1d_*:
//     v(q, k) = sum_i S(q, i) * u(i, k)       (cross-element: W cells per vector)
// Layout (W = SIMD width in doubles, cells interleaved in lanes):
//     u[(k * n_d + i) * W + lane],  v[(k * n_q + q) * W + lane],  S[q * n_d + i]
//
// Why this exists. The audit (mfgen/audit) shows every existing mf-kernels
// variant keeps only 1-2 independent FMA accumulator chains in its inner loop.
// With FMA latency L = 4 and P = 2 FMA ports, a loop needs A >= L*P = 8
// independent chains to reach FMA throughput; with 1-2 chains it is latency
// bound at 0.25-0.5 FMA/cycle. This kernel tiles QB quadrature rows x KB
// spectator columns, giving A = QB*KB independent accumulators, while sharing
// each u load across QB rows and each S broadcast across KB columns:
//     per i:  KB vector loads (u) + QB broadcasts (S) + QB*KB FMAs.
// Register need ~ QB*KB + KB + 1 (AVX2 R = 16, AVX-512 R = 32).
//
// BCAST selects how S is broadcast on AVX-512:
//     BCAST_REG : vbroadcastsd into a register (1 load uop, 1 register)
//     BCAST_MEM : FMA with embedded {1to8} memory broadcast (no register, but
//                 every FMA carries a load uop). This is the model's 2.5 trade-off.
#pragma once
#include <cstddef>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
  #define MFG_INLINE inline __attribute__((always_inline))
  #define MFG_RESTRICT __restrict__
#else
  #define MFG_INLINE inline
  #define MFG_RESTRICT
#endif

namespace mfg {

enum Bcast { BCAST_REG = 0, BCAST_MEM = 1 };

// ---------------------------------------------------------------- ISA traits
template <int W> struct Vec;

#if defined(__AVX2__) && defined(__FMA__)
template <> struct Vec<4> {
  using T = __m256d;
  static MFG_INLINE T zero() { return _mm256_setzero_pd(); }
  static MFG_INLINE T load(const double* p) { return _mm256_load_pd(p); }
  static MFG_INLINE void store(double* p, T x) { _mm256_store_pd(p, x); }
  static MFG_INLINE T bcast(const double* p) { return _mm256_broadcast_sd(p); }
  static MFG_INLINE T fma(T a, T b, T c) { return _mm256_fmadd_pd(a, b, c); }
  // AVX2 has no embedded broadcast; BCAST_MEM falls back to a register broadcast.
  static MFG_INLINE T fma_bmem(const double* s, T b, T c) { return _mm256_fmadd_pd(_mm256_broadcast_sd(s), b, c); }
};
#endif

#if defined(__AVX512F__)
template <> struct Vec<8> {
  using T = __m512d;
  static MFG_INLINE T zero() { return _mm512_setzero_pd(); }
  static MFG_INLINE T load(const double* p) { return _mm512_load_pd(p); }
  static MFG_INLINE void store(double* p, T x) { _mm512_store_pd(p, x); }
  static MFG_INLINE T bcast(const double* p) { return _mm512_set1_pd(*p); }
  static MFG_INLINE T fma(T a, T b, T c) { return _mm512_fmadd_pd(a, b, c); }
  // Compilers fold set1(*s) into an embedded {1to8} memory operand of the FMA.
  static MFG_INLINE T fma_bmem(const double* s, T b, T c) { return _mm512_fmadd_pd(_mm512_set1_pd(*s), b, c); }
};
#endif

// ------------------------------------------------------- generic tail kernel
// Handles any leftover (q, k) rectangle one output at a time (A = 1). Only used
// for remainders, so its latency-bound speed does not matter for full tiles.
template <int W>
MFG_INLINE void contract_tail(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                              double* MFG_RESTRICT v, int n_q, int n_d,
                              int q0, int q1, int k0, int k1) {
  using V = Vec<W>;
  for (int k = k0; k < k1; ++k)
    for (int q = q0; q < q1; ++q) {
      typename V::T acc = V::zero();
      for (int i = 0; i < n_d; ++i)
        acc = V::fma(V::bcast(S + q * n_d + i), V::load(u + ((size_t)k * n_d + i) * W), acc);
      V::store(v + ((size_t)k * n_q + q) * W, acc);
    }
}

// ------------------------------------------------------------- tiled kernel
template <int W, int QB, int KB, int BC = BCAST_REG>
MFG_INLINE void contract_tiled(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                               double* MFG_RESTRICT v, int n_q, int n_d, int n_spec) {
  using V = Vec<W>;
  using T = typename V::T;
  const int qfull = (n_q / QB) * QB;
  const int kfull = (n_spec / KB) * KB;
  for (int k = 0; k < kfull; k += KB) {
    for (int q = 0; q < qfull; q += QB) {
      T acc[QB][KB];
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) acc[a][b] = V::zero();
      for (int i = 0; i < n_d; ++i) {
        T ub[KB];
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) ub[b] = V::load(u + ((size_t)(k + b) * n_d + i) * W);
#pragma GCC unroll 16
        for (int a = 0; a < QB; ++a) {
          const double* s = S + (q + a) * n_d + i;
          if constexpr (BC == BCAST_MEM) {
#pragma GCC unroll 16
            for (int b = 0; b < KB; ++b) acc[a][b] = V::fma_bmem(s, ub[b], acc[a][b]);
          } else {
            const T sv = V::bcast(s);
#pragma GCC unroll 16
            for (int b = 0; b < KB; ++b) acc[a][b] = V::fma(sv, ub[b], acc[a][b]);
          }
        }
      }
#pragma GCC unroll 16
      for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) V::store(v + ((size_t)(k + b) * n_q + q + a) * W, acc[a][b]);
    }
    if (qfull < n_q) contract_tail<W>(S, u, v, n_q, n_d, qfull, n_q, k, k + KB);
  }
  if (kfull < n_spec) contract_tail<W>(S, u, v, n_q, n_d, 0, n_q, kfull, n_spec);
}

// Scalar reference for any W (lanes are independent cells).
template <int W>
inline void contract_ref(const double* S, const double* u, double* v, int n_q, int n_d, int n_spec) {
  for (int k = 0; k < n_spec; ++k)
    for (int q = 0; q < n_q; ++q)
      for (int l = 0; l < W; ++l) {
        double acc = 0.0;
        for (int i = 0; i < n_d; ++i) acc += S[q * n_d + i] * u[((size_t)k * n_d + i) * W + l];
        v[((size_t)k * n_q + q) * W + l] = acc;
      }
}

inline double contract_flops(int W, int n_q, int n_d, int n_spec) {
  return 2.0 * n_q * n_d * (double)n_spec * W;
}

} // namespace mfg
