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
// MFG_UNALIGNED switches the AVX2 / AVX-512 loads and stores to the unaligned forms (for
// callers whose arrays are only malloc-aligned, e.g. libCEED work vectors).
//
// BCAST selects how S is broadcast on AVX-512:
//     BCAST_REG : vbroadcastsd into a register (1 load uop, 1 register)
//     BCAST_MEM : FMA with embedded {1to8} memory broadcast (no register, but
//                 every FMA carries a load uop). This is the model's 2.5 trade-off.
#pragma once
#include <stddef.h>   // C header: available for cross targets without libstdc++
#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
  #include <arm_neon.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define MFG_INLINE inline __attribute__((always_inline))
  #define MFG_RESTRICT __restrict__
#else
  #define MFG_INLINE inline
  #define MFG_RESTRICT
#endif

namespace mfg {

// -----------------------------------------------------------------------------
// Even-odd coefficient tables, built ONCE per basis matrix at setup (eo_tables /
// eo_extend in eo_basis.hpp), never per kernel call. A basis matrix S (rows x
// cols, row-major) handed to an even-odd kernel is followed, at eo_off(rows, cols),
// by two (rows/2) x (cols/2 + 1) tables
//     P[h][i] = (S[h][i] + S[h][cols-1-i]) / 2,   M[h][i] = (S[h][i] - S[h][cols-1-i]) / 2,
//     P[h][cols/2] = M[h][cols/2] = S[h][cols/2]   (odd cols: the middle node),
// so the recombination v[h] = X + Y, v[rows-1-h] = X - Y needs no scaling.
// Values use (X, Y) = (P.E, M.O); derivatives use (X, Y) = (M.O, P.E). Direct
// kernels read only S and ignore the tables.
MFG_INLINE constexpr int eo_off(int rows, int cols) { return (rows * cols + 7) & ~7; }
MFG_INLINE constexpr int eo_hstride(int cols) { return cols / 2 + 1; }
MFG_INLINE constexpr int eo_ext_size(int rows, int cols) { return eo_off(rows, cols) + 2 * (rows / 2) * eo_hstride(cols); }
inline void eo_tables(const double* S, int rows, int cols, double* dst) {
  const int hq = rows / 2, hd = cols / 2, hs = eo_hstride(cols);
  double* P = dst;
  double* M = dst + hq * hs;
  for (int h = 0; h < hq; ++h) {
    for (int i = 0; i < hd; ++i) {
      P[h * hs + i] = 0.5 * (S[h * cols + i] + S[h * cols + cols - 1 - i]);
      M[h * hs + i] = 0.5 * (S[h * cols + i] - S[h * cols + cols - 1 - i]);
    }
    const double mid = (cols & 1) ? S[h * cols + hd] : 0.0;
    P[h * hs + hd] = mid;
    M[h * hs + hd] = mid;
  }
}

// Minimum independent accumulator chains a tile must keep to reach FMA throughput:
// FMA latency x FMA ports (4 x 2 on Skylake-SP, Golden Cove and Zen 3). Tiles with
// fewer chains (row remainders, the odd middle row) split their sum over i into
// ceil(MFG_MIN_CHAINS / chains) partial accumulators.
#ifndef MFG_MIN_CHAINS
#define MFG_MIN_CHAINS 8
#endif
MFG_INLINE constexpr int mfg_nsplit(int chains, int terms) {
  const int n = chains >= MFG_MIN_CHAINS ? 1 : (MFG_MIN_CHAINS + chains - 1) / chains;
  return n < terms ? (n > 0 ? n : 1) : (terms > 0 ? terms : 1);
}

enum Bcast { BCAST_REG = 0, BCAST_MEM = 1 };

// strided contraction entry point: (S, u, v, n_rows_out, n_contract, n_out, n_in)
using MidFn = void (*)(const double*, const double*, double*, int, int, int, int);

// ---------------------------------------------------------------- ISA traits
template <int W> struct Vec;

#if defined(__AVX2__) && defined(__FMA__)
template <> struct Vec<4> {
  using T = __m256d;
  static MFG_INLINE T zero() { return _mm256_setzero_pd(); }
  static MFG_INLINE T load(const double* p) {
#if defined(MFG_UNALIGNED)
    return _mm256_loadu_pd(p);
#else
    return _mm256_load_pd(p);
#endif
  }
  static MFG_INLINE void store(double* p, T x) {
#if defined(MFG_UNALIGNED)
    _mm256_storeu_pd(p, x);
#else
    _mm256_store_pd(p, x);
#endif
  }
  static MFG_INLINE T bcast(const double* p) { return _mm256_broadcast_sd(p); }
  static MFG_INLINE T fma(T a, T b, T c) { return _mm256_fmadd_pd(a, b, c); }
  // AVX2 has no embedded broadcast; BCAST_MEM falls back to a register broadcast.
  static MFG_INLINE T fma_bmem(const double* s, T b, T c) { return _mm256_fmadd_pd(_mm256_broadcast_sd(s), b, c); }
  static MFG_INLINE T bcast_val(double x) { return _mm256_set1_pd(x); }
};
#endif

#if defined(__AVX512F__)
template <> struct Vec<8> {
  using T = __m512d;
  static MFG_INLINE T zero() { return _mm512_setzero_pd(); }
  static MFG_INLINE T load(const double* p) {
#if defined(MFG_UNALIGNED)
    return _mm512_loadu_pd(p);
#else
    return _mm512_load_pd(p);
#endif
  }
  static MFG_INLINE void store(double* p, T x) {
#if defined(MFG_UNALIGNED)
    _mm512_storeu_pd(p, x);
#else
    _mm512_store_pd(p, x);
#endif
  }
  static MFG_INLINE T bcast(const double* p) { return _mm512_set1_pd(*p); }
  static MFG_INLINE T fma(T a, T b, T c) { return _mm512_fmadd_pd(a, b, c); }
  // Compilers fold set1(*s) into an embedded {1to8} memory operand of the FMA.
  static MFG_INLINE T fma_bmem(const double* s, T b, T c) { return _mm512_fmadd_pd(_mm512_set1_pd(*s), b, c); }
  static MFG_INLINE T bcast_val(double x) { return _mm512_set1_pd(x); }
};
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
// NEON: 2 doubles per 128-bit register, 32 architectural vector registers.
// fma(a, b, c) = c + a*b -> vfmaq_f64(c, a, b). Broadcast via vld1q_dup_f64 (load-replicate).
template <> struct Vec<2> {
  using T = float64x2_t;
  static MFG_INLINE T zero() { return vdupq_n_f64(0.0); }
  static MFG_INLINE T load(const double* p) { return vld1q_f64(p); }
  static MFG_INLINE void store(double* p, T x) { vst1q_f64(p, x); }
  static MFG_INLINE T bcast(const double* p) { return vld1q_dup_f64(p); }
  static MFG_INLINE T fma(T a, T b, T c) { return vfmaq_f64(c, a, b); }
  static MFG_INLINE T fma_bmem(const double* s, T b, T c) { return vfmaq_f64(c, vld1q_dup_f64(s), b); }
  static MFG_INLINE T bcast_val(double x) { return vdupq_n_f64(x); }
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

// =============================================================================
// Strided ("middle-index") contraction: the transpose-free building block.
//
//   v[((o*n_q + q)*n_in + j)*W + l] = sum_i S[q*n_d + i] * u[((o*n_d + i)*n_in + j)*W + l]
//
// One kernel covers all three sum-factorization passes on a tensor stored with
// x fastest, with NO memory transposes in between:
//   pass x : n_out = (#y)*(#z), n_in = 1
//   pass y : n_out = #z,         n_in = #x
//   pass z : n_out = 1,          n_in = (#x)*(#y)
// The old 1D kernels are the special case n_in = 1 (k = o).
//
// Tiling: QB output rows x KB consecutive spectators s = o*n_in + j. Each
// spectator in a tile gets its own base pointer, so tiles may cross o boundaries
// and any n_in works. Tails keep QB (spectator tail) or KB (row tail) chains
// instead of falling back to a single chain.
// =============================================================================
template <int W>
MFG_INLINE size_t in_base(int s, int n_d, int n_in) {
  const int o = s / n_in, j = s - o * n_in;
  return ((size_t)o * n_d * n_in + j) * W;
}

template <int W, int QB, int KB>
MFG_INLINE void mid_block(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                          double* MFG_RESTRICT v, int n_q, int n_d, int n_in,
                          int q0, int nqb, int s0, int nkb) {
  // generic block of nqb (<= QB) rows x nkb (<= KB) spectators; nqb, nkb are
  // compile-time in the hot path (full tiles) and runtime only in tails.
  using V = Vec<W>;
  using T = typename V::T;
  const size_t istride = (size_t)n_in * W;
  size_t ub[KB], vb[KB];
  for (int b = 0; b < nkb; ++b) {
    const int s = s0 + b, o = s / n_in, j = s - o * n_in;
    ub[b] = ((size_t)o * n_d * n_in + j) * W;
    vb[b] = ((size_t)o * n_q * n_in + j) * W;
  }
  T acc[QB][KB];
  for (int a = 0; a < nqb; ++a)
    for (int b = 0; b < nkb; ++b) acc[a][b] = V::zero();
  for (int i = 0; i < n_d; ++i) {
    T x[KB];
    for (int b = 0; b < nkb; ++b) x[b] = V::load(u + ub[b] + i * istride);
    for (int a = 0; a < nqb; ++a) {
      const T sv = V::bcast(S + (q0 + a) * n_d + i);
      for (int b = 0; b < nkb; ++b) acc[a][b] = V::fma(sv, x[b], acc[a][b]);
    }
  }
  for (int a = 0; a < nqb; ++a)
    for (int b = 0; b < nkb; ++b) V::store(v + vb[b] + (size_t)(q0 + a) * istride, acc[a][b]);
}

template <int W, int QB, int KB>
MFG_INLINE void mid_tile_full(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                              double* MFG_RESTRICT v, int n_q, int n_d, int n_in, int q0, int s0) {
  using V = Vec<W>;
  using T = typename V::T;
  const size_t istride = (size_t)n_in * W;
  const double* up[KB];
  double* vp[KB];
#pragma GCC unroll 16
  for (int b = 0; b < KB; ++b) {
    const int s = s0 + b, o = s / n_in, j = s - o * n_in;
    up[b] = u + ((size_t)o * n_d * n_in + j) * W;
    vp[b] = v + ((size_t)o * n_q * n_in + j) * W + (size_t)q0 * istride;
  }
  T acc[QB][KB];
#pragma GCC unroll 16
  for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) acc[a][b] = V::zero();
  const double* Sq = S + q0 * n_d;
  for (int i = 0; i < n_d; ++i) {
    T x[KB];
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) x[b] = V::load(up[b] + i * istride);
#pragma GCC unroll 16
    for (int a = 0; a < QB; ++a) {
      const T sv = V::bcast(Sq + a * n_d + i);
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b) acc[a][b] = V::fma(sv, x[b], acc[a][b]);
    }
  }
#pragma GCC unroll 16
  for (int a = 0; a < QB; ++a)
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b) V::store(vp[b] + a * istride, acc[a][b]);
}

template <int W, int QB, int KB>
MFG_INLINE void contract_mid(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                             double* MFG_RESTRICT v, int n_q, int n_d, int n_out, int n_in) {
  const int n_spec = n_out * n_in;
  const int qfull = (n_q / QB) * QB, kfull = (n_spec / KB) * KB;
  for (int s = 0; s < kfull; s += KB) {
    for (int q = 0; q < qfull; q += QB) mid_tile_full<W, QB, KB>(S, u, v, n_q, n_d, n_in, q, s);
    if (qfull < n_q) mid_block<W, QB, KB>(S, u, v, n_q, n_d, n_in, qfull, n_q - qfull, s, KB);
  }
  if (kfull < n_spec)
    for (int q = 0; q < n_q; q += QB)
      mid_block<W, QB, KB>(S, u, v, n_q, n_d, n_in, q, (q + QB <= n_q) ? QB : n_q - q, kfull, n_spec - kfull);
}

// =============================================================================
// Tiled even-odd (symmetry) contraction, same strided layout.
//
// Values  : S[n_q-1-q][n_d-1-i] =  S[q][i]     (DERIV = false)
// Derivs  : S[n_q-1-q][n_d-1-i] = -S[q][i]     (DERIV = true)
// E_i = u_i + u_{n_d-1-i}, O_i = u_i - u_{n_d-1-i} (i < n_d/2), mid node u_md if n_d odd.
// Two channels X (-> v[q] + v[mirror]) and Y (-> v[q] - v[mirror]):
//   values: X = sum P*E + S[q][md] u_md,  Y = sum M*O     (P, M: halved tables, eo_tables)
//   derivs: X = sum M*O,                  Y = sum P*E + S[q][md] u_md
//   v[q] = X + Y,  v[n_q-1-q] = X - Y
// FMAs per output pair: ~n_d instead of 2*n_d. Tile: QB row-pairs x KB
// spectators, two accumulators each -> A = 2*QB*KB chains, so it is compared
// with the direct kernel at EQUAL independent chains (the fair C1 setting).
// The E/O pre-combination lives in a small L1 scratch (adds, no shuffles:
// cross-element layout never needs permutes).
// =============================================================================
template <int W, int QB, int KB, bool DERIV>
MFG_INLINE void contract_mid_eo(const double* MFG_RESTRICT S, const double* MFG_RESTRICT u,
                                double* MFG_RESTRICT v, int n_q, int n_d, int n_out, int n_in) {
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int MAXH = 16;
  const int hq = n_q / 2, hd = n_d / 2, md = hd;
  const bool oddd = n_d & 1, oddq = n_q & 1;
  // coefficient tables: built once at setup (eo_tables), read from behind S
  const int hs = eo_hstride(n_d);
  const double* Sp = S + eo_off(n_q, n_d);
  const double* Sm = Sp + hq * hs;
  const double* CX = DERIV ? Sm : Sp;   // channel X coefficients
  const double* CY = DERIV ? Sp : Sm;
  const size_t istride = (size_t)n_in * W;
  const int n_spec = n_out * n_in;
  alignas(64) double Eb[KB][MAXH][W], Ob[KB][MAXH][W], Mb[KB][W];

  for (int s0 = 0; s0 < n_spec; s0 += KB) {
    const int nkb = (s0 + KB <= n_spec) ? KB : n_spec - s0;
    const double* up[KB];
    double* vp[KB];
    for (int b = 0; b < nkb; ++b) {
      const int s = s0 + b, o = s / n_in, j = s - o * n_in;
      up[b] = u + ((size_t)o * n_d * n_in + j) * W;
      vp[b] = v + ((size_t)o * n_q * n_in + j) * W;
    }
    // pre-combine
    for (int b = 0; b < nkb; ++b) {
      for (int i = 0; i < hd; ++i) {
        const T a = V::load(up[b] + i * istride), c = V::load(up[b] + (n_d - 1 - i) * istride);
        V::store(Eb[b][i], a + c);
        V::store(Ob[b][i], a - c);
      }
      if (oddd) V::store(Mb[b], V::load(up[b] + md * istride));
    }
    const double (*XB)[MAXH][W] = DERIV ? Ob : Eb;   // channel X input
    const double (*YB)[MAXH][W] = DERIV ? Eb : Ob;
    // row pairs
    for (int q0 = 0; q0 < hq; q0 += QB) {
      const int nqb = (q0 + QB <= hq) ? QB : hq - q0;
      T X[QB][KB], Y[QB][KB];
      for (int a = 0; a < nqb; ++a)
        for (int b = 0; b < nkb; ++b) { X[a][b] = V::zero(); Y[a][b] = V::zero(); }
      if (nqb == QB && nkb == KB) {
        for (int i = 0; i < hd; ++i) {
          T xb[KB], yb[KB];
#pragma GCC unroll 16
          for (int b = 0; b < KB; ++b) { xb[b] = V::load(XB[b][i]); yb[b] = V::load(YB[b][i]); }
#pragma GCC unroll 16
          for (int a = 0; a < QB; ++a) {
            const T cx = V::bcast(CX + (q0 + a) * hs + i), cy = V::bcast(CY + (q0 + a) * hs + i);
#pragma GCC unroll 16
            for (int b = 0; b < KB; ++b) { X[a][b] = V::fma(cx, xb[b], X[a][b]); Y[a][b] = V::fma(cy, yb[b], Y[a][b]); }
          }
        }
      } else {
        for (int i = 0; i < hd; ++i)
          for (int a = 0; a < nqb; ++a) {
            const T cx = V::bcast(CX + (q0 + a) * hs + i), cy = V::bcast(CY + (q0 + a) * hs + i);
            for (int b = 0; b < nkb; ++b) {
              X[a][b] = V::fma(cx, V::load(XB[b][i]), X[a][b]);
              Y[a][b] = V::fma(cy, V::load(YB[b][i]), Y[a][b]);
            }
          }
      }
      if (oddd)   // mid node goes to X for values, Y for derivatives
        for (int a = 0; a < nqb; ++a) {
          const T c = V::bcast(Sp + (q0 + a) * hs + hd);   // = S[q][md]
          for (int b = 0; b < nkb; ++b) {
            if (DERIV) Y[a][b] = V::fma(c, V::load(Mb[b]), Y[a][b]);
            else       X[a][b] = V::fma(c, V::load(Mb[b]), X[a][b]);
          }
        }
      for (int a = 0; a < nqb; ++a)
        for (int b = 0; b < nkb; ++b) {
          const int q = q0 + a;
          V::store(vp[b] + (size_t)q * istride, X[a][b] + Y[a][b]);
          V::store(vp[b] + (size_t)(n_q - 1 - q) * istride, X[a][b] - Y[a][b]);
        }
    }
    if (oddq) {   // middle quadrature row: values use E (+mid), derivs use O
      for (int b = 0; b < nkb; ++b) {
        T acc = V::zero();
        for (int i = 0; i < hd; ++i)
          acc = V::fma(V::bcast(S + hq * n_d + i), V::load(DERIV ? Ob[b][i] : Eb[b][i]), acc);
        if (oddd && !DERIV) acc = V::fma(V::bcast(S + hq * n_d + md), V::load(Mb[b]), acc);
        V::store(vp[b] + (size_t)hq * istride, acc);
      }
    }
  }
}

// 1D-layout convenience wrappers (n_in = 1), signature-compatible with mfk::Apply1DFn
template <int W, int QB, int KB>
MFG_INLINE void contract_tiled2(const double* S, const double* u, double* v, int n_q, int n_d, int n_spec) {
  contract_mid<W, QB, KB>(S, u, v, n_q, n_d, n_spec, 1);
}
template <int W, int QB, int KB, bool DERIV>
MFG_INLINE void contract_eo_tiled(const double* S, const double* u, double* v, int n_q, int n_d, int n_spec) {
  contract_mid_eo<W, QB, KB, DERIV>(S, u, v, n_q, n_d, n_spec, 1);
}

// Strided scalar reference
template <int W>
inline void contract_mid_ref(const double* S, const double* u, double* v, int n_q, int n_d, int n_out, int n_in) {
  for (int o = 0; o < n_out; ++o)
    for (int q = 0; q < n_q; ++q)
      for (int j = 0; j < n_in; ++j)
        for (int l = 0; l < W; ++l) {
          double acc = 0.0;
          for (int i = 0; i < n_d; ++i) acc += S[q * n_d + i] * u[(((size_t)o * n_d + i) * n_in + j) * W + l];
          v[(((size_t)o * n_q + q) * n_in + j) * W + l] = acc;
        }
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
