// SPDX-License-Identifier: MIT
// mfgen/kernels/within.hpp - WITHIN-element layout, contraction along the
// contiguous (x) axis: the place where Claim C1's port trade-off appears.
//
// Layout: one element, x fastest, x padded to a multiple of W:
//   u[line][NDP]  (NDP = ceil(ND/W)*W, zero padded),  line = (i2, i3) flattened
//   v[line][NQP]  (NQP = ceil(NQ/W)*W)
//   ST[i][NQP]    transposed, zero-padded 1D matrix (column i of S as vectors over q)
// Output vectors run over q (x of the output), so
//   v[line][q-block] = sum_i  u[line][i] * ST[i][q-block]
// needs u[line][i] broadcast to all lanes. Two ways:
//   BCAST : broadcast straight from memory (vbroadcastsd): one LOAD uop per (line, i)
//   PERM  : load the line once as NDP/W vectors, then lane-broadcast in registers
//           with vpermpd: one SHUFFLE uop per (line, i), no extra loads
// Skylake-SP model (blueprint 2.3): AVX-512 shuffles run on p5 = 2nd FMA unit,
// AVX2 shuffles on p5 with FMAs on p0/p1. So PERM should cost FMA throughput on
// AVX-512 but be ~free on AVX2, while BCAST costs load slots on both.
// Tile: KB lines x NQB q-vectors -> A = KB*NQB accumulator chains.
#pragma once
#include "tiled.hpp"
#include <type_traits>

namespace mfg {

enum XMode { X_BCAST = 0, X_PERM = 1 };

template <int W> struct LaneBcast;
#if defined(__AVX2__)
// The permute is emitted through inline asm on purpose: with intrinsics both g++
// and clang see that the vector came from memory and turn "load + lane broadcast"
// back into a broadcast-from-memory (audit: zero vpermpd emitted), which silently
// removes the trade-off this kernel exists to measure. mf-gen will need the same
// control over instruction selection.
template <> struct LaneBcast<4> {
  template <int LANE> static MFG_INLINE __m256d get(__m256d v) {
    __m256d r;
    asm("vpermpd {%[imm], %[src], %[dst]|%[dst], %[src], %[imm]}" : [dst] "=x"(r) : [src] "x"(v), [imm] "i"(LANE * 0x55));
    return r;                                               // vpermpd ymm, ymm, imm8 (port 5)
  }
};
#endif
#if defined(__AVX512F__)
template <> struct LaneBcast<8> {
  template <int LANE> static MFG_INLINE __m512d get(__m512d v) {
    const __m512i idx = _mm512_set1_epi64(LANE);
    __m512d r;
    // {AT&T|Intel} alternatives so the file also builds with -masm=intel (the audit does)
    asm("vpermpd {%[tab], %[idx], %[dst]|%[dst], %[idx], %[tab]}" : [dst] "=v"(r) : [idx] "v"(idx), [tab] "v"(v));
    return r;                                                   // vpermpd zmm, zmm, zmm (port 5)
  }
};
#endif

template <int N, int W> constexpr int padw() { return ((N + W - 1) / W) * W; }

// compile-time loop helper so lane indices are template constants
template <int I, int N, class F> MFG_INLINE void static_for(F&& f) {
  if constexpr (I < N) { f(std::integral_constant<int, I>{}); static_for<I + 1, N>(f); }
}

template <int W, int NQ, int ND, int KB, int MODE>
MFG_INLINE void passx_within(const double* MFG_RESTRICT ST, const double* MFG_RESTRICT u,
                             double* MFG_RESTRICT v, int n_lines) {
  using V = Vec<W>;
  using T = typename V::T;
  constexpr int NDP = padw<ND, W>(), NQP = padw<NQ, W>();
  constexpr int NQB = NQP / W, NDB = NDP / W;
  int l = 0;
  for (; l + KB <= n_lines; l += KB) {
    T acc[KB][NQB];
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
      for (int c = 0; c < NQB; ++c) acc[b][c] = V::zero();
    if constexpr (MODE == X_BCAST) {
#pragma GCC unroll 16
      for (int i = 0; i < ND; ++i) {
        T s[NQB];
#pragma GCC unroll 16
        for (int c = 0; c < NQB; ++c) s[c] = V::load(ST + i * NQP + c * W);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) {
          const T x = V::bcast(u + (size_t)(l + b) * NDP + i);
#pragma GCC unroll 16
          for (int c = 0; c < NQB; ++c) acc[b][c] = V::fma(x, s[c], acc[b][c]);
        }
      }
    } else {
      T line[KB][NDB];
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
        for (int d = 0; d < NDB; ++d) line[b][d] = V::load(u + (size_t)(l + b) * NDP + d * W);
      static_for<0, ND>([&](auto ic) {
        constexpr int i = decltype(ic)::value;
        T s[NQB];
#pragma GCC unroll 16
        for (int c = 0; c < NQB; ++c) s[c] = V::load(ST + i * NQP + c * W);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) {
          const T x = LaneBcast<W>::template get<i % W>(line[b][i / W]);
#pragma GCC unroll 16
          for (int c = 0; c < NQB; ++c) acc[b][c] = V::fma(x, s[c], acc[b][c]);
        }
      });
    }
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
      for (int c = 0; c < NQB; ++c) V::store(v + (size_t)(l + b) * NQP + c * W, acc[b][c]);
  }
  for (; l < n_lines; ++l) {   // line tail (BCAST form)
    T acc[NQB];
    for (int c = 0; c < NQB; ++c) acc[c] = V::zero();
    for (int i = 0; i < ND; ++i) {
      const T x = V::bcast(u + (size_t)l * NDP + i);
      for (int c = 0; c < NQB; ++c) acc[c] = V::fma(x, V::load(ST + i * NQP + c * W), acc[c]);
    }
    for (int c = 0; c < NQB; ++c) V::store(v + (size_t)l * NQP + c * W, acc[c]);
  }
}

// build the transposed, zero-padded matrix ST[i][NQP] from S[q][i]
template <int W, int NQ, int ND>
inline void make_ST(const double* S, double* ST) {
  constexpr int NQP = padw<NQ, W>();
  for (int i = 0; i < ND; ++i)
    for (int q = 0; q < NQP; ++q) ST[i * NQP + q] = (q < NQ) ? S[q * ND + i] : 0.0;
}

} // namespace mfg
