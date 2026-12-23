// SPDX-License-Identifier: MIT
// mfgen/heldout/within_neon.hpp - WITHIN-element contraction along the contiguous axis for
// NEON (W = 2 doubles per 128-bit register), the Apple M4 counterpart of kernels/within.hpp.
//
// Same layout as within.hpp: u[line][NDP], v[line][NQP], ST[i][NQP] (NDP, NQP padded to 2).
// v[line][q-block] = sum_i u[line][i] * ST[i][q-block] needs u[line][i] in every lane. NEON
// offers four ways; the last three have no AVX counterpart:
//   BCAST : ld1r (load-and-replicate) from memory: one load per (line, i). Forced with inline asm:
//           g++ turns vld1q_dup_f64 into SCALAR below (found by objdump on this file).
//   SCALAR: scalar load (ldr d) and FMLA by element on lane 0 (vfmaq_n_f64): what compilers emit
//           for a broadcast-from-memory written with intrinsics.
//   PERM  : load the line once, then dup vD.2d, vN.d[lane] in registers: one extra vector op
//           per (line, i). Forced with inline asm: compilers otherwise fold the dup into
//           FMLA-by-element (LANE below), which would hide the cost this mode exists to measure.
//   LANE  : load the line once and use FMLA (by element), vfmaq_laneq_f64: the lane broadcast
//           is part of the FMA itself, so it costs neither a load nor a separate vector op.
// On x86 the PERM / BCAST trade-off is load ports vs the shuffle port; on Apple cores the
// question is whether FMLA-by-element issues at full FMA rate (machines/apple_m4.yaml: assumed).
// Tile: KB lines x NQB q-vectors -> A = KB * NQB accumulator chains (32 vector registers).
#pragma once
#include "tiled.hpp"
#include "within.hpp"

#if defined(__ARM_NEON)
#include <arm_neon.h>

namespace mfg {

enum XModeNeon { XN_BCAST = 0, XN_PERM = 1, XN_LANE = 2, XN_SCALAR = 3 };

template <int LANE> MFG_INLINE float64x2_t neon_dup_lane_asm(float64x2_t v) {
  float64x2_t r;
  if constexpr (LANE == 0)
    asm("dup %0.2d, %1.d[0]" : "=w"(r) : "w"(v));
  else
    asm("dup %0.2d, %1.d[1]" : "=w"(r) : "w"(v));
  return r;
}

MFG_INLINE float64x2_t neon_ld1r_asm(const double* p) {
  float64x2_t r;
  asm("ld1r {%0.2d}, [%1]" : "=w"(r) : "r"(p) : "memory");
  return r;
}

template <int NQ, int ND, int KB, int MODE>
MFG_INLINE void passx_within_neon(const double* MFG_RESTRICT ST, const double* MFG_RESTRICT u,
                                  double* MFG_RESTRICT v, int n_lines) {
  using V = Vec<2>;
  using T = float64x2_t;
  constexpr int NDP = padw<ND, 2>(), NQP = padw<NQ, 2>();
  constexpr int NQB = NQP / 2, NDB = NDP / 2;
  int l = 0;
  for (; l + KB <= n_lines; l += KB) {
    T acc[KB][NQB];
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
      for (int c = 0; c < NQB; ++c) acc[b][c] = V::zero();
    if constexpr (MODE == XN_BCAST || MODE == XN_SCALAR) {
#pragma GCC unroll 16
      for (int i = 0; i < ND; ++i) {
        T s[NQB];
#pragma GCC unroll 16
        for (int c = 0; c < NQB; ++c) s[c] = V::load(ST + i * NQP + c * 2);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) {
          const double* src = u + (size_t)(l + b) * NDP + i;
          if constexpr (MODE == XN_BCAST) {
            const T x = neon_ld1r_asm(src);
#pragma GCC unroll 16
            for (int c = 0; c < NQB; ++c) acc[b][c] = V::fma(x, s[c], acc[b][c]);
          } else {
            const double x = *src;
#pragma GCC unroll 16
            for (int c = 0; c < NQB; ++c) acc[b][c] = vfmaq_n_f64(acc[b][c], s[c], x);
          }
        }
      }
    } else {
      T line[KB][NDB];
#pragma GCC unroll 16
      for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
        for (int d = 0; d < NDB; ++d) line[b][d] = V::load(u + (size_t)(l + b) * NDP + d * 2);
      static_for<0, ND>([&](auto ic) {
        constexpr int i = decltype(ic)::value;
        T s[NQB];
#pragma GCC unroll 16
        for (int c = 0; c < NQB; ++c) s[c] = V::load(ST + i * NQP + c * 2);
#pragma GCC unroll 16
        for (int b = 0; b < KB; ++b) {
          if constexpr (MODE == XN_PERM) {
            const T x = neon_dup_lane_asm<i % 2>(line[b][i / 2]);
#pragma GCC unroll 16
            for (int c = 0; c < NQB; ++c) acc[b][c] = V::fma(x, s[c], acc[b][c]);
          } else {
#pragma GCC unroll 16
            for (int c = 0; c < NQB; ++c) acc[b][c] = vfmaq_laneq_f64(acc[b][c], s[c], line[b][i / 2], i % 2);
          }
        }
      });
    }
#pragma GCC unroll 16
    for (int b = 0; b < KB; ++b)
#pragma GCC unroll 16
      for (int c = 0; c < NQB; ++c) V::store(v + (size_t)(l + b) * NQP + c * 2, acc[b][c]);
  }
  for (; l < n_lines; ++l) {   // line tail (BCAST form)
    T acc[NQB];
    for (int c = 0; c < NQB; ++c) acc[c] = V::zero();
    for (int i = 0; i < ND; ++i) {
      const T x = V::bcast(u + (size_t)l * NDP + i);
      for (int c = 0; c < NQB; ++c) acc[c] = V::fma(x, V::load(ST + i * NQP + c * 2), acc[c]);
    }
    for (int c = 0; c < NQB; ++c) V::store(v + (size_t)l * NQP + c * 2, acc[c]);
  }
}

} // namespace mfg
#endif
