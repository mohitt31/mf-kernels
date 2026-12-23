// SPDX-License-Identifier: MIT
// mfgen/kernels/gather.hpp - element restriction G (gather) and G^T (scatter-add)
// for the CROSS-element layout (W elements interleaved in the lanes).
//
// The P0 operator benchmark showed the plain G / G^T (index map read per (e, j),
// four scattered elements per j, scalar everything) taking 30-37% of BP3 time at
// high p. Two replacements, both general (built from the element->dof map, no
// assumption about the mesh beyond what is checked at setup):
//
//   idx  : the map is re-laid once as idx[batch][j][W] (int32), so gather is one
//          linear walk: an AVX2 vgatherdpd per j. Scatter-add walks the same map
//          in order (scalar adds: elements in one batch share dofs, so lanes must
//          be added one after another). Inactive lanes of the last batch point at
//          a padding slot, so there are no branches.
//   line : if every element's x-lines are contiguous in the global vector
//          (dof(i1) = dof(0) + i1, checked for every element at setup: true for
//          lexicographic structured meshes and for deal.II/MFEM-style numberings
//          inside an element row), each line is read as nd contiguous doubles per
//          element and transposed W x W in registers. G^T does the reverse with a
//          read-modify-write of each element's line, lanes in order (correct when
//          neighbouring elements share the end node of a line).
// deal.II's "contiguous indices" detection in MatrixFree is the same idea.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mfg {

constexpr long GS_PAD = 64;   // zeros appended to global vectors (>= max nd)

template <int W>
struct Restriction {
  int nd = 0, nd3 = 0, nbatch = 0;
  long ndofs = 0;
  bool line_contiguous = false;
  std::vector<int32_t> idx;    // [batch][nd3][W]
  std::vector<int32_t> lbase;  // [batch][nd*nd][W]  first dof of each x-line

  void build(const int* emap, long nelem, int nd_, long ndofs_) {
    nd = nd_; nd3 = nd * nd * nd; ndofs = ndofs_;
    nbatch = (int)((nelem + W - 1) / W);
    idx.assign((size_t)nbatch * nd3 * W, (int32_t)ndofs);   // padding slot
    lbase.assign((size_t)nbatch * nd * nd * W, (int32_t)ndofs);
    line_contiguous = true;
    for (long e = 0; e < nelem; ++e) {
      const long b = e / W; const int l = (int)(e % W);
      const int* m = emap + (size_t)e * nd3;
      for (int j = 0; j < nd3; ++j) idx[((size_t)b * nd3 + j) * W + l] = m[j];
      for (int line = 0; line < nd * nd; ++line) {
        const int base = m[line * nd];
        lbase[((size_t)b * nd * nd + line) * W + l] = base;
        for (int i = 1; i < nd; ++i)
          if (m[line * nd + i] != base + i) line_contiguous = false;
      }
    }
  }

  // ------------------------------------------------------------------ idx
  void gather_idx(int b, const double* ug, double* ue) const {
    const int32_t* ix = &idx[(size_t)b * nd3 * W];
#if defined(__AVX2__)
    if constexpr (W == 4) {
      for (int j = 0; j < nd3; ++j) {
        const __m128i vi = _mm_loadu_si128((const __m128i*)(ix + j * 4));
        _mm256_store_pd(ue + j * 4, _mm256_i32gather_pd(ug, vi, 8));
      }
      return;
    }
#endif
    for (int k = 0; k < nd3 * W; ++k) ue[k] = ug[ix[k]];
  }
  void scatter_idx(int b, const double* ve, double* vg) const {
    const int32_t* ix = &idx[(size_t)b * nd3 * W];
    for (int k = 0; k < nd3 * W; ++k) vg[ix[k]] += ve[k];
  }

  // ----------------------------------------------------------------- line
  // software prefetch distance in batches (0 = off). The line gather touches nd^2
  // separate rows per batch (81 at p = 8), more streams than the L2 streamer tracks,
  // so the next batch's rows are prefetched explicitly.
  int pf = 0;

  void gather_line(int b, const double* ug, double* ue) const {
    const int32_t* lb = &lbase[(size_t)b * nd * nd * W];
    const int32_t* lbn = (pf && b + pf < nbatch) ? &lbase[(size_t)(b + pf) * nd * nd * W] : nullptr;
    for (int line = 0; line < nd * nd; ++line) {
#if defined(__AVX2__)
      if (lbn) {
        const char* a = (const char*)(ug + lbn[line * W]);
        const char* z = (const char*)(ug + lbn[line * W + W - 1] + nd - 1);
        for (; a <= z; a += 64) _mm_prefetch(a, _MM_HINT_T0);
      }
#endif
      const double* r[W];
      for (int l = 0; l < W; ++l) r[l] = ug + lb[line * W + l];
      double* out = ue + (size_t)line * nd * W;
      int i = 0;
#if defined(__AVX2__)
      if constexpr (W == 4) {
        for (; i + 4 <= nd; i += 4) {   // 4x4 transpose: rows = elements, cols = i1
          const __m256d a = _mm256_loadu_pd(r[0] + i), c = _mm256_loadu_pd(r[1] + i);
          const __m256d d = _mm256_loadu_pd(r[2] + i), f = _mm256_loadu_pd(r[3] + i);
          const __m256d t0 = _mm256_unpacklo_pd(a, c), t1 = _mm256_unpackhi_pd(a, c);
          const __m256d t2 = _mm256_unpacklo_pd(d, f), t3 = _mm256_unpackhi_pd(d, f);
          _mm256_store_pd(out + (i + 0) * 4, _mm256_permute2f128_pd(t0, t2, 0x20));
          _mm256_store_pd(out + (i + 1) * 4, _mm256_permute2f128_pd(t1, t3, 0x20));
          _mm256_store_pd(out + (i + 2) * 4, _mm256_permute2f128_pd(t0, t2, 0x31));
          _mm256_store_pd(out + (i + 3) * 4, _mm256_permute2f128_pd(t1, t3, 0x31));
        }
      }
#endif
      for (; i < nd; ++i)
        for (int l = 0; l < W; ++l) out[i * W + l] = r[l][i];
    }
  }
  void scatter_line(int b, const double* ve, double* vg) const {
    const int32_t* lb = &lbase[(size_t)b * nd * nd * W];
    const int32_t* lbn = (pf && b + pf < nbatch) ? &lbase[(size_t)(b + pf) * nd * nd * W] : nullptr;
    for (int line = 0; line < nd * nd; ++line) {
#if defined(__AVX2__)
      if (lbn) {
        const char* a = (const char*)(vg + lbn[line * W]);
        const char* z = (const char*)(vg + lbn[line * W + W - 1] + nd - 1);
        for (; a <= z; a += 64) _mm_prefetch(a, _MM_HINT_T0);
      }
#endif
      const double* in = ve + (size_t)line * nd * W;
      int i = 0;
#if defined(__AVX2__)
      if constexpr (W == 4) {
        for (; i + 4 <= nd; i += 4) {
          const __m256d a = _mm256_load_pd(in + (i + 0) * 4), c = _mm256_load_pd(in + (i + 1) * 4);
          const __m256d d = _mm256_load_pd(in + (i + 2) * 4), f = _mm256_load_pd(in + (i + 3) * 4);
          const __m256d t0 = _mm256_unpacklo_pd(a, c), t1 = _mm256_unpackhi_pd(a, c);
          const __m256d t2 = _mm256_unpacklo_pd(d, f), t3 = _mm256_unpackhi_pd(d, f);
          const __m256d row[4] = {_mm256_permute2f128_pd(t0, t2, 0x20), _mm256_permute2f128_pd(t1, t3, 0x20),
                                  _mm256_permute2f128_pd(t0, t2, 0x31), _mm256_permute2f128_pd(t1, t3, 0x31)};
          for (int l = 0; l < 4; ++l) {   // lanes in order: neighbours may share a node
            double* g = vg + lb[line * 4 + l] + i;
            _mm256_storeu_pd(g, _mm256_add_pd(_mm256_loadu_pd(g), row[l]));
          }
        }
      }
#endif
      for (int l = 0; l < W; ++l) {
        double* g = vg + lb[line * W + l];
        for (int k = i; k < nd; ++k) g[k] += in[k * W + l];
      }
    }
  }
};

} // namespace mfg
