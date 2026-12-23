// tests/trackj/stub/fixed.hpp - STAND-IN for mfgen/kernels/fixed.hpp, for dry runs of
// bench_quad.cpp on a machine without the full mf-gen tree. NOT a benchmark kernel:
// scalar code with the same template signatures as fx_entry / eo_entry
// (MidFn: S, u, v, rows, contract, n_out, n_in). eo_entry really does the even-odd
// split (same formulas as emit.py), so the dry run also checks that bench_quad builds
// symmetric value and antisymmetric derivative matrices for every rule and orientation.
// Never put numbers from this stub anywhere.
#pragma once
#include <cstddef>
namespace mfg {
using MidFn = void (*)(const double*, const double*, double*, int, int, int, int);

template <int W, int QB, int KB, int R, int C>
void fx_entry(const double* S, const double* u, double* v, int, int, int no, int ni) {
  for (int o = 0; o < no; ++o)
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < ni; ++j)
        for (int l = 0; l < W; ++l) {
          double s = 0;
          for (int c = 0; c < C; ++c) s += S[r * C + c] * u[(((size_t)o * C + c) * ni + j) * W + l];
          v[(((size_t)o * R + r) * ni + j) * W + l] = s;
        }
}

template <int W, int QB, int KB, bool DERIV, int R, int C>
void eo_entry(const double* S, const double* u, double* v, int, int, int no, int ni) {
  constexpr int HQ = R / 2, HD = C / 2;
  for (int o = 0; o < no; ++o)
    for (int j = 0; j < ni; ++j)
      for (int l = 0; l < W; ++l) {
        auto U = [&](int c) { return u[(((size_t)o * C + c) * ni + j) * W + l]; };
        auto V = [&](int r) -> double& { return v[(((size_t)o * R + r) * ni + j) * W + l]; };
        double E[C], O[C];
        for (int i = 0; i < HD; ++i) { E[i] = U(i) + U(C - 1 - i); O[i] = U(i) - U(C - 1 - i); }
        if (C % 2) E[HD] = U(HD);
        for (int q = 0; q < HQ; ++q) {
          double X = 0, Y = 0;
          for (int i = 0; i < HD; ++i) {
            const double pp = S[q * C + i] + S[q * C + C - 1 - i], mm = S[q * C + i] - S[q * C + C - 1 - i];
            if (!DERIV) { X += pp * E[i]; Y += mm * O[i]; } else { X += mm * O[i]; Y += pp * E[i]; }
          }
          if (C % 2) { if (!DERIV) X += 2.0 * S[q * C + HD] * E[HD]; else Y += 2.0 * S[q * C + HD] * E[HD]; }
          V(q) = 0.5 * (X + Y);
          V(R - 1 - q) = 0.5 * (X - Y);
        }
        if (R % 2) {
          double m = 0;
          for (int i = 0; i < HD; ++i) m += S[HQ * C + i] * (DERIV ? O[i] : E[i]);
          if (C % 2 && !DERIV) m += S[HQ * C + HD] * E[HD];
          V(HQ) = m;
        }
      }
}
}  // namespace mfg
