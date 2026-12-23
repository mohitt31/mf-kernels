// test_auto2.cpp - correctness of the mfgen2.py dispatch tables (mfgen_auto2_W4.hpp / _W8.hpp):
// every (shape, values/derivative) entry vs a scalar reference, three pass geometries.
// Build with -DMFG_TEST_W=4 (AVX2 or better) or -DMFG_TEST_W=8 (AVX-512). No timing.
#ifndef MFG_TEST_W
#define MFG_TEST_W 4
#endif
#include "../eo_basis.hpp"
#if MFG_TEST_W == 4
#include "mfgen_auto2_W4.hpp"
#else
#include "mfgen_auto2_W8.hpp"
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace mfg;
constexpr int W = MFG_TEST_W;

static double* aalloc(size_t n) {
  size_t b = ((n * sizeof(double) + 63) / 64) * 64;
  double* p = (double*)std::aligned_alloc(64, b ? b : 64);
  std::memset(p, 0, b ? b : 64);
  return p;
}

// sym (kind 1): S[q][i] = S[nq-1-q][nd-1-i]; anti (kind 2): = -S[nq-1-q][nd-1-i]
static void make_S(std::vector<double>& S, int nq, int nd, int kind, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  S.assign((size_t)nq * nd, 0.0);
  for (int q = 0; q < nq; ++q)
    for (int i = 0; i < nd; ++i) {
      const int q2 = nq - 1 - q, i2 = nd - 1 - i;
      if (q * nd + i > q2 * nd + i2) continue;
      const double x = d(rng);
      S[q * nd + i] = x;
      if (kind == 1) S[q2 * nd + i2] = x;
      else { S[q2 * nd + i2] = -x; if (q == q2 && i == i2) S[q * nd + i] = 0.0; }
    }
  mfg::eo_extend(S, nq, nd);
}

int main() {
#if MFG_TEST_W == 8 && !defined(__AVX512F__)
  std::printf("W=8 dispatch needs AVX-512: skipped\n");
  return 0;
#else
  std::mt19937_64 rng(2027);
  std::uniform_real_distribution<double> d(-1, 1);
  int fails = 0, entries = 0;
  long checked = 0;
  // orient 0/1: the rectangular (p+2, p+1) / (p+1, p+2) passes; orient 2: the square (p+2, p+2) collocation
  // derivative passes of BP3 (colloc.hpp), derivative parity only
  for (int p = 1; p <= 8; ++p)
    for (int orient = 0; orient < 3; ++orient)
      for (int deriv = 0; deriv < 2; ++deriv) {
        if (orient == 2 && !deriv) continue;
        const int nq = orient == 1 ? p + 1 : p + 2, nd = orient == 0 ? p + 1 : p + 2;
#if MFG_TEST_W == 4
        MidFn f = deriv ? autogen2::pick4_d(nq, nd) : autogen2::pick4_v(nq, nd);
#else
        MidFn f = deriv ? autogen2::pick8_d(nq, nd) : autogen2::pick8_v(nq, nd);
#endif
        if (!f) { std::printf("FAIL no entry for %dx%d %c\n", nq, nd, deriv ? 'd' : 'v'); ++fails; continue; }
        ++entries;
        std::vector<double> S;
        make_S(S, nq, nd, deriv ? 2 : 1, rng);
        const int geo[3][2] = {{nd * nd, 1}, {nd, nq}, {1, nq * nq}};
        for (int g = 0; g < 3; ++g) {
          const int no = geo[g][0], ni = geo[g][1];
          const size_t nu = (size_t)no * nd * ni * W, nv = (size_t)no * nq * ni * W;
          double* u = aalloc(nu);
          double* v = aalloc(nv);
          for (size_t j = 0; j < nu; ++j) u[j] = d(rng);
          f(S.data(), u, v, nq, nd, no, ni);
          double err = 0, mx = 0;
          for (int o = 0; o < no; ++o)
            for (int q = 0; q < nq; ++q)
              for (int j = 0; j < ni; ++j)
                for (int l = 0; l < W; ++l) {
                  double r = 0;
                  for (int i = 0; i < nd; ++i) r += S[q * nd + i] * u[(((size_t)o * nd + i) * ni + j) * W + l];
                  const double got = v[(((size_t)o * nq + q) * ni + j) * W + l];
                  err = std::max(err, std::abs(got - r));
                  mx = std::max(mx, std::abs(r));
                }
          ++checked;
          if (err > 1e-12 * (1 + mx)) {
            std::printf("FAIL %dx%d %c geo %d: max err %.3e\n", nq, nd, deriv ? 'd' : 'v', g, err);
            ++fails;
          }
          std::free(u);
          std::free(v);
        }
      }
  std::printf("W=%d dispatch entries: %d, cases checked: %ld, failures: %d -> %s\n", W, entries, checked, fails,
              fails ? "FAILED" : "all pass");
  return fails ? 1 : 0;
#endif
}
