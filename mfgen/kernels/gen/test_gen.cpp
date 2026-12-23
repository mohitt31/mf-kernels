// test_gen.cpp - correctness of every mf-gen emitted kernel (gen_kernels.hpp)
// against a scalar reference: p = 1..8, both orientations (interpolation and
// integration shapes), three pass geometries (x, y, z), values and derivatives
// (even-odd uses centrosymmetric / anti-centrosymmetric S). No timing.
#include "../eo_basis.hpp"
#include "gen_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace mfg;

static double* aalloc(size_t n) {
  size_t b = ((n * sizeof(double) + 63) / 64) * 64;
  double* p = (double*)std::aligned_alloc(64, b ? b : 64);
  std::memset(p, 0, b ? b : 64);
  return p;
}

// S[q][i], q < nq, i < nd; sym: S[q][i] = S[nq-1-q][nd-1-i]; anti: = -S[nq-1-q][nd-1-i]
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
      else if (kind == 2) { S[q2 * nd + i2] = -x; if (q == q2 && i == i2) S[q * nd + i] = 0.0; }
      else S[q2 * nd + i2] = (q * nd + i == q2 * nd + i2) ? x : d(rng);
    }
  mfg::eo_extend(S, nq, nd);   // even-odd tables (setup); direct kernels read only the matrix
}

static int run(const gen::GenKernel* reg, size_t n, int W, std::mt19937_64& rng, long& checked) {
  int fails = 0;
  std::uniform_real_distribution<double> d(-1, 1);
  for (size_t k = 0; k < n; ++k) {
    const gen::GenKernel& K = reg[k];
    const int nq = K.nq, nd = K.nd;
    const int kind = K.alg == 'd' ? 0 : (K.deriv ? 2 : 1);
    std::vector<double> S;
    make_S(S, nq, nd, kind, rng);
    // pass geometries for a 3D element with contracted size nd, rows nq
    const int geo[3][2] = {{nd * nd, 1}, {nd, nq}, {1, nq * nq}};
    for (int g = 0; g < 3; ++g) {
      const int no = geo[g][0], ni = geo[g][1];
      const size_t nu = (size_t)no * nd * ni * W, nv = (size_t)no * nq * ni * W;
      double* u = aalloc(nu);
      double* v = aalloc(nv);
      for (size_t j = 0; j < nu; ++j) u[j] = d(rng);
      K.fn(S.data(), u, v, no, ni);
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
        std::printf("FAIL %s geo %d (no=%d ni=%d): max err %.3e\n", K.name, g, no, ni, err);
        ++fails;
      }
      std::free(u);
      std::free(v);
    }
  }
  return fails;
}

int main() {
  std::mt19937_64 rng(2027);
  int fails = 0;
  long checked = 0;
  size_t nk = 0;
#if defined(__AVX2__)
  nk += sizeof(gen::registry4) / sizeof(gen::registry4[0]);
  fails += run(gen::registry4, sizeof(gen::registry4) / sizeof(gen::registry4[0]), 4, rng, checked);
#endif
#if defined(__AVX512F__)
  nk += sizeof(gen::registry8) / sizeof(gen::registry8[0]);
  fails += run(gen::registry8, sizeof(gen::registry8) / sizeof(gen::registry8[0]), 8, rng, checked);
#endif
  std::printf("emitted kernels: %zu, cases checked: %ld, failures: %d -> %s\n", nk, checked, fails,
              fails ? "FAILED" : "all pass");
  return fails ? 1 : 0;
}
