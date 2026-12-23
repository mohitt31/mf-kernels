// test_gen_trackK.cpp - correctness of EVERY emitted kernel (registry4 / registry8)
// against a scalar reference, for the three BP operator pass geometries of each
// shape plus odd spectator counts (tails). Values use a centrosymmetric S,
// derivatives an anti-centrosymmetric S (the even-odd preconditions).
// Build (both widths):  g++/clang++ -O3 -march=skylake-avx512 -std=c++17 -Imfgen/kernels
// AVX2-only build:      ... -march=skylake  (registry8 compiled out)
#include "../eo_basis.hpp"
#include "gen/gen_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace mfg;

static double* aalloc(size_t n) { return (double*)aligned_alloc(64, ((n * 8 + 63) / 64) * 64 + 64); }

template <int W>
static int run(const gen::GenKernel* reg, size_t nreg, std::mt19937_64& rng, long& ncase) {
  std::uniform_real_distribution<double> d(-1, 1);
  int fails = 0;
  for (size_t k = 0; k < nreg; ++k) {
    const auto& K = reg[k];
    const int NQ = K.nq, ND = K.nd;   // rows out, contracted
    std::vector<double> S((size_t)NQ * ND);
    for (auto& x : S) x = d(rng);
    if (K.alg == 'e') {
      const double sg = K.deriv ? -1.0 : 1.0;
      for (int q = 0; q < NQ; ++q) for (int i = 0; i < ND; ++i) {
        const int q2 = NQ - 1 - q, i2 = ND - 1 - i;
        if (q * ND + i > q2 * ND + i2) continue;
        if (q == q2 && i == i2) { S[q * ND + i] = K.deriv ? 0.0 : S[q * ND + i]; continue; }
        S[q2 * ND + i2] = sg * S[q * ND + i];
      }
    }
    mfg::eo_extend(S, NQ, ND);
    const int a = (NQ > ND) ? NQ : ND, b = (NQ > ND) ? ND : NQ;   // nq, nd of the operator
    const int geo[][2] = {{b * b, 1}, {b, a}, {1, a * a}, {a * a, 1}, {a, b}, {1, b * b}, {3, 7}, {1, 5}, {2, 1}};
    for (auto& g : geo) {
      const int no = g[0], ni = g[1];
      const size_t nu = (size_t)no * ND * ni * W, nv = (size_t)no * NQ * ni * W;
      double* u = aalloc(nu); double* v = aalloc(nv); double* r = aalloc(nv);
      for (size_t j = 0; j < nu; ++j) u[j] = d(rng);
      for (size_t j = 0; j < nv; ++j) v[j] = 1e300;   // catch unwritten outputs
      K.fn(S.data(), u, v, no, ni);
      contract_mid_ref<W>(S.data(), u, r, NQ, ND, no, ni);
      double e = 0, n = 0;
      for (size_t j = 0; j < nv; ++j) { e = std::fmax(e, std::fabs(v[j] - r[j])); n = std::fmax(n, std::fabs(r[j])); }
      ++ncase;
      if (!(e <= 1e-13 * std::fmax(1.0, n))) { printf("WRONG %s no=%d ni=%d err=%.3e\n", K.name, no, ni, e); ++fails; }
      free(u); free(v); free(r);
    }
  }
  return fails;
}

int main() {
  std::mt19937_64 rng(2026);
  long ncase = 0; int fails = 0; size_t nk = 0;
#if defined(__AVX2__)
  nk += sizeof(gen::registry4) / sizeof(gen::registry4[0]);
  fails += run<4>(gen::registry4, sizeof(gen::registry4) / sizeof(gen::registry4[0]), rng, ncase);
#endif
#if defined(__AVX512F__)
  nk += sizeof(gen::registry8) / sizeof(gen::registry8[0]);
  fails += run<8>(gen::registry8, sizeof(gen::registry8) / sizeof(gen::registry8[0]), rng, ncase);
#endif
  printf("emitted kernels: %zu, cases: %ld, WRONG: %d\n", nk, ncase, fails);
  return fails ? 1 : 0;
}
