// test_colloc.cpp - every FAIR template kernel on the square (n_q, n_q) collocation-derivative
// shapes, p = 1..8, values and derivative parity, all three pass geometries, against a scalar
// contraction; plus the collocation matrix itself (exact derivative of degree <= n_q-1 polynomials).
// Build: g++ -O2 -march=native -std=c++17 -Imfgen/kernels -Iinclude/mfk -Ibenchmarks/mfem-comparison/include \
//        mfgen/kernels/test_colloc.cpp -o test_colloc
#include "colloc.hpp"
#include "fixed.hpp"
#include "numerics.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace mfg;

static double* aalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, (n ? n : 1) * sizeof(double))) std::abort();
  return (double*)p;
}

template <int W>
static int check(const char* name, MidFn f, const std::vector<double>& S, int n, std::mt19937_64& rng, long& cases) {
  std::uniform_real_distribution<double> d(-1, 1);
  const int geo[3][2] = {{n * n, 1}, {n, n}, {1, n * n}};
  int fails = 0;
  for (auto& g : geo) {
    const int no = g[0], ni = g[1];
    const size_t nu = (size_t)no * n * ni * W;
    double* u = aalloc(nu);
    double* v = aalloc(nu);
    for (size_t i = 0; i < nu; ++i) u[i] = d(rng);
    f(S.data(), u, v, n, n, no, ni);
    double err = 0, nrm = 0;
    for (int o = 0; o < no; ++o)
      for (int q = 0; q < n; ++q)
        for (int j = 0; j < ni; ++j)
          for (int l = 0; l < W; ++l) {
            double ref = 0;
            for (int i = 0; i < n; ++i) ref += S[(size_t)q * n + i] * u[(((size_t)o * n + i) * ni + j) * W + l];
            const double got = v[(((size_t)o * n + q) * ni + j) * W + l];
            err = std::max(err, std::abs(got - ref));
            nrm = std::max(nrm, std::abs(ref));
          }
    ++cases;
    if (err > 1e-12 * std::max(1.0, nrm)) { std::printf("FAIL %s n=%d geo(%d,%d): err %.3e\n", name, n, no, ni, err); ++fails; }
    std::free(u);
    std::free(v);
  }
  return fails;
}

int main() {
  std::mt19937_64 rng(7);
  int fails = 0;
  long cases = 0;
  double dmax = 0;
  for (int p = 1; p <= 8; ++p) {
    const int n = p + 2;
    std::vector<double> B, dB, qx, qw, nodes, D, Dt;
    num::build_B(p, B, dB, qx, qw, nodes);
    build_colloc_D(qx, D, Dt);
    // D must differentiate x^k exactly for k <= n-1
    for (int k = 0; k < n; ++k)
      for (int q = 0; q < n; ++q) {
        double s = 0;
        for (int j = 0; j < n; ++j) s += D[(size_t)q * n + j] * std::pow(qx[j], k);
        const double ex = k ? k * std::pow(qx[q], k - 1) : 0.0;
        dmax = std::max(dmax, std::abs(s - ex));
      }
    // value-parity test matrix (centrosymmetric) for the value kernels
    std::vector<double> V((size_t)n * n);
    std::uniform_real_distribution<double> d(-1, 1);
    for (int q = 0; q < n; ++q)
      for (int i = 0; i < n; ++i)
        if (q * n + i <= (n - 1 - q) * n + (n - 1 - i)) V[(size_t)q * n + i] = V[(size_t)(n - 1 - q) * n + (n - 1 - i)] = d(rng);
#define T4(QB, KB) fails += check<4>("fx4_q" #QB "k" #KB, fx_for<4, QB, KB>(n, n), D, n, rng, cases);   \
                   fails += check<4>("fx4_q" #QB "k" #KB "_v", fx_for<4, QB, KB>(n, n), V, n, rng, cases);
#define E4(QB, KB) fails += check<4>("eo4_q" #QB "k" #KB "_d", eo_for<4, QB, KB, true>(n, n), D, n, rng, cases);  \
                   fails += check<4>("eo4_q" #QB "k" #KB "_dt", eo_for<4, QB, KB, true>(n, n), Dt, n, rng, cases); \
                   fails += check<4>("eo4_q" #QB "k" #KB "_v", eo_for<4, QB, KB, false>(n, n), V, n, rng, cases);
    T4(2, 4) T4(4, 2) E4(1, 4) E4(2, 2)
#if defined(__AVX512F__)
#define T8(QB, KB) fails += check<8>("fx8_q" #QB "k" #KB, fx_for<8, QB, KB>(n, n), D, n, rng, cases);
#define E8(QB, KB) fails += check<8>("eo8_q" #QB "k" #KB "_d", eo_for<8, QB, KB, true>(n, n), D, n, rng, cases);  \
                   fails += check<8>("eo8_q" #QB "k" #KB "_v", eo_for<8, QB, KB, false>(n, n), V, n, rng, cases);
    T8(4, 4) E8(2, 4) E8(4, 2)
#endif
  }
  std::printf("collocation D exact to %.2e on monomials of degree <= n_q-1; square-shape kernel cases: %ld, failures: %d -> %s\n",
              dmax, cases, fails, fails || dmax > 1e-10 ? "FAILED" : "all pass");
  return (fails || dmax > 1e-10) ? 1 : 0;
}
