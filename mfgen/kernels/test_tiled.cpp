// test_tiled.cpp - correctness + in-cache throughput of the tiled seed kernels
// against the existing mf-kernels variants.
//
// Correctness: every kernel vs the scalar reference, p = 1..8, n_q = p+2,
// n_d = p+1 (CEED BP convention), random S, random u, all spectator sizes used
// by the three sum-factorization passes. Exit code != 0 on any mismatch.
//
// Throughput: one 1D contraction pass (n_spec = n_q * n_d, the middle pass),
// data resident in L1/L2, median of R timed blocks. Reports GFLOP/s using the
// standard 2*n_q*n_d*n_spec*W count for every kernel (even-odd shows its saving
// as higher GFLOP/s). This is a DEVELOPMENT sanity check on whatever machine it
// runs on, not a paper measurement: paper numbers come from bench/ on Shakti.
#include "tiled.hpp"
#include "apply_1d.hpp"
#include "evenodd_rect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mfg;

static double* aalloc(size_t n) {
  size_t bytes = ((n * sizeof(double) + 63) / 64) * 64;
  double* p = static_cast<double*>(std::aligned_alloc(64, bytes));
  std::memset(p, 0, bytes);
  return p;
}

using Fn = void (*)(const double*, const double*, double*, int, int, int);
struct K { const char* name; int W; Fn f; };

#define WRAP(name, ...) static void name(const double* S, const double* u, double* v, int q, int d, int s) { __VA_ARGS__(S, u, v, q, d, s); }
WRAP(k_avx2, mfk::apply_1d_avx2)
WRAP(k_blocked, mfk::apply_1d_avx2_blocked)
WRAP(k_eo, mfk::apply_1d_evenodd_rect)
WRAP(k_t4_q2k4, contract_tiled<4, 2, 4>)
WRAP(k_t4_q4k2, contract_tiled<4, 4, 2>)
WRAP(k_t4_q4k3, contract_tiled<4, 4, 3>)
#if defined(__AVX512F__)
WRAP(k_t8_q4k4r, contract_tiled<8, 4, 4, BCAST_REG>)
WRAP(k_t8_q4k4m, contract_tiled<8, 4, 4, BCAST_MEM>)
WRAP(k_t8_q4k6r, contract_tiled<8, 4, 6, BCAST_REG>)
#endif

static std::vector<K> kernels() {
  std::vector<K> ks = {
      {"mfk_avx2", 4, k_avx2},     {"mfk_blocked", 4, k_blocked}, {"mfk_evenodd", 4, k_eo},
      {"t4_q2k4", 4, k_t4_q2k4},   {"t4_q4k2", 4, k_t4_q4k2},     {"t4_q4k3", 4, k_t4_q4k3},
#if defined(__AVX512F__)
      {"t8_q4k4_reg", 8, k_t8_q4k4r}, {"t8_q4k4_mem", 8, k_t8_q4k4m}, {"t8_q4k6_reg", 8, k_t8_q4k6r},
#endif
  };
  return ks;
}

// symmetric value matrix (needed by even-odd): S[nq-1-q][nd-1-i] == S[q][i]
static void make_sym(std::vector<double>& S, int nq, int nd, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  S.resize((size_t)nq * nd);
  for (auto& x : S) x = d(rng);
  for (int q = 0; q < nq; ++q)
    for (int i = 0; i < nd; ++i) {
      double a = S[q * nd + i], b = S[(nq - 1 - q) * nd + (nd - 1 - i)];
      S[q * nd + i] = S[(nq - 1 - q) * nd + (nd - 1 - i)] = 0.5 * (a + b);
    }
}

int main(int argc, char** argv) {
  int reps = 31;
  double min_block_s = 0.02;
  const char* csv = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
  }
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(-1, 1);
  auto ks = kernels();

  // ---------------- correctness
  int fails = 0;
  for (int p = 1; p <= 8; ++p) {
    int nd = p + 1, nq = p + 2;
    std::vector<double> S;
    make_sym(S, nq, nd, rng);
    int specs[3] = {nd * nd, nd * nq, nq * nq};
    for (const K& k : ks)
      for (int s : specs) {
        double* u = aalloc((size_t)s * nd * k.W);
        double* v = aalloc((size_t)s * nq * k.W);
        double* r = aalloc((size_t)s * nq * k.W);
        for (size_t j = 0; j < (size_t)s * nd * k.W; ++j) u[j] = dist(rng);
        k.f(S.data(), u, v, nq, nd, s);
        if (k.W == 4) contract_ref<4>(S.data(), u, r, nq, nd, s);
        else contract_ref<8>(S.data(), u, r, nq, nd, s);
        double err = 0, nrm = 0;
        for (size_t j = 0; j < (size_t)s * nq * k.W; ++j) {
          err = std::max(err, std::abs(v[j] - r[j]));
          nrm = std::max(nrm, std::abs(r[j]));
        }
        if (err > 1e-13 * std::max(1.0, nrm)) {
          printf("FAIL %s p=%d spec=%d err=%.3e\n", k.name, p, s, err);
          ++fails;
        }
        free(u); free(v); free(r);
      }
  }
  printf("correctness: %s (%zu kernels x p=1..8 x 3 pass shapes)\n", fails ? "FAILED" : "all pass", ks.size());
  if (fails) return 1;

  // ---------------- throughput (middle pass, in cache)
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "kernel,W,p,n_q,n_d,n_spec,median_s,gflops\n");
  printf("\n%-14s", "GFLOP/s  p=");
  for (int p = 1; p <= 8; ++p) printf("%8d", p);
  printf("\n");
  for (const K& k : ks) {
    printf("%-14s", k.name);
    for (int p = 1; p <= 8; ++p) {
      int nd = p + 1, nq = p + 2, s = nq * nd;
      std::vector<double> S;
      make_sym(S, nq, nd, rng);
      double* u = aalloc((size_t)s * nd * k.W);
      double* v = aalloc((size_t)s * nq * k.W);
      for (size_t j = 0; j < (size_t)s * nd * k.W; ++j) u[j] = dist(rng);
      double fl = contract_flops(k.W, nq, nd, s);
      // calibrate inner repetitions so one timed block lasts >= min_block_s
      long inner = 1;
      for (;;) {
        auto t0 = std::chrono::steady_clock::now();
        for (long r = 0; r < inner; ++r) { k.f(S.data(), u, v, nq, nd, s); asm volatile("" ::"r"(v) : "memory"); }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (dt >= min_block_s) break;
        inner *= 2;
      }
      std::vector<double> ts;
      for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (long it = 0; it < inner; ++it) { k.f(S.data(), u, v, nq, nd, s); asm volatile("" ::"r"(v) : "memory"); }
        ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
      }
      std::sort(ts.begin(), ts.end());
      double med = ts[ts.size() / 2], gf = fl / med * 1e-9;
      printf("%8.2f", gf);
      if (f) fprintf(f, "%s,%d,%d,%d,%d,%d,%.6e,%.4f\n", k.name, k.W, p, nq, nd, s, med, gf);
      free(u); free(v);
    }
    printf("\n");
  }
  if (f) fclose(f);
  return 0;
}
