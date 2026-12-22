// within_bench.cpp - Claim C1 at kernel level: within-element contraction along
// the contiguous axis, broadcast-from-memory (load port) vs in-register permute
// (shuffle port), AVX2 vs AVX-512, p = 1..8 (NQ = p+2, ND = p+1).
// Correctness against a scalar reference, then in-cache throughput. Development
// check: paper numbers come from Shakti.
#include "within.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace mfg;

static double* aalloc(size_t n) {
  size_t b = ((n * sizeof(double) + 63) / 64) * 64;
  double* p = (double*)std::aligned_alloc(64, b);
  memset(p, 0, b);
  return p;
}

template <int W, int NQ, int ND, int KB, int MODE>
static void run(const char* name, FILE* csv, int reps, std::mt19937_64& rng, int& fails) {
  constexpr int NDP = padw<ND, W>(), NQP = padw<NQ, W>();
  const int n_lines = 2048;   // many elements' worth of lines, stays in L2
  std::uniform_real_distribution<double> d(-1, 1);
  std::vector<double> S(NQ * ND);
  for (auto& x : S) x = d(rng);
  double* ST = aalloc((size_t)ND * NQP);
  make_ST<W, NQ, ND>(S.data(), ST);
  double* u = aalloc((size_t)n_lines * NDP);
  double* v = aalloc((size_t)n_lines * NQP);
  for (int l = 0; l < n_lines; ++l)
    for (int i = 0; i < ND; ++i) u[(size_t)l * NDP + i] = d(rng);
  passx_within<W, NQ, ND, KB, MODE>(ST, u, v, n_lines);
  double err = 0;
  for (int l = 0; l < n_lines; ++l)
    for (int q = 0; q < NQ; ++q) {
      double r = 0;
      for (int i = 0; i < ND; ++i) r += S[q * ND + i] * u[(size_t)l * NDP + i];
      err = std::max(err, std::abs(r - v[(size_t)l * NQP + q]));
    }
  if (err > 1e-12) { printf("FAIL %s p=%d err=%.3e\n", name, ND - 1, err); ++fails; }
  long inner = 1;
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    for (long r = 0; r < inner; ++r) { passx_within<W, NQ, ND, KB, MODE>(ST, u, v, n_lines); asm volatile("" ::"r"(v) : "memory"); }
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 0.02) break;
    inner *= 2;
  }
  std::vector<double> ts;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (long it = 0; it < inner; ++it) { passx_within<W, NQ, ND, KB, MODE>(ST, u, v, n_lines); asm volatile("" ::"r"(v) : "memory"); }
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
  }
  std::sort(ts.begin(), ts.end());
  const double med = ts[ts.size() / 2];
  const double useful = 2.0 * NQ * ND * (double)n_lines;      // real (unpadded) FLOPs
  printf(" %7.2f", useful / med * 1e-9);
  if (csv) fprintf(csv, "%s,%d,%d,%d,%d,%.6e,%.4f\n", name, W, ND - 1, NQ, ND, med, useful / med * 1e-9);
  free(ST); free(u); free(v);
}

template <int W, int KB, int MODE>
static void sweep(const char* name, FILE* csv, int reps, std::mt19937_64& rng, int& fails) {
  printf("%-16s", name);
  run<W, 3, 2, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 4, 3, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 5, 4, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 6, 5, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 7, 6, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 8, 7, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 9, 8, KB, MODE>(name, csv, reps, rng, fails);
  run<W, 10, 9, KB, MODE>(name, csv, reps, rng, fails);
  printf("\n");
}

int main(int argc, char** argv) {
  int reps = 15;
  const char* path = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) path = argv[++a];
  }
  FILE* csv = path ? fopen(path, "w") : nullptr;
  if (csv) fprintf(csv, "kernel,W,p,n_q,n_d,median_s,useful_gflops\n");
  std::mt19937_64 rng(3);
  int fails = 0;
  printf("useful GFLOP/s (unpadded)    p=   1       2       3       4       5       6       7       8\n");
  sweep<4, 2, X_BCAST>("avx2_bcast_k2", csv, reps, rng, fails);
  sweep<4, 2, X_PERM>("avx2_perm_k2", csv, reps, rng, fails);
  sweep<4, 4, X_BCAST>("avx2_bcast_k4", csv, reps, rng, fails);
  sweep<4, 4, X_PERM>("avx2_perm_k4", csv, reps, rng, fails);
#if defined(__AVX512F__)
  sweep<8, 4, X_BCAST>("avx512_bcast_k4", csv, reps, rng, fails);
  sweep<8, 4, X_PERM>("avx512_perm_k4", csv, reps, rng, fails);
  sweep<8, 8, X_BCAST>("avx512_bcast_k8", csv, reps, rng, fails);
  sweep<8, 8, X_PERM>("avx512_perm_k8", csv, reps, rng, fails);
#endif
  printf("correctness: %s\n", fails ? "FAILED" : "all pass");
  if (csv) fclose(csv);
  return fails ? 1 : 0;
}
