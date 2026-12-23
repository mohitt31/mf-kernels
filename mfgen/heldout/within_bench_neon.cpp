// within_bench_neon.cpp - NEON (W = 2) counterpart of kernels/within_bench.cpp for the Apple M4:
// within-element contraction along the contiguous axis, p = 1..8 (NQ = p+2, ND = p+1), with the
// lane broadcast done four ways (within_neon.hpp): ld1r from memory (BCAST), scalar load + FMLA by
// element (SCALAR, the compilers' own form), dup in registers (PERM), and FMLA by element (LANE). Correctness against a scalar reference
// first, then in-cache throughput (only meaningful on the real machine, not under emulation).
// Build (M4):  clang++ -O3 -mcpu=apple-m4 -std=c++17 -Imfgen/kernels -Imfgen/heldout \
//                  mfgen/heldout/within_bench_neon.cpp -o within_bench_neon
#include "within_neon.hpp"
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
  size_t b = ((n * sizeof(double) + 127) / 128) * 128;
  double* p = (double*)std::aligned_alloc(128, b);   // 128-byte lines on Apple cores
  memset(p, 0, b);
  return p;
}

static bool g_check_only = false;

template <int NQ, int ND, int KB, int MODE>
static void run(const char* name, FILE* csv, int reps, std::mt19937_64& rng, int& fails) {
  constexpr int W = 2;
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
  passx_within_neon<NQ, ND, KB, MODE>(ST, u, v, n_lines);
  double err = 0;
  for (int l = 0; l < n_lines; ++l)
    for (int q = 0; q < NQ; ++q) {
      double r = 0;
      for (int i = 0; i < ND; ++i) r += S[q * ND + i] * u[(size_t)l * NDP + i];
      err = std::max(err, std::abs(r - v[(size_t)l * NQP + q]));
    }
  if (err > 1e-12) { printf("FAIL %s p=%d err=%.3e\n", name, ND - 1, err); ++fails; }
  if (g_check_only) { printf(" %7s", err > 1e-12 ? "FAIL" : "ok"); free(ST); free(u); free(v); return; }
  long inner = 1;
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    for (long r = 0; r < inner; ++r) { passx_within_neon<NQ, ND, KB, MODE>(ST, u, v, n_lines); asm volatile("" ::"r"(v) : "memory"); }
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 0.02) break;
    inner *= 2;
  }
  std::vector<double> ts;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (long it = 0; it < inner; ++it) { passx_within_neon<NQ, ND, KB, MODE>(ST, u, v, n_lines); asm volatile("" ::"r"(v) : "memory"); }
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
  }
  std::sort(ts.begin(), ts.end());
  const double med = ts[ts.size() / 2];
  const double useful = 2.0 * NQ * ND * (double)n_lines;      // real (unpadded) FLOPs
  printf(" %7.2f", useful / med * 1e-9);
  if (csv) fprintf(csv, "%s,%d,%d,%d,%d,%.6e,%.4f\n", name, W, ND - 1, NQ, ND, med, useful / med * 1e-9);
  free(ST); free(u); free(v);
}

template <int KB, int MODE>
static void sweep(const char* name, FILE* csv, int reps, std::mt19937_64& rng, int& fails) {
  printf("%-16s", name);
  run<3, 2, KB, MODE>(name, csv, reps, rng, fails);
  run<4, 3, KB, MODE>(name, csv, reps, rng, fails);
  run<5, 4, KB, MODE>(name, csv, reps, rng, fails);
  run<6, 5, KB, MODE>(name, csv, reps, rng, fails);
  run<7, 6, KB, MODE>(name, csv, reps, rng, fails);
  run<8, 7, KB, MODE>(name, csv, reps, rng, fails);
  run<9, 8, KB, MODE>(name, csv, reps, rng, fails);
  run<10, 9, KB, MODE>(name, csv, reps, rng, fails);
  printf("\n");
}

int main(int argc, char** argv) {
  int reps = 15;
  const char* path = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) path = argv[++a];
    else if (!strcmp(argv[a], "--check-only")) g_check_only = true;   // correctness only (e.g. under qemu)
  }
  FILE* csv = path ? fopen(path, "w") : nullptr;
  if (csv) fprintf(csv, "kernel,W,p,n_q,n_d,median_s,useful_gflops\n");
  std::mt19937_64 rng(3);
  int fails = 0;
  printf("useful GFLOP/s (unpadded)    p=   1       2       3       4       5       6       7       8\n");
  sweep<2, XN_BCAST>("neon_bcast_k2", csv, reps, rng, fails);
  sweep<2, XN_SCALAR>("neon_scalar_k2", csv, reps, rng, fails);
  sweep<2, XN_PERM>("neon_perm_k2", csv, reps, rng, fails);
  sweep<2, XN_LANE>("neon_lane_k2", csv, reps, rng, fails);
  sweep<4, XN_BCAST>("neon_bcast_k4", csv, reps, rng, fails);
  sweep<4, XN_SCALAR>("neon_scalar_k4", csv, reps, rng, fails);
  sweep<4, XN_PERM>("neon_perm_k4", csv, reps, rng, fails);
  sweep<4, XN_LANE>("neon_lane_k4", csv, reps, rng, fails);
  sweep<8, XN_BCAST>("neon_bcast_k8", csv, reps, rng, fails);
  sweep<8, XN_SCALAR>("neon_scalar_k8", csv, reps, rng, fails);
  sweep<8, XN_PERM>("neon_perm_k8", csv, reps, rng, fails);
  sweep<8, XN_LANE>("neon_lane_k8", csv, reps, rng, fails);
  printf("correctness: %s\n", fails ? "FAILED" : "all pass");
  if (csv) fclose(csv);
  return fails ? 1 : 0;
}
