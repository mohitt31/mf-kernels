// test_tiled.cpp - correctness + in-cache throughput of the tiled seed kernels
// against the existing mf-kernels variants.
//
// Correctness: every kernel vs the scalar reference, p = 1..8, n_q = p+2,
// n_d = p+1 (CEED BP convention), random S, random u, all spectator sizes used
// by the three sum-factorization passes. Exit code != 0 on any mismatch.
//
// Throughput: one 1D contraction pass (n_out = n_q * n_d, n_in = 1: the x pass,
// contracted index contiguous; not the strided middle pass),
// data resident in L1/L2, median of R timed blocks. Reports GFLOP/s using the
// standard 2*n_q*n_d*n_spec*W count for every kernel (even-odd shows its saving
// as higher GFLOP/s). This is a DEVELOPMENT sanity check on whatever machine it
// runs on, not a paper measurement: paper numbers come from bench/ on Shakti.
#include "tiled.hpp"
#include "fixed.hpp"
#include "eo_basis.hpp"
#include "provenance.hpp"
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
struct K { const char* name; int W; Fn f; bool antisym = false; };

#define WRAP(name, ...) static void name(const double* S, const double* u, double* v, int q, int d, int s) { __VA_ARGS__(S, u, v, q, d, s); }
WRAP(k_avx2, mfk::apply_1d_avx2)
WRAP(k_blocked, mfk::apply_1d_avx2_blocked)
WRAP(k_eo, mfk::apply_1d_evenodd_rect)
WRAP(k_t4_q2k4, contract_tiled<4, 2, 4>)
WRAP(k_t4_q4k2, contract_tiled<4, 4, 2>)
WRAP(k_t4_q4k3, contract_tiled<4, 4, 3>)
WRAP(k_m4_q2k4, contract_tiled2<4, 2, 4>)
WRAP(k_m4_q4k2, contract_tiled2<4, 4, 2>)
static void k_eo4_q2k2(const double* S, const double* u, double* v, int q, int d, int s) { contract_eo_tiled<4, 2, 2, false>(S, u, v, q, d, s); }
static void k_eo4_q1k4(const double* S, const double* u, double* v, int q, int d, int s) { contract_eo_tiled<4, 1, 4, false>(S, u, v, q, d, s); }
static void k_eo4d_q2k2(const double* S, const double* u, double* v, int q, int d, int s) { contract_eo_tiled<4, 2, 2, true>(S, u, v, q, d, s); }
static void k_fx4_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<4, 2, 4>(S, u, v, q, d, s, 1); }
static void k_fx4_q4k2(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<4, 4, 2>(S, u, v, q, d, s, 1); }
static void k_eofx4_q2k2(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<4, 2, 2, false>(S, u, v, q, d, s, 1); }
static void k_eofx4_q1k4(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<4, 1, 4, false>(S, u, v, q, d, s, 1); }
static void k_eofx4d_q2k2(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<4, 2, 2, true>(S, u, v, q, d, s, 1); }
#if defined(__AVX512F__)
static void k_fx8_q4k4(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<8, 4, 4>(S, u, v, q, d, s, 1); }
static void k_eofx8_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<8, 2, 4, false>(S, u, v, q, d, s, 1); }
static void k_eofx8_q4k2(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<8, 4, 2, false>(S, u, v, q, d, s, 1); }
static void k_eofx8d_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<8, 2, 4, true>(S, u, v, q, d, s, 1); }
WRAP(k_m8_q4k4, contract_tiled2<8, 4, 4>)
static void k_eo8_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { contract_eo_tiled<8, 2, 4, false>(S, u, v, q, d, s); }
static void k_eo8d_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { contract_eo_tiled<8, 2, 4, true>(S, u, v, q, d, s); }
WRAP(k_t8_q4k4r, contract_tiled<8, 4, 4, BCAST_REG>)
WRAP(k_t8_q4k4m, contract_tiled<8, 4, 4, BCAST_MEM>)
WRAP(k_t8_q4k6r, contract_tiled<8, 4, 6, BCAST_REG>)
#endif

static std::vector<K> kernels() {
  std::vector<K> ks = {
      {"mfk_avx2", 4, k_avx2},     {"mfk_blocked", 4, k_blocked}, {"mfk_evenodd", 4, k_eo},
      {"t4_q2k4", 4, k_t4_q2k4},   {"t4_q4k2", 4, k_t4_q4k2},     {"t4_q4k3", 4, k_t4_q4k3},
      {"m4_q2k4", 4, k_m4_q2k4},   {"m4_q4k2", 4, k_m4_q4k2},
      {"eo4_q2k2", 4, k_eo4_q2k2}, {"eo4_q1k4", 4, k_eo4_q1k4},   {"eo4d_q2k2", 4, k_eo4d_q2k2, true},
      {"fx4_q2k4", 4, k_fx4_q2k4}, {"fx4_q4k2", 4, k_fx4_q4k2},
      {"eofx4_q2k2", 4, k_eofx4_q2k2}, {"eofx4_q1k4", 4, k_eofx4_q1k4}, {"eofx4d_q2k2", 4, k_eofx4d_q2k2, true},
#if defined(__AVX512F__)
      {"t8_q4k4_reg", 8, k_t8_q4k4r}, {"t8_q4k4_mem", 8, k_t8_q4k4m}, {"t8_q4k6_reg", 8, k_t8_q4k6r},
      {"m8_q4k4", 8, k_m8_q4k4},   {"eo8_q2k4", 8, k_eo8_q2k4},   {"eo8d_q2k4", 8, k_eo8d_q2k4, true},
      {"fx8_q4k4", 8, k_fx8_q4k4}, {"eofx8_q2k4", 8, k_eofx8_q2k4}, {"eofx8_q4k2", 8, k_eofx8_q4k2},
      {"eofx8d_q2k4", 8, k_eofx8d_q2k4, true},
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
  eo_extend(S, nq, nd);   // even-odd tables built once here, never in a kernel call
}

static void make_antisym(std::vector<double>& S, int nq, int nd, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  S.resize((size_t)nq * nd);
  for (auto& x : S) x = d(rng);
  for (int q = 0; q < nq; ++q)
    for (int i = 0; i < nd; ++i) {
      int q2 = nq - 1 - q, i2 = nd - 1 - i;
      if (q2 * nd + i2 < q * nd + i) continue;
      double a = S[q * nd + i], b = S[q2 * nd + i2];
      double m = 0.5 * (a - b);
      S[q * nd + i] = m; S[q2 * nd + i2] = -m;   // self-mirrored entry becomes 0
    }
  eo_extend(S, nq, nd);
}

// strided (n_in > 1) correctness of contract_mid and contract_mid_eo
static int test_strided(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(-1, 1);
  int fails = 0;
  for (int p = 1; p <= 8; ++p) {
    int nd = p + 1, nq = p + 2;
    std::vector<double> S, A;
    make_sym(S, nq, nd, rng); make_antisym(A, nq, nd, rng);
    int shapes[3][2] = {{nd * nd, 1}, {nd, nq}, {1, nq * nq}};   // passes x, y, z
    for (auto& sh : shapes) {
      int no = sh[0], ni = sh[1];
      size_t nu = (size_t)no * nd * ni * 4, nv = (size_t)no * nq * ni * 4;
      double* u = aalloc(nu); double* v = aalloc(nv); double* r = aalloc(nv);
      for (size_t j = 0; j < nu; ++j) u[j] = dist(rng);
      auto chk = [&](const char* nm, const std::vector<double>& M) {
        contract_mid_ref<4>(M.data(), u, r, nq, nd, no, ni);
        double e = 0, n = 0;
        for (size_t j = 0; j < nv; ++j) { e = std::max(e, std::abs(v[j] - r[j])); n = std::max(n, std::abs(r[j])); }
        if (e > 1e-13 * std::max(1.0, n)) { printf("FAIL strided %s p=%d out=%d in=%d err=%.3e\n", nm, p, no, ni, e); ++fails; }
      };
      contract_mid<4, 2, 4>(S.data(), u, v, nq, nd, no, ni); chk("mid<4,2,4>", S);
      contract_mid<4, 4, 2>(S.data(), u, v, nq, nd, no, ni); chk("mid<4,4,2>", S);
      contract_mid_eo<4, 2, 2, false>(S.data(), u, v, nq, nd, no, ni); chk("eo<4,2,2>", S);
      contract_mid_eo<4, 2, 2, true>(A.data(), u, v, nq, nd, no, ni); chk("eo_deriv<4,2,2>", A);
      fx_any<4, 2, 4>(S.data(), u, v, nq, nd, no, ni); chk("fx<4,2,4>", S);
      eo_any<4, 2, 2, false>(S.data(), u, v, nq, nd, no, ni); chk("eofx<4,2,2>", S);
      eo_any<4, 1, 4, false>(S.data(), u, v, nq, nd, no, ni); chk("eofx<4,1,4>", S);
      eo_any<4, 2, 2, true>(A.data(), u, v, nq, nd, no, ni); chk("eofx_deriv<4,2,2>", A);
      // transposed shapes (integration direction: rows = nd, contract = nq)
      {
        std::vector<double> St((size_t)nd * nq), At((size_t)nd * nq);
        for (int a = 0; a < nd; ++a) for (int c = 0; c < nq; ++c) { St[a * nq + c] = S[c * nd + a]; At[a * nq + c] = A[c * nd + a]; }
        eo_extend(St, nd, nq); eo_extend(At, nd, nq);
        size_t nu2 = (size_t)no * nq * ni * 4, nv2 = (size_t)no * nd * ni * 4;
        double* u2 = aalloc(nu2); double* v2 = aalloc(nv2); double* r2 = aalloc(nv2);
        for (size_t j = 0; j < nu2; ++j) u2[j] = dist(rng);
        auto chk2 = [&](const char* nm, const std::vector<double>& M) {
          contract_mid_ref<4>(M.data(), u2, r2, nd, nq, no, ni);
          double e = 0, n = 0;
          for (size_t j = 0; j < nv2; ++j) { e = std::max(e, std::abs(v2[j] - r2[j])); n = std::max(n, std::abs(r2[j])); }
          if (e > 1e-13 * std::max(1.0, n)) { printf("FAIL strided-T %s p=%d err=%.3e\n", nm, p, e); ++fails; }
        };
        fx_any<4, 2, 4>(St.data(), u2, v2, nd, nq, no, ni); chk2("fxT", St);
        eo_any<4, 2, 2, false>(St.data(), u2, v2, nd, nq, no, ni); chk2("eofxT", St);
        eo_any<4, 2, 2, true>(At.data(), u2, v2, nd, nq, no, ni); chk2("eofxT_deriv", At);
        free(u2); free(v2); free(r2);
      }
      free(u); free(v); free(r);
    }
  }
  printf("strided correctness (passes x/y/z, direct + even-odd values/derivs): %s\n", fails ? "FAILED" : "all pass");
  return fails;
}

int main(int argc, char** argv) {
  int reps = 31;
  double min_block_s = 0.02;
  const char* csv = nullptr;
  bool check_only = false;   // --check: correctness only, no timing
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!strcmp(argv[a], "--check")) check_only = true;
  }
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(-1, 1);
  auto ks = kernels();

  // ---------------- correctness
  int fails = 0;
  for (int p = 1; p <= 8; ++p) {
    int nd = p + 1, nq = p + 2;
    std::vector<double> Ssym, Santi;
    make_sym(Ssym, nq, nd, rng); make_antisym(Santi, nq, nd, rng);
    int specs[3] = {nd * nd, nd * nq, nq * nq};
    for (const K& k : ks)
      for (int s : specs) {
        const std::vector<double>& S = k.antisym ? Santi : Ssym;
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
  fails += test_strided(rng);
  if (fails) return 1;
  if (check_only) return 0;

  // ---------------- throughput: x pass (n_in = 1, contracted index contiguous), in cache
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "kernel,W,p,n_q,n_d,n_spec,median_s,gflops,pass,%s\n", mfg::prov::header());
  printf("\n%-14s", "GFLOP/s  p=");
  for (int p = 1; p <= 8; ++p) printf("%8d", p);
  printf("\n");
  for (const K& k : ks) {
    printf("%-14s", k.name);
    for (int p = 1; p <= 8; ++p) {
      int nd = p + 1, nq = p + 2, s = nq * nd;
      std::vector<double> S;
      if (k.antisym) make_antisym(S, nq, nd, rng); else make_sym(S, nq, nd, rng);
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
      if (f) fprintf(f, "%s,%d,%d,%d,%d,%d,%.6e,%.4f,x,%s\n", k.name, k.W, p, nq, nd, s, med, gf, mfg::prov::row().c_str());
      free(u); free(v);
    }
    printf("\n");
  }
  if (f) fclose(f);
  return 0;
}
