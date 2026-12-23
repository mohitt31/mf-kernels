// layout_bench.cpp - Claim C1 end to end at element level: full BP1 mass operator
// (interp, quadrature scaling, integration) in CROSS-element vs WITHIN-element
// layout, p = 1..8, AVX2 (W=4) and AVX-512 (W=8), WITHIN in BCAST and PERM form.
//
// Both layouts are checked against a scalar reference on the same elements.
// A pool of elements small enough to stay in L2 is cycled, so the measurement is
// compute + L1/L2 working set, not DRAM (gather/scatter excluded for both; noted).
// Output: useful (unpadded) GFLOP/s per variant, plus the scratch working set in
// KiB so the L1 cliff can be read off. Development numbers only.
#include "provenance.hpp"
#include "layout.hpp"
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
  double* p = (double*)std::aligned_alloc(64, b ? b : 64);
  memset(p, 0, b ? b : 64);
  return p;
}

struct Ref {  // scalar reference for one element, x fastest, unpadded
  int nq, nd;
  std::vector<double> B, Bt;
  void apply(const double* u, const double* qd, double* v) const {
    std::vector<double> a((size_t)nd * nd * nq), b((size_t)nd * nq * nq), Q((size_t)nq * nq * nq);
    for (int i3 = 0; i3 < nd; ++i3) for (int i2 = 0; i2 < nd; ++i2) for (int q1 = 0; q1 < nq; ++q1) {
      double s = 0; for (int i1 = 0; i1 < nd; ++i1) s += B[q1 * nd + i1] * u[(i3 * nd + i2) * nd + i1];
      a[(i3 * nd + i2) * nq + q1] = s; }
    for (int i3 = 0; i3 < nd; ++i3) for (int q2 = 0; q2 < nq; ++q2) for (int q1 = 0; q1 < nq; ++q1) {
      double s = 0; for (int i2 = 0; i2 < nd; ++i2) s += B[q2 * nd + i2] * a[(i3 * nd + i2) * nq + q1];
      b[(i3 * nq + q2) * nq + q1] = s; }
    for (int q3 = 0; q3 < nq; ++q3) for (int q2 = 0; q2 < nq; ++q2) for (int q1 = 0; q1 < nq; ++q1) {
      double s = 0; for (int i3 = 0; i3 < nd; ++i3) s += B[q3 * nd + i3] * b[(i3 * nq + q2) * nq + q1];
      Q[(q3 * nq + q2) * nq + q1] = s * qd[(q3 * nq + q2) * nq + q1]; }
    for (int a3 = 0; a3 < nd; ++a3) for (int q2 = 0; q2 < nq; ++q2) for (int q1 = 0; q1 < nq; ++q1) {
      double s = 0; for (int q3 = 0; q3 < nq; ++q3) s += Bt[a3 * nq + q3] * Q[(q3 * nq + q2) * nq + q1];
      b[(a3 * nq + q2) * nq + q1] = s; }
    for (int a3 = 0; a3 < nd; ++a3) for (int a2 = 0; a2 < nd; ++a2) for (int q1 = 0; q1 < nq; ++q1) {
      double s = 0; for (int q2 = 0; q2 < nq; ++q2) s += Bt[a2 * nq + q2] * b[(a3 * nq + q2) * nq + q1];
      a[(a3 * nd + a2) * nq + q1] = s; }
    for (int a3 = 0; a3 < nd; ++a3) for (int a2 = 0; a2 < nd; ++a2) for (int a1 = 0; a1 < nd; ++a1) {
      double s = 0; for (int q1 = 0; q1 < nq; ++q1) s += Bt[a1 * nq + q1] * a[(a3 * nd + a2) * nq + q1];
      v[(a3 * nd + a2) * nd + a1] = s; }
  }
};

template <class F> static double time_med(F&& f, int reps) {
  long inner = 1;
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    for (long r = 0; r < inner; ++r) f();
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 0.02) break;
    inner *= 2;
  }
  std::vector<double> ts;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (long it = 0; it < inner; ++it) f();
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner);
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

static FILE* g_csv = nullptr;
static int g_fails = 0;
static int g_reps = 9;
static constexpr int POOL = 32;   // elements cycled (L2-resident for p <= 8)

template <int W, int NQ, int ND>
struct Case {
  static constexpr int NDP = padw<ND, W>(), NQP = padw<NQ, W>();
  std::vector<double> B, Bt;
  std::vector<double> u, qd;           // reference data, [e][...] unpadded
  std::vector<double> vref;
  Ref ref;
  explicit Case(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> d(-1, 1), pos(0.5, 1.5);
    B.resize(NQ * ND); Bt.resize(ND * NQ);
    for (int q = 0; q < NQ; ++q) for (int i = 0; i < ND; ++i) { B[q * ND + i] = d(rng); Bt[i * NQ + q] = B[q * ND + i]; }
    u.resize((size_t)POOL * ND * ND * ND); qd.resize((size_t)POOL * NQ * NQ * NQ);
    for (auto& x : u) x = d(rng);
    for (auto& x : qd) x = pos(rng);
    ref = Ref{NQ, ND, B, Bt};
    vref.resize(u.size());
    for (int e = 0; e < POOL; ++e)
      ref.apply(&u[(size_t)e * ND * ND * ND], &qd[(size_t)e * NQ * NQ * NQ], &vref[(size_t)e * ND * ND * ND]);
  }
  double check(const std::vector<double>& v) const {
    double err = 0, mx = 0;
    for (size_t i = 0; i < v.size(); ++i) { err = std::max(err, std::abs(v[i] - vref[i])); mx = std::max(mx, std::abs(vref[i])); }
    return err / (mx > 0 ? mx : 1);
  }
};

static void report(const char* layout, const char* variant, int W, int p, int nq, int nd, double t_per_elem, double ws_kib, double err) {
  const double gf = bp1_flops(nq, nd) / t_per_elem * 1e-9;
  printf(" %7.2f", gf);
  if (err > 1e-11) { printf("!"); ++g_fails; fprintf(stderr, "FAIL %s/%s W=%d p=%d relerr=%.3e\n", layout, variant, W, p, err); }
  if (g_csv) fprintf(g_csv, "%s,%s,%d,%d,%d,%d,%.6e,%.4f,%.2f,%.2e,%s\n", layout, variant, W, p, nq, nd, t_per_elem, gf, ws_kib, err, mfg::prov::row().c_str());
}

template <int W, int NQ, int ND, int QB, int KB>
static void run_cross(const char* name, std::mt19937_64& rng) {
  Case<W, NQ, ND> c(rng);
  constexpr int NB = POOL / W;
  const size_t nU = (size_t)ND * ND * ND * W, nQ = (size_t)NQ * NQ * NQ * W;
  double* U = aalloc(NB * nU); double* V = aalloc(NB * nU); double* qd = aalloc(NB * nQ);
  double* t1 = aalloc((size_t)ND * ND * NQ * W); double* t2 = aalloc((size_t)ND * NQ * NQ * W); double* Q = aalloc(nQ);
  for (int e = 0; e < POOL; ++e) {
    const int b = e / W, l = e % W;
    for (size_t k = 0; k < (size_t)ND * ND * ND; ++k) U[b * nU + k * W + l] = c.u[(size_t)e * ND * ND * ND + k];
    for (size_t k = 0; k < (size_t)NQ * NQ * NQ; ++k) qd[b * nQ + k * W + l] = c.qd[(size_t)e * NQ * NQ * NQ + k];
  }
  auto body = [&] {
    for (int b = 0; b < NB; ++b) bp1_cross<W, NQ, ND, QB, KB>(c.B.data(), c.Bt.data(), U + b * nU, V + b * nU, qd + b * nQ, t1, t2, Q);
    asm volatile("" ::"r"(V) : "memory");
  };
  body();
  std::vector<double> v(c.u.size());
  for (int e = 0; e < POOL; ++e) {
    const int b = e / W, l = e % W;
    for (size_t k = 0; k < (size_t)ND * ND * ND; ++k) v[(size_t)e * ND * ND * ND + k] = V[b * nU + k * W + l];
  }
  const double t = time_med(body, g_reps) / POOL;
  report("cross", name, W, ND - 1, NQ, ND, t, cross_ws_doubles(W, NQ, ND) * 8 / 1024.0, c.check(v));
  free(U); free(V); free(qd); free(t1); free(t2); free(Q);
}

template <int W, int NQ, int ND, int KBX, int MODE, int QB, int KB>
static void run_within(const char* name, std::mt19937_64& rng) {
  using C = Case<W, NQ, ND>;
  C c(rng);
  constexpr int NDP = C::NDP, NQP = C::NQP;
  const size_t nU = (size_t)ND * ND * NDP, nQ = (size_t)NQ * NQ * NQP;
  double* STB = aalloc((size_t)ND * NQP); double* STBt = aalloc((size_t)NQ * NDP);
  make_ST<W, NQ, ND>(c.B.data(), STB);
  make_ST<W, ND, NQ>(c.Bt.data(), STBt);
  double* U = aalloc(POOL * nU); double* V = aalloc(POOL * nU); double* qd = aalloc(POOL * nQ);
  double* t1 = aalloc((size_t)ND * ND * NQP); double* t2 = aalloc((size_t)ND * NQ * NQP); double* Q = aalloc(nQ);
  for (int e = 0; e < POOL; ++e) {
    for (int l = 0; l < ND * ND; ++l) for (int i = 0; i < ND; ++i)
      U[e * nU + (size_t)l * NDP + i] = c.u[(size_t)e * ND * ND * ND + (size_t)l * ND + i];
    for (int l = 0; l < NQ * NQ; ++l) for (int q = 0; q < NQ; ++q)
      qd[e * nQ + (size_t)l * NQP + q] = c.qd[(size_t)e * NQ * NQ * NQ + (size_t)l * NQ + q];
  }
  auto body = [&] {
    for (int e = 0; e < POOL; ++e)
      bp1_within<W, NQ, ND, KBX, MODE, QB, KB>(STB, STBt, c.B.data(), c.Bt.data(), U + e * nU, V + e * nU, qd + e * nQ, t1, t2, Q);
    asm volatile("" ::"r"(V) : "memory");
  };
  body();
  std::vector<double> v(c.u.size());
  for (int e = 0; e < POOL; ++e)
    for (int l = 0; l < ND * ND; ++l) for (int i = 0; i < ND; ++i)
      v[(size_t)e * ND * ND * ND + (size_t)l * ND + i] = V[e * nU + (size_t)l * NDP + i];
  const double t = time_med(body, g_reps) / POOL;
  report("within", name, W, ND - 1, NQ, ND, t, within_ws_doubles(W, NQ, ND) * 8 / 1024.0, c.check(v));
  free(STB); free(STBt); free(U); free(V); free(qd); free(t1); free(t2); free(Q);
}

template <int W, int QB, int KB>
static void sweep_cross(const char* name, std::mt19937_64& rng) {
  printf("cross  %-20s", name);
  run_cross<W, 3, 2, QB, KB>(name, rng);  run_cross<W, 4, 3, QB, KB>(name, rng);
  run_cross<W, 5, 4, QB, KB>(name, rng);  run_cross<W, 6, 5, QB, KB>(name, rng);
  run_cross<W, 7, 6, QB, KB>(name, rng);  run_cross<W, 8, 7, QB, KB>(name, rng);
  run_cross<W, 9, 8, QB, KB>(name, rng);  run_cross<W, 10, 9, QB, KB>(name, rng);
  printf("\n");
}
template <int W, int KBX, int MODE, int QB, int KB>
static void sweep_within(const char* name, std::mt19937_64& rng) {
  printf("within %-20s", name);
  run_within<W, 3, 2, KBX, MODE, QB, KB>(name, rng);  run_within<W, 4, 3, KBX, MODE, QB, KB>(name, rng);
  run_within<W, 5, 4, KBX, MODE, QB, KB>(name, rng);  run_within<W, 6, 5, KBX, MODE, QB, KB>(name, rng);
  run_within<W, 7, 6, KBX, MODE, QB, KB>(name, rng);  run_within<W, 8, 7, KBX, MODE, QB, KB>(name, rng);
  run_within<W, 9, 8, KBX, MODE, QB, KB>(name, rng);  run_within<W, 10, 9, KBX, MODE, QB, KB>(name, rng);
  printf("\n");
}

static void ws_line(int W) {
  printf("ws KiB cross  W=%d           ", W);
  for (int p = 1; p <= 8; ++p) printf(" %7.1f", cross_ws_doubles(W, p + 2, p + 1) * 8 / 1024.0);
  printf("\nws KiB within W=%d           ", W);
  for (int p = 1; p <= 8; ++p) printf(" %7.1f", within_ws_doubles(W, p + 2, p + 1) * 8 / 1024.0);
  printf("\n");
}

// High-p extension (p = 9..15), best variants only, compiled with -DMFG_LAYOUT_EXT.
// Looks for the L2 cliff of the CROSS layout and the padding sweet spots of WITHIN
// (n_q a multiple of W: p = 14 for W = 8, p = 10 and 14 for W = 4).
#if defined(MFG_LAYOUT_EXT)
template <int W, int NQ, int ND> static void ext_one(std::mt19937_64& rng) {
  printf("p=%2d  ws cross %7.1f KiB  within %6.1f KiB |", ND - 1, cross_ws_doubles(W, NQ, ND) * 8 / 1024.0,
         within_ws_doubles(W, NQ, ND) * 8 / 1024.0);
  run_cross<W, NQ, ND, 2, 4>("q2k4", rng);
  run_cross<W, NQ, ND, 4, 2>("q4k2", rng);
  run_within<W, NQ, ND, 4, X_BCAST, 4, 2>("bcast_k4", rng);
  run_within<W, NQ, ND, 4, X_PERM, 4, 2>("perm_k4", rng);
  printf("\n");
}
template <int W> static void ext_sweep(std::mt19937_64& rng) {
  printf("W=%d  columns: cross_q2k4 cross_q4k2 within_bcast_k4 within_perm_k4\n", W);
  ext_one<W, 11, 10>(rng); ext_one<W, 12, 11>(rng); ext_one<W, 13, 12>(rng);
  ext_one<W, 14, 13>(rng); ext_one<W, 15, 14>(rng); ext_one<W, 16, 15>(rng); ext_one<W, 17, 16>(rng);
}
#endif

int main(int argc, char** argv) {
  const char* path = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) g_reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) path = argv[++a];
  }
  g_csv = path ? fopen(path, "w") : nullptr;
  if (g_csv) fprintf(g_csv, "layout,variant,W,p,n_q,n_d,sec_per_elem,useful_gflops,ws_kib,relerr,%s\n", mfg::prov::header());
  std::mt19937_64 rng(11);
#if defined(MFG_LAYOUT_EXT)
  ext_sweep<4>(rng);
#if defined(__AVX512F__)
  ext_sweep<8>(rng);
#endif
  printf("correctness: %s\n", g_fails ? "FAILED" : "all pass");
  if (g_csv) fclose(g_csv);
  return g_fails ? 1 : 0;
#endif
  printf("BP1 mass operator, useful GFLOP/s per element        p=   1       2       3       4       5       6       7       8\n");
  ws_line(4);
  sweep_cross<4, 2, 4>("avx2_q2k4", rng);
  sweep_cross<4, 4, 2>("avx2_q4k2", rng);
  sweep_within<4, 2, X_BCAST, 4, 2>("avx2_bcast_k2", rng);
  sweep_within<4, 4, X_BCAST, 4, 2>("avx2_bcast_k4", rng);
  sweep_within<4, 2, X_PERM, 4, 2>("avx2_perm_k2", rng);
  sweep_within<4, 4, X_PERM, 4, 2>("avx2_perm_k4", rng);
#if defined(__AVX512F__)
  ws_line(8);
  sweep_cross<8, 2, 4>("avx512_q2k4", rng);
  sweep_cross<8, 4, 2>("avx512_q4k2", rng);
  sweep_within<8, 2, X_BCAST, 4, 2>("avx512_bcast_k2", rng);
  sweep_within<8, 4, X_BCAST, 4, 2>("avx512_bcast_k4", rng);
  sweep_within<8, 2, X_PERM, 4, 2>("avx512_perm_k2", rng);
  sweep_within<8, 4, X_PERM, 4, 2>("avx512_perm_k4", rng);
#endif
  printf("correctness: %s\n", g_fails ? "FAILED" : "all pass");
  if (g_csv) fclose(g_csv);
  return g_fails ? 1 : 0;
}
