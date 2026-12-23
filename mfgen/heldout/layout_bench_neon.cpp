// layout_bench_neon.cpp - NEON (W = 2) port of kernels/layout_bench.cpp for the Apple M4:
// full BP1 mass operator (interp, quadrature scaling, integration) per element in the
// CROSS-element layout (2 elements in the lanes, contract_fx<2,...>) vs the WITHIN-element
// layout (x contiguous, padded to 2), p = 1..8. WITHIN's x passes use passx_within_neon in
// the four lane-broadcast forms of within_neon.hpp (BCAST ld1r / SCALAR ldr+fmla-by-element /
// PERM dup / LANE fmla-laneq); its y and z passes are contract_fx<2,...> as on x86.
//
// Every variant is checked against a scalar reference on the same elements. A pool of
// elements small enough to stay in L2 is cycled (gather/scatter excluded for both layouts).
// --check-only prints ok/FAIL per case and skips timing (used under qemu-aarch64 on x86).
//
// Build (macOS, Apple clang):
//   clang++ -O3 -mcpu=apple-m4 -std=c++17 -DNDEBUG -Imfgen/kernels -Imfgen/heldout \
//           mfgen/heldout/layout_bench_neon.cpp -o layout_bench_neon
// Cross build (Linux):  aarch64-linux-gnu-g++ -O3 -march=armv8.2-a -std=c++17 ... (same -I)
#include "layout.hpp"
#include "within_neon.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(__ARM_NEON)
#error "layout_bench_neon.cpp needs an AArch64 (NEON) target"
#endif

using namespace mfg;

namespace mfg {
// WITHIN BP1 with the NEON x pass; y/z passes identical to bp1_within in layout.hpp.
template <int NQ, int ND, int KBX, int MODE, int QB, int KB>
MFG_INLINE void bp1_within_neon(const double* STB, const double* STBt, const double* B, const double* Bt,
                                const double* U, double* V, const double* qd,
                                double* t1, double* t2, double* Q) {
  constexpr int W = 2;
  constexpr int NQP = padw<NQ, W>();
  constexpr int NQB = NQP / W;
  passx_within_neon<NQ, ND, KBX, MODE>(STB, U, t1, ND * ND);        // [i3][i2][NQP]
  contract_fx<W, NQ, ND, QB, KB>(B, t1, t2, ND, NQB);                // [i3][q2][NQP]
  contract_fx<W, NQ, ND, QB, KB>(B, t2, Q,  1,  NQ * NQB);           // [q3][q2][NQP]
  constexpr size_t n = (size_t)NQ * NQ * NQP;
  for (size_t i = 0; i < n; ++i) Q[i] *= qd[i];                      // padded lanes stay 0
  contract_fx<W, ND, NQ, QB, KB>(Bt, Q,  t2, 1,  NQ * NQB);          // [a3][q2][NQP]
  contract_fx<W, ND, NQ, QB, KB>(Bt, t2, t1, ND, NQB);               // [a3][a2][NQP]
  passx_within_neon<ND, NQ, KBX, MODE>(STBt, t1, V, ND * ND);        // [a3][a2][NDP]
}
} // namespace mfg

static double* aalloc(size_t n) {   // 128-byte lines on Apple cores
  size_t b = ((n * sizeof(double) + 127) / 128) * 128;
  double* p = (double*)std::aligned_alloc(128, b ? b : 128);
  memset(p, 0, b ? b : 128);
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
static bool g_check_only = false;
static constexpr int W = 2;
static constexpr int POOL = 32;   // elements cycled (L2-resident for p <= 8)

template <int NQ, int ND>
struct Case {
  std::vector<double> B, Bt, u, qd, vref;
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

static void report(const char* layout, const char* variant, int p, int nq, int nd, double t_per_elem, double ws_kib, double err) {
  const bool bad = err > 1e-11;
  if (bad) { ++g_fails; fprintf(stderr, "FAIL %s/%s W=2 p=%d relerr=%.3e\n", layout, variant, p, err); }
  if (g_check_only) { printf(" %7s", bad ? "FAIL" : "ok"); return; }
  const double gf = bp1_flops(nq, nd) / t_per_elem * 1e-9;
  printf(" %7.2f%s", gf, bad ? "!" : "");
  if (g_csv) fprintf(g_csv, "%s,%s,%d,%d,%d,%d,%.6e,%.4f,%.2f,%.2e\n", layout, variant, W, p, nq, nd, t_per_elem, gf, ws_kib, err);
}

template <int NQ, int ND, int QB, int KB>
static void run_cross(const char* name, std::mt19937_64& rng) {
  Case<NQ, ND> c(rng);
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
  const double t = g_check_only ? 1.0 : time_med(body, g_reps) / POOL;
  report("cross", name, ND - 1, NQ, ND, t, cross_ws_doubles(W, NQ, ND) * 8 / 1024.0, c.check(v));
  free(U); free(V); free(qd); free(t1); free(t2); free(Q);
}

template <int NQ, int ND, int KBX, int MODE, int QB, int KB>
static void run_within(const char* name, std::mt19937_64& rng) {
  Case<NQ, ND> c(rng);
  constexpr int NDP = padw<ND, W>(), NQP = padw<NQ, W>();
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
      bp1_within_neon<NQ, ND, KBX, MODE, QB, KB>(STB, STBt, c.B.data(), c.Bt.data(), U + e * nU, V + e * nU, qd + e * nQ, t1, t2, Q);
    asm volatile("" ::"r"(V) : "memory");
  };
  body();
  std::vector<double> v(c.u.size());
  for (int e = 0; e < POOL; ++e)
    for (int l = 0; l < ND * ND; ++l) for (int i = 0; i < ND; ++i)
      v[(size_t)e * ND * ND * ND + (size_t)l * ND + i] = V[e * nU + (size_t)l * NDP + i];
  const double t = g_check_only ? 1.0 : time_med(body, g_reps) / POOL;
  report("within", name, ND - 1, NQ, ND, t, within_ws_doubles(W, NQ, ND) * 8 / 1024.0, c.check(v));
  free(STB); free(STBt); free(U); free(V); free(qd); free(t1); free(t2); free(Q);
}

template <int QB, int KB>
static void sweep_cross(const char* name, std::mt19937_64& rng) {
  printf("cross  %-20s", name);
  run_cross<3, 2, QB, KB>(name, rng);  run_cross<4, 3, QB, KB>(name, rng);
  run_cross<5, 4, QB, KB>(name, rng);  run_cross<6, 5, QB, KB>(name, rng);
  run_cross<7, 6, QB, KB>(name, rng);  run_cross<8, 7, QB, KB>(name, rng);
  run_cross<9, 8, QB, KB>(name, rng);  run_cross<10, 9, QB, KB>(name, rng);
  printf("\n"); fflush(stdout);
}
template <int KBX, int MODE, int QB, int KB>
static void sweep_within(const char* name, std::mt19937_64& rng) {
  printf("within %-20s", name);
  run_within<3, 2, KBX, MODE, QB, KB>(name, rng);  run_within<4, 3, KBX, MODE, QB, KB>(name, rng);
  run_within<5, 4, KBX, MODE, QB, KB>(name, rng);  run_within<6, 5, KBX, MODE, QB, KB>(name, rng);
  run_within<7, 6, KBX, MODE, QB, KB>(name, rng);  run_within<8, 7, KBX, MODE, QB, KB>(name, rng);
  run_within<9, 8, KBX, MODE, QB, KB>(name, rng);  run_within<10, 9, KBX, MODE, QB, KB>(name, rng);
  printf("\n"); fflush(stdout);
}

int main(int argc, char** argv) {
  const char* path = nullptr;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) g_reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) path = argv[++a];
    else if (!strcmp(argv[a], "--check-only")) g_check_only = true;
  }
  g_csv = (path && !g_check_only) ? fopen(path, "w") : nullptr;
  if (g_csv) fprintf(g_csv, "layout,variant,W,p,n_q,n_d,sec_per_elem,useful_gflops,ws_kib,relerr\n");
  std::mt19937_64 rng(11);
  printf("BP1 mass operator, NEON W=2, %s                 p=   1       2       3       4       5       6       7       8\n",
         g_check_only ? "correctness only" : "useful GFLOP/s per element");
  if (!g_check_only) {
    printf("ws KiB cross  W=2           ");
    for (int p = 1; p <= 8; ++p) printf(" %7.1f", cross_ws_doubles(W, p + 2, p + 1) * 8 / 1024.0);
    printf("\nws KiB within W=2           ");
    for (int p = 1; p <= 8; ++p) printf(" %7.1f", within_ws_doubles(W, p + 2, p + 1) * 8 / 1024.0);
    printf("\n");
  }
  sweep_cross<2, 4>("neon_q2k4", rng);
  sweep_cross<4, 2>("neon_q4k2", rng);
  sweep_within<2, XN_BCAST, 4, 2>("neon_bcast_k2", rng);
  sweep_within<4, XN_BCAST, 4, 2>("neon_bcast_k4", rng);
  sweep_within<2, XN_SCALAR, 4, 2>("neon_scalar_k2", rng);
  sweep_within<4, XN_SCALAR, 4, 2>("neon_scalar_k4", rng);
  sweep_within<2, XN_PERM, 4, 2>("neon_perm_k2", rng);
  sweep_within<4, XN_PERM, 4, 2>("neon_perm_k4", rng);
  sweep_within<2, XN_LANE, 4, 2>("neon_lane_k2", rng);
  sweep_within<4, XN_LANE, 4, 2>("neon_lane_k4", rng);
  printf("correctness: %s\n", g_fails ? "FAILED" : "all pass");
  if (g_csv) fclose(g_csv);
  return g_fails ? 1 : 0;
}
