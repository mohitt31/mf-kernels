// bench_eo_trackK.cpp - INDICATIVE ONLY (noisy 2-core dev VM, no pinned clock):
// in-cache time of each emitted vs template even-odd kernel of eo512_tu.cpp,
// middle-pass geometry (n_out = ND, n_in = NQ), median of 15 blocks of >= 20 ms.
#include "../kernels/eo_basis.hpp"
#include "eo512_tu.cpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include <dlfcn.h>
typedef void (*KFn)(const double*, const double*, double*, int, int);
static double med_time(KFn f, const double* S, const double* u, double* v, int no, int ni) {
  long inner = 1;
  for (;;) { auto t0 = std::chrono::steady_clock::now(); for (long r = 0; r < inner; ++r) { f(S, u, v, no, ni); asm volatile("" ::"r"(v) : "memory"); }
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 0.02) break; inner *= 2; }
  std::vector<double> ts;
  for (int k = 0; k < 15; ++k) { auto t0 = std::chrono::steady_clock::now(); for (long r = 0; r < inner; ++r) { f(S, u, v, no, ni); asm volatile("" ::"r"(v) : "memory"); }
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner); }
  std::sort(ts.begin(), ts.end()); return ts[7];
}
int main(int argc, char** argv) {
  const int W = argc > 1 ? atoi(argv[1]) : 8;
  const int tiles8[2][2] = {{2, 4}, {4, 2}}, tiles4[2][2] = {{2, 2}, {1, 4}};
  std::mt19937_64 rng(3); std::uniform_real_distribution<double> d(-1, 1);
  printf("kernel,p,t_tmpl_ns,t_gen_ns,gen_over_tmpl\n");
  for (int t = 0; t < 2; ++t) for (int p = 3; p <= 8; ++p) {
    const int NQ = p + 2, ND = p + 1, QB = W == 8 ? tiles8[t][0] : tiles4[t][0], KB = W == 8 ? tiles8[t][1] : tiles4[t][1];
    char a[96], b[96];
    snprintf(a, 96, "audit_tmpl_e%d_%dx%d_q%dk%d", W, NQ, ND, QB, KB); snprintf(b, 96, "audit_gen_e%d_%dx%d_q%dk%d", W, NQ, ND, QB, KB);
    KFn ft = (KFn)dlsym(RTLD_DEFAULT, a), fg = (KFn)dlsym(RTLD_DEFAULT, b);
    std::vector<double> S((size_t)NQ * ND); for (auto& x : S) x = d(rng); mfg::eo_extend(S, NQ, ND);
    const int no = ND, ni = NQ;
    double* u = (double*)aligned_alloc(64, (size_t)no * ND * ni * W * 8); double* v = (double*)aligned_alloc(64, (size_t)no * NQ * ni * W * 8);
    for (size_t j = 0; j < (size_t)no * ND * ni * W; ++j) u[j] = d(rng);
    double tt = 1e9, tg = 1e9;
    for (int rep = 0; rep < 3; ++rep) { tt = std::min(tt, med_time(ft, S.data(), u, v, no, ni)); tg = std::min(tg, med_time(fg, S.data(), u, v, no, ni)); }
    printf("%s,%d,%.1f,%.1f,%.3f\n", b + 10, p, tt * 1e9, tg * 1e9, tg / tt);
    free(u); free(v);
  }
}
