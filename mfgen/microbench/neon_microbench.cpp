// neon_microbench.cpp - Apple M-series (or any AArch64) FMA latency / throughput,
// to fill mfgen/machines/apple_m4.yaml with MEASURED values.
//
// Runs k independent fmla chains (k = 1..24) for a fixed number of FMAs and
// reports FMAs per nanosecond. With latency L and P FMA pipes:
//   k * (1/L) FMAs per cycle while k < L*P   (latency bound, grows linearly in k)
//   P FMAs per cycle once k >= L*P            (throughput bound, plateau)
// so the plateau gives P*f and the knee gives L*P. A dependent fmla chain (k=1)
// gives f/L. Combine with a scalar dependent-add clock estimate for f.
//
// Build & run on the Mac (Apple clang):
//   clang++ -O2 -std=c++17 mfgen/microbench/neon_microbench.cpp -o neon_mb && ./neon_mb --csv m4_fma.csv
// Keep the Mac on power, close heavy apps, run 3 times.
#if !defined(__aarch64__)
#error "neon_microbench.cpp is for AArch64 (Apple M-series) only"
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Each macro expands to one fmla on accumulator register v<i>, sources v30, v31.
#define F(i) "fmla v" #i ".2d, v30.2d, v31.2d\n\t"

template <int K>
static double run_chains(long iters) {
  double t0 = now_s();
  for (long it = 0; it < iters; ++it) {
    // 8 rounds of K independent fmla per iteration
    if constexpr (K == 1)  asm volatile(F(0) F(0) F(0) F(0) F(0) F(0) F(0) F(0) ::: "v0", "memory");
    if constexpr (K == 2)  asm volatile(F(0) F(1) F(0) F(1) F(0) F(1) F(0) F(1) F(0) F(1) F(0) F(1) F(0) F(1) F(0) F(1) ::: "v0", "v1", "memory");
    if constexpr (K == 4)  { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) ::: "v0","v1","v2","v3","memory"); }
    if constexpr (K == 8)  { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) ::: "v0","v1","v2","v3","v4","v5","v6","v7","memory"); }
    if constexpr (K == 12) { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","memory"); }
    if constexpr (K == 16) { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","memory"); }
    if constexpr (K == 20) { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16) F(17) F(18) F(19) ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","memory"); }
    if constexpr (K == 24) { for (int r = 0; r < 8; ++r) asm volatile(F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","memory"); }
  }
  const double fmas = (K == 1 ? 8.0 : (K == 2 ? 16.0 : 8.0 * K)) * iters;
  return fmas / (now_s() - t0) * 1e-9;   // FMAs per ns
}

// scalar dependent add chain on a REGISTER operand (immediate adds can be eliminated on some cores)
static double clock_est(long iters) {
  long x = 1, y = 3;
  double t0 = now_s();
  for (long it = 0; it < iters; ++it) {
    asm volatile("add %0, %0, %1\n\tadd %0, %0, %1\n\tadd %0, %0, %1\n\tadd %0, %0, %1\n\t"
                 "add %0, %0, %1\n\tadd %0, %0, %1\n\tadd %0, %0, %1\n\tadd %0, %0, %1"
                 : "+r"(x) : "r"(y));
  }
  return 8.0 * iters / (now_s() - t0) * 1e-9;   // GHz if add latency = 1
}

template <class Fn>
static double med(Fn f, int reps) {
  std::vector<double> v;
  for (int i = 0; i < reps; ++i) v.push_back(f());
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  const char* csv = nullptr;
  int reps = 9;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
  }
  const long IT = 20000000;
  double ghz = med([&] { return clock_est(IT); }, reps);
  printf("clock estimate (dependent add chain): %.3f GHz\n", ghz);
  struct R { int k; double fpns; };
  std::vector<R> rs = {
      {1, med([&] { return run_chains<1>(IT); }, reps)},   {2, med([&] { return run_chains<2>(IT); }, reps)},
      {4, med([&] { return run_chains<4>(IT / 4); }, reps)}, {8, med([&] { return run_chains<8>(IT / 8); }, reps)},
      {12, med([&] { return run_chains<12>(IT / 12); }, reps)}, {16, med([&] { return run_chains<16>(IT / 16); }, reps)},
      {20, med([&] { return run_chains<20>(IT / 20); }, reps)}, {24, med([&] { return run_chains<24>(IT / 24); }, reps)}};
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "k_chains,fma_per_ns,fma_per_cycle_est,clock_ghz_est\n");
  printf("%8s %12s %16s\n", "chains", "FMA/ns", "FMA/cycle(est)");
  for (auto& r : rs) {
    printf("%8d %12.3f %16.3f\n", r.k, r.fpns, r.fpns / ghz);
    if (f) fprintf(f, "%d,%.5f,%.5f,%.5f\n", r.k, r.fpns, r.fpns / ghz, ghz);
  }
  const double lat = ghz / rs[0].fpns;   // cycles per dependent fmla
  const double plateau = rs.back().fpns / ghz;
  printf("\nFMA latency ~ %.2f cycles, plateau ~ %.2f FMA/cycle -> chains needed ~ %.0f\n", lat, plateau, lat * plateau);
  if (f) fclose(f);
  return 0;
}
