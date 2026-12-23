// autotune.cpp - review row 5: the autotuning baseline the model has to beat.
//
// For every shape (W in {4, 8}, p = 1..8, n_q = p+2, n_d = p+1, x pass (n_out = n_q*n_d,
// n_in = 1, contracted index contiguous), in cache, the
// fair-comparison setup of test_tiled.cpp) it times EVERY fair candidate (direct fx_any and
// even-odd eo_any tiles) and keeps the fastest: that is an exhaustive autotuner. It records the
// tuning wall time (all candidate timings for that shape, calibration included) and, in a separate
// evaluation phase, times the tuner's pick and the model's picks (read from --picks, e.g.
// results/compare_selection_dev.csv) interleaved round-robin, so all of them see the same clock.
//
//   autotune [--reps 31] [--tune-reps R] [--picks FILE] [--rules pick_v1,pick_v2_clang] [--csv OUT] [--check]
//
// --tune-reps: repetitions per candidate while tuning (default = --reps); a cheaper tuner uses fewer.
// --check: correctness of every candidate vs the scalar reference only, no timing.
// Output CSV rows: phase (tune|eval), W, p, kernel, role, median_s, gflops, tune_wall_s.
#include "eo_basis.hpp"
#include "provenance.hpp"
#include "tiled.hpp"
#include "fixed.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace mfg;
using Fn = void (*)(const double*, const double*, double*, int, int, int);
struct K { const char* name; int W; Fn f; };

static void a_fx4_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<4, 2, 4>(S, u, v, q, d, s, 1); }
static void a_fx4_q4k2(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<4, 4, 2>(S, u, v, q, d, s, 1); }
static void a_eofx4_q1k4(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<4, 1, 4, false>(S, u, v, q, d, s, 1); }
static void a_eofx4_q2k2(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<4, 2, 2, false>(S, u, v, q, d, s, 1); }
#if defined(__AVX512F__)
static void a_fx8_q4k4(const double* S, const double* u, double* v, int q, int d, int s) { fx_any<8, 4, 4>(S, u, v, q, d, s, 1); }
static void a_eofx8_q2k4(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<8, 2, 4, false>(S, u, v, q, d, s, 1); }
static void a_eofx8_q4k2(const double* S, const double* u, double* v, int q, int d, int s) { eo_any<8, 4, 2, false>(S, u, v, q, d, s, 1); }
#endif

// the candidate sets of model_v2.FAIR / gen/compare_selection.py
static std::vector<K> candidates() {
  return {
      {"fx4_q2k4", 4, a_fx4_q2k4}, {"fx4_q4k2", 4, a_fx4_q4k2}, {"eofx4_q1k4", 4, a_eofx4_q1k4}, {"eofx4_q2k2", 4, a_eofx4_q2k2},
#if defined(__AVX512F__)
      {"fx8_q4k4", 8, a_fx8_q4k4}, {"eofx8_q2k4", 8, a_eofx8_q2k4}, {"eofx8_q4k2", 8, a_eofx8_q4k2},
#endif
  };
}

static double* aalloc(size_t n) {
  size_t bytes = ((n * sizeof(double) + 63) / 64) * 64;
  double* p = static_cast<double*>(std::aligned_alloc(64, bytes));
  std::memset(p, 0, bytes);
  return p;
}

static void make_sym(std::vector<double>& S, int nq, int nd, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  S.resize((size_t)nq * nd);
  for (auto& x : S) x = d(rng);
  for (int q = 0; q < nq; ++q)
    for (int i = 0; i < nd; ++i) {
      double a = S[q * nd + i], b = S[(nq - 1 - q) * nd + (nd - 1 - i)];
      S[q * nd + i] = S[(nq - 1 - q) * nd + (nd - 1 - i)] = 0.5 * (a + b);
    }
  mfg::eo_extend(S, nq, nd);   // even-odd tables, once per matrix
}

struct Shape {
  int W, p, nq, nd, s;
  std::vector<double> S;
  double *u, *v;
};

static long calibrate(const K& k, Shape& sh, double min_block_s) {
  long inner = 1;
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    for (long r = 0; r < inner; ++r) { k.f(sh.S.data(), sh.u, sh.v, sh.nq, sh.nd, sh.s); asm volatile("" ::"r"(sh.v) : "memory"); }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (dt >= min_block_s) return inner;
    inner *= 2;
  }
}

static double one_block(const K& k, Shape& sh, long inner) {
  auto t0 = std::chrono::steady_clock::now();
  for (long it = 0; it < inner; ++it) { k.f(sh.S.data(), sh.u, sh.v, sh.nq, sh.nd, sh.s); asm volatile("" ::"r"(sh.v) : "memory"); }
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / inner;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// picks[(W, p)][rule] = kernel name, from a CSV with columns W, p and one column per rule
static std::map<std::pair<int, int>, std::map<std::string, std::string>> read_picks(const char* path, const std::vector<std::string>& rules) {
  std::map<std::pair<int, int>, std::map<std::string, std::string>> out;
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
  std::string line;
  std::getline(f, line);
  std::vector<std::string> head;
  { std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) head.push_back(c); }
  auto col = [&](const std::string& n) { for (size_t i = 0; i < head.size(); ++i) if (head[i] == n) return (int)i; return -1; };
  int cW = col("W"), cp = col("p");
  while (std::getline(f, line)) {
    std::vector<std::string> c; std::stringstream ss(line); std::string x;
    while (std::getline(ss, x, ',')) c.push_back(x);
    if (cW < 0 || cp < 0 || (int)c.size() <= std::max(cW, cp)) continue;
    auto key = std::make_pair(atoi(c[cW].c_str()), atoi(c[cp].c_str()));
    for (const auto& r : rules) { int i = col(r); if (i >= 0 && i < (int)c.size()) out[key][r] = c[i]; }
  }
  return out;
}

int main(int argc, char** argv) {
  int reps = 31, tune_reps = -1;
  bool check = false;
  const char *csv = nullptr, *picks_path = nullptr;
  std::string rules_s = "pick_v1,pick_v2_clang";
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--tune-reps") && a + 1 < argc) tune_reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!strcmp(argv[a], "--picks") && a + 1 < argc) picks_path = argv[++a];
    else if (!strcmp(argv[a], "--rules") && a + 1 < argc) rules_s = argv[++a];
    else if (!strcmp(argv[a], "--check")) check = true;
  }
  if (tune_reps < 0) tune_reps = reps;
  std::vector<std::string> rules;
  { std::stringstream ss(rules_s); std::string r; while (std::getline(ss, r, ',')) rules.push_back(r); }
  auto ks = candidates();
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(-1, 1);

  // correctness of every candidate first (all three pass shapes of the operator)
  int fails = 0;
  for (int p = 1; p <= 8; ++p) {
    int nd = p + 1, nq = p + 2;
    std::vector<double> S; make_sym(S, nq, nd, rng);
    for (const K& k : ks)
      for (int s : {nd * nd, nd * nq, nq * nq}) {
        double *u = aalloc((size_t)s * nd * k.W), *v = aalloc((size_t)s * nq * k.W), *r = aalloc((size_t)s * nq * k.W);
        for (size_t j = 0; j < (size_t)s * nd * k.W; ++j) u[j] = dist(rng);
        k.f(S.data(), u, v, nq, nd, s);
        if (k.W == 4) contract_ref<4>(S.data(), u, r, nq, nd, s); else contract_ref<8>(S.data(), u, r, nq, nd, s);
        double e = 0, n = 0;
        for (size_t j = 0; j < (size_t)s * nq * k.W; ++j) { e = std::max(e, std::abs(v[j] - r[j])); n = std::max(n, std::abs(r[j])); }
        if (e > 1e-13 * std::max(1.0, n)) { printf("FAIL %s p=%d spec=%d err=%.3e\n", k.name, p, s, e); ++fails; }
        free(u); free(v); free(r);
      }
  }
  printf("correctness: %s (%zu candidates x p=1..8 x 3 pass shapes)\n", fails ? "FAILED" : "all pass", ks.size());
  if (fails) return 1;
  if (check) return 0;

  std::map<std::pair<int, int>, std::map<std::string, std::string>> picks;
  if (picks_path) picks = read_picks(picks_path, rules);
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "phase,W,p,kernel,role,median_s,gflops,tune_wall_s,%s\n", mfg::prov::header());
  const double min_block_s = 0.02;
  double total_tune = 0;
  for (int W : {4, 8}) {
    for (int p = 1; p <= 8; ++p) {
      std::vector<const K*> cand;
      for (const K& k : ks) if (k.W == W) cand.push_back(&k);
      if (cand.empty()) continue;
      Shape sh{W, p, p + 2, p + 1, (p + 2) * (p + 1), {}, nullptr, nullptr};
      make_sym(sh.S, sh.nq, sh.nd, rng);
      sh.u = aalloc((size_t)sh.s * sh.nd * W); sh.v = aalloc((size_t)sh.s * sh.nq * W);
      for (size_t j = 0; j < (size_t)sh.s * sh.nd * W; ++j) sh.u[j] = dist(rng);
      double fl = contract_flops(W, sh.nq, sh.nd, sh.s);
      // ---- tune: time every candidate, keep the fastest
      auto t0 = std::chrono::steady_clock::now();
      std::map<std::string, long> inner;
      std::map<std::string, double> tmed;
      for (const K* k : cand) {
        inner[k->name] = calibrate(*k, sh, min_block_s);
        std::vector<double> ts;
        for (int r = 0; r < tune_reps; ++r) ts.push_back(one_block(*k, sh, inner[k->name]));
        tmed[k->name] = median(ts);
      }
      double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      total_tune += wall;
      const K* best = *std::min_element(cand.begin(), cand.end(), [&](const K* a, const K* b) { return tmed[a->name] < tmed[b->name]; });
      for (const K* k : cand)
        if (f) fprintf(f, "tune,%d,%d,%s,%s,%.6e,%.4f,%.4f,%s\n", W, p, k->name, k == best ? "autotuner_pick" : "candidate",
                       tmed[k->name], fl / tmed[k->name] * 1e-9, wall, mfg::prov::row().c_str());
      // ---- evaluate: tuner pick and model picks, interleaved round-robin (same clock for all)
      std::vector<std::pair<std::string, const K*>> roles = {{"autotuner", best}};
      for (const auto& r : rules) {
        auto it = picks.find({W, p});
        if (it == picks.end() || !it->second.count(r)) continue;
        for (const K* k : cand) if (it->second.at(r) == k->name) roles.push_back({r, k});
      }
      std::vector<std::vector<double>> ts(roles.size());
      for (int rep = 0; rep < reps; ++rep)
        for (size_t i = 0; i < roles.size(); ++i) ts[i].push_back(one_block(*roles[i].second, sh, inner[roles[i].second->name]));
      for (size_t i = 0; i < roles.size(); ++i) {
        double m = median(ts[i]);
        if (f) fprintf(f, "eval,%d,%d,%s,%s,%.6e,%.4f,,%s\n", W, p, roles[i].second->name, roles[i].first.c_str(), m, fl / m * 1e-9, mfg::prov::row().c_str());
      }
      printf("W=%d p=%d: tuned %zu candidates in %.2f s, pick %s\n", W, p, cand.size(), wall, best->name);
      free(sh.u); free(sh.v);
    }
  }
  printf("total tuning wall time: %.2f s\n", total_tune);
  if (f) fclose(f);
  return 0;
}
