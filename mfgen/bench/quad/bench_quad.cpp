// bench_quad.cpp - kernel-level timings for the three quadrature rules (Track J), with
// per-kernel hardware counters (effective clock, AVX frequency licenses).
//
// One build = one generated table (see gen_quad_bench.py, build_quad.sh):
//   c++ -O3 -std=c++17 -march=... -DQUAD_TABLE='"gen/quad_W8_q1.hpp"'
//       (continued) -Imfgen/kernels -Ibenchmarks/mfem-comparison/include mfgen/bench/quad/bench_quad.cpp
//
// For every table entry (kernel x shape x value/derivative):
//   1. build the real 1D matrix: GLL nodal basis (n_d = p+1) at n_q Gauss points,
//      values B or derivatives dB, transposed for the integration orientation,
//   2. check the kernel against a scalar reference (max abs error, scaled),
//   3. time --reps repetitions on the "fair" geometry of mfgen.py regret
//      (n_out = rows * contracted, n_in = 1, data in L1/L2), each repetition long
//      enough (--min-ms) for the counters, with counters read around that one loop.
//
// CSV, one row per repetition:
//   timestamp,git_sha,job_id,alloc_id,node,compiler,flags,W,rule,nq,nd,p,orient,kernel,alg,qb,kb,
//   deriv,rows,contract,n_out,n_in,inner,rep,time_s,gflops,max_err,nominal_ghz,eff_ghz,<counters>
// gflops uses the standard FLOP count 2*rows*contract*n_out*n_in*W for every kernel
// (even-odd gets credit for the FLOPs it saves, as in the fair comparison).
// eff_ghz = cycles / ref_cycles * nominal_ghz (empty if counters are unavailable).
//
// Run pinned: taskset -c 0 ./bench_quad_W8_q1 --csv out.csv [--reps 11] [--min-ms 5] [--pmax 8]
// Correctness only (no timing, for machines that must not be used for timing): --check-only
#include "eo_basis.hpp"
#include "provenance.hpp"
#include "fixed.hpp"
#include "numerics.hpp"
#include "../perf_counters.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

namespace mfgq {
using Fn = void (*)(const double*, const double*, double*, int, int, int, int);
struct Entry {
  const char* name;
  int W, rule, nq, nd, p;
  const char* orient;
  const char* alg;
  int qb, kb;
  bool deriv;
  int rows, contract;  // kernel shape: v has `rows`, S is rows x contract
  Fn fn;
};
}  // namespace mfgq

#ifndef QUAD_TABLE
#error "define QUAD_TABLE, e.g. -DQUAD_TABLE='\"gen/quad_W4_q2.hpp\"'"
#endif
#include QUAD_TABLE

namespace {

const char* envs(const char* k, const char* d = "") {
  const char* v = std::getenv(k);
  return v ? v : d;
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double* aalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, n * sizeof(double) + 64)) std::abort();
  return static_cast<double*>(p);
}

// rows x contract matrix for this entry (row-major, S[r*contract + c])
std::vector<double> matrix_for(const mfgq::Entry& e) {
  std::vector<double> nodes, qx, qw, val, der;
  num::gauss_lobatto(e.nd, nodes);
  num::gauss_legendre(e.nq, qx, qw);
  std::vector<double> B((size_t)e.nq * e.nd), dB((size_t)e.nq * e.nd);
  for (int q = 0; q < e.nq; ++q) {
    num::lagrange_at(nodes, qx[q], val, der);
    for (int i = 0; i < e.nd; ++i) {
      B[(size_t)q * e.nd + i] = val[i];
      dB[(size_t)q * e.nd + i] = der[i];
    }
  }
  const std::vector<double>& M = e.deriv ? dB : B;
  if (std::strcmp(e.orient, "interp") == 0) { std::vector<double> R = M; mfg::eo_extend(R, e.nq, e.nd); return R; }  // nq x nd (+ even-odd tables)
  std::vector<double> T((size_t)e.nd * e.nq);           // integration: nd x nq (transpose)
  for (int q = 0; q < e.nq; ++q)
    for (int i = 0; i < e.nd; ++i) T[(size_t)i * e.nq + q] = M[(size_t)q * e.nd + i];
  mfg::eo_extend(T, e.nd, e.nq);   // even-odd tables, once
  return T;
}

// v[((o*R+r)*ni+j)*W+l] = sum_c S[r*C+c] u[((o*C+c)*ni+j)*W+l]
void reference(const double* S, const double* u, double* v, int R, int C, int no, int ni, int W) {
  for (int o = 0; o < no; ++o)
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < ni; ++j)
        for (int l = 0; l < W; ++l) {
          double s = 0;
          for (int c = 0; c < C; ++c) s += S[(size_t)r * C + c] * u[(((size_t)o * C + c) * ni + j) * W + l];
          v[(((size_t)o * R + r) * ni + j) * W + l] = s;
        }
}

}  // namespace

int main(int argc, char** argv) {
  const char* csv = nullptr;
  int reps = 11, pmin = 1, pmax = 8;
  double min_ms = 5.0;
  const char* only = nullptr;
  bool check_only = false;   // correctness against the scalar reference only, no timing
  for (int a = 1; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--check-only")) { check_only = true; continue; }
    if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!std::strcmp(argv[a], "--reps") && a + 1 < argc) reps = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--min-ms") && a + 1 < argc) min_ms = std::atof(argv[++a]);
    else if (!std::strcmp(argv[a], "--pmin") && a + 1 < argc) pmin = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--pmax") && a + 1 < argc) pmax = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--kernel") && a + 1 < argc) only = argv[++a];
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[a]);
      return 2;
    }
  }
  std::vector<mfgperf::Event> ev = mfgperf::default_events();
  for (auto& e : mfgperf::raw_events_from_env()) ev.push_back(e);
  mfgperf::Counters ctr(ev);
  const double nominal = mfgperf::nominal_ghz();
  if (!ctr.any()) std::fprintf(stderr, "note: hardware counters unavailable here; counter columns stay empty\n");

  FILE* f = csv ? std::fopen(csv, "w") : nullptr;
  if (csv && !f) {
    std::perror(csv);
    return 1;
  }
  if (f)
    std::fprintf(f,
                 "timestamp,git_sha,job_id,alloc_id,node,compiler,flags,W,rule,nq,nd,p,orient,kernel,alg,qb,kb,"
                 "deriv,rows,contract,n_out,n_in,inner,rep,time_s,gflops,max_err,nominal_ghz,eff_ghz,%s\n",
                 ctr.csv_header().c_str());
  const long tstamp = (long)std::time(nullptr);
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> dist(-1, 1);
  int wrong = 0, n_done = 0;
  std::printf("%-12s %-4s %-6s %-3s %-6s %-5s %-9s %-8s %s\n", "kernel", "rule", "orient", "p", "deriv", "shape",
              "GFLOP/s", "eff_GHz", "max_err");
  for (const mfgq::Entry& e : MFGQ_TABLE) {
    if (e.p < pmin || e.p > pmax) continue;
    if (only && std::strcmp(only, e.name)) continue;
    const int R = e.rows, C = e.contract, W = e.W;
    const int no = R * C, ni = 1;
    const std::vector<double> S = matrix_for(e);
    const size_t nu = (size_t)no * C * ni * W, nv = (size_t)no * R * ni * W;
    double* u = aalloc(nu);
    double* v = aalloc(nv);
    double* r = aalloc(nv);
    for (size_t i = 0; i < nu; ++i) u[i] = dist(rng);
    // correctness
    e.fn(S.data(), u, v, R, C, no, ni);
    reference(S.data(), u, r, R, C, no, ni, W);
    double err = 0, nrm = 0;
    for (size_t i = 0; i < nv; ++i) {
      err = std::max(err, std::abs(v[i] - r[i]));
      nrm = std::max(nrm, std::abs(r[i]));
    }
    err /= std::max(1.0, nrm);
    const bool bad = err > 1e-12;
    wrong += bad;
    if (check_only) {
      if (bad) std::printf("%-12s q%-3d %-6s %-3d %-6s %2dx%-2d WRONG max_err %.1e\n", e.name, e.rule, e.orient, e.p,
                           e.deriv ? "deriv" : "value", R, C, err);
      ++n_done;
      std::free(u); std::free(v); std::free(r);
      continue;
    }
    // calibrate inner iterations to about min_ms per repetition
    int inner = 1;
    for (;;) {
      const double t0 = now_s();
      for (int it = 0; it < inner; ++it) e.fn(S.data(), u, v, R, C, no, ni);
      const double dt = now_s() - t0;
      if (dt * 1e3 >= min_ms || inner > (1 << 26)) break;
      inner *= 2;
    }
    const double flops = 2.0 * R * C * (double)no * ni * W * inner;
    std::vector<double> ts(reps);
    double med_ghz = -1;
    std::vector<double> ghz;
    for (int rep = 0; rep < reps; ++rep) {
      ctr.start();
      const double t0 = now_s();
      for (int it = 0; it < inner; ++it) e.fn(S.data(), u, v, R, C, no, ni);
      const double dt = now_s() - t0;
      ctr.stop();
      ts[rep] = dt;
      const double cyc = ctr.value("cycles"), ref = ctr.value("ref_cycles");
      const double eff = (cyc > 0 && ref > 0 && nominal > 0) ? cyc / ref * nominal : -1;
      if (eff > 0) ghz.push_back(eff);
      if (f) {
        char effs[32] = "";
        if (eff > 0) std::snprintf(effs, sizeof(effs), "%.4f", eff);
        std::fprintf(f,
                     "%ld,%s,%s,%s,%s,%s,\"%s\",%d,%d,%d,%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6e,%.4f,%.3e,%.3f,%s,%s\n",
                     tstamp, mfg::prov::git().c_str(), envs("MFG_JOB_ID", "local"), envs("MFG_ALLOC_ID", "0"),
                     mfg::prov::node().c_str(), mfg::prov::compiler().c_str(), mfg::prov::flags().c_str(), W, e.rule,
                     e.nq, e.nd, e.p, e.orient, e.name, e.alg, e.qb, e.kb, (int)e.deriv, R, C, no, ni, inner, rep, dt,
                     flops / dt * 1e-9, err, nominal, effs, ctr.csv_values().c_str());
      }
    }
    if (!ghz.empty()) {
      std::sort(ghz.begin(), ghz.end());
      med_ghz = ghz[ghz.size() / 2];
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-12s q%-3d %-6s %-3d %-6s %2dx%-2d %-9.2f %-8.3f %.1e%s\n", e.name, e.rule, e.orient, e.p,
                e.deriv ? "deriv" : "value", R, C, flops / ts[ts.size() / 2] * 1e-9, med_ghz, err,
                bad ? "  WRONG" : "");
    ++n_done;
    std::free(u);
    std::free(v);
    std::free(r);
  }
  if (f) std::fclose(f);
  std::printf("%d entries, %d wrong\n", n_done, wrong);
  return wrong ? 3 : 0;
}
