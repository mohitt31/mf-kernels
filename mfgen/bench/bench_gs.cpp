// bench_gs.cpp - gather / scatter (element restriction G and G^T) on their own, with
// hardware counters, for the Track J question "why is gather/scatter 18-24% of BP3 at
// p >= 4, and why did three alternative implementations not help on the dev VM?".
//
// Same mesh, numbering and batching as mfgen/bench/bench_op.cpp: [0,1]^3, n^3 Q_p
// elements, global nodes lexicographic with x fastest, element-local nodes i1 fastest,
// W elements per batch interleaved in SIMD lanes (u_e[j*W + l]).
//   gather : u_e[j*W+l]  = u_g[emap[e*nd3+j]]        for the W elements of a batch
//   scatter: v_g[emap[e*nd3+j]] += v_e[j*W+l]
// Modes:
//   idx   one indexed load / read-modify-write per node (bench_op's base path)
//   line  uses that the nd nodes along x of an element are consecutive in u_g:
//         one base index per (i3, i2) line, then nd contiguous accesses
// Phases are timed separately (gather only, scatter only) and together, each with its
// own counter readings. Element work is replaced by a copy u_e -> v_e so the
// compiler cannot drop the loads.
//
// Counters (perf_counters.hpp): cycles, ref-cycles, instructions, L1D / LLC / dTLB
// read misses (generic, no encodings needed); MFG_PERF_RAW=skx_mem adds Skylake-SP
// MEM_LOAD_RETIRED.{L1,L2,L3}_MISS, DTLB walks and L3-miss stall cycles.
//
// CSV, one row per repetition:
//   timestamp,git_sha,job_id,alloc_id,node,compiler,flags,binding,W,p,nelem,ndofs,mode,phase,rep,
//   time_s,ns_per_dof,bytes_est,gbs_est,<counters>
// bytes_est counts each global value read/written once per element visit (8 B) plus the
// index (4 B): a lower bound on the traffic, used for a rough GB/s, not a roofline claim.
//
//   g++ -O3 -march=native -std=c++17 mfgen/bench/bench_gs.cpp -o bench_gs
//   taskset -c 0 ./bench_gs --csv gs.csv [--W 8] [--pmin 1 --pmax 8] [--target 2000000] [--reps 11]
#include "perf_counters.hpp"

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

namespace {

const char* envs(const char* k, const char* d = "") {
  const char* v = std::getenv(k);
  return v ? v : d;
}
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Mesh {
  int n, p, nd, np1;
  long nelem, ndofs;
  std::vector<int> emap;  // [elem][nd^3], i1 fastest
  void build(int n_, int p_) {
    n = n_; p = p_; nd = p + 1; np1 = n * p + 1;
    nelem = (long)n * n * n;
    ndofs = (long)np1 * np1 * np1;
    emap.resize((size_t)nelem * nd * nd * nd);
    long e = 0;
    for (int ez = 0; ez < n; ++ez)
      for (int ey = 0; ey < n; ++ey)
        for (int ex = 0; ex < n; ++ex, ++e) {
          int* m = &emap[(size_t)e * nd * nd * nd];
          for (int i3 = 0; i3 < nd; ++i3)
            for (int i2 = 0; i2 < nd; ++i2)
              for (int i1 = 0; i1 < nd; ++i1)
                m[(i3 * nd + i2) * nd + i1] = ((ez * p + i3) * np1 + (ey * p + i2)) * np1 + (ex * p + i1);
        }
  }
};

int pick_n(int p, long target) {
  int n = (int)std::lround((std::cbrt((double)target) - 1.0) / p);
  return std::max(2, n);
}

// ---- kernels (W runtime; small fixed set instantiated for the compiler to vectorize) ----
template <int W>
void gather_idx(const Mesh& m, const double* ug, double* ue, long e0, int act) {
  const int nd3 = m.nd * m.nd * m.nd;
  for (int j = 0; j < nd3; ++j)
    for (int l = 0; l < W; ++l) ue[(size_t)j * W + l] = l < act ? ug[m.emap[(size_t)(e0 + l) * nd3 + j]] : 0.0;
}
template <int W>
void scatter_idx(const Mesh& m, double* vg, const double* ve, long e0, int act) {
  const int nd3 = m.nd * m.nd * m.nd;
  for (int l = 0; l < act; ++l)
    for (int j = 0; j < nd3; ++j) vg[m.emap[(size_t)(e0 + l) * nd3 + j]] += ve[(size_t)j * W + l];
}
template <int W>
void gather_line(const Mesh& m, const double* ug, double* ue, long e0, int act) {
  const int nd = m.nd, nd3 = nd * nd * nd;
  for (int l = 0; l < W; ++l) {
    if (l >= act) {
      for (int j = 0; j < nd3; ++j) ue[(size_t)j * W + l] = 0.0;
      continue;
    }
    const int* em = &m.emap[(size_t)(e0 + l) * nd3];
    for (int r = 0; r < nd * nd; ++r) {
      const double* src = ug + em[r * nd];
      for (int i1 = 0; i1 < nd; ++i1) ue[(size_t)(r * nd + i1) * W + l] = src[i1];
    }
  }
}
template <int W>
void scatter_line(const Mesh& m, double* vg, const double* ve, long e0, int act) {
  const int nd = m.nd, nd3 = nd * nd * nd;
  for (int l = 0; l < act; ++l) {
    const int* em = &m.emap[(size_t)(e0 + l) * nd3];
    for (int r = 0; r < nd * nd; ++r) {
      double* dst = vg + em[r * nd];
      for (int i1 = 0; i1 < nd; ++i1) dst[i1] += ve[(size_t)(r * nd + i1) * W + l];
    }
  }
}

template <int W>
struct Runner {
  static double run(const Mesh& m, const std::string& mode, int phase, const double* ug, double* vg, double* ue,
                    double* ve) {
    const int nd3 = m.nd * m.nd * m.nd;
    const long nb = (m.nelem + W - 1) / W;
    const bool line = mode == "line";
    double sink = 0;
    if (phase != 0) std::fill(vg, vg + m.ndofs, 0.0);
    for (long b = 0; b < nb; ++b) {
      const long e0 = b * W;
      const int act = (int)std::min<long>(W, m.nelem - e0);
      if (phase != 1) {  // gather
        line ? gather_line<W>(m, ug, ue, e0, act) : gather_idx<W>(m, ug, ue, e0, act);
        if (phase == 0) sink += ue[(size_t)(b % nd3) * W];
      }
      if (phase == 2) std::memcpy(ve, ue, sizeof(double) * nd3 * W);
      if (phase != 0) line ? scatter_line<W>(m, vg, ve, e0, act) : scatter_idx<W>(m, vg, ve, e0, act);
    }
    return sink;
  }
};

}  // namespace

int main(int argc, char** argv) {
  long target = 2000000;
  int reps = 11, pmin = 1, pmax = 8, W = 8;
  const char* csv = nullptr;
  std::string modes = "idx,line";
  for (int a = 1; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--target") && a + 1 < argc) target = std::atol(argv[++a]);
    else if (!std::strcmp(argv[a], "--reps") && a + 1 < argc) reps = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--pmin") && a + 1 < argc) pmin = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--pmax") && a + 1 < argc) pmax = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--W") && a + 1 < argc) W = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!std::strcmp(argv[a], "--modes") && a + 1 < argc) modes = argv[++a];
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[a]);
      return 2;
    }
  }
  if (W != 4 && W != 8) {
    std::fprintf(stderr, "--W must be 4 or 8 (elements per batch, as in bench_op)\n");
    return 2;
  }
  std::vector<mfgperf::Event> ev = mfgperf::default_events();
  for (auto& e : mfgperf::generic_cache_events()) ev.push_back(e);
  for (auto& e : mfgperf::raw_events_from_env()) ev.push_back(e);
  mfgperf::Counters ctr(ev);
  if (!ctr.any()) std::fprintf(stderr, "note: hardware counters unavailable here; counter columns stay empty\n");
  FILE* f = csv ? std::fopen(csv, "w") : nullptr;
  if (csv && !f) {
    std::perror(csv);
    return 1;
  }
  if (f)
    std::fprintf(f,
                 "timestamp,git_sha,job_id,alloc_id,node,compiler,flags,binding,W,p,nelem,ndofs,mode,phase,rep,"
                 "time_s,ns_per_dof,bytes_est,gbs_est,%s\n",
                 ctr.csv_header().c_str());
  const long tstamp = (long)std::time(nullptr);
  const char* phase_name[3] = {"gather", "scatter", "gather+scatter"};
  std::printf("%-3s %-5s %-15s %-10s %-11s %-8s\n", "p", "mode", "phase", "ndofs", "median_s", "ns/DOF");
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> dist(-1, 1);
  for (int p = pmin; p <= pmax; ++p) {
    Mesh m;
    m.build(pick_n(p, target), p);
    const int nd3 = m.nd * m.nd * m.nd;
    std::vector<double> ug(m.ndofs), vg(m.ndofs);
    for (auto& x : ug) x = dist(rng);
    std::vector<double> ue((size_t)nd3 * W), ve((size_t)nd3 * W);
    // correctness: idx and line must agree (gather+scatter of ones counts node multiplicity)
    {
      std::vector<double> a(m.ndofs), b(m.ndofs);
      auto both = [&](const char* md, std::vector<double>& out) {
        if (W == 8) Runner<8>::run(m, md, 2, ug.data(), out.data(), ue.data(), ve.data());
        else Runner<4>::run(m, md, 2, ug.data(), out.data(), ue.data(), ve.data());
      };
      both("idx", a);
      both("line", b);
      double err = 0;
      for (long i = 0; i < m.ndofs; ++i) err = std::max(err, std::abs(a[i] - b[i]));
      if (err > 0) {
        std::fprintf(stderr, "p=%d: idx and line disagree (%.3e)\n", p, err);
        return 3;
      }
    }
    const double bytes_one = (double)m.nelem * nd3 * (8.0 + 4.0);
    size_t mpos = 0;
    while (mpos <= modes.size()) {
      size_t me = modes.find(',', mpos);
      if (me == std::string::npos) me = modes.size();
      const std::string mode = modes.substr(mpos, me - mpos);
      mpos = me + 1;
      if (mode.empty()) continue;
      for (int phase = 0; phase < 3; ++phase) {
        std::vector<double> ts(reps);
        double sink = 0;
        for (int r = -1; r < reps; ++r) {  // r = -1: warm-up
          ctr.start();
          const double t0 = now_s();
          sink += (W == 8) ? Runner<8>::run(m, mode, phase, ug.data(), vg.data(), ue.data(), ve.data())
                           : Runner<4>::run(m, mode, phase, ug.data(), vg.data(), ue.data(), ve.data());
          const double dt = now_s() - t0;
          ctr.stop();
          if (r < 0) continue;
          ts[r] = dt;
          // scatter is a read-modify-write: 2x the value traffic of a gather
          const double bytes = phase == 0 ? bytes_one : (phase == 1 ? bytes_one + m.nelem * nd3 * 8.0
                                                                    : 2 * bytes_one + m.nelem * nd3 * 8.0);
          if (f)
            std::fprintf(f, "%ld,%s,%s,%s,%s,%s,\"%s\",%s,%d,%d,%ld,%ld,%s,%s,%d,%.6e,%.4f,%.0f,%.3f,%s\n", tstamp,
                         envs("MFG_GIT_SHA", "unknown"), envs("MFG_JOB_ID", "local"), envs("MFG_ALLOC_ID", "0"),
                         envs("MFG_NODE", "local"), envs("MFG_COMPILER", "unknown"), envs("MFG_FLAGS", ""),
                         envs("MFG_BINDING", "unknown"), W, p, m.nelem, m.ndofs, mode.c_str(), phase_name[phase], r,
                         dt, dt / m.ndofs * 1e9, bytes, bytes / dt * 1e-9, ctr.csv_values().c_str());
        }
        std::sort(ts.begin(), ts.end());
        const double med = ts[ts.size() / 2];
        std::printf("%-3d %-5s %-15s %-10ld %-11.4e %-8.3f%s\n", p, mode.c_str(), phase_name[phase], m.ndofs, med,
                    med / m.ndofs * 1e9, sink == 12345.678 ? " " : "");
      }
    }
  }
  if (f) std::fclose(f);
  return 0;
}
