// bench_op_neon.cpp - held-out architecture (Apple M-series / any AArch64 with NEON):
// full CEED BP1 / BP3 operator apply  v = G^T B^T D B G u  with the mf-gen kernels at
// W = 2 (Vec<2> in tiled.hpp: 2 doubles per 128-bit register, 32 registers).
//
// Same mesh, basis, FLOP convention and CSV schema (blueprint section 6.6) as
// mfgen/bench/bench_op.cpp, but self-contained: no AVX headers, so it builds with
// Apple clang on an M4 and with any aarch64 cross compiler.
//
// Variants (all transpose-free, strided contractions; see operator_fused.hpp):
//   naive        scalar strided reference (correctness reference)
//   mid_n2q2k4   runtime-shape tiled direct           (contract_mid<2,2,4>)
//   fx_n2q2k4    compile-time-shape direct            (fx_any<2,2,4>)
//   fx_n2q4k4    compile-time-shape direct, 16 chains (fx_any<2,4,4>)
//   eo_n2q2k4    compile-time-shape even-odd          (eo_any<2,2,4,*>)
//   eo_n2q4k2    compile-time-shape even-odd          (eo_any<2,4,2,*>)
// NEON has 32 vector registers like AVX-512 but only 2 lanes, and Apple P-cores
// have 4 FP pipes, so the minimum chain count is L x 4 = 16: the q4k4 tiles exist
// for that reason (blueprint 2.4).
//
// Usage: bench_op_neon [--target N] [--reps R] [--op bp1|bp3|both] [--pmin a] [--pmax b]
//                      [--variant list] [--csv path] [--no-check]
#include "eo_basis.hpp"
#include "provenance.hpp"
#include "numerics.hpp"
#include "tiled.hpp"
#include "operator_fused.hpp"
#include "fixed.hpp"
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

static constexpr int W = 2;

// identical to mfk::bp1_flops_per_cell / bp3_flops_per_cell (bp_operator.hpp), copied
// because that header pulls in the AVX kernels
static double bp1_flops_per_cell(int nq, int nd) {
  double interp = 2.0 * ((double)nq * nd * nd * nd + (double)nq * nq * nd * nd + (double)nq * nq * nq * nd);
  double D = (double)nq * nq * nq;
  double integ = 2.0 * ((double)nd * nq * nq * nq + (double)nd * nd * nq * nq + (double)nd * nd * nd * nq);
  return interp + D + integ;
}
static double bp3_flops_per_cell(int nq, int nd) {
  double grad = 3.0 * 2.0 * ((double)nq * nd * nd * nd + (double)nq * nq * nd * nd + (double)nq * nq * nq * nd);
  double D = 15.0 * (double)nq * nq * nq;
  double integ = 3.0 * 2.0 * ((double)nd * nq * nq * nq + (double)nd * nd * nq * nq + (double)nd * nd * nd * nq);
  return grad + D + integ;
}

static double* aalloc(size_t n) {
  void* p = nullptr;
  size_t bytes = ((n * sizeof(double) + 63) / 64) * 64;
  if (posix_memalign(&p, 64, bytes ? bytes : 64)) { fprintf(stderr, "alloc failed\n"); exit(1); }
  memset(p, 0, bytes ? bytes : 64);
  return (double*)p;
}
struct Buf {
  double* p = nullptr;
  explicit Buf(size_t n) : p(aalloc(n)) {}
  ~Buf() { free(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  double* get() const { return p; }
};

static void M_ref(const double* S, const double* u, double* v, int q, int d, int no, int ni) { mfg::contract_mid_ref<W>(S, u, v, q, d, no, ni); }
static void M_mid(const double* S, const double* u, double* v, int q, int d, int no, int ni) { mfg::contract_mid<W, 2, 4>(S, u, v, q, d, no, ni); }

struct Variant { const char* name; mfg::MidFn Mv, Md; const char* eo; const char* tile; };

static const char* envs(const char* k, const char* d = "") { const char* v = getenv(k); return v ? v : d; }
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Mesh {   // structured Q_p mesh on [0,1]^3, lexicographic, element nodes i1 fastest
  int n, p, nd, nq, np1;
  long nelem, ndofs;
  double h;
  std::vector<int> emap;
  void build(int n_, int p_) {
    n = n_; p = p_; nd = p + 1; nq = p + 2; np1 = n * p + 1; h = 1.0 / n;
    nelem = (long)n * n * n; ndofs = (long)np1 * np1 * np1;
    emap.resize((size_t)nelem * nd * nd * nd);
    long e = 0;
    for (int ez = 0; ez < n; ++ez) for (int ey = 0; ey < n; ++ey) for (int ex = 0; ex < n; ++ex, ++e) {
      int* m = &emap[(size_t)e * nd * nd * nd];
      for (int i3 = 0; i3 < nd; ++i3) for (int i2 = 0; i2 < nd; ++i2) for (int i1 = 0; i1 < nd; ++i1)
        m[(i3 * nd + i2) * nd + i1] = ((ez * p + i3) * np1 + (ey * p + i2)) * np1 + (ex * p + i1);
    }
  }
};
static int pick_n(int p, long target) { return std::max(2, (int)std::lround((std::cbrt((double)target) - 1.0) / p)); }

int main(int argc, char** argv) {
  long target = 2000000;
  int reps = 21, pmin = 1, pmax = 8;
  const char *op_sel = "both", *csv = nullptr, *var_sel = "all";
  bool check = true;
  for (int a = 1; a < argc; ++a) {
    if (!strcmp(argv[a], "--target") && a + 1 < argc) target = atol(argv[++a]);
    else if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--op") && a + 1 < argc) op_sel = argv[++a];
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
    else if (!strcmp(argv[a], "--variant") && a + 1 < argc) var_sel = argv[++a];
    else if (!strcmp(argv[a], "--pmin") && a + 1 < argc) pmin = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--pmax") && a + 1 < argc) pmax = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--no-check")) check = false;
  }
  std::vector<Variant> variants = {
      {"naive", M_ref, M_ref, "direct", "q1k1"},
      {"mid_n2q2k4", M_mid, M_mid, "direct", "q2k4"},
      {"fx_n2q2k4", mfg::fx_any<W, 2, 4>, mfg::fx_any<W, 2, 4>, "direct", "q2k4"},
      {"fx_n2q4k4", mfg::fx_any<W, 4, 4>, mfg::fx_any<W, 4, 4>, "direct", "q4k4"},
      {"eo_n2q2k4", mfg::eo_any<W, 2, 4, false>, mfg::eo_any<W, 2, 4, true>, "eo_all", "q2k4"},
      {"eo_n2q4k2", mfg::eo_any<W, 4, 2, false>, mfg::eo_any<W, 4, 2, true>, "eo_all", "q4k2"},
  };
  if (strcmp(var_sel, "all")) {
    std::vector<Variant> keep{variants[0]};   // naive kept as the correctness reference
    for (size_t i = 1; i < variants.size(); ++i) if (strstr(var_sel, variants[i].name)) keep.push_back(variants[i]);
    variants.swap(keep);
  }
  FILE* f = csv ? fopen(csv, "w") : nullptr;
  if (f) fprintf(f, "timestamp,git_sha,job_id,alloc_id,node,arch,isa,compiler,flags,variant,layout,"
                    "eo_mode,tile,p,q,bp,geometry,nelem,ndofs,nranks,nthreads,binding,rep,time_s,"
                    "dofs_per_s,gflops,max_rel_err_vs_naive\n");
  const long tstamp = (long)time(nullptr);
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> dist(-1, 1);
  int wrong = 0;
  printf("%-4s %-3s %-11s %-9s %-9s %-11s %-10s %-9s\n", "op", "p", "variant", "elems", "uniqueDOF", "median_s", "GDOF/s", "GFLOP/s");
  for (int which = 0; which < 2; ++which) {
    const bool is_bp1 = which == 0;
    const char* opname = is_bp1 ? "BP1" : "BP3";
    if (is_bp1 && !strcmp(op_sel, "bp3")) continue;
    if (!is_bp1 && !strcmp(op_sel, "bp1")) continue;
    for (int p = pmin; p <= pmax; ++p) {
      const int nd = p + 1, nq = p + 2, nd3 = nd * nd * nd, nq3 = nq * nq * nq;
      Mesh mesh; mesh.build(pick_n(p, target), p);
      const long nelem = mesh.nelem;
      const int nbatch = (int)((nelem + W - 1) / W);
      std::vector<double> B, dB, qx, qw, nodes; num::build_B(p, B, dB, qx, qw, nodes);
      std::vector<double> Bt(nd * nq), dBt(nd * nq);
      for (int i = 0; i < nd; ++i) for (int q = 0; q < nq; ++q) { Bt[i * nq + q] = B[q * nd + i]; dBt[i * nq + q] = dB[q * nd + i]; }
      mfg::eo_extend(B, nq, nd); mfg::eo_extend(dB, nq, nd); mfg::eo_extend(Bt, nd, nq); mfg::eo_extend(dBt, nd, nq);   // setup, once
      std::vector<double> qd1((size_t)nq3 * W), qd6((size_t)nq3 * 6 * W);
      const double detJ = std::pow(mesh.h * 0.5, 3), mscale = mesh.h * 0.5;
      for (int q1 = 0; q1 < nq; ++q1) for (int q2 = 0; q2 < nq; ++q2) for (int q3 = 0; q3 < nq; ++q3) {
        const int Q = (q1 * nq + q2) * nq + q3; const double w = qw[q1] * qw[q2] * qw[q3];
        for (int l = 0; l < W; ++l) {
          qd1[(size_t)Q * W + l] = w * detJ;
          const double m = w * mscale; double* d = &qd6[(size_t)Q * 6 * W];
          d[0 * W + l] = m; d[1 * W + l] = 0; d[2 * W + l] = 0; d[3 * W + l] = m; d[4 * W + l] = 0; d[5 * W + l] = m;
        }
      }
      std::vector<double> ug(mesh.ndofs), vg(mesh.ndofs);
      for (auto& x : ug) x = dist(rng);
      Buf ue((size_t)nd3 * W), ve((size_t)nd3 * W), t1((size_t)nq3 * W), t2((size_t)nq3 * W), Q((size_t)nq3 * W);
      Buf Gx((size_t)nq3 * W), Gy((size_t)nq3 * W), Gz((size_t)nq3 * W), acc((size_t)nd3 * W);
      Buf tx((size_t)nq3 * W), ta((size_t)nq3 * W), tb((size_t)nq3 * W), tc((size_t)nq3 * W);
      auto apply = [&](const Variant& V) {
        std::fill(vg.begin(), vg.end(), 0.0);
        for (int b = 0; b < nbatch; ++b) {
          const long e0 = (long)b * W;
          const int act = (int)std::min((long)W, nelem - e0);
          for (int j = 0; j < nd3; ++j) for (int l = 0; l < W; ++l)
            ue.get()[(size_t)j * W + l] = l < act ? ug[mesh.emap[(size_t)(e0 + l) * nd3 + j]] : 0.0;
          if (is_bp1)
            mfg::bp1_elem_f<W>(V.Mv, B.data(), Bt.data(), ue.get(), ve.get(), qd1.data(), t1.get(), t2.get(), Q.get(), nq, nd);
          else
            mfg::bp3_elem_f<W>(V.Mv, V.Md, B.data(), dB.data(), Bt.data(), dBt.data(), ue.get(), ve.get(), qd6.data(),
                               Gx.get(), Gy.get(), Gz.get(), tx.get(), ta.get(), tb.get(), tc.get(), acc.get(), nq, nd);
          for (int l = 0; l < act; ++l)
            for (int j = 0; j < nd3; ++j) vg[mesh.emap[(size_t)(e0 + l) * nd3 + j]] += ve.get()[(size_t)j * W + l];
        }
      };
      const double flops = (is_bp1 ? bp1_flops_per_cell(nq, nd) : bp3_flops_per_cell(nq, nd)) * (double)nelem;
      std::vector<double> vref;
      if (check) { apply(variants[0]); vref = vg; }
      for (const Variant& V : variants) {
        apply(V);   // warm-up
        double relerr = 0.0;
        if (check) {
          double nrm = 0;
          for (size_t j = 0; j < vg.size(); ++j) { relerr = std::max(relerr, std::abs(vg[j] - vref[j])); nrm = std::max(nrm, std::abs(vref[j])); }
          relerr /= nrm > 0 ? nrm : 1.0;
        }
        const bool bad = check && relerr > 1e-12;
        wrong += bad;
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) { const double a = now_s(); apply(V); ts.push_back(now_s() - a); }
        std::vector<double> sorted = ts;
        std::sort(sorted.begin(), sorted.end());
        const double med = sorted[sorted.size() / 2];
        printf("%-4s %-3d %-11s %-9ld %-9ld %-11.3e %-10.3f %-9.2f %s\n", opname, p, V.name, nelem, mesh.ndofs, med,
               mesh.ndofs / med * 1e-9, flops / med * 1e-9, bad ? "WRONG" : "");
        if (f)
          for (int r = 0; r < (int)ts.size(); ++r)
            fprintf(f, "%ld,%s,%s,%s,%s,%s,neon,%s,\"%s\",%s,cross_element_strided,%s,%s,%d,%d,%s,affine,%ld,%ld,1,1,%s,%d,%.6e,%.6e,%.4f,%.3e\n",
                    tstamp, mfg::prov::git().c_str(), envs("MFG_JOB_ID", "local"), envs("MFG_ALLOC_ID", "0"),
                    mfg::prov::node().c_str(), mfg::prov::cpu().c_str(), mfg::prov::compiler().c_str(), mfg::prov::flags().c_str(),
                    V.name, V.eo, V.tile, p, nq, opname, nelem, mesh.ndofs, envs("MFG_BINDING", "unknown"), r, ts[r],
                    mesh.ndofs / ts[r], flops / ts[r] * 1e-9, relerr);
      }
    }
  }
  if (f) fclose(f);
  printf("\ncorrectness: %s\n", wrong ? "SOME VARIANTS WRONG" : "all variants match naive");
  return wrong ? 1 : 0;
}
