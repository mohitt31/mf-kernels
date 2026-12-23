// bp_baseline.cpp - MFEM / libCEED baselines for the mf-gen study, in the same CSV schema as
// mfgen/bench/bench_op.cpp (blueprint section 6.6: one row per timed repetition).
//
// Derived from benchmarks/mfem-comparison/src/mfem_bp.cpp (bench mode). Differences:
//   * one CSV row per repetition (hierarchical bootstrap in mfgen/bench/stats.py)
//   * --pmin/--pmax, MFG_* environment metadata, as bench_op
//   * a correctness invariant per case, which needs no second device:
//       BP1: |1^T M 1 - 1|            (unit-cube volume)
//       BP3: ||A 1||_inf / ||A x||_inf (gradient of a constant is zero)
//   * GFLOP/s from the same standard per-element count as bench_op (bp_operator.hpp)
//
// Mesh: structured n^3 hexahedra on the unit cube, order-p Gauss-Lobatto H1 space, q = p+2
// Gauss points (rule order 2p+3); n chosen exactly as bench_op's pick_n, so unique DoFs match.
//
// Device strings (--device), when MFEM is built with MFEM_USE_CEED=YES:
//   cpu                                native MFEM partial assembly
//   ceed-cpu:/cpu/self/opt/blocked     libCEED, optimised C, 8-element blocks
//   ceed-cpu:/cpu/self/avx/blocked     libCEED, AVX intrinsics tensor contraction
//   ceed-cpu:/cpu/self/xsmm/blocked    libCEED, LIBXSMM small-GEMM tensor contraction
//   ceed-cpu:/cpu/self/mfgen/blocked   libCEED + mf-gen kernels (mfgen/integration patch)
//
// Build:  g++ -std=c++17 -O3 -march=native bp_baseline.cpp -o bp_baseline \
//             -I$MFEM_DIR -L$MFEM_DIR -lmfem -L$CEED_DIR/lib -lceed -Wl,-rpath,$CEED_DIR/lib
#include "mfem.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
using namespace mfem;

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int pick_n(int p, long target) {  // identical to bench_op.cpp
  int n = (int)std::lround((std::cbrt((double)target) - 1.0) / p);
  return n < 2 ? 2 : n;
}
static const char* envs(const char* k, const char* d = "") { const char* v = getenv(k); return v ? v : d; }

static double bp1_flops_per_cell(int nq, int nd) {  // = mfk::bp1_flops_per_cell
  double interp = 2.0 * ((double)nq * nd * nd * nd + (double)nq * nq * nd * nd + (double)nq * nq * nq * nd);
  double integ  = 2.0 * ((double)nd * nq * nq * nq + (double)nd * nd * nq * nq + (double)nd * nd * nd * nq);
  return interp + (double)nq * nq * nq + integ;
}
static double bp3_flops_per_cell(int nq, int nd) {  // = mfk::bp3_flops_per_cell
  double grad  = 6.0 * ((double)nq * nd * nd * nd + (double)nq * nq * nd * nd + (double)nq * nq * nq * nd);
  double integ = 6.0 * ((double)nd * nq * nq * nq + (double)nd * nd * nq * nq + (double)nd * nd * nd * nq);
  return grad + 15.0 * (double)nq * nq * nq + integ;
}

int main(int argc, char** argv) {
  const char* device_config = "cpu";
  const char* op_sel = "both";
  const char* csv = nullptr;
  long target = 2000000;
  int reps = 21, pmin = 1, pmax = 8;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--device") && i + 1 < argc) device_config = argv[++i];
    else if (!strcmp(argv[i], "--op") && i + 1 < argc) op_sel = argv[++i];
    else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
    else if (!strcmp(argv[i], "--target") && i + 1 < argc) target = atol(argv[++i]);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pmin") && i + 1 < argc) pmin = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pmax") && i + 1 < argc) pmax = atoi(argv[++i]);
  }
  Device device(device_config);
  device.Print();

  FILE* f = nullptr;
  if (csv) {
    FILE* probe = fopen(csv, "r");
    const bool fresh = (probe == nullptr);
    if (probe) fclose(probe);
    f = fopen(csv, "a");
    if (f && fresh)
      fprintf(f, "timestamp,git_sha,job_id,alloc_id,node,arch,isa,compiler,flags,variant,layout,eo_mode,tile,p,q,bp,geometry,nelem,ndofs,"
                 "nranks,nthreads,binding,rep,time_s,dofs_per_s,gflops,max_rel_err_vs_naive\n");
  }
  const long tstamp = (long)time(nullptr);
  const std::string dev(device_config);
  const std::string variant = (dev == "cpu") ? "mfem_pa" : ("libceed:" + dev.substr(dev.find(':') + 1));

  for (int which = 0; which < 2; ++which) {
    const bool bp1 = (which == 0);
    if (bp1 && !strcmp(op_sel, "bp3")) continue;
    if (!bp1 && !strcmp(op_sel, "bp1")) continue;
    for (int p = pmin; p <= pmax; ++p) {
      const int n = pick_n(p, target), nd = p + 1, nq = p + 2;
      Mesh mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
      H1_FECollection fec(p, 3, BasisType::GaussLobatto);
      FiniteElementSpace fes(&mesh, &fec);
      const IntegrationRule& ir = IntRules.Get(Geometry::CUBE, 2 * p + 3);

      BilinearForm a(&fes);
      a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      ConstantCoefficient one(1.0);
      if (bp1) a.AddDomainIntegrator(new MassIntegrator(one, &ir));
      else a.AddDomainIntegrator(new DiffusionIntegrator(one, &ir));
      a.Assemble();

      Vector x(fes.GetVSize()), y(fes.GetVSize());
      x.Randomize(1);
      // invariant check (correctness, independent of the device)
      Vector ones(fes.GetVSize()), A1(fes.GetVSize());
      ones = 1.0;
      a.Mult(ones, A1);
      a.Mult(x, y);
      double inv;
      if (bp1) inv = std::fabs((ones * A1) - 1.0);
      else inv = A1.Normlinf() / std::max(y.Normlinf(), 1e-300);

      std::vector<double> ts;
      ts.reserve(reps);
      for (int r = 0; r < reps; ++r) {
        double t0 = now_s();
        a.Mult(x, y);
        ts.push_back(now_s() - t0);
      }
      const long udof = fes.GetTrueVSize();
      const double fl = (bp1 ? bp1_flops_per_cell(nq, nd) : bp3_flops_per_cell(nq, nd)) * fes.GetNE();
      std::vector<double> s = ts;
      std::sort(s.begin(), s.end());
      // x^T A x with the same deterministic x on every device: compare across devices
      printf("%s p=%-2d %-36s NE=%-8d uDOF=%-9ld med=%.3es GDOF/s=%.3f invariant=%.1e xAx=%.15e%s\n", bp1 ? "BP1" : "BP3", p,
             variant.c_str(), fes.GetNE(), udof, s[s.size() / 2], udof / s[s.size() / 2] * 1e-9, inv, x * y, inv > 1e-10 ? " CHECK" : "");
      if (f)
        for (int r = 0; r < reps; ++r)
          fprintf(f, "%ld,%s,%s,%s,%s,%s,%s,%s,\"%s\",%s,%s,%s,%s,%d,%d,%s,affine,%d,%ld,%s,1,%s,%d,%.6e,%.6e,%.4f,%.3e\n", tstamp,
                  envs("MFG_GIT_SHA", "unknown"), envs("MFG_JOB_ID", "local"), envs("MFG_ALLOC_ID", "0"), envs("MFG_NODE", "local"),
                  envs("MFG_ARCH", "unknown"), envs("MFG_ISA", "native"), envs("MFG_COMPILER", "unknown"), envs("MFG_FLAGS", ""),
                  variant.c_str(), dev == "cpu" ? "mfem_pa" : "libceed_blocked8", "library_default", "library_default", p, nq,
                  bp1 ? "BP1" : "BP3", fes.GetNE(), udof, envs("MFG_NRANKS", "1"), envs("MFG_BINDING", "unknown"), r, ts[r], udof / ts[r],
                  fl / ts[r] * 1e-9, inv);
    }
  }
  if (f) fclose(f);
  return 0;
}
